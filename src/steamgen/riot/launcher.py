"""Console launcher: choose a credentials ``.txt`` via Windows file explorer.

On launch with no arguments the tool prints a short instruction, opens the
native file picker (Explorer-style dialog), reads the selected credentials
file into memory only, and runs the native background Riot login with
``RIOT_USER`` / ``RIOT_PASS`` set just for the duration of the run.  Values are
never displayed, logged or written to artifacts; displayed runner output is
scrubbed of both values as a second line of defence.
"""

from __future__ import annotations

import io
import os
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

_MAX_CREDENTIALS_BYTES = 64 * 1024
_KEY_ALIASES = {
    "RIOT_USER": "user",
    "RIOTUSER": "user",
    "USERNAME": "user",
    "USER": "user",
    "RIOT_PASS": "password",
    "RIOTPASS": "password",
    "PASSWORD": "password",
    "PASS": "password",
}


def _split_assignment(line: str) -> tuple[str, str] | None:
    for sep in ("=", ":"):
        if sep not in line:
            continue
        key, value = line.split(sep, 1)
        norm = "_".join(key.strip().upper().split())
        field = _KEY_ALIASES.get(norm)
        if field:
            return field, value.strip()
    return None


def parse_credentials_text(text: str) -> tuple[str, str]:
    """Parse a credentials file's text into ``(user, password)``.

    Accepted formats (blank lines and ``#`` comment lines are ignored):

    * ``RIOT_USER=...`` and ``RIOT_PASS=...`` (also ``username=`` /
      ``password=``, with ``=`` or ``:`` as separator);
    * exactly two lines: username on the first, password on the second.

    Error messages never include file contents.
    """
    lines = [
        raw.strip()
        for raw in text.splitlines()
        if raw.strip() and not raw.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError("The selected credentials file is empty.")

    keyed: dict[str, str] = {}
    for line in lines:
        parsed = _split_assignment(line)
        if parsed is not None:
            field, value = parsed
            keyed[field] = value
    if keyed:
        user = keyed.get("user", "")
        password = keyed.get("password", "")
        if not user or not password:
            raise ValueError(
                "Credentials file must include both RIOT_USER and RIOT_PASS."
            )
        return user, password

    if len(lines) != 2:
        raise ValueError(
            "Credentials file must contain either RIOT_USER=... and "
            "RIOT_PASS=... lines, or exactly two lines: username then password."
        )
    user, password = lines[0], lines[1]
    if not user or not password:
        raise ValueError("Username or password is empty.")
    return user, password


def _decode_credentials_bytes(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def load_credentials_file(path: str | Path) -> tuple[str, str]:
    """Load credentials from a user-selected text file without logging it."""
    p = Path(path)
    try:
        if not p.is_file():
            raise ValueError("Select an existing credentials .txt file.")
        raw = p.read_bytes()
    except ValueError:
        raise
    except OSError:
        raise ValueError("Could not read the selected credentials file.") from None
    if not raw:
        raise ValueError("The selected credentials file is empty.")
    if len(raw) > _MAX_CREDENTIALS_BYTES:
        raise ValueError(
            "Credentials file is too large; use a small .txt file with the "
            "account credentials."
        )
    try:
        text = _decode_credentials_bytes(raw)
    except (UnicodeDecodeError, LookupError):
        raise ValueError("Credentials file is not valid text.") from None
    return parse_credentials_text(text)


def sanitize_output(text: str, secrets: tuple[str, ...]) -> str:
    """Scrub any accidental credential occurrence from displayed output."""
    cleaned = text
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "***")
    return cleaned


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def default_runs_root() -> Path:
    if getattr(sys, "frozen", False):
        return _app_root() / "runs"
    return _app_root() / "artifacts" / "runs" / "riot_gui"


def make_run_dir() -> Path:
    """Create a per-run artifact folder, falling back to LOCALAPPDATA."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidates = [
        default_runs_root(),
        Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
        / "steamgen"
        / "riot-login-runs",
    ]
    last_error: OSError | None = None
    for root in candidates:
        out = root / stamp
        try:
            out.mkdir(parents=True, exist_ok=True)
            return out
        except OSError as exc:
            last_error = exc
    raise OSError(f"could not create an artifacts folder: {last_error}")


def choose_credentials_file(initial_dir: str | None = None) -> str:
    """Open the Windows file explorer picker and return the chosen path."""
    import tkinter as tk  # noqa: PLC0415
    from tkinter import filedialog  # noqa: PLC0415

    start = initial_dir
    if not start:
        desktop = Path.home() / "Desktop"
        start = str(desktop if desktop.is_dir() else Path.home())
    root = tk.Tk()
    root.withdraw()
    try:
        try:
            root.attributes("-topmost", True)
            root.update()
        except Exception:  # noqa: BLE001
            pass
        return str(
            filedialog.askopenfilename(
                parent=root,
                title="Select Riot account credentials (.txt)",
                initialdir=start,
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            )
            or ""
        )
    finally:
        try:
            root.destroy()
        except Exception:  # noqa: BLE001
            pass


def run_login(user: str, password: str, out_dir: Path) -> tuple[int, str]:
    """Run the native background login once and return scrubbed output."""
    os.environ["RIOT_USER"] = user
    os.environ["RIOT_PASS"] = password
    buf = io.StringIO()
    code = 1
    try:
        from steamgen.riot import runner  # noqa: PLC0415

        with redirect_stdout(buf), redirect_stderr(buf):
            code = int(
                runner.main(
                    [
                        "--native",
                        "--background",
                        "--submit",
                        "--timeout",
                        "30",
                        "--out",
                        str(out_dir),
                    ]
                )
            )
    except BaseException as exc:  # noqa: BLE001
        code = 1
        buf.write(f"\nerror: {type(exc).__name__}: {exc}\n")
    finally:
        os.environ.pop("RIOT_USER", None)
        os.environ.pop("RIOT_PASS", None)
    text = sanitize_output(buf.getvalue(), (user, password))
    user = password = ""
    return code, text


def _result_line(code: int) -> str:
    if code == 0:
        return "Result: login succeeded - Riot session stored in the dedicated profile."
    if code == 7:
        return "Result: login failed (exit 7)."
    if code == 8:
        return (
            "Result: Riot requires email verification (exit 8); no code was "
            "entered or bypassed."
        )
    return f"Result: finished with exit code {code}."


def _self_check(extra: list[str]) -> int:
    try:
        from PIL import Image, ImageDraw  # noqa: F401, PLC0415
        from steamgen.riot import runner  # noqa: F401, PLC0415
        from steamgen.riot.native_chrome import NativeChrome  # noqa: F401, PLC0415

        if extra:
            load_credentials_file(extra[0])
        return 0
    except Exception:  # noqa: BLE001
        return 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--check":
        return _self_check(args[1:])
    if args and args[0] in ("-h", "--help"):
        print(
            "Riot Login (background)\n"
            "Usage: RiotLogin.cmd [credentials.txt]\n"
            "With no file argument, Windows Explorer's file picker opens so you "
            "can choose the credentials .txt file."
        )
        return 0

    picked = False
    if args and not args[0].startswith("-"):
        path = args[0]
    else:
        print(
            "Riot Login (background)\n"
            "Please choose your Riot account credentials .txt file in the file "
            "explorer window...",
            flush=True,
        )
        path = choose_credentials_file()
        picked = True
        if not path:
            print("No credentials file selected. Exiting.", flush=True)
            if picked and sys.stdin and sys.stdin.isatty():
                _pause()
            return 2

    try:
        user, password = load_credentials_file(path)
    except ValueError as exc:
        print(f"Credentials file error: {exc}", flush=True)
        code = 2
        if picked and sys.stdin and sys.stdin.isatty():
            _pause()
        return code

    try:
        out_dir = make_run_dir()
    except OSError as exc:
        print(str(exc), flush=True)
        if picked and sys.stdin and sys.stdin.isatty():
            _pause()
        return 1

    print(f"Credentials file: {Path(path).name}", flush=True)
    print(
        "Signing in to Riot in the background (one submission, hidden window)...",
        flush=True,
    )
    print(f"Artifacts: {out_dir}", flush=True)
    code, text = run_login(user, password, out_dir)
    if text.strip():
        print(text.rstrip(), flush=True)
    print(_result_line(code), flush=True)
    if picked and sys.stdin and sys.stdin.isatty():
        _pause()
    return code


def _pause() -> None:
    try:
        input("Press Enter to close...")
    except EOFError:
        pass


if __name__ == "__main__":
    sys.exit(main())
