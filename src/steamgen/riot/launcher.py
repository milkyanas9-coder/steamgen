"""Console launcher: choose a credentials ``.txt`` via Windows file explorer.

On launch with no arguments the tool prints a short instruction, opens the
native file picker (Explorer-style dialog), reads the selected credentials
file into memory only, and processes each ``user:password`` line sequentially
through the native background Riot login.  For every account ``RIOT_USER`` /
``RIOT_PASS`` are set just for the duration of that account's run; values are
never displayed, logged or written to artifacts.  Each account gets its own
dedicated persistent Chrome profile and artifact subfolder so sessions do not
collide.  Displayed runner output is scrubbed of the account credentials as a
second line of defence.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

_MAX_CREDENTIALS_BYTES = 64 * 1024
LOGIN_TIMEOUT_SECONDS = 10


def parse_credentials_text(text: str) -> list[tuple[str, str]]:
    """Parse ``user:password`` lines into a list of account pairs.

    Blank lines and ``#`` comment lines are ignored.  A line splits on its
    first colon so passwords may contain further colons.  Error messages
    include only the line number, never file contents.
    """
    accounts: list[tuple[str, str]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(
                f"Line {lineno} is not in user:password format."
            )
        user, password = line.split(":", 1)
        user = user.strip()
        password = password.strip()
        if not user or not password:
            raise ValueError(
                f"Line {lineno} must include both user and password around ':'."
            )
        accounts.append((user, password))
    if not accounts:
        raise ValueError("The selected credentials file is empty.")
    return accounts


def _decode_credentials_bytes(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def load_credentials_file(path: str | Path) -> list[tuple[str, str]]:
    """Load ``user:password`` accounts without logging their contents."""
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
            "Credentials file is too large; use a small .txt file with one "
            "user:password account per line."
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


def mask_user(user: str) -> str:
    """Return a short, partly masked account label for console output."""
    name = user.strip()
    if not name:
        return "***"
    local, sep, domain = name.partition("@")
    if sep:
        shown = local[:2] if len(local) > 2 else local[:1]
        return f"{shown}***@{domain}"
    return f"{name[:2]}***" if len(name) > 2 else "***"


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def default_runs_root() -> Path:
    if getattr(sys, "frozen", False):
        return _app_root() / "runs"
    return _app_root() / "artifacts" / "runs" / "riot_gui"


def default_profile_root() -> Path:
    return (
        Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
        / "steamgen"
        / "riot-profiles-native"
    )


def profile_dir_for(user: str) -> Path:
    """Deterministic dedicated profile folder for one Riot account."""
    digest = hashlib.sha256(
        user.strip().lower().encode("utf-8")
    ).hexdigest()[:16]
    return default_profile_root() / digest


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


def run_login(
    user: str,
    password: str,
    out_dir: Path,
    profile_dir: Path | None = None,
) -> tuple[int, str]:
    """Run the native background login once for one account."""
    os.environ["RIOT_USER"] = user
    os.environ["RIOT_PASS"] = password
    buf = io.StringIO()
    code = 1
    try:
        from steamgen.riot import runner  # noqa: PLC0415

        argv = [
            "--native",
            "--background",
            "--submit",
            "--timeout",
            str(LOGIN_TIMEOUT_SECONDS),
            "--out",
            str(out_dir),
        ]
        if profile_dir is not None:
            argv.extend(["--profile-dir", str(profile_dir)])
        with redirect_stdout(buf), redirect_stderr(buf):
            code = int(runner.main(argv))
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
        return "Result: working - login succeeded, Riot session stored in the dedicated profile."
    if code == 7:
        return "Result: bad credentials (exit 7)."
    if code == 8:
        return (
            "Result: 2FA / email verification required (exit 8); no code was "
            "entered or bypassed."
        )
    return f"Result: other error (exit {code})."


def _empty_stats() -> dict[str, int]:
    return {"working": 0, "twofa": 0, "bad": 0, "other": 0}


def _record_stat(stats: dict[str, int], code: int) -> None:
    if code == 0:
        stats["working"] += 1
    elif code == 8:
        stats["twofa"] += 1
    elif code == 7:
        stats["bad"] += 1
    else:
        stats["other"] += 1


def _stats_line(stats: dict[str, int]) -> str:
    return (
        f"Stats: Working:{stats['working']}  2FA:{stats['twofa']}  "
        f"Bad credentials:{stats['bad']}  Other:{stats['other']}"
    )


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


def _finish(code: int, picked: bool) -> int:
    if picked and sys.stdin and sys.stdin.isatty():
        _pause()
    return code


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--check":
        return _self_check(args[1:])
    if args and args[0] in ("-h", "--help"):
        print(
            "Riot Login (background)\n"
            "Usage: RiotLogin.cmd [credentials.txt]\n"
            "The file holds one user:password account per line (comments "
            "starting with # and blank lines are ignored). With no file "
            "argument, Windows Explorer's file picker opens so you can choose "
            "the credentials .txt file."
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
            return _finish(2, picked)

    try:
        accounts = load_credentials_file(path)
    except ValueError as exc:
        print(f"Credentials file error: {exc}", flush=True)
        return _finish(2, picked)

    try:
        out_root = make_run_dir()
    except OSError as exc:
        print(str(exc), flush=True)
        return _finish(1, picked)

    try:
        from steamgen.riot.browser import prepare_browser  # noqa: PLC0415

        prepare_browser(log=lambda message: print(message, flush=True))
    except Exception as exc:  # noqa: BLE001
        print(f"Browser setup failed: {exc}", flush=True)
        return _finish(1, picked)

    print(
        f"Credentials file: {Path(path).name} ({len(accounts)} account(s))",
        flush=True,
    )
    print(
        "Running accounts sequentially in the background (one submission per "
        "account, hidden window)...",
        flush=True,
    )
    print(f"Artifacts: {out_root}", flush=True)

    results: list[tuple[int, str, int]] = []
    stats = _empty_stats()
    total = len(accounts)
    print(_stats_line(stats), flush=True)
    for idx, (user, password) in enumerate(accounts, 1):
        account_out = out_root / f"account_{idx:02d}"
        try:
            account_out.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(
                f"\nAccount {idx}/{total}: could not create artifacts: {exc}",
                flush=True,
            )
            _record_stat(stats, 1)
            results.append((idx, user, 1))
            print(_stats_line(stats), flush=True)
            continue
        profile_dir = profile_dir_for(user)
        print(f"\nAccount {idx}/{total} ({mask_user(user)})", flush=True)
        print(f"Artifacts: {account_out}", flush=True)
        code, text = run_login(user, password, account_out, profile_dir=profile_dir)
        if text.strip():
            print(text.rstrip(), flush=True)
        print(_result_line(code), flush=True)
        _record_stat(stats, code)
        print(_stats_line(stats), flush=True)
        results.append((idx, user, code))
        user = password = ""

    print("\nSummary:", flush=True)
    for idx, user, code in results:
        if code == 0:
            status = "WORKING"
        elif code == 7:
            status = "BAD CREDENTIALS"
        elif code == 8:
            status = "2FA REQUIRED (not entered)"
        else:
            status = f"OTHER (exit {code})"
        print(f"  {idx}. {mask_user(user)}: {status}", flush=True)
    print(_stats_line(stats), flush=True)
    succeeded = stats["working"]
    print(f"Processed {len(results)} account(s): {succeeded} succeeded.", flush=True)

    final_code = 0
    if len(results) != total or any(code != 0 for _, _, code in results):
        final_code = next(
            (code for _, _, code in results if code != 0),
            1,
        )
    return _finish(final_code, picked)


def _pause() -> None:
    try:
        input("Press Enter to close...")
    except EOFError:
        pass


if __name__ == "__main__":
    sys.exit(main())
