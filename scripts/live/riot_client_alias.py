"""Read the display name of the account already signed into Riot Client.

This is the no-browser/no-OTP fallback: if Riot Client is installed and signed
in, its local loopback API exposes the account's Riot ID.  The lockfile
password and any tokens stay in memory and are never printed or written.

Usage:
    python scripts/live/riot_client_alias.py
    python scripts/live/riot_client_alias.py --lockfile <path> --json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_LOCKFILE = (
    Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
    / "Riot Games"
    / "Riot Client"
    / "Config"
    / "lockfile"
)
USERINFO_PATH = "/rso-auth/v1/authorization/userinfo"


def read_lockfile(path: Path) -> tuple[str, int, str, str]:
    """Return ``(name, port, password, protocol)`` from Riot's lockfile."""
    text = path.read_text(encoding="utf-8").strip()
    parts = text.split(":", 4)
    if len(parts) != 5:
        raise ValueError("unexpected Riot Client lockfile format")
    name, _pid, port, password, protocol = parts
    if not port.isdigit():
        raise ValueError("Riot Client lockfile has no valid port")
    return name, int(port), password, protocol


def fetch_userinfo(port: int, password: str, *, timeout: float = 10.0) -> dict:
    base = f"https://127.0.0.1:{port}"
    auth = base64.b64encode(("riot:" + password).encode("utf-8")).decode("ascii")
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    request = urllib.request.Request(
        base + USERINFO_PATH,
        headers={"Authorization": "Basic " + auth, "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        outer = json.loads(response.read().decode("utf-8", "replace"))
    info = outer.get("userInfo") if isinstance(outer, dict) else None
    if isinstance(info, str):
        info = json.loads(info)
    if not isinstance(info, dict):
        raise ValueError("Riot Client userinfo response was not an object")
    return info


def alias_from_userinfo(info: dict) -> dict:
    acct = info.get("acct")
    if not isinstance(acct, dict):
        acct = {}
    game_name = acct.get("game_name") if isinstance(acct.get("game_name"), str) else ""
    tag_line = acct.get("tag_line") if isinstance(acct.get("tag_line"), str) else ""
    return {
        "game_name": game_name,
        "tag_line": tag_line,
        "display_name": f"{game_name}#{tag_line}" if game_name and tag_line else game_name,
        "region": info.get("region") or info.get("country") or "",
        "source": "riot-client-local-api",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lockfile", default=str(DEFAULT_LOCKFILE))
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args(argv)

    path = Path(args.lockfile)
    if not path.is_file():
        print(f"Riot Client lockfile not found: {path}", file=sys.stderr)
        return 2
    try:
        _name, port, password, protocol = read_lockfile(path)
        if protocol != "https":
            print(f"unexpected Riot Client protocol: {protocol}", file=sys.stderr)
            return 3
        info = fetch_userinfo(port, password, timeout=args.timeout)
        alias = alias_from_userinfo(info)
    except urllib.error.HTTPError as exc:
        print(
            f"Riot Client local API returned HTTP {exc.code} "
            "(is Riot Client signed in and fully started?)",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, urllib.error.URLError) as exc:
        print(f"could not read Riot Client account: {exc}", file=sys.stderr)
        return 1
    finally:
        password = ""  # drop the lockfile secret as soon as the request is made

    if not alias["display_name"]:
        print("Riot Client userinfo did not include a Riot ID", file=sys.stderr)
        return 4
    if args.json:
        print(json.dumps(alias, ensure_ascii=False))
    else:
        print(alias["display_name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
