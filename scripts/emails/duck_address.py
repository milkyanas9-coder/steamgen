"""Mint / list DuckDuckGo Email Protection addresses.

Duck has no public "give me a token" endpoint: the Bearer token comes from the
DuckDuckGo app/browser after email-protection signup (Settings -> Email
Protection).  Everything after that is automatable, which is what this script
does.

Usage:
    set DUCK_TOKEN=...            (or --token-file path)
    python scripts/emails/duck_address.py            # create one address
    python scripts/emails/duck_address.py --list     # show existing ones
    python scripts/emails/duck_address.py --json     # machine-readable output

Addresses are stored in artifacts/emails/duck_addresses.json (append-only).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "artifacts" / "emails" / "duck_addresses.json"
BASE = "https://quack.duckduckgo.com/api/email/addresses"


def _token(args) -> str:
    tok = os.environ.get("DUCK_TOKEN", "").strip()
    if not tok and args.token_file:
        tok = Path(args.token_file).read_text(encoding="utf-8").strip()
    if not tok:
        sys.exit(
            "missing DUCK_TOKEN.\n"
            "Get it from the DuckDuckGo app: Settings -> Email Protection ->\n"
            "the autofill/extension authorization, or capture the Authorization\n"
            "header the app sends to quack.duckduckgo.com."
        )
    return tok


def _call(method: str, token: str) -> dict | list:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    resp = requests.request(method, BASE, headers=headers, timeout=30)
    if resp.status_code == 401:
        sys.exit("token rejected (401): re-export DUCK_TOKEN from the Duck app")
    if resp.status_code == 429:
        sys.exit("Duck rate-limited this account (429): wait or use another account")
    resp.raise_for_status()
    return resp.json()


def _ledger_add(address: str) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if LEDGER.exists():
        rows = json.loads(LEDGER.read_text(encoding="utf-8") or "[]")
    rows.append({"address": address, "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    LEDGER.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-file")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    token = _token(args)
    if args.list:
        rows = _call("GET", token)
        out = [r.get("address") for r in rows] if isinstance(rows, list) else rows
        print(json.dumps(out, indent=2) if args.json else "\n".join(out or []))
        return 0

    data = _call("POST", token)
    address = data.get("address") if isinstance(data, dict) else None
    if not address:
        sys.exit(f"unexpected response: {data!r}")
    _ledger_add(address)
    print(json.dumps({"address": address}, indent=2) if args.json else address)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
