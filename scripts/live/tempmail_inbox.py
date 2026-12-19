"""Create and poll mail.tm disposable inboxes.

    python scripts/live/tempmail_inbox.py new
    python scripts/live/tempmail_inbox.py new --json
    python scripts/live/tempmail_inbox.py messages --address a@b
    python scripts/live/tempmail_inbox.py wait --address a@b --timeout 300

``new`` prints the address (and records the login in
``artifacts/emails/tempmail_inboxes.json``).  ``wait`` polls for a Steam
verification mail and prints the link.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SRC = ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from steamgen.mail.tempmail import (  # noqa: E402
    TempMailError,
    create_inbox,
    inbox_from_ledger,
    messages,
    record_inbox,
    wait_for_steam_link,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("new", "messages", "wait"), nargs="?", default="new")
    ap.add_argument("--address", default=None, help="existing inbox address")
    ap.add_argument("--prefix", default="user", help="local-part prefix for new")
    ap.add_argument("--timeout", type=float, default=180.0, help="wait timeout (s)")
    ap.add_argument("--poll", type=float, default=5.0, help="poll interval (s)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.command == "new":
            inbox = create_inbox(prefix=args.prefix)
            record_inbox(inbox)
            if args.json:
                print(json.dumps(inbox.as_dict(), indent=2))
            else:
                print(inbox.address)
            return 0

        if not args.address:
            print("--address is required for this command", file=sys.stderr)
            return 2
        inbox = inbox_from_ledger(args.address)

        if args.command == "messages":
            rows = messages(inbox.token)
            payload = [
                {
                    "id": row.get("id"),
                    "subject": row.get("subject"),
                    "from": row.get("from"),
                    "createdAt": row.get("createdAt"),
                }
                for row in rows
            ]
            print(json.dumps(payload, indent=2))
            return 0

        link, seen = wait_for_steam_link(
            inbox.token, timeout=args.timeout, poll=args.poll
        )
        print(json.dumps({"link": link, "seen": seen}, indent=2))
        return 0 if link else 1
    except TempMailError as exc:
        print(f"tempmail failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
