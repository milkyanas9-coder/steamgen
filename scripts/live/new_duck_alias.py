"""Create fresh DuckDuckGo ``@duck.com`` aliases for signup runs.

The bearer token is read from ``DDG_EMAIL_TOKEN`` (or ``--token``) and is
never printed.  Each generated address is appended to
``artifacts/emails/duck_aliases.json`` together with an optional note, so the
alias used for a signup can be found later when the verification mail arrives.

Usage
-----
    python scripts/live/new_duck_alias.py --note "steam signup"
    python scripts/live/new_duck_alias.py --count 3
    python scripts/live/new_duck_alias.py --json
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

from steamgen.mail.duck import (  # noqa: E402
    TOKEN_ENV,
    DuckAliasError,
    create_alias,
    record_alias,
    token_from_env,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=1, help="aliases to create (1-10)")
    ap.add_argument("--note", default="", help="label stored in the ledger")
    ap.add_argument("--token", default=None, help=f"bearer token (default: ${TOKEN_ENV})")
    ap.add_argument("--ledger", type=Path, default=None, help="override ledger path")
    ap.add_argument("--json", action="store_true", help="print a JSON array")
    args = ap.parse_args(argv)

    if not 1 <= args.count <= 10:
        print("--count must be between 1 and 10", file=sys.stderr)
        return 2
    if args.token is None and not token_from_env():
        print(
            f"no token: set {TOKEN_ENV}/{TOKEN_FILE_ENV} or pass --token",
            file=sys.stderr,
        )
        return 2

    made: list[str] = []
    seen: set[str] = set()
    try:
        for _ in range(args.count):
            email = create_alias(args.token, avoid=seen)
            seen.add(email)
            made.append(email)
            record_alias(email, note=args.note, path=args.ledger)
    except DuckAliasError as exc:
        print(f"alias failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(made, indent=2))
    else:
        for email in made:
            print(email)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
