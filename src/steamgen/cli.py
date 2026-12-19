"""Unified command line entry point: ``python -m steamgen <command>``.

Commands
--------
targets      List Chrome DevTools targets on the Steam client CDP endpoint.
steam-join   Solve one live Steam-client hCaptcha and (optionally) submit.
point        Solve a saved electricity point-board screenshot offline.
demo         Print pointers to the Playwright demo runner in ``scripts/live``.
"""

from __future__ import annotations

import json
import sys

from steamgen.paths import ROOT


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="steamgen",
        description="hCaptcha solver toolkit (dataset, models, solvers, live CDP flow).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("targets", help="list CDP targets on 127.0.0.1:8080")

    p_join = sub.add_parser("steam-join", help="solve one Steam-client hCaptcha")
    p_join.add_argument("--self-test", action="store_true", help="classify saved instrument tiles")
    p_join.add_argument("--submit", action="store_true", help="submit the join form after a token")
    p_join.add_argument("--pages", type=int, default=3)

    p_point = sub.add_parser("point", help="solve a saved point-board image")
    p_point.add_argument("--board", required=True)
    p_point.add_argument("--prompt", required=True)
    p_point.add_argument("--rect", default=None, help="x,y,w,h image strip (auto-detected if omitted)")
    p_point.add_argument("--debug", default=None, help="write an overlay PNG here")

    sub.add_parser("demo", help="show how to run the public-demo live probe")
    return parser


def cmd_targets(_args) -> int:
    from steamgen.cdp import target_list

    try:
        targets = target_list()
    except Exception as exc:  # noqa: BLE001
        print(f"CDP endpoint unavailable: {exc}")
        return 2
    for t in targets:
        print(f"{t.get('type','?'):9} {t.get('id','?')}  {(t.get('url') or '')[:120]}")
    return 0


def cmd_steam_join(args) -> int:
    from steamgen.steam.join_flow import main as join_main

    argv = []
    if args.self_test:
        argv.append("--self-test")
    if args.submit:
        argv.append("--submit")
    argv.extend(["--pages", str(args.pages)])
    return join_main(argv)


def cmd_point(args) -> int:
    from steamgen.solvers.point import main as point_main

    argv = ["--board", args.board, "--prompt", args.prompt]
    if args.rect:
        argv.extend(["--rect", args.rect])
    if args.debug:
        argv.extend(["--debug", args.debug])
    return point_main(argv)


def cmd_demo(_args) -> int:
    print("Public demo (Playwright, public hCaptcha keys only):")
    print(f"  python {ROOT / 'scripts' / 'live' / 'solve_live.py'} --key easy --attempts 3")
    print(f"  python {ROOT / 'scripts' / 'live' / 'live_probe.py'} --key discord --attempts 3")
    print("See docs/OPERATIONS.md for the Steam client runbook.")
    return 0


COMMANDS = {
    "targets": cmd_targets,
    "steam-join": cmd_steam_join,
    "point": cmd_point,
    "demo": cmd_demo,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
