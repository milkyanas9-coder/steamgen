"""Solve a saved picture-piece drag board offline and write an overlay.

Usage
-----
    python scripts/research/picture_drag_solve.py BOARD.png PIECE.png \
        --slot 90 84 --out overlay.png

Run this against the crops saved by ``join_flow.dump_challenge_visuals()``
(``artifacts/runs/steam_client_probe/unsupported_debug/``) before wiring the
solver into the live flow.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from steamgen.solvers.picture_drag import solve_piece_drag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("board", type=Path, help="board image (the photograph with the hole)")
    ap.add_argument("piece", type=Path, help="draggable piece image")
    ap.add_argument(
        "--slot",
        type=float,
        nargs=2,
        metavar=("W", "H"),
        help="expected hole size in board pixels (entity size); default: piece size",
    )
    ap.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=[1.0],
        help="slot size multipliers to try (default: 1.0)",
    )
    ap.add_argument("--out", type=Path, help="overlay PNG path")
    args = ap.parse_args(argv)

    board = cv2.imread(str(args.board), cv2.IMREAD_COLOR)
    piece = cv2.imread(str(args.piece), cv2.IMREAD_UNCHANGED)
    if board is None:
        print(f"cannot read board: {args.board}", file=sys.stderr)
        return 2
    if piece is None:
        print(f"cannot read piece: {args.piece}", file=sys.stderr)
        return 2

    plan = solve_piece_drag(
        board,
        piece,
        slot_size=tuple(args.slot) if args.slot else None,
        scale_steps=tuple(args.scales),
    )
    payload = {
        "ok": plan.ok,
        "confidence": round(plan.confidence, 4),
        "board_size": plan.board_size,
        "target_box": plan.target_box,
        "target_center": [round(v, 2) for v in plan.target_center],
        "target_fraction": [round(v, 5) for v in plan.target_fraction],
        "candidates": [
            {
                "box": c.box,
                "score": round(c.score, 4),
                "continuity": round(c.continuity, 4),
                "flatness": round(c.flatness, 4),
                "edge": round(c.edge, 4),
                "mad": round(c.mad, 2),
            }
            for c in plan.candidates
        ],
    }
    print(json.dumps(payload, indent=2))

    if args.out:
        overlay = board.copy()
        for i, cand in enumerate(plan.candidates):
            x, y, w, h = cand.box
            color = (0, 220, 0) if i == 0 else (0, 160, 255)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                overlay,
                f"{cand.score:.2f}",
                (x + 3, max(12, y + 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        cx, cy = (int(round(v)) for v in plan.target_center)
        cv2.drawMarker(
            overlay, (cx, cy), (0, 220, 0), cv2.MARKER_CROSS, 18, 2
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), overlay)
        print(f"overlay -> {args.out}")
    return 0 if plan.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
