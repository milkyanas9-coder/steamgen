"""Solve a saved hexagonal jigsaw drag board offline and write an overlay.

Usage
-----
    python scripts/research/jigsaw_solve.py BOARD.png --out overlay.png

``BOARD.png`` is the whole challenge canvas (the 500x470 CSS board or its
1000x940 backing store), exactly as saved by
``join_flow.run_jigsaw_challenge()`` (``artifacts/runs/steam_client_probe/jigsaw/board.png``)
or by the read-only dump.  The overlay marks the hole, the tray pieces with
their continuity scores, and the centre-to-centre drag the live flow performs.

Exit code is 0 when a confident plan exists, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from steamgen.solvers.puzzle_drag import solve_jigsaw


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("board", type=Path, help="challenge canvas image")
    ap.add_argument("--out", type=Path, help="overlay PNG path")
    ap.add_argument(
        "--fill",
        action="store_true",
        help="also paste the chosen piece into the hole for a visual check",
    )
    args = ap.parse_args(argv)

    board = cv2.imread(str(args.board), cv2.IMREAD_COLOR)
    if board is None:
        print(f"cannot read board: {args.board}", file=sys.stderr)
        return 2

    plan = solve_jigsaw(board)
    if plan is None:
        print(json.dumps({"ok": False, "reason": "not a jigsaw board"}))
        return 1

    scale = plan.scale
    payload = {
        "ok": plan.ok,
        "scale": round(scale, 3),
        "gap_center": [round(v, 2) for v in plan.gap_center],
        "gap_box": list(plan.gap_box),
        "best_index": plan.best_index,
        "confidence": round(plan.confidence, 4),
        "start_css": [round(v / scale, 2) for v in plan.start] if plan.ok else None,
        "pieces": [
            {
                "box": list(p.box),
                "center": [round(p.center[0], 1), round(p.center[1], 1)],
                "score": round(p.score, 2),
                "median": round(p.median, 2),
                "mean": round(p.mean, 2),
                "rotation": p.rotation,
                "samples": p.samples,
            }
            for p in plan.pieces
        ],
    }
    print(json.dumps(payload, indent=2))

    if args.out or args.fill:
        overlay = board.copy()
        x, y, w, h = plan.gap_box
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 220, 0), 1)
        for i, piece in enumerate(plan.pieces):
            px, py, pw, ph = piece.box
            chosen = i == plan.best_index
            color = (0, 220, 0) if chosen else (0, 160, 255)
            label = f"{piece.score:.1f}" + (" *" if chosen else "")
            cv2.rectangle(overlay, (px, py), (px + pw, py + ph), color, 1)
            cv2.putText(
                overlay, label, (px + 2, max(12, py - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )
            cx, cy = (int(round(v)) for v in piece.center)
            cv2.drawMarker(overlay, (cx, cy), color, cv2.MARKER_CROSS, 12, 1)
        gx, gy = (int(round(v)) for v in plan.gap_center)
        cv2.drawMarker(overlay, (gx, gy), (0, 220, 0), cv2.MARKER_TILTED_CROSS, 16, 1)
        if plan.ok:
            sx, sy = (int(round(v)) for v in plan.start)
            cv2.arrowedLine(overlay, (sx, sy), (gx, gy), (255, 160, 0), 1, cv2.LINE_AA)

        if args.fill and plan.ok:
            piece = plan.pieces[plan.best_index]
            dx, dy = plan.gap_center[0] - piece.center[0], plan.gap_center[1] - piece.center[1]
            matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            warp = cv2.warpAffine(
                board, matrix,
                (board.shape[1], board.shape[0]), flags=cv2.INTER_NEAREST,
            )
            mask = cv2.warpAffine(
                piece.mask, matrix,
                (board.shape[1], board.shape[0]), flags=cv2.INTER_NEAREST,
            )
            hole = plan.gap_box
            keep = (
                (np.arange(mask.shape[1])[None, :] >= hole[0] + 2)
                & (np.arange(mask.shape[1])[None, :] <= hole[0] + hole[2] - 2)
                & (np.arange(mask.shape[0])[:, None] >= hole[1] + 2)
                & (np.arange(mask.shape[0])[:, None] <= hole[1] + hole[3] - 2)
            )
            take = (mask > 0) & keep
            overlay[take] = warp[take]

        out = args.out or args.board.with_name(args.board.stem + "_plan.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), overlay)
        print(f"overlay -> {out}")
    return 0 if plan.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
