"""Analyze the captured drag-the-tile challenge and render an annotated board.

Usage:
    python scripts/check_drag.py [capture_dir] [out_png]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.solvers.drag import (  # noqa: E402
    analyze_drag_board,
    annotate_board,
    load_capture,
    solve_drag,
)

DEFAULT_CAPTURE = ROOT / "artifacts" / "live" / "20261210_191643" / "14_discord"
DEFAULT_OUT = ROOT / "artifacts" / "drag_agent" / "board_14.png"


def _fmt_matrix(matrix: list[list[str]]) -> str:
    width = max([len(v) for row in matrix for v in row] + [5])
    lines = []
    for row in matrix:
        lines.append("  ".join((v if v else ".").rjust(width) for v in row))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    capture = Path(argv[0]) if argv else DEFAULT_CAPTURE
    out_path = Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT

    canvas, draws, meta = load_capture(capture)
    prompt = meta.get("prompt_dom") or meta.get("prompt")
    analysis = analyze_drag_board(canvas, draws)
    solution = solve_drag(canvas, draws)

    grid = analysis["grid"]
    print(f"capture: {capture}")
    print(f"prompt:  {prompt}")
    print(
        "grid:    {rows} rows x {cols} cols  bbox={bbox}  cell={cw:.1f}x{ch:.1f}px".format(
            rows=grid["rows"],
            cols=grid["cols"],
            bbox=tuple(round(v, 1) for v in grid["bbox"]),
            cw=grid["cell_w"],
            ch=grid["cell_h"],
        )
    )
    print(f"draws:   {len(draws)} entries; badges detected: {analysis['n_badges']}")
    print("\nboard matrix (row 0 at top):")
    print(_fmt_matrix(analysis["matrix"]))
    print(
        f"\nspare: {analysis['spare_token']} at ({analysis['spare_center'][0]:.1f}, "
        f"{analysis['spare_center'][1]:.1f})  source={analysis['spare_source']}"
    )
    print(f"rule:  {analysis['win_rule']}")
    print("\ntop empty-cell candidates:")
    for cand in analysis["candidates"][:6]:
        tag = "WIN " if cand["is_win"] else "    "
        print(
            f"  {tag}({cand['row']},{cand['col']}) center=({cand['cx']:.1f},{cand['cy']:.1f}) "
            f"run_h={cand['run_h']} run_v={cand['run_v']} lines={cand['lines_completed']} "
            f"dist={cand['distance_to_spare']:.0f}"
        )
    if analysis["ambiguous"]:
        print("NOTE: more than one winning cell; ranked list returned.")

    print("\naction:")
    print(json.dumps({k: solution[k] for k in ("action", "from", "to", "handle")}, indent=2))
    print(f"drag path:        {solution['path']}")
    print(f"click fallback:   {solution['click_sequence']}")
    print(f"handle fallback:  {solution['handle_sequence']}")

    annotated = annotate_board(canvas, analysis, solution)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), annotated)
    print(f"\noverlay: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
