"""Regression test for the hCaptcha count-grid family.

The 2026-12-11 Steam capture shows a legend with "1x red panda" and "1x tiger"
over a 4x3 animal grid.  The only correct clicks are the red-panda tile and the
tiger tile; every other animal is a decoy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.solvers.countgrid import (  # noqa: E402
    analyze_count_grid,
    clip_available,
    detect_grid_tiles,
    detect_legend_icons,
    solve_count_grid,
)

CAPTURE = (
    ROOT
    / "artifacts"
    / "runs"
    / "steam_join_20261211_join4"
    / "solve"
    / "icons"
    / "page0.png"
)
RED_PANDA_BOX = (209, 612, 133, 124)
TIGER_BOX = (222, 767, 117, 117)

# A later capture whose second legend target is a mostly-white chicken.  A
# saturation-only legend detector misses it, so this guards the pill anchor.
CHICKEN_CAPTURE = (
    ROOT
    / "artifacts"
    / "runs"
    / "steam_join_20261211_cooldown1"
    / "solve_a0"
    / "countgrid"
    / "page0.png"
)
HEDGEHOG_BOX = (364, 459, 134, 132)
CHICKEN_BOX = (514, 464, 130, 128)

requires_clip = pytest.mark.skipif(not clip_available(), reason="CLIP required")


def _capture():
    if not CAPTURE.exists():
        pytest.skip(f"capture missing: {CAPTURE}")
    canvas = cv2.imread(str(CAPTURE))
    assert canvas is not None
    return canvas


def _inside(point: tuple[float, float], box: tuple[int, int, int, int]) -> bool:
    x, y = point
    bx, by, bw, bh = box
    return bx <= x <= bx + bw and by <= y <= by + bh


def test_grid_and_legend_detection() -> None:
    canvas = _capture()
    tiles = detect_grid_tiles(canvas)
    assert len(tiles) == 12
    assert RED_PANDA_BOX in tiles
    assert TIGER_BOX in tiles
    legend = detect_legend_icons(canvas, min(box[1] for box in tiles))
    assert len(legend) == 2


@requires_clip
def test_count_grid_picks_red_panda_and_tiger() -> None:
    canvas = _capture()
    analysis = analyze_count_grid(canvas)
    assert analysis["error"] == ""
    points = analysis["points"]
    assert len(points) == 2
    assert any(_inside(p, RED_PANDA_BOX) for p in points)
    assert any(_inside(p, TIGER_BOX) for p in points)
    assert solve_count_grid(canvas) == points


def test_legend_detects_white_chicken() -> None:
    if not CHICKEN_CAPTURE.exists():
        pytest.skip(f"capture missing: {CHICKEN_CAPTURE}")
    canvas = cv2.imread(str(CHICKEN_CAPTURE))
    assert canvas is not None
    tiles = detect_grid_tiles(canvas)
    legend = detect_legend_icons(canvas, min(box[1] for box in tiles))
    assert len(legend) == 2


@requires_clip
def test_count_grid_picks_hedgehog_and_chicken() -> None:
    if not CHICKEN_CAPTURE.exists():
        pytest.skip(f"capture missing: {CHICKEN_CAPTURE}")
    canvas = cv2.imread(str(CHICKEN_CAPTURE))
    assert canvas is not None
    analysis = analyze_count_grid(canvas)
    assert analysis["error"] == ""
    points = analysis["points"]
    assert len(points) == 2
    assert any(_inside(p, HEDGEHOG_BOX) for p in points)
    assert any(_inside(p, CHICKEN_BOX) for p in points)
