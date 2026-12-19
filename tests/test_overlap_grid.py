"""Tests for the "click on all cells where two lines overlap" solver."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.solvers.overlap_grid import (  # noqa: E402
    _arm_hue_from_patch,
    _circular_hue_distance,
    _hue_mode,
    analyze_overlap_grid,
    annotate_overlap_grid,
    solve_overlap_grid,
)

CAPTURE = ROOT / "artifacts" / "live" / "20261210_191643" / "07_hcaptcha" / "canvas.png"
ROI_OFFSET = (20.0, 270.0)

EXPECTED_CELLS = {(3, 0), (6, 1), (0, 3), (4, 7)}
EXPECTED_ROI_POINTS = [(442.5, 65.5), (664.5, 139.1), (220.5, 286.3), (516.5, 580.7)]
EXPECTED_POINTS = [(x + ROI_OFFSET[0], y + ROI_OFFSET[1]) for x, y in EXPECTED_ROI_POINTS]


# ---------------------------------------------------------------------------
# Unit helpers
# ---------------------------------------------------------------------------


def test_circular_hue_distance_wraps() -> None:
    assert _circular_hue_distance(10, 170) == 20.0
    assert _circular_hue_distance(170, 10) == 20.0
    assert _circular_hue_distance(179, 1) == 2.0
    assert _circular_hue_distance(0, 0) == 0.0
    assert _circular_hue_distance(0, 90) == 90.0
    assert _circular_hue_distance(30.0, 30.5) == 0.5
    # symmetry for a range of hues
    for a in (0, 15, 75, 120, 179):
        for b in (0, 40, 100, 155, 178):
            assert _circular_hue_distance(a, b) == _circular_hue_distance(b, a)


def test_hue_mode_on_synthetic_hues() -> None:
    hues = np.array([30] * 20, dtype=np.int32)
    mode = _hue_mode(hues)
    assert mode is not None
    assert _circular_hue_distance(mode, 30) <= 3

    rng = np.random.default_rng(7)
    spread = np.concatenate([np.arange(25, 36), rng.integers(25, 36, size=40)]).astype(np.int32)
    mode = _hue_mode(spread)
    assert mode is not None
    assert _circular_hue_distance(mode, 30) <= 3

    # empty input has no mode
    assert _hue_mode(np.array([], dtype=np.int32)) is None
    # a strict minimum count is honoured
    assert _hue_mode(np.array([10] * 5), min_count=6) is None


def test_arm_hue_mode_on_synthetic_patch() -> None:
    patch = np.zeros((9, 9, 3), dtype=np.uint8)
    patch[..., 0] = 30
    patch[..., 1] = 220
    patch[..., 2] = 220
    hue, coverage, n_vivid = _arm_hue_from_patch(patch)
    assert hue is not None
    assert _circular_hue_distance(hue, 30) <= 3
    assert coverage == 1.0
    assert n_vivid == 81

    # background-like patch: vivid count below the threshold -> no stroke
    dark = np.zeros((9, 9, 3), dtype=np.uint8)
    dark[..., 0] = 30
    dark[..., 1] = 20
    dark[..., 2] = 80
    hue, coverage, n_vivid = _arm_hue_from_patch(dark)
    assert hue is None
    assert n_vivid == 0
    assert coverage == 0.0


# ---------------------------------------------------------------------------
# 07 capture regression
# ---------------------------------------------------------------------------


def _capture() -> np.ndarray:
    if not CAPTURE.exists():
        import pytest

        pytest.skip(f"capture missing: {CAPTURE}")
    canvas = cv2.imread(str(CAPTURE))
    assert canvas is not None
    return canvas


def test_07_returns_exactly_four_verified_crossings() -> None:
    canvas = _capture()
    analysis = analyze_overlap_grid(canvas, "Click on all cells where two lines overlap")
    chosen_cells = {(int(c["i"]), int(c["j"])) for c in analysis["chosen"]}
    assert chosen_cells == EXPECTED_CELLS
    assert analysis["n_candidates"] == 4
    assert analysis["n_chosen"] == 4

    points = solve_overlap_grid(canvas, "Click on all cells where two lines overlap")
    assert len(points) == 4
    for expected in EXPECTED_POINTS:
        nearest = min(math.hypot(x - expected[0], y - expected[1]) for x, y in points)
        assert nearest <= 12.0, f"no point within 12 px of {expected} (nearest {nearest:.1f})"


def test_07_points_stay_inside_canvas() -> None:
    canvas = _capture()
    points = solve_overlap_grid(canvas)
    height, width = canvas.shape[:2]
    assert points
    for x, y in points:
        assert 0.0 <= x < width
        assert 0.0 <= y < height


def test_annotate_returns_canvas_sized_overlay() -> None:
    canvas = _capture()
    analysis = analyze_overlap_grid(canvas)
    overlay = annotate_overlap_grid(canvas, analysis)
    assert overlay.shape == canvas.shape
    assert overlay.dtype == canvas.dtype
    # overlay must actually modify pixels
    assert np.any(overlay != canvas)


# ---------------------------------------------------------------------------
# Six-point cap on a synthetic board with eight crossings
# ---------------------------------------------------------------------------


def _synthetic_eight_crossings() -> tuple[np.ndarray, list[tuple[int, int]]]:
    canvas = np.full((940, 1000, 3), 18, np.uint8)
    xs = [ROI_OFFSET[0] + 220.5 + 74.0 * i for i in range(8)]
    ys = [ROI_OFFSET[1] + 65.5 + 73.6 * j for j in range(8)]
    color_a = cv2.cvtColor(np.uint8([[[15, 220, 235]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    color_b = cv2.cvtColor(np.uint8([[[100, 220, 235]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    rows, cols = [2, 5], [1, 3, 4, 6]
    for j in rows:
        y = int(round(ys[j]))
        cv2.line(canvas, (int(xs[0]) - 45, y), (int(xs[-1]) + 45, y), color_a, 12, cv2.LINE_AA)
    for i in cols:
        x = int(round(xs[i]))
        cv2.line(canvas, (x, int(ys[0]) - 45), (x, int(ys[-1]) + 45), color_b, 12, cv2.LINE_AA)
    return canvas, [(i, j) for j in rows for i in cols]


def test_more_than_six_candidates_are_capped() -> None:
    canvas, expected_cells = _synthetic_eight_crossings()
    analysis = analyze_overlap_grid(canvas, "Click on all cells where two lines overlap")
    assert analysis["n_candidates"] == 8
    assert len(expected_cells) == 8

    points = solve_overlap_grid(canvas)
    assert len(points) == 6
    # every returned point is one of the eight synthetic crossings
    expected_xy = [
        (ROI_OFFSET[0] + 220.5 + 74.0 * i, ROI_OFFSET[1] + 65.5 + 73.6 * j)
        for i, j in expected_cells
    ]
    for x, y in points:
        assert min(math.hypot(x - ex, y - ey) for ex, ey in expected_xy) <= 10.0

    # scores must be in descending order
    scores = [c["score"] for c in analysis["chosen"]]
    assert scores == sorted(scores, reverse=True)
