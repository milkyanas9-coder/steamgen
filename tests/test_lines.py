"""Regression tests for the short-lines solver on the 2026-12-10 live captures."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.solvers.lines import (  # noqa: E402
    MAX_EDGE,
    ROI,
    _reject_reason,
    analyze_short_lines,
    annotate_short_lines,
    count_from_prompt,
    longest_skeleton_path,
    solve_short_lines,
)

CAPTURE_DIR = ROOT / "artifacts" / "live" / "20261210_191643"
LIVE_PAGE0 = (
    ROOT / "artifacts" / "runs" / "live_drag_20261210" / "attempt_01" / "lines" / "page0.png"
)
PROMPT = "Please click on the TWO lines that are shorter"

# Ground-truth stroke rectangles in absolute canvas coordinates: (x, y, w, h).
# 02: olive stroke (shortest) and salmon stroke (second shortest).
GT_02_OLIVE = (233, 619, 99, 91)
GT_02_SALMON = (528, 698, 179, 73)
# 06: the thick yellow->mint L-shaped stroke must survive ranking.
GT_06_YELLOW_L = (261, 687, 95, 104)


def _sam_available() -> bool:
    from steamgen.paths import weight_path

    if not weight_path("sam_b.pt").exists():
        return False
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def _point_in_box(
    point: tuple[float, float], box: tuple[int, int, int, int], pad: float = 0.0
) -> bool:
    x, y = point
    bx, by, bw, bh = box
    return (
        bx - pad <= x <= bx + bw + pad
        and by - pad <= y <= by + bh + pad
    )


@pytest.fixture(scope="module")
def analyses() -> dict[str, dict]:
    """Run SAM exactly once per capture and reuse the analyses for every test."""
    if not _sam_available():
        pytest.skip("SAM weights or CUDA unavailable")
    out: dict[str, dict] = {}
    for scene in ("02_discord", "06_discord"):
        canvas_path = CAPTURE_DIR / scene / "canvas.png"
        if not canvas_path.exists():
            pytest.skip(f"capture missing: {canvas_path}")
        canvas = cv2.imread(str(canvas_path))
        assert canvas is not None
        analysis = analyze_short_lines(canvas, PROMPT)
        analysis["_canvas"] = canvas
        analysis["_points"] = solve_short_lines(canvas, PROMPT)
        out[scene] = analysis
    return out


@pytest.fixture(scope="module")
def live_page0() -> dict:
    if not _sam_available():
        pytest.skip("SAM weights or CUDA unavailable")
    if not LIVE_PAGE0.exists():
        pytest.skip(f"live page missing: {LIVE_PAGE0}")
    canvas = cv2.imread(str(LIVE_PAGE0))
    analysis = analyze_short_lines(canvas, PROMPT)
    analysis["_points"] = solve_short_lines(canvas, PROMPT)
    return analysis


def test_live_page0_prefers_mint_stroke_and_rejects_ridge(live_page0: dict) -> None:
    points = live_page0["_points"]
    assert len(points) == 2
    # The genuine mint stroke is the shortest (sk~118); the left beige loop is
    # second (sk~328).  The pale grassy ridge (edge 0.49) must not be chosen.
    mint = (354, 629, 30, 126)
    left_loop = (54, 524, 169, 153)
    ridge = (679, 577, 140, 104)
    assert any(_point_in_box(p, mint, pad=10) for p in points), points
    assert any(_point_in_box(p, left_loop, pad=15) for p in points), points
    assert not any(_point_in_box(p, ridge, pad=5) for p in points), points
    assert all(c["edge"] <= MAX_EDGE + 1e-9 for c in live_page0["candidates"])


def test_count_from_prompt() -> None:
    assert count_from_prompt(PROMPT) == 2
    assert count_from_prompt("Please click on the TWO lines that are shorter") == 2
    assert count_from_prompt("Please click on the three lines that are shorter") == 3
    assert count_from_prompt("Select 4 lines") == 4
    assert count_from_prompt("Please click on the lines that are shorter") == 2
    assert count_from_prompt("", default=2) == 2


def test_longest_skeleton_path_on_synthetic_line() -> None:
    skel = np.zeros((40, 140), dtype=bool)
    skel[20, 10:120] = True
    length, path = longest_skeleton_path(skel)
    assert len(path) == 110
    assert {path[0], path[-1]} == {(20, 10), (20, 119)}
    assert length == pytest.approx(109.0, abs=0.1)


def test_solve_returns_two_distinct_interior_points(analyses: dict[str, dict]) -> None:
    x0, y0, x1, y1 = ROI
    for scene, analysis in analyses.items():
        points = analysis["_points"]
        assert len(points) == 2, scene
        assert all(isinstance(v, float) for p in points for v in p), scene
        (ax, ay), (bx, by) = points
        assert np.hypot(ax - bx, ay - by) > 10.0, scene
        for x, y in points:
            assert 0 <= x < 1000 and 0 <= y < 940, scene
            # Keep clear of the ROI border (clicks there are unreliable).
            assert x0 + 5 <= x <= x1 - 5, scene
            assert y0 + 5 <= y <= y1 - 5, scene


def test_02_points_hit_the_two_known_short_strokes(analyses: dict[str, dict]) -> None:
    points = analyses["02_discord"]["_points"]
    assert _point_in_box(points[0], GT_02_OLIVE, pad=25), points
    assert _point_in_box(points[1], GT_02_SALMON, pad=25), points
    # The two clicks must refer to different strokes, not the same one twice.
    assert not _point_in_box(points[0], GT_02_SALMON, pad=25)
    assert not _point_in_box(points[1], GT_02_OLIVE, pad=25)


def test_06_yellow_l_stroke_is_chosen_by_measured_length(
    analyses: dict[str, dict],
) -> None:
    analysis = analyses["06_discord"]
    points = analysis["_points"]
    assert len(points) == 2

    candidates = analysis["candidates"]
    # Candidate table is ordered by measured skeleton (centreline) length.
    assert [c["sk_len"] for c in candidates] == sorted(c["sk_len"] for c in candidates)
    yellow = [
        c
        for c in candidates
        if _point_in_box(tuple(c["click"]), GT_06_YELLOW_L, pad=12)
    ]
    assert yellow, [(c["idx"], c["bbox"], c["sk_len"]) for c in candidates]
    chosen_yellow = min(yellow, key=lambda c: c["sk_len"])
    assert chosen_yellow["rank"] == 1
    assert any(_point_in_box(p, GT_06_YELLOW_L, pad=12) for p in points)
    # It was ranked purely by centreline length, not dropped for being thick.
    assert chosen_yellow["width"] > 35.0
    assert chosen_yellow["sk_len"] == pytest.approx(179.5, abs=15.0)


def test_textured_photo_candidate_is_rejected() -> None:
    base = {
        "area": 3000,
        "touch": False,
        "sk_len": 120.0,
        "width": 26.0,
        "thick": 20.0,
        "width_cv": 0.10,
        "end_ratio": 0.70,
        "click": (200, 400),
        "ratio": 0.20,
        "along": 11.0,
        "chroma": 40.0,
        "edge": 0.10,
    }
    assert _reject_reason(base) is None
    # A textured photo ridge (live false positive measured edge=0.49).
    assert _reject_reason({**base, "edge": 0.49}) == "textured_photo"
    assert _reject_reason({**base, "edge": MAX_EDGE + 0.01}) == "textured_photo"


def test_annotate_returns_canvas_copy(analyses: dict[str, dict]) -> None:
    analysis = analyses["02_discord"]
    canvas = analysis["_canvas"]
    vis = annotate_short_lines(canvas, analysis)
    assert vis.shape == canvas.shape
    assert vis.dtype == canvas.dtype
    assert not np.shares_memory(vis, canvas)
    assert np.any(vis != canvas)
