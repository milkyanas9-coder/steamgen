"""Offline regression tests for the drag-the-tile solver on the 2026-12-10 capture."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.solvers.drag import (  # noqa: E402
    analyze_drag_board,
    load_capture,
    solve_drag,
)

CAPTURE = ROOT / "artifacts" / "live" / "20261210_191643" / "14_discord"
ANIMAL_CAPTURE = (
    ROOT / "artifacts" / "runs" / "live_drag_20261210" / "attempt_02" / "drag" / "drag.png"
)

EXPECTED_MATRIX = [
    ["", "plus", "plus", "star", ""],
    ["", "", "", "", "star"],
    ["", "", "", "", "star"],
    ["star", "plus", "star", "star", ""],
]


@pytest.fixture(scope="module")
def capture():
    if not (CAPTURE / "canvas.png").exists():
        pytest.skip(f"capture missing: {CAPTURE}")
    canvas, draws, meta = load_capture(CAPTURE)
    return canvas, draws, meta


@pytest.fixture(scope="module")
def analysis(capture):
    canvas, draws, _meta = capture
    return analyze_drag_board(canvas, draws)


@pytest.fixture(scope="module")
def solution(capture):
    canvas, draws, _meta = capture
    return solve_drag(canvas, draws)


def test_prompt_matches_family(capture):
    _canvas, _draws, meta = capture
    assert meta["prompt_dom"] == "Drag the tile where it will line up three matching shapes"


def test_grid_is_4x5(analysis):
    grid = analysis["grid"]
    assert grid["rows"] == 4
    assert grid["cols"] == 5
    # grid must live inside the 1000x940 task canvas
    x0, y0, x1, y1 = grid["bbox"]
    assert 0 <= x0 < x1 <= 1000
    assert 0 <= y0 < y1 <= 940
    assert len(grid["centers_x"]) == 5
    assert len(grid["centers_y"]) == 4


def test_every_cell_has_a_known_state(analysis):
    assert len(analysis["cells"]) == 20
    for cell in analysis["cells"]:
        assert cell["token"] is None or isinstance(cell["token"], str)
        assert cell["token"] in (None, "plus", "star")
        assert np.isfinite(cell["cx"]) and np.isfinite(cell["cy"])


def test_reconstructed_matrix(analysis):
    assert analysis["matrix"] == EXPECTED_MATRIX
    assert analysis["n_tokens"] == 9
    assert analysis["n_empty"] == 11
    labels = [v for row in analysis["matrix"] for v in row if v]
    assert labels.count("plus") == 3
    assert labels.count("star") == 6


def test_spare_tile(analysis, capture):
    canvas, _draws, _meta = capture
    assert analysis["spare_token"] == "plus"
    sx, sy = analysis["spare_center"]
    assert 0 <= sx < canvas.shape[1] and 0 <= sy < canvas.shape[0]
    # spare sits right of the board
    grid = analysis["grid"]
    assert sx > grid["bbox"][2]


def test_suggested_move(analysis):
    assert analysis["suggested_rc"] == (0, 0)
    assert analysis["ambiguous"] is False
    assert len(analysis["winning_candidates"]) == 1
    cand = analysis["suggested_cell"]
    assert (cand["row"], cand["col"]) == (0, 0)
    assert analysis["matrix"][cand["row"]][cand["col"]] == ""
    assert max(cand["run_h"], cand["run_v"]) >= 3
    for other in analysis["winning_candidates"]:
        assert analysis["matrix"][other["row"]][other["col"]] == ""
        assert other["is_win"] is True


def test_solution_action(analysis, solution, capture):
    canvas, _draws, _meta = capture
    assert solution["action"] == "drag"
    assert solution["from"] is not None and solution["to"] is not None
    fx, fy = solution["from"]
    tx, ty = solution["to"]
    sx, sy = analysis["spare_center"]
    assert abs(fx - sx) <= 2 and abs(fy - sy) <= 2
    cell = analysis["suggested_cell"]
    assert abs(tx - cell["cx"]) <= 2 and abs(ty - cell["cy"]) <= 2
    h, w = canvas.shape[:2]
    for x, y in solution["path"]:
        assert 0 <= x <= w and 0 <= y <= h
    assert solution["handle_detected"] is True
    hx, hy = solution["handle"]
    # handle sits above the spare tile
    assert hy < fy
    assert len(solution["click_sequence"]) == 2
    assert len(solution["handle_sequence"]) == 2


def test_works_without_draws(capture):
    canvas, _draws, _meta = capture
    a = analyze_drag_board(canvas, None)
    assert (a["grid"]["rows"], a["grid"]["cols"]) == (4, 5)
    assert a["spare_token"] == "plus"
    assert a["suggested_rc"] == (0, 0)


@pytest.fixture(scope="module")
def animal_analysis():
    if not ANIMAL_CAPTURE.exists():
        pytest.skip(f"animal capture missing: {ANIMAL_CAPTURE}")
    import cv2

    canvas = cv2.imread(str(ANIMAL_CAPTURE))
    analysis = analyze_drag_board(canvas, None)
    if analysis["spare_token"] not in ("frog", "turtle"):
        pytest.skip("CLIP animal labels unavailable in this environment")
    return canvas, analysis


def test_animal_board_left_spare(animal_analysis):
    _canvas, analysis = animal_analysis
    assert analysis["grid"]["rows"] == 4
    assert analysis["grid"]["cols"] == 5
    assert analysis["matrix"] == [
        ["", "", "turtle", "", ""],
        ["", "", "", "", ""],
        ["", "turtle", "", "", ""],
        ["", "frog", "frog", "turtle", ""],
    ]
    assert analysis["spare_token"] == "frog"
    # The animal variant puts the spare tray left of the grid.
    assert analysis["spare_center"][0] < analysis["grid"]["bbox"][0]
    assert analysis["suggested_rc"] == (3, 0)
    assert analysis["ambiguous"] is False
    assert len(analysis["winning_candidates"]) == 1


def test_animal_solution_targets_left_cell(animal_analysis):
    canvas, analysis = animal_analysis
    solution = solve_drag(canvas, None)
    assert solution["action"] == "drag"
    assert solution["spare_token"] == "frog"
    fx, fy = solution["from"]
    sx, sy = analysis["spare_center"]
    assert abs(fx - sx) <= 2 and abs(fy - sy) <= 2
    tx, ty = solution["to"]
    grid = analysis["grid"]
    x0, y0, x1, y1 = grid["bbox"]
    cell_w = (x1 - x0) / 5
    cell_h = (y1 - y0) / 4
    # Drop point must land inside the bottom-left cell (row 3, col 0).
    assert x0 <= tx <= x0 + cell_w
    assert y0 + 3 * cell_h <= ty <= y1


def test_works_at_half_resolution(capture):
    import cv2

    canvas, draws, _meta = capture
    small = cv2.resize(canvas, (500, 470), interpolation=cv2.INTER_AREA)
    a = analyze_drag_board(small, draws)
    assert (a["grid"]["rows"], a["grid"]["cols"]) == (4, 5)
    assert a["matrix"] == EXPECTED_MATRIX
    assert a["suggested_rc"] == (0, 0)
    s = solve_drag(small, draws)
    assert s["action"] == "drag"
    assert 0 <= s["to"][0] <= 500 and 0 <= s["to"][1] <= 470
