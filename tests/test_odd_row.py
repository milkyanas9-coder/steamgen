"""Tests for the odd-row ("Click the object that is different from its row") solver.

The contract tests (prompt validation, fail-closed behaviour and a synthetic
board) run by default.  The two captured page-1 boards only run when
``STEAMGEN_RUN_ODD_ROW=1`` is set, because they document a live hCaptcha
capture and are not shipped with every checkout.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from steamgen.solvers.odd_row import analyze_odd_row, solve_odd_row

ROOT = Path(__file__).resolve().parents[1]
RUN_CAPTURES = os.environ.get("STEAMGEN_RUN_ODD_ROW") == "1"

PROMPT = "Click the object that is different from its row"

# Captured page-1 boards.  Both happen to have the single odd object in the
# top row, second column (row 1, column 2 in 1-based hCaptcha terms).  Small
# copies live under tests/fixtures/odd_row so CI can run them; otherwise the
# original live-run artifact paths are used.
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "odd_row"
CAPTURES = {
    "b1": FIXTURE_DIR / "b1_canvas.png"
    if (FIXTURE_DIR / "b1_canvas.png").is_file()
    else ROOT / "artifacts" / "runs" / "riot_solve" / "20261219_123740" / "canvas.png",
    "b2": FIXTURE_DIR / "b2_canvas.png"
    if (FIXTURE_DIR / "b2_canvas.png").is_file()
    else ROOT / "artifacts" / "runs" / "riot_solve" / "20261219_132206" / "canvas.png",
}

# Fallback 4x4 cell centres on the 1000x940 canvas backing when a test only has
# a point.  Captured boards differ in perspective, so tests that call the
# solver pass the detected ``detail["grid_points"]`` lattice instead.
_CELL_X = [170.0 + (c + 0.5) * 167.5 for c in range(4)]
_CELL_Y = [280.0 + (r + 0.5) * 145.0 for r in range(4)]
CELL_CENTRES = [[(x, y) for x in _CELL_X] for y in _CELL_Y]
EXPECTED_CELL = (0, 1)  # zero-based (row, column) -> R1C2


def nearest_cell(point, grid_points=None) -> tuple[int, int]:
    x, y = float(point[0]), float(point[1])
    best = None
    if grid_points:
        for r in range(4):
            for c in range(4):
                quad = (
                    grid_points[r][c],
                    grid_points[r][c + 1],
                    grid_points[r + 1][c + 1],
                    grid_points[r + 1][c],
                )
                cx = sum(float(p[0]) for p in quad) / 4.0
                cy = sum(float(p[1]) for p in quad) / 4.0
                distance = (x - cx) ** 2 + (y - cy) ** 2
                if best is None or distance < best[0]:
                    best = (distance, r, c)
        return best[1], best[2]
    for r, row in enumerate(CELL_CENTRES):
        for c, (cx, cy) in enumerate(row):
            distance = (x - cx) ** 2 + (y - cy) ** 2
            if best is None or distance < best[0]:
                best = (distance, r, c)
    return best[1], best[2]


def synthetic_board(odd_row: int = 1, odd_col: int = 2):
    """A flat-background 4x4 grid with one square among circles."""
    cv2 = pytest.importorskip("cv2")
    image = np.full((1000, 1000, 3), 225, np.uint8)
    lines = [100, 300, 500, 700, 900]
    for x in lines:
        cv2.line(image, (x, 90), (x, 910), (35, 35, 40), 5, cv2.LINE_AA)
    for y in lines:
        cv2.line(image, (90, y), (910, y), (35, 35, 40), 5, cv2.LINE_AA)
    for r in range(4):
        for c in range(4):
            cx = (lines[c] + lines[c + 1]) // 2
            cy = (lines[r] + lines[r + 1]) // 2
            if (r, c) == (odd_row, odd_col):
                cv2.rectangle(
                    image, (cx - 42, cy - 42), (cx + 42, cy + 42), (40, 40, 210), -1
                )
                cv2.rectangle(
                    image, (cx - 42, cy - 42), (cx + 42, cy + 42), (20, 20, 90), 3
                )
            else:
                cv2.circle(image, (cx, cy), 48, (210, 120, 40), -1)
                cv2.circle(image, (cx, cy), 48, (90, 50, 15), 3)
    return image


# --- contract ---------------------------------------------------------------


def test_analyze_odd_row_rejects_unknown_prompt():
    image = synthetic_board()
    out = analyze_odd_row(image, "Click the animal with paws")
    assert out["points"] == []
    assert out["ambiguous"] is True
    assert isinstance(out["reason"], str) and out["reason"]
    assert isinstance(out["rows"], list)
    assert isinstance(out["scores"], dict)
    assert isinstance(out["detail"], dict)


def test_analyze_odd_row_fails_closed_without_image():
    out = analyze_odd_row(None, PROMPT)
    assert out["points"] == []
    assert out["ambiguous"] is True
    assert isinstance(out["reason"], str) and out["reason"]


def test_analyze_odd_row_fails_closed_on_blank_or_tiny_image():
    blank = np.full((940, 1000, 3), 240, np.uint8)
    out = analyze_odd_row(blank, PROMPT)
    assert out["points"] == []
    assert out["ambiguous"] is True
    assert isinstance(out["reason"], str) and out["reason"]

    tiny = np.full((40, 40, 3), 240, np.uint8)
    tiny_out = analyze_odd_row(tiny, PROMPT)
    assert tiny_out["points"] == []
    assert tiny_out["ambiguous"] is True


def test_solve_odd_row_returns_the_analyze_points():
    image = synthetic_board(odd_row=2, odd_col=3)
    out = analyze_odd_row(image, PROMPT)
    assert solve_odd_row(image, PROMPT) == out["points"]


# --- synthetic board --------------------------------------------------------


def test_synthetic_odd_row_picks_the_odd_object():
    image = synthetic_board(odd_row=2, odd_col=3)
    out = analyze_odd_row(image, PROMPT)

    assert out["ambiguous"] is False, out.get("reason")
    assert len(out["points"]) == 1, out
    point = out["points"][0]
    assert 0.0 <= point[0] < 1000.0
    assert 0.0 <= point[1] < 1000.0
    assert nearest_cell(point, out["detail"].get("grid_points")) == (2, 3)
    assert out["detail"].get("selected") == [3, 4]


PROMPT_COL = "Click the object that is different from its column"


def test_synthetic_odd_column_picks_the_odd_object():
    image = synthetic_board(odd_row=2, odd_col=3)
    out = analyze_odd_row(image, PROMPT_COL)
    assert out["ambiguous"] is False, out.get("reason")
    assert out["detail"].get("orientation") == "column"
    assert len(out["points"]) == 1, out
    point = out["points"][0]
    assert nearest_cell(point, out["detail"].get("grid_points")) == (2, 3)
    assert out["detail"].get("selected") == [3, 4]


def test_transpose_sim_swaps_rows_and_columns():
    from steamgen.solvers.odd_row import _transpose_sim

    sim = np.arange(256, dtype=np.float64).reshape(16, 16)
    transposed = _transpose_sim(sim)
    for r1 in range(4):
        for c1 in range(4):
            for r2 in range(4):
                for c2 in range(4):
                    assert transposed[c1 * 4 + r1, c2 * 4 + r2] == sim[r1 * 4 + c1, r2 * 4 + c2]


def test_synthetic_odd_row_writes_debug_overlay(tmp_path):
    image = synthetic_board()
    debug_path = tmp_path / "odd_row_debug.png"
    out = analyze_odd_row(image, PROMPT, debug_path=str(debug_path))
    assert out["points"], out
    assert debug_path.is_file() and debug_path.stat().st_size > 0


# --- captured boards --------------------------------------------------------


@pytest.mark.skipif(
    not RUN_CAPTURES, reason="set STEAMGEN_RUN_ODD_ROW=1 to run captured-board tests"
)
@pytest.mark.parametrize("name", sorted(CAPTURES))
def test_captured_odd_row_board_picks_top_row_second_column(name):
    cv2 = pytest.importorskip("cv2")
    path = CAPTURES[name]
    if not path.is_file():
        pytest.skip(f"captured board missing: {path}")
    image = cv2.imread(str(path))
    assert image is not None
    assert image.shape[:2] == (940, 1000)

    out = analyze_odd_row(image, PROMPT)

    assert out["ambiguous"] is False, out.get("reason")
    assert len(out["points"]) == 1, out
    point = out["points"][0]
    assert 0.0 <= point[0] < 1000.0
    assert 0.0 <= point[1] < 940.0
    assert nearest_cell(point, out["detail"].get("grid_points")) == EXPECTED_CELL
    assert out["detail"].get("selected") == [1, 2]
    assert isinstance(out["scores"], dict) and out["scores"]
    assert len(out["rows"]) == 4
