"""Offline tests for the hexagonal jigsaw drag solver.

Two flavours of fixture:

- a synthetic board built here (fast, deterministic) that checks the layout
  rules and the decoy rejection;
- a real Steam capture (``fixtures/jigsaw_steam_01.png``) that pins the exact
  geometry hCaptcha served, at both 1x and 2x backing-store scale.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from steamgen.solvers.puzzle_drag import JigsawPlan, solve_jigsaw

FIXTURES = Path(__file__).parent / "fixtures"
REAL_BOARD = FIXTURES / "jigsaw_steam_01.png"

W, H = 500, 470
TRAY_W = 143
PROMPT_Y = 115
BG = (228, 228, 232)
HOLE = (278, 236)  # gap centre in the real board / synthetic board
HOLE_R = 40
PIECE_R = 40


def _hexagon(cx: float, cy: float, r: float) -> np.ndarray:
    angles = np.deg2rad(np.arange(6) * 60 + 30)
    pts = np.stack([cx + r * np.cos(angles), cy + r * np.sin(angles)], axis=1)
    return pts.round().astype(np.int32)


def _pattern(w: int = W, h: int = H) -> np.ndarray:
    """A smooth, colourful picture region with a few blobs (a plausible photo)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0] = 150 + 60 * np.sin(xx / 41.0) + 25 * np.cos(yy / 57.0)
    img[..., 1] = 120 + 55 * np.cos((xx + yy) / 63.0)
    img[..., 2] = 90 + 45 * np.sin((xx - yy) / 37.0)
    rng = np.random.default_rng(7)
    for _ in range(12):
        c = (int(rng.integers(30, w - 30)), int(rng.integers(130, h - 30)))
        col = tuple(int(v) for v in rng.integers(40, 220, 3))
        cv2.circle(img, c, int(rng.integers(12, 40)), col, -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def _decoy(w: int = W, h: int = H, seed: int = 21) -> np.ndarray:
    """High-variance content that cannot continue the smooth picture ring."""
    rng = np.random.default_rng(seed)
    small = rng.integers(20, 235, (h // 8, w // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _synthetic_board(*, decoy: bool = True) -> np.ndarray:
    pic = _pattern()
    board = np.full((H, W, 3), BG, np.uint8)
    board[PROMPT_Y:, TRAY_W:] = pic[PROMPT_Y:, TRAY_W:]

    # Cut a hexagon of picture, then darken the hole.
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [_hexagon(*HOLE, HOLE_R)], 255)
    piece_img = cv2.bitwise_and(pic, pic, mask=mask)
    board[mask > 0] = (40, 45, 55)

    # Tray: the real piece at the top, an obvious decoy below.
    decoy_src = _decoy()
    for slot, source in (
        ((76, 184), piece_img),
        ((78, 300), cv2.bitwise_and(decoy_src, decoy_src, mask=mask) if decoy else None),
    ):
        if source is None:
            continue
        warp = np.float32([[1, 0, slot[0] - HOLE[0]], [0, 1, slot[1] - HOLE[1]]])
        smask = cv2.warpAffine(mask, warp, (W, H))
        moved = cv2.warpAffine(source, warp, (W, H))
        board[smask > 0] = moved[smask > 0]
        cv2.polylines(
            board, [_hexagon(slot[0], slot[1], HOLE_R)], True, (20, 20, 20), 1
        )

    # "+ Move" pills above each piece.
    cv2.rectangle(board, (43, 124), (109, 144), (56, 45, 38), -1)
    cv2.rectangle(board, (43, 237), (109, 257), (56, 45, 38), -1)
    # Prompt bar strip so the top border looks like the real board.
    board[:PROMPT_Y, :] = (245, 243, 240)
    return board


def test_synthetic_board_picks_the_continuous_piece() -> None:
    plan = solve_jigsaw(_synthetic_board())

    assert isinstance(plan, JigsawPlan)
    assert plan.ok
    assert plan.best_index == 0
    assert plan.confidence >= 0.55
    gx, gy = plan.gap_center
    assert abs(gx - HOLE[0]) <= 6 and abs(gy - HOLE[1]) <= 6
    sx, sy = plan.start
    assert abs(sx - 76) <= 8 and abs(sy - 184) <= 8


def test_synthetic_board_with_one_piece_still_solves() -> None:
    plan = solve_jigsaw(_synthetic_board(decoy=False))

    assert plan is not None and plan.ok
    assert plan.best_index == 0


def test_blank_canvas_is_rejected() -> None:
    assert solve_jigsaw(np.full((H, W, 3), 240, np.uint8)) is None


def test_gray_and_rgba_inputs_are_accepted() -> None:
    board = _synthetic_board()
    for converted in (
        cv2.cvtColor(board, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(board, cv2.COLOR_BGR2BGRA),
    ):
        plan = solve_jigsaw(converted)
        assert plan is not None and plan.best_index == 0


def test_rejects_non_image() -> None:
    with pytest.raises(TypeError):
        solve_jigsaw("not an image")  # type: ignore[arg-type]


@pytest.mark.skipif(not REAL_BOARD.exists(), reason="captured Steam board missing")
def test_real_steam_board_at_native_scale() -> None:
    board = cv2.imread(str(REAL_BOARD))
    assert board is not None
    plan = solve_jigsaw(board)

    assert plan is not None and plan.ok
    assert plan.best_index == 0
    assert plan.confidence > 0.8
    x, y, w, h = plan.gap_box
    assert abs(x - 237) <= 3 and abs(y - 199) <= 3
    assert abs(w - 80) <= 3 and abs(h - 79) <= 3
    assert plan.scale == pytest.approx(1.0)


@pytest.mark.skipif(not REAL_BOARD.exists(), reason="captured Steam board missing")
def test_real_steam_board_at_backing_store_scale() -> None:
    board = cv2.imread(str(REAL_BOARD))
    big = cv2.resize(board, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    plan = solve_jigsaw(big)

    assert plan is not None and plan.ok
    assert plan.best_index == 0
    assert plan.scale == pytest.approx(2.0)
    x, y, w, h = plan.gap_box
    assert abs(x - 474) <= 6 and abs(y - 398) <= 6
    assert abs(w - 160) <= 6 and abs(h - 158) <= 6
    # Callers convert the returned start point back to CSS pixels via scale.
    sx, sy = plan.start
    assert abs(sx / plan.scale - 77) <= 6 and abs(sy / plan.scale - 184) <= 6
