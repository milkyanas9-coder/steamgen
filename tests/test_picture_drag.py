"""Offline tests for the picture-piece drag solver (synthetic boards)."""

from __future__ import annotations

import cv2
import numpy as np

from steamgen.solvers.picture_drag import solve_piece_drag


def _photo(w: int = 480, h: int = 330, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 10, w // 10, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(16):
        x = int(rng.integers(0, w - 40))
        y = int(rng.integers(0, h - 30))
        ww = int(rng.integers(22, 90))
        hh = int(rng.integers(18, 70))
        color = tuple(int(v) for v in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + ww, y + hh), color, -1)
        else:
            cv2.circle(img, (x, y), max(10, min(ww, hh) // 2), color, -1)
    return cv2.GaussianBlur(img, (5, 5), 1.5)


def _board_with_hole(
    slot: tuple[int, int, int, int], *, fill: int = 190
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    photo = _photo()
    x, y, w, h = slot
    piece = photo[y : y + h, x : x + w].copy()
    board = photo.copy()
    board[y : y + h, x : x + w] = (fill, fill, fill)
    return board, piece, photo


def test_finds_the_hole() -> None:
    slot = (204, 118, 96, 96)
    board, piece, _ = _board_with_hole(slot)
    plan = solve_piece_drag(board, piece)

    assert plan.ok
    assert plan.board_size == (480, 330)
    bx, by, bw, bh = plan.target_box
    assert abs(plan.target_center[0] - (slot[0] + slot[2] / 2)) <= 8
    assert abs(plan.target_center[1] - (slot[1] + slot[3] / 2)) <= 8
    assert abs(bw - slot[2]) <= 2 and abs(bh - slot[3]) <= 2
    assert plan.candidates[0].continuity > 0.5

    fx, fy = plan.target_fraction
    assert 0.0 < fx < 1.0 and 0.0 < fy < 1.0


def test_ignores_a_duplicate_of_the_piece_elsewhere() -> None:
    slot = (204, 118, 96, 96)
    board, piece, _ = _board_with_hole(slot)
    # Paste the same content into the bottom-left corner: a plausible distractor
    # for template matching, but not the hole.
    board[210:306, 24:120] = piece
    plan = solve_piece_drag(board, piece)

    assert plan.ok
    assert abs(plan.target_center[0] - (slot[0] + slot[2] / 2)) <= 10
    assert abs(plan.target_center[1] - (slot[1] + slot[3] / 2)) <= 10


def test_resizes_piece_to_entity_slot_size() -> None:
    slot = (170, 96, 90, 84)
    board, piece, _ = _board_with_hole(slot)
    big_piece = cv2.resize(
        piece, (piece.shape[1] * 2, piece.shape[0] * 2), interpolation=cv2.INTER_CUBIC
    )
    plan = solve_piece_drag(
        board, big_piece, slot_size=(slot[2], slot[3]), scale_steps=(1.0,)
    )

    assert plan.ok
    assert abs(plan.target_center[0] - (slot[0] + slot[2] / 2)) <= 8
    assert abs(plan.target_center[1] - (slot[1] + slot[3] / 2)) <= 8


def test_unrelated_piece_scores_worse() -> None:
    slot = (204, 118, 96, 96)
    board, piece, _ = _board_with_hole(slot)
    wrong = np.full_like(piece, (12, 40, 200))
    good = solve_piece_drag(board, piece)
    bad = solve_piece_drag(board, wrong)
    assert good.confidence > bad.confidence
    assert not bad.ok
