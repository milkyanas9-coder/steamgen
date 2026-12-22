"""Tests for the "Drag the letter to the place where it fits" solver."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from steamgen.solvers.letter_drag import (
    analyze_letter_drag,
    looks_like_letter_drag,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "letter_drag"


def _stripes(h: int, w: int) -> np.ndarray:
    y = np.arange(h)[:, None]
    base = np.where(y % 6 < 3, 90, 170).astype(np.uint8)
    return np.repeat(base[:, :, None], w, axis=1).repeat(3, axis=2)


def _hatch_glyph(ch: str, size: int = 60) -> np.ndarray:
    mask = np.zeros((size, size), np.uint8)
    cv2.putText(mask, ch, (8, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.9, 255, 5, cv2.LINE_AA)
    return mask > 64


def test_prompt_detection() -> None:
    assert looks_like_letter_drag("Drag the letter to the place where it fits")
    assert not looks_like_letter_drag("Click the object that breaks the row pattern")


def test_crosshair_variant() -> None:
    h, w = 392, 520
    img = _stripes(h, w)
    # olive/coloured stripes like the live crosshair variant
    img[..., 0] = np.clip(img[..., 0].astype(np.int16) + 20, 0, 255)
    img[..., 2] = np.clip(img[..., 2].astype(np.int16) + 10, 0, 255)
    blue = (243, 150, 33)  # BGR for #2196F3
    red = (53, 57, 229)    # BGR for #E53935
    cv2.line(img, (160 - 11, 282), (160 + 11, 282), blue, 5)
    cv2.line(img, (160, 282 - 11), (160, 282 + 11), blue, 5)
    cv2.line(img, (468 - 11, 274), (468 + 11, 274), red, 5)
    cv2.line(img, (468, 274 - 11), (468, 274 + 11), red, 5)
    out = analyze_letter_drag(img)
    assert out["ok"], out
    assert out["variant"] == "crosshair"
    assert abs(out["start"][0] - 160) <= 6 and abs(out["start"][1] - 282) <= 6
    assert abs(out["end"][0] - 468) <= 6 and abs(out["end"][1] - 274) <= 6


def test_dark_blue_variant() -> None:
    h, w = 409, 520
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (90, 45, 20)  # dark blue background in BGR
    cv2.putText(img, "E", (280, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (248, 245, 245), 4, cv2.LINE_AA)
    cv2.rectangle(img, (430, 100), (490, 112), (248, 245, 245), -1)
    out = analyze_letter_drag(img)
    assert out["ok"], out
    assert out["variant"] == "dark-blue"
    assert abs(out["end"][0] - 460) <= 8 and abs(out["end"][1] - 106) <= 8
    # The start point only has to land on the filled letter glyph.
    assert 280 <= out["start"][0] <= 340 and 100 <= out["start"][1] <= 150


def test_hatched_board_matches_same_letter() -> None:
    h, w = 470, 500
    img = _stripes(h, w)
    # Two hatched targets on the board: E at (115, 330) and L at (255, 330).
    for ch, cx, cy in (("E", 115, 330), ("L", 255, 330)):
        mask = _hatch_glyph(ch)
        gh, gw = mask.shape
        y0, x0 = cy - gh // 2, cx - gw // 2
        yy, xx = np.mgrid[0:gh, 0:gw]
        pattern = np.where((xx + yy) % 8 < 4, 145, 125).astype(np.uint8)
        sub = img[y0:y0 + gh, x0:x0 + gw]
        for c in range(3):
            sub[..., c][mask] = pattern[mask]
    # Move pill at the right, with the solid E piece underneath.
    cv2.rectangle(img, (390, 122), (450, 142), (56, 45, 38), -1)
    piece_mask = _hatch_glyph("E")
    gh, gw = piece_mask.shape
    y0, x0 = 150, 390
    sub = img[y0:y0 + gh, x0:x0 + gw]
    sub[piece_mask] = (240, 240, 245)
    out = analyze_letter_drag(img)
    assert out["ok"], out
    assert out["variant"] == "hatched"
    assert 390 <= out["start"][0] <= 450 and 150 <= out["start"][1] <= 210
    assert abs(out["end"][0] - 111) <= 12 and abs(out["end"][1] - 330) <= 12
    assert out["targets"] >= 2


def test_live_tile_mosaic_variant_finds_letter() -> None:
    # Real runner captures: E and B pieces on the checkerboard/spiral glitch board.
    for filename, end, start_box in (
        ("e_canvas.png", (353, 420), (810, 290, 940, 460)),
        ("b_canvas.png", (170, 418), (760, 300, 930, 480)),
    ):
        img = cv2.imread(str(FIXTURES / filename))
        assert img is not None, filename
        out = analyze_letter_drag(img)
        assert out["ok"], (filename, out)
        assert out["variant"] == "mosaic", (filename, out)
        assert out["targets"] >= 2, (filename, out)
        assert abs(out["end"][0] - end[0]) <= 15, (filename, out)
        assert abs(out["end"][1] - end[1]) <= 15, (filename, out)
        sx0, sy0, sx1, sy1 = start_box
        assert sx0 <= out["start"][0] <= sx1, (filename, out)
        assert sy0 <= out["start"][1] <= sy1, (filename, out)


def test_fails_closed_on_blank_image() -> None:
    out = analyze_letter_drag(np.full((470, 500, 3), 240, np.uint8))
    assert out["ok"] is False
    assert out["reason"]
