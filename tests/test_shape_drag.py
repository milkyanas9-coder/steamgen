"""Tests for the shape-drag ("Move the vial into the empty slot") solver.

Pure mask utilities run without models; the SAM-backed board tests only run
when ``STEAMGEN_RUN_SAM=1`` is set and the captured vial boards are present.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from steamgen.solvers.shape_drag import (
    analyze_shape_drag,
    is_shape_drag_prompt,
    mask_iou,
    normalise_mask,
    refine_silhouette,
)

ROOT = Path(__file__).resolve().parents[1]
RUN_SAM = os.environ.get("STEAMGEN_RUN_SAM") == "1"

BOARDS = {
    "20261219_123659": [493, 344, 95, 180],
    "20261219_123820": [499, 361, 111, 182],
    "20261219_123906": [277, 550, 111, 186],
    "20261219_124906": [282, 368, 105, 167],
}
PROMPT = "Move the vial into the empty slot matching its shape"


def test_shape_drag_prompt_matching():
    assert is_shape_drag_prompt(PROMPT)
    assert is_shape_drag_prompt("MOVE THE potion INTO THE empty slot matching its SHAPE")
    assert not is_shape_drag_prompt("Click the animal with paws")
    assert not is_shape_drag_prompt("Click all items bigger than the reference object")


def test_normalise_mask_preserves_aspect_and_centres():
    mask = np.zeros((200, 100), np.uint8)
    mask[40:160, 20:60] = 1  # bbox 40 wide x 120 tall
    norm = normalise_mask(mask, [20, 40, 40, 120], size=160, pad=4)
    ys, xs = np.where(norm > 0)
    assert ys.min() >= 4 and ys.max() <= 155
    assert xs.min() >= 4 and xs.max() <= 155
    assert abs((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1) - 40 / 120) < 0.05


def test_normalise_mask_drop_top_ignores_wide_cap():
    mask = np.zeros((200, 160), np.uint8)
    mask[20:50, 10:150] = 1  # wide cap band: bbox 140 wide
    mask[50:170, 50:110] = 1  # body: 60 wide x 120 tall
    full = normalise_mask(mask, [10, 20, 140, 150])
    body = normalise_mask(mask, [10, 20, 140, 150], drop_top=0.26)
    fys, fxs = np.where(full > 0)
    bys, bxs = np.where(body > 0)
    full_aspect = (fxs.max() - fxs.min() + 1) / (fys.max() - fys.min() + 1)
    body_aspect = (bxs.max() - bxs.min() + 1) / (bys.max() - bys.min() + 1)
    assert full_aspect == pytest.approx(140 / 150, abs=0.05)
    assert body_aspect == pytest.approx(60 / 120, abs=0.05)


def test_refine_silhouette_recovers_dark_outline():
    cv2 = pytest.importorskip("cv2")
    image = np.full((140, 120, 3), 235, np.uint8)
    # Dark rectangle outline: outer 20..100 x 10..130, 5 px thick.
    image[10:130, 20:100] = (40, 40, 50)
    image[15:125, 25:95] = (230, 230, 230)
    interior = np.zeros((140, 120), bool)
    interior[15:125, 25:95] = True  # SAM returned only the interior
    refined = refine_silhouette(image, interior)
    ys, xs = np.where(refined)
    bbox = [
        int(xs.min()),
        int(ys.min()),
        int(xs.max() - xs.min() + 1),
        int(ys.max() - ys.min() + 1),
    ]
    assert bbox == [20, 10, 80, 120]
    assert bool(refined[60, 60])  # hole filled solid


def test_mask_iou_identical_disjoint_and_partial():
    a = np.zeros((20, 20), bool)
    a[2:12, 2:12] = True
    assert mask_iou(a, a) == pytest.approx(1.0)
    b = np.zeros_like(a)
    b[12:18, 12:18] = True
    assert mask_iou(a, b) == 0.0
    c = np.zeros_like(a)
    c[2:12, 2:7] = True  # half of a
    assert mask_iou(a, c) == pytest.approx(1 / 2)


def test_analyze_shape_drag_rejects_unknown_prompt():
    out = analyze_shape_drag(np.zeros((10, 10, 3), np.uint8), "Click the animal with paws")
    assert out["drag"] == {}
    assert "unsupported prompt" in out["detail"]["reason"]


def test_analyze_shape_drag_missing_image():
    out = analyze_shape_drag(None, PROMPT)
    assert out["drag"] == {}
    assert out["detail"]["reason"] == "no image"


@pytest.mark.skipif(not RUN_SAM, reason="set STEAMGEN_RUN_SAM=1 to run SAM board tests")
@pytest.mark.parametrize("run,expected_bbox", list(BOARDS.items()))
def test_captured_vial_boards_pick_matching_empty_slot(run, expected_bbox):
    cv2 = pytest.importorskip("cv2")
    path = ROOT / "artifacts" / "runs" / "riot_solve" / run / "canvas.png"
    if not path.is_file():
        pytest.skip(f"captured board missing: {path}")
    image = cv2.imread(str(path))
    out = analyze_shape_drag(image, PROMPT)
    assert out["drag"], out["detail"]
    detail = out["detail"]
    assert detail["chosen_bbox"] == expected_bbox
    assert detail["empty_count"] == 2
    assert detail["iou_margin"] > 0.05
    frm, to = out["drag"]["from"], out["drag"]["to"]
    # Start is near the Move badge (mover zone), target is inside the chosen slot.
    bx, by, bw, bh = detail["badge_bbox"]
    assert abs(frm[0] - (bx + bw / 2)) < 70
    assert by <= frm[1] <= by + 260
    sx, sy, sw, sh = expected_bbox
    assert sx <= to[0] <= sx + sw
    assert sy <= to[1] <= sy + sh
