"""Regression tests for the kawaii-sticker icon solver.

Scenes come from the 2026-12-10 live capture.  Scene 11 is the sports prompt
(oracle: tennis racket), scene 10 is the electricity prompt (oracle: battery)
and scene 00 is the sports prompt on an easy board.  SAM/CLIP analyses are
cached at module scope so each board is solved once.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.solvers.icons import (  # noqa: E402
    ROI_BOTTOM,
    ROI_LEFT,
    ROI_RIGHT,
    ROI_TOP,
    analyze_icons,
    annotate_icons,
    clip_available,
    mask_bbox,
    mask_passes_filter,
    parse_prompt_count,
    proposal_passes,
    sam_available,
    solve_icons,
)

BASE = ROOT / "artifacts" / "live" / "20261210_191643"
OUT = ROOT / "artifacts" / "icons_agent2"

SPORTS_PROMPT = "Select the item related to sports and games"
ELECTRICITY_PROMPT = "Click the item that needs electricity"

# Generous canvas-space boxes verified from the SAM overlays
# (artifacts/icons_agent2/icons_11_hcaptcha.png / icons_10_discord.png).
RACKET_BOX = (130, 410, 295, 610)  # (x0, y0, x1, y1)
CLOCK_BOX = (215, 600, 365, 730)
BACKPACK_BOX = (660, 550, 850, 760)
BATTERY_BOX = (380, 555, 510, 750)

_ANALYSES: dict[str, dict] = {}


def _capture(scene: str) -> np.ndarray:
    path = BASE / scene / "canvas.png"
    if not path.exists():
        pytest.skip(f"capture missing: {path}")
    canvas = cv2.imread(str(path))
    assert canvas is not None
    return canvas


def _analysis(scene: str, prompt: str) -> dict:
    if scene not in _ANALYSES:
        OUT.mkdir(parents=True, exist_ok=True)
        _ANALYSES[scene] = analyze_icons(
            _capture(scene), prompt, debug_path=OUT / f"test_{scene}.png"
        )
    return _ANALYSES[scene]


def _inside(point: tuple[float, float], box: tuple[int, int, int, int]) -> bool:
    x, y = point
    x0, y0, x1, y1 = box
    return x0 <= x <= x1 and y0 <= y <= y1


def _ready() -> bool:
    return sam_available() and clip_available()


requires_models = pytest.mark.skipif(
    not _ready(), reason="sam_b.pt + CUDA + CLIP required for scene regressions"
)


# ---------------------------------------------------------------------------
# Unit helpers
# ---------------------------------------------------------------------------


def test_parse_prompt_count() -> None:
    assert parse_prompt_count(SPORTS_PROMPT) == 1
    assert parse_prompt_count(ELECTRICITY_PROMPT) == 1
    assert parse_prompt_count("Click on the TWO items that overlap") == 2
    assert parse_prompt_count("Please select 2 icons") == 2
    assert parse_prompt_count("Click on all cells where two lines overlap") == 4
    assert parse_prompt_count("Select every item that is red") == 4
    assert parse_prompt_count("Find the icon") == 1
    assert parse_prompt_count("") == 1


def test_proposal_filter_area_side_and_border() -> None:
    good = (100, 100, 84, 55)
    assert proposal_passes(4000, good, 0.85, 960, 640)

    # area limits (inclusive at 500/80000 when the bbox is consistent)
    assert not proposal_passes(499, good, 0.85, 960, 640)
    assert proposal_passes(500, good, 0.85, 960, 640)
    assert proposal_passes(80000, (100, 100, 400, 200), 1.0, 960, 640)
    assert not proposal_passes(80001, (100, 100, 400, 200), 1.0, 960, 640)
    assert not proposal_passes(120000, (100, 100, 400, 300), 1.0, 960, 640)

    # bbox side limits
    assert not proposal_passes(4000, (100, 100, 34, 100), 0.85, 960, 640)
    assert not proposal_passes(4000, (100, 100, 421, 100), 0.85, 960, 640)

    # fill ratio
    assert not proposal_passes(4000, good, 0.25, 960, 640)
    assert proposal_passes(4000, good, 0.26, 960, 640)

    # border contact (and clamping to the requested ROI size)
    assert not proposal_passes(4000, (0, 100, 84, 55), 1.0, 960, 640)
    assert not proposal_passes(4000, (1, 100, 84, 55), 1.0, 960, 640)
    assert not proposal_passes(4000, (100, 100, 84, 55), 1.0, 185, 640)
    assert not proposal_passes(4000, (100, 100, 84, 55), 1.0, 960, 156)


def test_mask_filter_on_synthetic_masks() -> None:
    solid = np.zeros((200, 200), dtype=bool)
    solid[10:60, 10:60] = True
    assert mask_bbox(solid) == (10, 10, 50, 50)
    assert mask_passes_filter(solid)

    touching = np.zeros((200, 200), dtype=bool)
    touching[0:50, 0:50] = True
    assert mask_bbox(touching) == (0, 0, 50, 50)
    assert not mask_passes_filter(touching)

    tiny = np.zeros((200, 200), dtype=bool)
    tiny[20:30, 20:30] = True
    assert not mask_passes_filter(tiny)

    sparse = np.zeros((200, 200), dtype=bool)
    sparse[50:53, 10:190] = True
    sparse[10:190, 50:53] = True
    assert sparse.sum() >= 500
    assert mask_bbox(sparse) == (10, 10, 180, 180)
    assert not mask_passes_filter(sparse)

    slab = np.zeros((700, 700), dtype=bool)
    slab[100:400, 100:500] = True  # 400x300, area > MAX_AREA
    assert not mask_passes_filter(slab)

    assert not mask_passes_filter(np.zeros((50, 50), dtype=bool))


# ---------------------------------------------------------------------------
# Scene 11: sports -> tennis racket
# ---------------------------------------------------------------------------


@requires_models
def test_11_sports_picks_only_the_tennis_racket() -> None:
    canvas = _capture("11_hcaptcha")
    analysis = _analysis("11_hcaptcha", SPORTS_PROMPT)
    points = analysis["points"]

    assert analysis["chosen"], "solver returned no point"
    assert len(points) == 1
    assert len(analysis["chosen"]) == 1

    point = points[0]
    assert _inside(point, RACKET_BOX), f"point {point} outside racket box {RACKET_BOX}"
    assert not _inside(point, CLOCK_BOX)
    assert not _inside(point, BACKPACK_BOX)

    height, width = canvas.shape[:2]
    x, y = point
    assert 0.0 <= x < width and 0.0 <= y < height

    solved = solve_icons(canvas, SPORTS_PROMPT)
    assert solved == points


# ---------------------------------------------------------------------------
# Scene 10: electricity -> battery
# ---------------------------------------------------------------------------


@requires_models
def test_10_electricity_picks_the_battery() -> None:
    canvas = _capture("10_discord")
    analysis = _analysis("10_discord", ELECTRICITY_PROMPT)
    points = analysis["points"]

    assert len(points) == 1
    point = points[0]
    assert _inside(point, BATTERY_BOX), f"point {point} outside battery box {BATTERY_BOX}"

    height, width = canvas.shape[:2]
    x, y = point
    assert 0.0 <= x < width and 0.0 <= y < height


# ---------------------------------------------------------------------------
# Scene 00: sports -> exactly one in-ROI point
# ---------------------------------------------------------------------------


@requires_models
def test_00_sports_returns_one_valid_roi_point() -> None:
    canvas = _capture("00_easy")
    analysis = _analysis("00_easy", SPORTS_PROMPT)
    points = analysis["points"]

    assert len(points) == 1
    point = points[0]
    x, y = point
    assert ROI_LEFT <= x < ROI_RIGHT
    assert ROI_TOP <= y < ROI_BOTTOM

    height, width = canvas.shape[:2]
    assert 0.0 <= x < width and 0.0 <= y < height


# ---------------------------------------------------------------------------
# Overlay helper
# ---------------------------------------------------------------------------


@requires_models
def test_annotate_returns_canvas_sized_overlay() -> None:
    canvas = _capture("10_discord")
    analysis = _analysis("10_discord", ELECTRICITY_PROMPT)
    overlay = annotate_icons(canvas, analysis)
    assert overlay.shape == canvas.shape
    assert overlay.dtype == canvas.dtype
    assert np.any(overlay != canvas)
