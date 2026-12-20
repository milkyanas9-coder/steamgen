"""Offline tests for the "Click on the TWO shortest towers" canvas solver."""

from __future__ import annotations

import numpy as np
import pytest

from steamgen.riot import solvers as riot_solvers
from steamgen.riot.board import FAMILY_TOWERS, build_plan, classify_board
from steamgen.riot.solvers import SolverUnavailable, analyze_towers_board
from steamgen.solvers.towers import (
    ROI,
    ROI_H,
    ROI_W,
    ROI_X0,
    ROI_Y0,
    analyze_towers,
    parse_tower_prompt,
)

PROMPT = "Click on the TWO shortest towers"


def towers_board(prompt: str = PROMPT, png: str = "data:image/png;base64,cGFnZTE=") -> dict:
    return {
        "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html",
        "prompt": prompt,
        "tasks": [],
        "reference": "",
        "canvas": {
            "rect": {"x": 10.0, "y": 10.0, "w": 500.0, "h": 470.0},
            "iw": 1000,
            "ih": 940,
            "png": png,
        },
        "buttons": [
            {
                "text": "Skip",
                "aria": "Skip Challenge, page 1 of 2",
                "cls": "button-submit button",
            }
        ],
        "crumbs": 2,
        "error_text": "",
    }


def _rect_mask(x: int, y: int, w: int, h: int) -> np.ndarray:
    mask = np.zeros((ROI_H, ROI_W), dtype=bool)
    mask[y : y + h, x : x + w] = True
    return mask


def _canvas() -> np.ndarray:
    canvas = np.zeros((940, 1000, 3), dtype=np.uint8)
    rng = np.random.default_rng(0)
    canvas[ROI_Y0 : ROI[3], ROI_X0 : ROI[2]] = rng.integers(
        0, 256, (ROI_H, ROI_W, 3), dtype=np.uint8
    )
    return canvas


def _tower_masks() -> list[np.ndarray]:
    return [
        _rect_mask(600, 200, 120, 240),  # tall
        _rect_mask(340, 180, 120, 240),  # tall
        _rect_mask(210, 225, 120, 175),  # shortest
        _rect_mask(480, 255, 120, 177),  # second shortest
    ]


def test_parse_tower_prompt_variants():
    assert parse_tower_prompt(PROMPT) == ("shortest", 2)
    assert parse_tower_prompt("Click on the tallest tower") == ("tallest", 2)
    assert parse_tower_prompt("Select the 3 tallest towers") == ("tallest", 3)
    assert parse_tower_prompt("Click on the ONE shortest tower") == ("shortest", 1)
    assert parse_tower_prompt("Click on the cat") == ("", 0)
    assert parse_tower_prompt("") == ("", 0)


def test_classify_towers_board():
    classification = classify_board(towers_board())
    assert classification["family"] == FAMILY_TOWERS
    assert classification["supported"] is True
    assert classification["reason"] == "single large canvas tower-height selection scene"
    assert (classification["page"], classification["pages"]) == (1, 2)


def test_plan_builds_two_canvas_actions_in_x_order():
    board = towers_board()
    classification = classify_board(board)
    plan = build_plan(
        board,
        classification,
        {"family": FAMILY_TOWERS, "points": [[292.0, 565.0], [557.0, 612.0]]},
        canvas_box={
            "rect": board["canvas"]["rect"],
            "iframe": {"x": 100, "y": 50},
            "iw": 1000,
            "ih": 940,
        },
        submit=True,
    )
    assert plan["solver"] == "towers"
    assert plan["targets"] == [[292.0, 565.0], [557.0, 612.0]]
    assert [action["kind"] for action in plan["actions"]] == ["canvas", "canvas"]
    assert plan["actions"][0]["point"] == [292.0, 565.0]
    assert plan["actions"][0]["page"] == [256.0, 342.5]


def test_analyze_towers_selects_two_shortest_from_masks():
    detail = analyze_towers(_canvas(), PROMPT, masks_provider=lambda roi: _tower_masks())
    assert detail["direction"] == "shortest"
    assert detail["count"] == 2
    assert detail["reason"] == ""
    assert [item["height"] for item in detail["selected"]] == [175, 177]
    assert [item["bbox"] for item in detail["selected"]] == [
        [210, 225, 120, 175],
        [480, 255, 120, 177],
    ]
    assert len(detail["points"]) == 2
    for point in detail["points"]:
        x, y = point
        assert ROI_X0 <= x < ROI[2]
        assert ROI_Y0 <= y < ROI[3]
    # Points are in canvas coordinates (ROI offset added back).
    first, second = detail["points"]
    assert ROI_X0 + 210 <= first[0] <= ROI_X0 + 330
    assert ROI_Y0 + 225 <= first[1] <= ROI_Y0 + 400
    assert ROI_X0 + 480 <= second[0] <= ROI_X0 + 600
    assert ROI_Y0 + 255 <= second[1] <= ROI_Y0 + 432


def test_analyze_towers_includes_single_block_tower():
    # Live page 2: the shortest stack was a single block (bbox ~102x78,
    # fill ~0.747, area ~5943).  It must outrank every taller stack.
    single = _rect_mask(232, 350, 102, 78)  # 102*78=7956; remove corners -> ~0.75 fill
    single[:12, :12] = False
    single[:12, -12:] = False
    single[-12:, :12] = False
    single[-12:, -12:] = False
    masks = [
        _rect_mask(358, 245, 111, 180),
        _rect_mask(611, 299, 110, 178),
        _rect_mask(487, 314, 105, 115),
        single,
    ]
    detail = analyze_towers(_canvas(), PROMPT, masks_provider=lambda roi: masks)
    assert detail["selected"][0]["bbox"] == [232, 350, 102, 78]
    assert [item["height"] for item in detail["selected"]] == [78, 115]


def test_analyze_towers_collapses_sub_block_proposals():
    stack = _rect_mask(358, 245, 111, 180)
    top_block = _rect_mask(360, 247, 105, 58)
    second_block = _rect_mask(362, 300, 103, 55)
    one_block = _rect_mask(232, 350, 102, 78)
    other_short = _rect_mask(487, 314, 105, 115)
    detail = analyze_towers(
        _canvas(), PROMPT, masks_provider=lambda roi: [top_block, second_block, stack, other_short, one_block]
    )
    assert len(detail["candidates"]) == 3
    assert [item["height"] for item in detail["selected"]] == [78, 115]


def test_analyze_towers_selects_tallest():
    detail = analyze_towers(
        _canvas(), "Click on the 2 tallest towers", masks_provider=lambda roi: _tower_masks()
    )
    assert detail["direction"] == "tallest"
    assert detail["selected"][0]["height"] == 240
    # Both tall towers have equal height; order is deterministic by geometry.
    assert len(detail["selected"]) == 2
    assert {item["bbox"][0] for item in detail["selected"]} == {340, 600}


def test_analyze_towers_filters_background_border_and_duplicates():
    masks = _tower_masks() + [
        np.ones((ROI_H, ROI_W), dtype=bool),  # full background, too large
        _rect_mask(0, 320, 140, 280),  # touches left edge
        _rect_mask(210, 225, 120, 175),  # duplicate of shortest tower
        _rect_mask(800, 100, 40, 40),  # too small
    ]
    detail = analyze_towers(_canvas(), PROMPT, masks_provider=lambda roi: masks)
    assert detail["selected"][0]["bbox"] == [210, 225, 120, 175]
    assert len(detail["candidates"]) == 4


def test_analyze_towers_fails_closed_when_too_few_towers():
    detail = analyze_towers(
        _canvas(),
        "Click on the THREE shortest towers",
        masks_provider=lambda roi: _tower_masks()[:2],
    )
    assert detail["points"] == []
    assert detail["selected"] == []
    assert "found 2 towers but prompt asks for 3" == detail["reason"]


def test_analyze_towers_unsupported_prompt_and_missing_canvas():
    detail = analyze_towers(_canvas(), "Click the cat", masks_provider=lambda roi: _tower_masks())
    assert detail["points"] == []
    assert detail["reason"] == "unsupported towers prompt"

    detail = analyze_towers(None, PROMPT, masks_provider=lambda roi: _tower_masks())
    assert detail["points"] == []
    assert detail["reason"] == "canvas image missing"


def test_analyze_towers_rejects_flat_pattern_patches():
    # Smooth patches with plausible bbox/fill but no block edge contrast.
    canvas = np.full((940, 1000, 3), 90, dtype=np.uint8)
    patch = _rect_mask(820, 120, 141, 78)
    towers = _tower_masks()
    # Paint high-frequency detail only inside the real tower masks.
    rng = np.random.default_rng(1)
    roi_view = canvas[ROI_Y0 : ROI[3], ROI_X0 : ROI[2]]
    for mask in towers:
        roi_view[mask] = rng.integers(0, 256, (int(mask.sum()), 3), dtype=np.uint8)
    detail = analyze_towers(
        canvas, PROMPT, masks_provider=lambda roi: [patch] + towers
    )
    assert all(candidate["bbox"] != [820, 120, 141, 78] for candidate in detail["candidates"])
    assert [item["height"] for item in detail["selected"]] == [175, 177]


def test_analyze_towers_mask_provider_failure_fails_closed():
    def boom(roi):
        raise RuntimeError("sam unavailable")

    detail = analyze_towers(_canvas(), PROMPT, masks_provider=boom)
    assert detail["points"] == []
    assert "tower masks unavailable" in detail["reason"]


def test_bridge_normalises_points_and_passes_debug_path(monkeypatch):
    seen = {}

    def fake_analyze(image, prompt, debug_path=None):
        seen["prompt"] = prompt
        seen["debug_path"] = debug_path
        return {
            "points": [[292, 565], [557.0, 612.5], ["bad"], [None, 1]],
            "selected": [],
            "reason": "",
        }

    monkeypatch.setattr(riot_solvers, "decode_data_uri", lambda uri: _canvas())
    monkeypatch.setattr(riot_solvers, "_import_towers", lambda: fake_analyze)

    analysis = analyze_towers_board(towers_board(), out_dir="out")

    assert analysis["family"] == FAMILY_TOWERS
    assert analysis["points"] == [[292.0, 565.0], [557.0, 612.5]]
    assert seen["prompt"] == PROMPT
    assert seen["debug_path"].replace("\\", "/").endswith("out/towers_debug.png")


def test_bridge_requires_canvas_snapshot(monkeypatch):
    monkeypatch.setattr(riot_solvers, "decode_data_uri", lambda uri: None)
    with pytest.raises(SolverUnavailable, match="canvas snapshot missing"):
        analyze_towers_board(towers_board())
