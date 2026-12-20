"""Offline tests for the "Identify everything in the example image" grid."""

from __future__ import annotations

import numpy as np
import pytest

from steamgen.riot import solvers as riot_solvers
from steamgen.riot.board import (
    FAMILY_IDENTIFY_GRID,
    FAMILY_UNSUPPORTED,
    build_plan,
    classify_board,
)
from steamgen.riot.solvers import SolverUnavailable, analyze_identify_board
from steamgen.solvers.identify_grid import (
    GAUSSIAN_KERNELS,
    MEDIAN_KERNELS,
    REF_THRESHOLD,
    TILE_THRESHOLD,
    analyze_identify_grid,
    aggregate_evidence,
    preprocess_variants,
    select_targets,
)

PROMPT = "Identify everything that you can see in the example image"


def grid_board(prompt: str = PROMPT, reference: str = "https://imgs.hcaptcha.com/ref") -> dict:
    return {
        "prompt": prompt,
        "tasks": [
            {
                "index": i,
                "aria": f"Challenge Image {i + 1}",
                "rect": {"x": 10 + (i % 3) * 130, "y": 130 + (i // 3) * 130, "w": 120, "h": 120},
                "bg": f"https://imgs3.hcaptcha.com/tip/{i}.jpeg",
                "inner_bg": "",
            }
            for i in range(9)
        ],
        "reference": reference,
        "canvas": None,
        "buttons": [],
        "crumbs": 0,
        "error_text": "",
    }


def test_classify_identify_grid_family():
    classification = classify_board(grid_board())
    assert classification["family"] == FAMILY_IDENTIFY_GRID
    assert classification["supported"] is True
    assert (classification["page"], classification["pages"]) == (1, 1)


def test_classify_identify_grid_requires_reference_image():
    classification = classify_board(grid_board(reference=""))
    assert classification["family"] == FAMILY_UNSUPPORTED
    assert "reference" in classification["reason"]


def test_classify_identify_grid_prompt_is_not_size_grid():
    classification = classify_board(grid_board("Identify everything in the reference image"))
    assert classification["family"] == FAMILY_IDENTIFY_GRID
    assert classification["direction"] == ""


def test_build_plan_identify_grid_maps_tiles():
    board = grid_board()
    classification = classify_board(board)
    plan = build_plan(
        board,
        classification,
        {"selected": [1, 6, 8], "detail": {}},
        canvas_box={"iframe": {"x": 100, "y": 50}},
        submit=True,
    )
    assert plan["solver"] == "identify_grid"
    assert plan["targets"] == [1, 6, 8]
    assert [action["kind"] for action in plan["actions"]] == ["tile", "tile", "tile"]
    # iframe(100,50) + task 1 rect (140,130) + 60
    assert plan["actions"][0]["center_page"] == [300.0, 240.0]
    assert plan["button"]["expected"] == ["verify", "next", "submit"]


def test_preprocess_variants_cover_raw_gaussian_and_median():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    variants = preprocess_variants(image)
    assert len(variants) == 1 + len(GAUSSIAN_KERNELS) + len(MEDIAN_KERNELS)
    assert variants[0] is image
    assert all(variant.shape == image.shape for variant in variants)


def test_preprocess_variants_rejects_empty_image():
    with pytest.raises(ValueError, match="empty image"):
        preprocess_variants(np.zeros((0, 0, 3), dtype=np.uint8))


def test_aggregate_evidence_keeps_max_per_class():
    merged = aggregate_evidence(
        [
            {"bird": 0.2, "dog": 0.9},
            {"bird": 0.92, "cat": 0.55},
            {"bird": None, "cat": "0.71", "bad": "x"},
        ]
    )
    assert merged["bird"] == 0.92
    assert merged["dog"] == 0.9
    assert merged["cat"] == 0.71
    assert "bad" not in merged


def test_select_targets_matches_reference_classes():
    reference = {"car": 0.91, "cat": 0.84, "bird": 0.79, "person": 0.27}
    tiles = [
        {"banana": 0.94},
        {"bird": 0.92},
        {"banana": 0.95},
        {"dog": 0.85},
        {"dog": 0.94},
        {"dog": 0.95},
        {"bird": 0.92, "dog": 0.68},
        {"dog": 0.82},
        {"bird": 0.82, "cat": 0.57},
    ]
    selected, detail = select_targets(reference, tiles)
    assert selected == [1, 6, 8]
    assert [item["label"] for item in detail["reference_classes"]] == ["car", "cat", "bird"]
    assert detail["tiles"][8]["matches"] == {"cat": 0.57, "bird": 0.82}
    assert detail["tiles"][3]["matches"] == {}
    # classes below the reference threshold must not steer selection
    assert "person" not in [item["label"] for item in detail["reference_classes"]]


def test_select_targets_fails_closed_without_reference_classes():
    selected, detail = select_targets({"person": 0.27}, [{"person": 0.9}, {"bird": 0.95}])
    assert selected == []
    assert detail["reference_classes"] == []


def test_analyze_identify_grid_uses_injected_detector():
    reference = np.full((16, 16, 3), 10, dtype=np.uint8)
    tiles = [np.full((16, 16, 3), i, dtype=np.uint8) for i in range(9)]
    mapping = {
        10: {"car": 0.9, "cat": 0.84, "bird": 0.79},
        0: {"banana": 0.94},
        1: {"bird": 0.92},
        6: {"bird": 0.92},
        8: {"bird": 0.82, "cat": 0.57},
    }

    def detector(image):
        return mapping.get(int(image[0, 0, 0]), {"dog": 0.9})

    detail = analyze_identify_grid(reference, tiles, detector=detector)
    assert detail["selected"] == [1, 6, 8]
    assert detail["thresholds"] == {"reference": REF_THRESHOLD, "tile": TILE_THRESHOLD}


def test_analyze_identify_grid_requires_images():
    with pytest.raises(ValueError, match="reference"):
        analyze_identify_grid(None, [np.zeros((8, 8, 3), dtype=np.uint8)])
    with pytest.raises(ValueError, match="no tile"):
        analyze_identify_grid(np.zeros((8, 8, 3), dtype=np.uint8), [])


def test_bridge_extracts_media_and_orders_selected(monkeypatch):
    calls = []

    def fake_fetch(url, timeout=15.0):
        calls.append(url)
        return np.zeros((8, 8, 3), dtype=np.uint8)

    seen = {}

    def fake_analyze(reference, tiles):
        seen["n_tiles"] = len(tiles)
        return {"selected": [8, 1, 6, 99, 1], "reference_classes": [], "tiles": []}

    monkeypatch.setattr(riot_solvers, "fetch_bgr", fake_fetch)
    monkeypatch.setattr(riot_solvers, "_import_identify_grid", lambda: fake_analyze)

    analysis = analyze_identify_board(grid_board())

    assert analysis["family"] == FAMILY_IDENTIFY_GRID
    assert analysis["selected"] == [8, 1, 6]
    assert seen["n_tiles"] == 9
    assert calls[0] == "https://imgs.hcaptcha.com/ref"
    assert len(calls) == 10


def test_bridge_raises_when_media_missing(monkeypatch):
    monkeypatch.setattr(riot_solvers, "fetch_bgr", lambda url, timeout=15.0: None)
    with pytest.raises(SolverUnavailable, match="image download failed"):
        analyze_identify_board(grid_board())
