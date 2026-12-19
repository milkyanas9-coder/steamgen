"""Fast, model-free tests for the Riot size-comparison grid solver.

The selection / prompt-parsing logic is pure Python and always runs.  The
analysis tests monkeypatch the CLIP classifiers (and prototype loader) so they
run without GPU or model weights.  One optional end-to-end CLIP test is skipped
unless ``STEAMGEN_RUN_CLIP=1`` is set.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.solvers import size_grid as sg  # noqa: E402

CAPTURES = ROOT / "artifacts" / "runs" / "riot_probe"
PROTO_DIR = ROOT / "artifacts" / "riot_grid_prototypes"


# ---------------------------------------------------------------------------
# Prompt parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt",
    [
        "Click all items bigger than the reference object",
        "Click all items larger than the reference object",
        "Select the items that are bigger than the reference image",
        "Click the item bigger than the reference",
        "Choose every object larger than the reference object",
        "  CLICK ALL ITEMS BIGGER THAN THE REFERENCE OBJECT  ",
    ],
)
def test_parse_size_prompt_bigger(prompt: str) -> None:
    direction, label = sg.parse_size_prompt(prompt)
    assert direction == "bigger"
    assert label


@pytest.mark.parametrize(
    "prompt",
    [
        "Click all items smaller than the reference object",
        "Click all items tinier than the reference object",
        "Select the items that are smaller than the reference image",
        "Click the item smaller than the reference",
        "Choose every object shorter than the reference object",
    ],
)
def test_parse_size_prompt_smaller(prompt: str) -> None:
    direction, label = sg.parse_size_prompt(prompt)
    assert direction == "smaller"
    assert label


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "   ",
        "Click the big red car",
        "Click all items that are tiny",
        "Select the reference object",
        "bigger smaller than the reference object",
        "Click all animals with paws",
        "Click all items bigger than the reference object and also smaller than the reference",
    ],
)
def test_parse_size_prompt_fails_closed(prompt: str) -> None:
    assert sg.parse_size_prompt(prompt) == ("", "")


# ---------------------------------------------------------------------------
# Size table
# ---------------------------------------------------------------------------


def test_size_table_core_objects() -> None:
    assert sg._canonical_size("basketball") == 24.0
    assert sg._canonical_size("surfboard") == 200.0
    assert sg._canonical_size("smartphone") == 15.0
    assert sg._canonical_size("game controller") == 16.0
    assert sg._canonical_size("bird") == 15.0
    # Aliases resolve to the canonical object's size.
    assert sg._canonical_size("cell phone") == sg.OBJECT_SIZES_CM["smartphone"]
    assert sg._canonical_size("gamepad") == sg.OBJECT_SIZES_CM["game controller"]
    assert sg._canonical_size("not a real object") is None


def test_size_table_sanity_ordering() -> None:
    sizes = sg.OBJECT_SIZES_CM
    assert len(sizes) >= 200
    assert sizes["surfboard"] > sizes["basketball"]
    assert sizes["basketball"] > sizes["smartphone"]
    assert sizes["elephant"] > sizes["dog"] > sizes["mouse"]
    assert sizes["car"] > sizes["bicycle"] > sizes["book"]
    assert all(v > 0 for v in sizes.values())


# ---------------------------------------------------------------------------
# Selection logic (model-free)
# ---------------------------------------------------------------------------


def test_select_indices_bigger() -> None:
    ref = 24.0
    sizes = [200.0, 15.0, 16.0, 15.0, 200.0, None, 24.5]
    assert sg._select_indices(ref, sizes, "bigger") == [0, 4]
    # 24.5 is within the 15% dead band above 24.0 -> skipped.
    assert sg._select_indices(ref, sizes, "bigger", margin=1.02) == [0, 4, 6]


def test_select_indices_smaller() -> None:
    ref = 200.0
    sizes = [200.0, 15.0, 16.0, 15.0, 24.0, None, 180.0]
    assert sg._select_indices(ref, sizes, "smaller") == [1, 2, 3, 4]
    # 180 is within the dead band below 200 -> skipped at default margin.
    assert sg._select_indices(ref, sizes, "smaller", margin=1.05) == [1, 2, 3, 4, 6]


def test_select_indices_fail_closed() -> None:
    sizes = [200.0, 15.0, 16.0]
    assert sg._select_indices(None, sizes, "bigger") == []
    assert sg._select_indices(24.0, sizes, "") == []
    assert sg._select_indices(24.0, sizes, "unknown") == []
    assert sg._select_indices(24.0, [None, None, None], "bigger") == []


def test_relation() -> None:
    assert sg._relation(200.0, 24.0, "bigger") == "bigger"
    assert sg._relation(15.0, 24.0, "bigger") == "smaller"
    assert sg._relation(24.0, 24.0, "bigger") == "similar"
    assert sg._relation(None, 24.0, "bigger") == "unknown"


# ---------------------------------------------------------------------------
# analyze_size_grid / solve_size_grid with patched classifiers
# ---------------------------------------------------------------------------


def _fake_tiles(labels: list[str]) -> list[np.ndarray]:
    """Synthetic tiles whose first pixel encodes their index."""
    tiles = []
    for i in range(9):
        img = np.zeros((16, 16, 3), np.uint8)
        img[0, 0, 0] = (i + 1) * 10
        tiles.append(img)
    return tiles


def _patch_classifiers(monkeypatch, ref: dict, labels: list[str], sizes: list[float | None]) -> None:
    monkeypatch.setattr(sg, "_load_prototypes", lambda: {"emb": None})

    def fake_ref(_img):
        return dict(ref)

    def fake_tile(tile, _proto=None):
        idx = int(tile[0, 0, 0]) // 10 - 1
        size = sizes[idx]
        return {
            "object": labels[idx],
            "size_cm": size,
            "source": "test",
            "confidence": 0.99,
        }

    monkeypatch.setattr(sg, "_classify_reference", fake_ref)
    monkeypatch.setattr(sg, "_classify_tile", fake_tile)


def test_analyze_size_grid_bigger(monkeypatch) -> None:
    labels = ["surfboard", "smartphone", "surfboard", "game controller", "bird",
              "smartphone", "game controller", "bird", "surfboard"]
    sizes = [float(sg._canonical_size(l)) for l in labels]
    ref = {"object": "basketball", "size_cm": 24.0, "source": "test", "confidence": 0.9}
    _patch_classifiers(monkeypatch, ref, labels, sizes)

    tiles = _fake_tiles(labels)
    result = sg.analyze_size_grid(
        np.zeros((32, 32, 3), np.uint8), tiles, "Click all items bigger than the reference object"
    )
    assert result["direction"] == "bigger"
    assert result["selected"] == [0, 2, 8]
    assert [t["selected"] for t in result["tiles"]] == [i in (0, 2, 8) for i in range(9)]
    assert [t["index"] for t in result["tiles"]] == list(range(9))
    assert result["reference"]["object"] == "basketball"
    assert len(result["points"]) == len(result["selected"])
    assert sg.solve_size_grid(
        np.zeros((32, 32, 3), np.uint8), tiles, "Click all items bigger than the reference object"
    ) == [0, 2, 8]


def test_analyze_size_grid_smaller(monkeypatch) -> None:
    labels = ["surfboard", "smartphone", "surfboard", "game controller", "bird",
              "smartphone", "game controller", "bird", "surfboard"]
    sizes = [float(sg._canonical_size(l)) for l in labels]
    ref = {"object": "basketball", "size_cm": 24.0, "source": "test", "confidence": 0.9}
    _patch_classifiers(monkeypatch, ref, labels, sizes)

    result = sg.analyze_size_grid(
        np.zeros((32, 32, 3), np.uint8), _fake_tiles(labels),
        "Click all items smaller than the reference object",
    )
    assert result["direction"] == "smaller"
    assert result["selected"] == [1, 3, 4, 5, 6, 7]


def test_analyze_size_grid_unknown_reference_fails_closed(monkeypatch) -> None:
    labels = ["surfboard"] * 9
    sizes = [200.0] * 9
    ref = {"object": "", "size_cm": None, "source": "unknown", "confidence": 0.1}
    _patch_classifiers(monkeypatch, ref, labels, sizes)

    result = sg.analyze_size_grid(
        np.zeros((32, 32, 3), np.uint8), _fake_tiles(labels),
        "Click all items bigger than the reference object",
    )
    assert result["reference"]["object"] == ""
    assert result["selected"] == []
    assert not any(t["selected"] for t in result["tiles"])


def test_analyze_size_grid_unknown_tiles_not_selected(monkeypatch) -> None:
    labels = ["surfboard", "", "smartphone", "", "", "", "", "", ""]
    sizes = [200.0, None, 15.0, None, None, None, None, None, None]
    ref = {"object": "basketball", "size_cm": 24.0, "source": "test", "confidence": 0.9}
    _patch_classifiers(monkeypatch, ref, labels, sizes)

    result = sg.analyze_size_grid(
        np.zeros((32, 32, 3), np.uint8), _fake_tiles(labels),
        "Click all items bigger than the reference object",
    )
    assert result["selected"] == [0]
    assert result["tiles"][1]["selected"] is False


def test_analyze_size_grid_unknown_prompt_fails_closed(monkeypatch) -> None:
    labels = ["surfboard"] * 9
    sizes = [200.0] * 9
    ref = {"object": "basketball", "size_cm": 24.0, "source": "test", "confidence": 0.9}
    _patch_classifiers(monkeypatch, ref, labels, sizes)

    result = sg.analyze_size_grid(
        np.zeros((32, 32, 3), np.uint8), _fake_tiles(labels), "Click the red car"
    )
    assert result["direction"] == ""
    assert result["selected"] == []


def test_analyze_size_grid_result_keys_and_debug(monkeypatch, tmp_path) -> None:
    labels = ["surfboard", "smartphone", "surfboard", "game controller", "bird",
              "smartphone", "game controller", "bird", "surfboard"]
    sizes = [float(sg._canonical_size(l)) for l in labels]
    ref = {"object": "basketball", "size_cm": 24.0, "source": "test", "confidence": 0.9}
    _patch_classifiers(monkeypatch, ref, labels, sizes)

    debug_path = tmp_path / "debug.png"
    result = sg.analyze_size_grid(
        np.zeros((32, 32, 3), np.uint8), _fake_tiles(labels),
        "Click all items bigger than the reference object", debug_path=debug_path,
    )
    for key in ("prompt", "direction", "reference", "tiles", "selected"):
        assert key in result
    for key in ("object", "size_cm", "source", "confidence"):
        assert key in result["reference"]
    for tile in result["tiles"]:
        for key in ("index", "object", "size_cm", "source", "confidence", "selected"):
            assert key in tile
    assert debug_path.is_file() and debug_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Prototype manifest (fast, no CLIP)
# ---------------------------------------------------------------------------


def test_prototype_manifest_files() -> None:
    manifest_path = PROTO_DIR / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("prototype manifest not built")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest["items"]
    assert len(items) >= 4
    assert set(manifest["labels"]) >= {"smartphone", "surfboard", "game controller", "bird"}
    for item in items:
        assert item["label"] in sg.OBJECT_SIZES_CM
        assert (PROTO_DIR / item["file"]).is_file()
        assert 0 <= int(item["tile"]) <= 8


# ---------------------------------------------------------------------------
# Optional end-to-end CLIP integration test (skipped by default)
# ---------------------------------------------------------------------------

_RUN_CLIP = os.environ.get("STEAMGEN_RUN_CLIP") == "1"


@pytest.mark.skipif(not _RUN_CLIP, reason="set STEAMGEN_RUN_CLIP=1 to run CLIP integration")
def test_clip_integration_one_board() -> None:
    import cv2

    board = "20261218_233832/attempt01"
    folder = CAPTURES / board
    ref_path = folder / "src_reference.jpg"
    if not ref_path.is_file():
        ref_path = folder / "reference.png"
    if not ref_path.is_file() or not (PROTO_DIR / "manifest.json").is_file():
        pytest.skip("capture or prototype assets missing")
    ref = cv2.imread(str(ref_path))
    tiles = [cv2.imread(str(folder / f"src_tile{i + 1:02d}.jpg")) for i in range(9)]
    result = sg.analyze_size_grid(ref, tiles, "Click all items bigger than the reference object")
    assert result["reference"]["object"] == "basketball"
    assert result["selected"] == [2, 3]
