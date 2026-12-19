"""Regressions for Riot's canvas animal-scene solver.

``parse_prompt_targets`` is model-free and always runs.  The board tests
replay the 2026-12-18 Riot captures through SAM + CLIP + the sticker
prototype bank; they are skipped when the models or captures are absent.

The hard case is the Siamese cat in ``attempt05``: CLIP text alone reads its
brown face as a rabbit/panda, so the prototype path has to carry it.  The
``attempt06`` board adds a duck and six stickers, checking that the other
species are not swept into the "paws" set.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.solvers.animal_scene import (  # noqa: E402
    PROTOTYPE_DIR,
    analyze_animal_scene,
    parse_prompt_targets,
)
from steamgen.solvers.icons import clip_available, sam_available  # noqa: E402

CAPTURES = ROOT / "artifacts" / "runs" / "riot_probe" / "20261218_234348"
PROMPT = "Click the animal with paws"

# (capture dir, expected cat box in 1000x940 canvas space: x, y, w, h)
BOARDS = [
    ("attempt05", (450, 568, 106, 152)),
    ("attempt06", (679, 738, 101, 143)),
]


@pytest.mark.parametrize(
    ("prompt", "label", "included", "excluded"),
    [
        ("Click the animal with paws", "paws", {"cat", "dog", "rabbit"}, {"pig", "zebra", "chicken"}),
        ("Click the animal that has hooves", "hooves", {"pig", "zebra", "giraffe"}, {"cat", "duck"}),
        ("Click the animal with feathers", "feathers", {"chicken", "duck", "owl"}, {"pig", "cat"}),
        ("Click the bird", "bird", {"chicken", "duck", "owl"}, {"pig", "giraffe"}),
        ("Click the animal with a long neck", "long neck", {"giraffe", "ostrich"}, {"cat", "pig"}),
    ],
)
def test_parse_prompt_targets(prompt: str, label: str, included: set[str], excluded: set[str]) -> None:
    targets, got_label = parse_prompt_targets(prompt)
    assert got_label == label
    assert included <= targets
    assert not (excluded & targets)


def test_parse_prompt_targets_fails_closed_on_unknown_prompt() -> None:
    targets, label = parse_prompt_targets("Click the thing that goes brrr")
    assert targets == set()
    assert label == ""


requires_models = pytest.mark.skipif(
    not (sam_available() and clip_available() and PROTOTYPE_DIR.is_dir()),
    reason="sam_b.pt + CUDA + CLIP + riot_prototypes required",
)


@lru_cache(maxsize=None)
def _analysis(attempt: str) -> dict:
    path = CAPTURES / attempt / "canvas01.png"
    if not path.exists():
        pytest.skip(f"capture missing: {path}")
    canvas = cv2.imread(str(path))
    assert canvas is not None
    return analyze_animal_scene(canvas, PROMPT)


@requires_models
@pytest.mark.parametrize(("attempt", "cat_box"), BOARDS, ids=[b[0] for b in BOARDS])
def test_paws_prompt_picks_the_cat(attempt: str, cat_box: tuple[int, int, int, int]) -> None:
    analysis = _analysis(attempt)
    assert analysis["target_label"] == "paws"
    points = analysis["points"]
    assert len(points) == 1, f"expected one click, got {points}"
    x, y = points[0]
    bx, by, bw, bh = cat_box
    assert bx <= x <= bx + bw and by <= y <= by + bh, f"point {points[0]} outside cat box {cat_box}"
    cats = [c for c in analysis["candidates"] if c["species"] == "cat"]
    assert len(cats) == 1
    assert cats[0]["source"] == "prototype"
