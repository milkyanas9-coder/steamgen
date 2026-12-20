"""Regression tests for a free-form home prompt on the real Steam join widget.

The 2026-12-11 captures ask "Click the item or pet you'd usually see at home"
on boards whose only household item is a clothes iron.  Household appliances
are missing from the public sticker classes, so the solver scores zero-shot
household labels and uses the trained multi-class head as an animal filter;
the silhouette/gradient check rejects large plaid background blobs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.solvers.icons import (  # noqa: E402
    analyze_icons,
    clip_available,
    sam_available,
)

PROMPT = "Click the item or pet you\u2019d usually see at home"

# (capture directory, file name, generous canvas-space box around the iron)
CASES = [
    (
        ROOT / "artifacts" / "runs" / "steam_join_20261211_join2" / "solve" / "icons",
        "page0.png",
        (460, 635, 640, 830),
    ),
    (
        ROOT / "artifacts" / "runs" / "steam_join_20261211_join2" / "solve" / "icons",
        "page1.png",
        (745, 515, 915, 710),
    ),
    # join7 is the board where the pair probe picked the lion; the animal veto
    # and household labels must still land on the iron.
    (
        ROOT / "artifacts" / "runs" / "steam_join_20261211_join7" / "solve" / "icons",
        "page0.png",
        (707, 284, 866, 495),
    ),
    (
        ROOT / "artifacts" / "runs" / "steam_join_20261211_join7" / "solve" / "icons",
        "page1.png",
        (257, 622, 425, 823),
    ),
]

requires_models = pytest.mark.skipif(
    not (sam_available() and clip_available()),
    reason="sam_b.pt + CUDA + CLIP required for scene regressions",
)


def _capture(run: Path, name: str):
    path = run / name
    if not path.exists():
        pytest.skip(f"capture missing: {path}")
    canvas = cv2.imread(str(path))
    assert canvas is not None
    return canvas


def _inside(point: tuple[float, float], box: tuple[int, int, int, int]) -> bool:
    x, y = point
    x0, y0, x1, y1 = box
    return x0 <= x <= x1 and y0 <= y <= y1


@requires_models
def test_home_prompt_picks_the_lamp_on_riot_capture() -> None:
    path = ROOT / "tests" / "fixtures" / "electricity" / "home_lamp.png"
    canvas = cv2.imread(str(path))
    assert canvas is not None
    prompt = "Select the item or pet commonly found at home"
    analysis = analyze_icons(canvas, prompt)

    assert analysis["category"] == "home"
    points = analysis["points"]
    assert len(points) == 1, f"expected one click, got {points}"
    # The household target is the green lamp at canvas bbox (238, 365, 149, 162);
    # the tiger/lion/penguin/crocodile stickers are wild animals and must lose.
    assert _inside(points[0], (238, 365, 387, 527)), f"point {points[0]} outside lamp box"


@requires_models
@pytest.mark.parametrize(
    ("run", "name", "iron_box"),
    CASES,
    ids=[f"{run.parent.parent.name}-{name}" for run, name, _ in CASES],
)
def test_home_prompt_picks_the_iron(run: Path, name: str, iron_box) -> None:
    analysis = analyze_icons(_capture(run, name), PROMPT)
    points = analysis["points"]

    assert analysis["category"] == "home"
    assert len(points) == 1, f"expected one click, got {points}"
    assert _inside(points[0], iron_box), f"point {points[0]} outside iron box {iron_box}"
