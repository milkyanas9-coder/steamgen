"""Electricity-specific regressions for the prototype icon solver.

These tests pin the behaviour introduced for the "Click the item that needs
electricity" challenge:

* exactly one point is always returned (live config: min = max = 1 shape),
* prototype matching selects robot / battery / vacuum stickers, not decoys,
* the sharpness tie-break prefers an opaque sticker over a background doodle,
* the two pages that passed a live challenge on 2026-12-10 still pick the
  vacuum cleaner.

Scenes are the 2026-12-10 live captures.  Analyses are cached so each board is
solved once per process.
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
    _electricity_rank,
    _select_electricity,
    analyze_icons,
    clip_available,
    sam_available,
)

PROMPT = "Click the item that needs electricity"
BASE = ROOT / "artifacts" / "runs" / "live_headless_discord_20261210"
PROBE = ROOT / "artifacts" / "runs" / "probe_20261210_235938_discord" / "attempt_00" / "icons"

# scene -> (path, oracle label, generous canvas-space box (x0, y0, x1, y1))
SCENES = {
    "a1p0_robot": (BASE / "attempt_01/icons/page0.png", "robot", (190, 575, 370, 785)),
    "a2p0_robot": (BASE / "attempt_02/icons/page0.png", "robot", (750, 300, 880, 480)),
    "a3p1_vacuum": (BASE / "attempt_03/icons/page1.png", "vacuum", (150, 380, 350, 600)),
    "d10_battery": (
        ROOT / "artifacts/live/20261210_191643/10_discord/canvas.png",
        "battery",
        (380, 555, 510, 750),
    ),
    "probe0_vacuum": (PROBE / "page0.png", "vacuum", (160, 410, 320, 580)),
    "probe1_vacuum": (PROBE / "page1.png", "vacuum", (150, 410, 320, 580)),
}

_ANALYSES: dict[str, dict] = {}


def _ready() -> bool:
    return sam_available() and clip_available()


requires_models = pytest.mark.skipif(
    not _ready(), reason="sam_b.pt + CUDA + CLIP required for scene regressions"
)


def _analysis(name: str) -> dict:
    if name not in _ANALYSES:
        path = SCENES[name][0]
        if not path.exists():
            pytest.skip(f"capture missing: {path}")
        canvas = cv2.imread(str(path))
        assert canvas is not None
        _ANALYSES[name] = analyze_icons(canvas, PROMPT)
    return _ANALYSES[name]


def _inside(point: tuple[float, float], box: tuple[int, int, int, int]) -> bool:
    x, y = point
    x0, y0, x1, y1 = box
    return x0 <= x <= x1 and y0 <= y <= y1


def _prop(sim: float, idx: int, sharp: float, area: int = 4000) -> dict:
    # Matches the item dict produced by _score_proposals: selection needs the
    # fused ``score``, and the electricity branch needs a trusted proto_kind.
    kind = "robot" if idx == 0 else "vacuum"
    prop = {
        "proto_sim": sim,
        "proto_idx": idx,
        "proto_kind": kind,
        "sharpness": sharp,
        "area": area,
        "bbox": (0, 0, 60, 60),
    }
    prop["score"] = _electricity_rank(prop)
    return prop


# ---------------------------------------------------------------------------
# Selection logic (no models needed)
# ---------------------------------------------------------------------------


def test_sharpness_breaks_a_near_tie_towards_the_opaque_sticker() -> None:
    robot = _prop(sim=0.90, idx=0, sharp=5.0)  # rank 0.90 + 0.02
    vacuum = _prop(sim=0.88, idx=6, sharp=30.0)  # rank 0.88 + 0.12
    chosen = _select_electricity([robot, vacuum])
    assert chosen == [vacuum]


def test_decisive_similarity_ignores_a_sharper_decoy() -> None:
    robot = _prop(sim=0.95, idx=0, sharp=2.0)
    vacuum = _prop(sim=0.85, idx=6, sharp=30.0)
    chosen = _select_electricity([robot, vacuum])
    assert chosen == [robot]


def test_exact_prototype_tie_prefers_documented_order() -> None:
    robot = _prop(sim=0.90, idx=0, sharp=1.0)
    vacuum = _prop(sim=0.90, idx=6, sharp=30.0)
    chosen = _select_electricity([robot, vacuum])
    assert chosen == [robot]


# ---------------------------------------------------------------------------
# Scene regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(SCENES))
@requires_models
def test_electricity_scene_picks_the_oracle_sticker(name: str) -> None:
    analysis = _analysis(name)
    points = analysis["points"]
    assert len(points) == 1, f"{name}: expected exactly one electricity point, got {points}"

    _path, label, box = SCENES[name]
    point = points[0]
    assert _inside(point, box), f"{name}: {label} expected in {box}, got {point}"

    chosen = analysis["chosen"][0]
    assert chosen.get("proto_kind"), f"{name}: prototype metadata missing"
    assert chosen.get("proto_sim", 0.0) > 0.5, f"{name}: weak prototype match {chosen}"


@requires_models
def test_electricity_never_returns_empty_on_a_blank_canvas() -> None:
    """The live challenge requires one shape per image; never answer empty."""
    canvas = np.full((940, 1000, 3), 127, dtype=np.uint8)
    analysis = analyze_icons(canvas, PROMPT)
    assert len(analysis["points"]) == 1
