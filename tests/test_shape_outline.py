"""Tests for the "Drag each shape to its matching outline" solver."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import steamgen.steam.join_flow as jf
from steamgen.solvers.shape_outline import (
    analyze_shape_outline,
    is_shape_outline_prompt,
)

PROMPT = "Drag each shape to its matching outline"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "shape_outline"
BOX = {"x": 122, "y": 209, "w": 520, "h": 570}
INFO = {
    "text": PROMPT,
    "canvases": [
        {"r": {"x": 10, "y": 10, "w": 500, "h": 470}, "w": 1000, "h": 940},
    ],
}


def test_shape_outline_prompt_matching() -> None:
    assert is_shape_outline_prompt(PROMPT)
    assert is_shape_outline_prompt("DRAG EACH SHAPE TO THE MATCHING OUTLINE")
    assert not is_shape_outline_prompt("Drag the letter to the place where it fits")
    assert not is_shape_outline_prompt("Click the object that breaks the row pattern")
    assert jf.looks_like_shape_outline(PROMPT)
    assert jf.supported_prompt(PROMPT)
    assert jf.classify_family(PROMPT) == "shape-outline"


def test_analyze_shape_outline_rejects_unknown_prompt() -> None:
    image = np.zeros((940, 1000, 3), dtype=np.uint8)
    result = analyze_shape_outline(image, "Click the object that breaks the row pattern")
    assert result["ok"] is False
    assert result["moves"] == []


@pytest.mark.parametrize("name", ["c1.png", "c2.png", "c3.png", "c4.png"])
def test_analyze_shape_outline_on_live_captures(name: str, tmp_path: Path) -> None:
    image = cv2.imread(str(FIXTURES / name))
    assert image is not None
    result = analyze_shape_outline(
        image, PROMPT, debug_path=tmp_path / f"{name}_debug.png"
    )
    assert result["ok"] is True, result
    moves = result["moves"]
    assert len(moves) == 2
    assert len({m["outline"] for m in moves}) == 2
    assert len({m["piece"] for m in moves}) == 2
    for move in moves:
        assert move["iou"] >= 0.58
        assert move["margin"] >= 0.05
        sx, sy = move["start"]
        ex, ey = move["end"]
        assert 700 <= sx <= 980 and 280 <= sy <= 930
        assert 20 <= ex <= 650 and 250 <= ey <= 930
    assert (tmp_path / f"{name}_debug.png").exists()


class FakeCDP:
    def __init__(self) -> None:
        self.drags: list[tuple[float, float, float, float]] = []

    def drag(self, start, end, **_k):  # noqa: ANN001
        self.drags.append((start[0], start[1], end[0], end[1]))
        return [start, end]


def test_run_shape_outline_challenge_drags_each_piece_and_verifies(
    monkeypatch, tmp_path: Path
) -> None:
    image = cv2.imread(str(FIXTURES / "c1.png"))
    assert image is not None
    expected = analyze_shape_outline(image, PROMPT)
    clicks: list[tuple[float, float]] = []
    bs = FakeCDP()

    monkeypatch.setattr(jf, "OUT", tmp_path)
    monkeypatch.setattr(jf, "log", lambda *_a, **_k: None)
    monkeypatch.setattr(jf, "status", lambda **_k: None)
    monkeypatch.setattr(jf, "attach_challenge2", lambda *_a, **_k: ("csid", INFO, "tid"))
    monkeypatch.setattr(jf, "capture_canvas", lambda *_a, **_k: image)
    monkeypatch.setattr(
        jf, "click", lambda _bs, _sid, x, y: clicks.append((round(x, 1), round(y, 1)))
    )
    monkeypatch.setattr(jf, "read_token", lambda *_a: ("", "gid"))
    monkeypatch.setattr(jf, "wait_token", lambda *_a: ("P1_" + "x" * 200, "gid"))
    monkeypatch.setattr(
        jf, "challenge_button",
        lambda *_a, **_k: {"label": "Verify", "x": 468, "y": 540, "w": 70, "h": 35},
    )

    result = jf.run_shape_outline_challenge(bs, "sid", BOX)
    assert result["ok"] is True
    assert result["pages"] == 1
    assert len(bs.drags) == len(expected["moves"]) == 2
    # Canvas backing store is 2x, box + canvas rect offset applies.
    first = expected["moves"][0]
    assert bs.drags[0][0] == pytest.approx(122 + 10 + first["start"][0] / 2)
    assert bs.drags[0][1] == pytest.approx(209 + 10 + first["start"][1] / 2)
    assert bs.drags[0][2] == pytest.approx(122 + 10 + first["end"][0] / 2)
    assert bs.drags[0][3] == pytest.approx(209 + 10 + first["end"][1] / 2)
    assert clicks[-1] == (122 + 468, 209 + 540)
