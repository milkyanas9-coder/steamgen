"""Offline contract test for the jigsaw drag + Verify submit step.

The live flow (2026-12-12) is: drag the piece into the hole, the footer button
flips from "Skip" to "Verify", press it, token appears.  These tests pin that
sequence with a fake CDP so a refactor cannot silently drop the Verify click.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

import steamgen.steam.join_flow as jf

FIXTURE = Path(__file__).parent / "fixtures" / "jigsaw_steam_01.png"
BOX = {"x": 122, "y": 209, "w": 520, "h": 570}


def _info() -> dict:
    return {
        "text": "Drag the correct puzzle piece to its matching place to fix the image",
        "canvases": [
            {"r": {"x": 10, "y": 10, "w": 500, "h": 470}, "w": 1000, "h": 940},
        ],
    }


class FakeCDP:
    """Just enough CDP for the jigsaw path; records mouse events and drags."""

    def __init__(self, button: dict | None) -> None:
        self.button = button
        self.events: list[dict] = []
        self.drags: list[tuple] = []

    def send(self, method, params=None, timeout=20.0, session_id=None):  # noqa: ANN001
        if method == "Runtime.evaluate":
            return {"result": {"value": self.button}}
        if method == "Input.dispatchMouseEvent":
            self.events.append({"params": dict(params or {}), "sid": session_id})
            return {}
        raise AssertionError(f"unexpected method {method}")

    def drag(self, start, end, *, session_id=None, **_kw):  # noqa: ANN001
        self.drags.append((start, end, session_id))
        return [start, end]


@pytest.fixture()
def jigsaw_env(monkeypatch, tmp_path):
    img = cv2.imread(str(FIXTURE))
    assert img is not None
    monkeypatch.setattr(jf, "log", lambda *_a, **_k: None)
    monkeypatch.setattr(jf, "OUT", tmp_path)
    monkeypatch.setattr(
        jf,
        "attach_challenge2",
        lambda _bs, _box, info=_info(): ("csid", info, "tid"),
    )
    monkeypatch.setattr(jf, "capture_canvas", lambda *_a, **_k: img.copy())
    return img


def test_verify_click_after_registered_drop(jigsaw_env, monkeypatch) -> None:
    monkeypatch.setattr(
        jf, "wait_token", lambda _bs, _sid, _t: ("P1_" + "x" * 200, "gid-1")
    )
    button = {"label": "Verify", "x": 468, "y": 540, "w": 70, "h": 35}
    bs = FakeCDP(button)

    result = jf.run_jigsaw_challenge(bs, "psid", BOX, allow_drag=True)

    assert result["ok"] is True
    assert result["placed"] is True
    assert result["advanced"] is True
    assert len(result["token"]) > 100
    assert result["gid"] == "gid-1"
    assert len(bs.drags) == 1
    start, end, session = bs.drags[0]
    assert session == "psid"
    assert start[0] == pytest.approx(BOX["x"] + result["plan"]["start"][0], abs=0.1)
    assert end[0] == pytest.approx(BOX["x"] + result["plan"]["end"][0], abs=0.1)

    # The drop registers -> the footer is clicked at its centre.
    assert [e["params"]["type"] for e in bs.events] == [
        "mouseMoved", "mousePressed", "mouseReleased",
    ]
    for event in bs.events:
        params = event["params"]
        assert params["x"] == pytest.approx(BOX["x"] + button["x"])
        assert params["y"] == pytest.approx(BOX["y"] + button["y"])
        # Page-target coordinates, not the challenge iframe's session.
        assert event["sid"] == "psid"


def test_force_piece_selects_requested_piece(jigsaw_env, monkeypatch) -> None:
    monkeypatch.setattr(
        jf, "wait_token", lambda _bs, _sid, _t: ("P1_" + "x" * 200, "gid-2")
    )
    button = {"label": "Verify", "x": 468, "y": 540, "w": 70, "h": 35}
    bs = FakeCDP(button)

    result = jf.run_jigsaw_challenge(
        bs, "psid", BOX, allow_drag=True, force_piece=1
    )

    assert result["ok"] is True
    assert result["plan"]["forced"] is True
    assert result["plan"]["best_index"] == 1
    assert len(bs.drags) == 1


def test_inconclusive_plan_tries_pieces_until_verify(jigsaw_env, monkeypatch) -> None:
    real = jf.solve_jigsaw

    def inconclusive(img):
        plan = real(img)
        plan.confidence = 0.0
        return plan

    labels = iter(["Skip", "Verify"])
    monkeypatch.setattr(jf, "solve_jigsaw", inconclusive)
    monkeypatch.setattr(
        jf,
        "challenge_button",
        lambda *_a, **_k: {
            "label": next(labels), "x": 468, "y": 540, "w": 70, "h": 35
        },
    )
    monkeypatch.setattr(
        jf, "wait_token", lambda _bs, _sid, _t: ("P1_" + "x" * 200, "gid-9")
    )
    bs = FakeCDP(None)

    result = jf.run_jigsaw_challenge(bs, "psid", BOX, allow_drag=True)

    assert result["ok"] is True
    assert result["placed"] is True
    assert result["plan"]["drags"] == [
        {"piece": 0, "footer": "Skip"},
        {"piece": 1, "footer": "Verify"},
    ]
    assert len(bs.drags) == 2


def test_no_click_when_drop_not_registered(jigsaw_env, monkeypatch) -> None:
    called = []
    monkeypatch.setattr(jf, "wait_token", lambda *_a: called.append(1) or ("", ""))
    bs = FakeCDP({"label": "Skip", "x": 468, "y": 540, "w": 70, "h": 35})

    result = jf.run_jigsaw_challenge(bs, "psid", BOX, allow_drag=True)

    assert result["ok"] is False
    assert result["placed"] is False
    assert result["plan"]["footer"] == "Skip"
    assert result["token"] == ""
    assert len(bs.drags) == 1
    assert bs.events == []
    assert called == []


def test_capture_only_does_not_drag(jigsaw_env) -> None:
    bs = FakeCDP({"label": "Skip", "x": 0, "y": 0, "w": 1, "h": 1})

    result = jf.run_jigsaw_challenge(bs, "psid", BOX, allow_drag=False)

    assert result["ok"] is True
    assert result["dragged"] is False
    assert bs.drags == [] and bs.events == []


def test_jigsaw_prompt_variants() -> None:
    # Steam has served both wordings live; the point board must not match.
    assert jf.looks_like_jigsaw(
        "Complete the picture by dragging the correct piece into place"
    )
    assert jf.looks_like_jigsaw(
        "Drag the correct puzzle piece to its matching place to fix the image"
    )
    assert jf.looks_like_jigsaw("Drag the matching puzzle piece into the gap")
    assert not jf.looks_like_jigsaw("Select all images with electric appliances")
    assert not jf.looks_like_jigsaw("")


def test_classify_family() -> None:
    canvas = {"canvases": [{"r": {"x": 0, "y": 0, "w": 500, "h": 470}}]}
    assert jf.classify_family(
        "Complete the picture by dragging the correct piece into place", canvas
    ) == "jigsaw"
    assert jf.classify_family(
        "Complete the picture by dragging the correct piece into place"
    ) == "picture-drag"
    assert jf.classify_family(
        "Select the item that uses electricity to work"
    ) == "point-electric"
    assert jf.classify_family(
        "Select all images with musical instruments that have strings"
    ) == "instrument-strings"
    assert jf.classify_family(
        "Click on the images that appear in the legend"
    ) == "count-grid"
    assert jf.classify_family(
        "Click on all cells where two lines overlap"
    ) == "overlap"
    assert jf.classify_family(
        "Drag the tile where it will line up three matching shapes"
    ) == "match3"
    assert jf.classify_family("Something new entirely") == "unknown"
