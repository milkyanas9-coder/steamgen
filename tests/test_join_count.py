"""Fake-CDP tests for the legend/count-grid live path."""

from __future__ import annotations

import numpy as np
import pytest

import steamgen.steam.join_flow as jf

BOX = {"x": 122, "y": 209, "w": 520, "h": 570}
INFO = {
    "text": "Click on the images that appear in the legend",
    "canvases": [
        {"r": {"x": 10, "y": 10, "w": 500, "h": 470}, "w": 1000, "h": 940},
    ],
}


class FakeCDP:
    def send(self, *_a, **_k):  # noqa: ANN001
        return {}


@pytest.fixture()
def count_env(monkeypatch, tmp_path):
    clicks: list[tuple] = []
    labels = iter(["Next", "Verify"])
    monkeypatch.setattr(jf, "OUT", tmp_path)
    monkeypatch.setattr(jf, "log", lambda *_a, **_k: None)
    monkeypatch.setattr(jf, "status", lambda **_k: None)
    monkeypatch.setattr(jf, "attach_challenge2", lambda *_a, **_k: ("csid", INFO, "tid"))
    monkeypatch.setattr(
        jf, "capture_canvas",
        lambda *_a, **_k: np.zeros((940, 1000, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        jf, "click", lambda _bs, _sid, x, y: clicks.append((round(x, 1), round(y, 1)))
    )
    monkeypatch.setattr(jf, "read_token", lambda *_a: ("", "gid"))
    monkeypatch.setattr(
        jf, "wait_token", lambda *_a: ("P1_" + "x" * 200, "gid")
    )
    monkeypatch.setattr(
        jf,
        "challenge_button",
        lambda *_a, **_k: {
            "label": next(labels), "x": 468, "y": 540, "w": 70, "h": 35
        },
    )
    return clicks


def test_count_grid_clicks_points_and_verifies(count_env, monkeypatch) -> None:
    import steamgen.solvers.countgrid as cg

    monkeypatch.setattr(
        cg, "solve_count_grid", lambda _img: [(100.0, 200.0), (300.0, 400.0)]
    )
    result = jf.run_count_challenge(FakeCDP(), "sid", BOX, max_pages=2)

    assert result["ok"] is True
    assert result["pages"] == 2
    # 2 tile clicks on page 1 + 1 Next, 2 tile clicks on page 2 + 1 Verify
    assert len(count_env) == 6
    # canvas backing scale is 2.0: page = box + rect + px/2
    assert count_env[0] == (122 + 10 + 50.0, 209 + 10 + 100.0)
    assert count_env[3] == (122 + 10 + 50.0, 209 + 10 + 100.0)
    assert count_env[2] == (122 + 468, 209 + 540)  # Next
    assert count_env[5] == (122 + 468, 209 + 540)  # Verify


def test_count_grid_no_canvas(count_env, monkeypatch) -> None:
    monkeypatch.setattr(
        jf, "attach_challenge2",
        lambda *_a, **_k: ("csid", {"text": "legend", "canvases": []}, "tid"),
    )
    result = jf.run_count_challenge(FakeCDP(), "sid", BOX)
    assert result["ok"] is False
    assert result["reason"] == "no_canvas"


def test_count_prompt_helpers() -> None:
    assert jf.looks_like_count_grid("Click on the images that appear in the legend")
    assert jf.looks_like_count_grid("Select images according to the counts shown")
    assert not jf.looks_like_count_grid("Select the item that uses electricity")
    assert jf.supported_prompt("Click on the images that appear in the legend")
    assert jf.supported_prompt("Complete the picture by dragging the piece")
    assert jf.supported_prompt("Find all the items powered by electricity")
    assert not jf.supported_prompt("Select all images with musical instruments")


def test_letter_drag_clicks_verify_after_drag(
    count_env, monkeypatch, tmp_path
) -> None:
    import steamgen.solvers.letter_drag as ld

    drags: list[tuple] = []
    box = {"x": 122, "y": 209, "w": 520, "h": 570}
    info = {
        "text": "Drag the letter to the place where it fits",
        "canvases": [
            {"r": {"x": 10, "y": 10, "w": 500, "h": 470}, "w": 1000, "h": 940},
        ],
    }

    class DragCDP:
        def drag(self, start, end, **_k):  # noqa: ANN001
            drags.append((round(start[0], 1), round(start[1], 1),
                          round(end[0], 1), round(end[1], 1)))
            return [(start[0], start[1]), (end[0], end[1])]

    monkeypatch.setattr(jf, "OUT", tmp_path)
    monkeypatch.setattr(jf, "attach_challenge2", lambda *_a, **_k: ("csid", info, "tid"))
    monkeypatch.setattr(
        jf, "capture_canvas",
        lambda *_a, **_k: np.zeros((940, 1000, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        ld, "analyze_letter_drag",
        lambda _img, **_k: {
            "ok": True, "variant": "hatched",
            "start": [200.0, 300.0], "end": [500.0, 600.0],
            "confidence": 0.9,
        },
    )
    monkeypatch.setattr(
        jf, "challenge_button",
        lambda *_a, **_k: {"label": "Verify", "x": 468, "y": 540, "w": 70, "h": 35},
    )
    monkeypatch.setattr(jf, "read_token", lambda *_a: ("", "gid"))
    monkeypatch.setattr(jf, "wait_token", lambda *_a: ("P1_" + "x" * 200, "gid"))

    result = jf.run_letter_drag_challenge(DragCDP(), "sid", box)
    assert result["ok"] is True
    assert result["pages"] == 1
    assert drags == [(232.0, 369.0, 382.0, 519.0)]
    # Verify footer is relative to the challenge box.
    assert count_env[-1] == (122 + 468, 209 + 540)


def test_odd_prompt_helpers() -> None:
    rows = (
        "Click the object that is different from its row",
        "Click the object that breaks the row pattern",
    )
    cols = (
        "Click the object that is different from its column",
        "Click the object that does not fit the column pattern",
    )
    for row in rows:
        assert jf.looks_like_odd(row)
        assert jf.supported_prompt(row)
        assert jf.classify_family(row) == "odd-row"
    for col in cols:
        assert jf.looks_like_odd(col)
        assert jf.supported_prompt(col)
        assert jf.classify_family(col) == "odd-column"
    # Letter-drag is a supported family with its own solver.
    letter = "Drag the letter to the place where it fits"
    assert jf.looks_like_letter_drag(letter)
    assert jf.supported_prompt(letter)
    assert jf.classify_family(letter) == "letter-drag"
    assert not jf.supported_prompt("Drag the letters below to fill in the blank")


def test_canvas_blank_helper() -> None:
    assert jf.canvas_is_blank(None)
    assert jf.canvas_is_blank(np.zeros((940, 1000, 3), dtype=np.uint8))
    board = np.zeros((940, 1000, 3), dtype=np.uint8)
    board[100:400, 100:400] = 200
    assert not jf.canvas_is_blank(board)


def test_odd_row_blank_canvas_returns_challenge_blank(monkeypatch, tmp_path) -> None:
    info = {
        "text": "Click the object that breaks the row pattern",
        "canvases": [
            {"r": {"x": 10, "y": 10, "w": 500, "h": 470}, "w": 1000, "h": 940},
        ],
    }
    monkeypatch.setattr(jf, "OUT", tmp_path)
    monkeypatch.setattr(jf, "log", lambda *_a, **_k: None)
    monkeypatch.setattr(jf, "status", lambda **_k: None)
    monkeypatch.setattr(jf.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(jf, "attach_challenge2", lambda *_a, **_k: ("csid", info, "tid"))
    monkeypatch.setattr(
        jf, "capture_canvas",
        lambda *_a, **_k: np.zeros((940, 1000, 3), dtype=np.uint8),
    )
    result = jf.run_odd_row_challenge(FakeCDP(), "sid", BOX)
    assert result["ok"] is False
    assert result["reason"] == "challenge_blank"
