"""Offline tests for the trusted CDP drag primitive.

No browser or Steam session is opened: ``send`` is recorded by a subclass.
"""

from __future__ import annotations

import math
import random

from steamgen.cdp import CDP, drag_path


class RecordingCDP(CDP):
    def __init__(self) -> None:
        self.sent: list[tuple[str, dict | None, str | None]] = []

    def send(self, method, params=None, timeout=20.0, session_id=None):  # noqa: ANN001
        self.sent.append((method, params, session_id))
        return {}


def _events(rec: RecordingCDP) -> list[dict]:
    return [params for method, params, _ in rec.sent if method == "Input.dispatchMouseEvent"]


def test_drag_path_endpoints_and_bend() -> None:
    rng = random.Random(7)
    path = drag_path((10.0, 20.0), (300.0, 200.0), steps=20, rng=rng)
    assert math.dist(path[0], (10.0, 20.0)) < 5.0
    assert path[-1] == (300.0, 200.0)
    assert len(path) == 20
    # Every intermediate point stays inside a generous corridor around the line.
    for x, y in path[1:-1]:
        assert 0 <= x <= 320
        assert 0 <= y <= 220


def test_drag_path_short_distance() -> None:
    path = drag_path((5.0, 5.0), (5.2, 5.2), rng=random.Random(1))
    assert path == [(5.0, 5.0), (5.2, 5.2)]


def test_drag_emits_trusted_press_move_release() -> None:
    rec = RecordingCDP()
    path = rec.drag(
        (100.0, 120.0),
        (420.0, 300.0),
        steps=16,
        hover=0,
        press=0,
        step_delay=(0, 0),
        session_id="sid-1",
        rng=random.Random(3),
    )

    assert len(path) == 16
    assert all(sid == "sid-1" for _, _, sid in rec.sent)

    events = _events(rec)
    assert events[0]["type"] == "mouseMoved"
    assert events[0]["buttons"] == 0
    assert (events[0]["x"], events[0]["y"]) == (100.0, 120.0)

    pressed = [e for e in events if e["type"] == "mousePressed"]
    assert len(pressed) == 1
    assert pressed[0]["buttons"] == 1
    assert pressed[0]["button"] == "left"
    assert (pressed[0]["x"], pressed[0]["y"]) == (100.0, 120.0)

    held = [
        e
        for e in events
        if e["type"] == "mouseMoved" and e["buttons"] == 1
    ]
    assert len(held) == len(path)
    assert (held[0]["x"], held[0]["y"]) == tuple(path[0])
    assert (held[-1]["x"], held[-1]["y"]) == tuple(path[-1])

    assert events[-1]["type"] == "mouseReleased"
    assert events[-1]["buttons"] == 0
    assert (events[-1]["x"], events[-1]["y"]) == (420.0, 300.0)

    # Press must precede every held move; release must follow them all.
    press_idx = events.index(pressed[0])
    assert all(events.index(e) > press_idx for e in held)
    assert events.index(events[-1]) > events.index(held[-1])


def test_drag_is_deterministic_for_seed() -> None:
    a = RecordingCDP()
    b = RecordingCDP()
    kwargs = dict(steps=12, hover=0, press=0, step_delay=(0, 0), session_id="s")
    pa = a.drag((0.0, 0.0), (200.0, 100.0), rng=random.Random(11), **kwargs)
    pb = b.drag((0.0, 0.0), (200.0, 100.0), rng=random.Random(11), **kwargs)
    assert pa == pb
    assert a.sent == b.sent
