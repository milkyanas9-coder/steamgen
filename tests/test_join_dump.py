"""Offline test for the live challenge dump helper (no browser, no Steam)."""

from __future__ import annotations

import base64
import json

import cv2
import numpy as np

import steamgen.steam.join_flow as jf


class FakeCDP:
    def __init__(self, info: dict) -> None:
        self.info = info
        self.clips: list[dict] = []

    def send(self, method, params=None, timeout=20.0, session_id=None):  # noqa: ANN001
        if method == "Target.getTargets":
            return {
                "targetInfos": [
                    {"targetId": "t1", "url": "https://hcaptcha.com/#frame=challenge"},
                    {"targetId": "t2", "url": "https://store.steampowered.com/join"},
                ]
            }
        if method == "Target.attachToTarget":
            return {"sessionId": "csid"}
        if method == "Runtime.evaluate":
            return {"result": {"value": self.info}}
        if method == "Page.captureScreenshot":
            self.clips.append(params["clip"])
            ok, buf = cv2.imencode(".png", np.zeros((2, 2, 3), np.uint8))
            assert ok
            return {"data": base64.b64encode(buf.tobytes()).decode()}
        raise AssertionError(f"unexpected method {method}")


def test_dump_saves_dom_and_large_element_crops(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(jf, "log", lambda *_a, **_k: None)
    info = {
        "url": "https://hcaptcha.com/#frame=challenge",
        "text": "Complete the picture by dragging the correct piece into place",
        "imgs": [
            {
                "tag": "img",
                "aria": None,
                "cls": "",
                "r": {"x": 10, "y": 20, "w": 100, "h": 80},
                "src": "https://imgs.hcaptcha.com/board.jpg",
                "nw": 480,
                "nh": 330,
            },
            {
                "tag": "img",
                "aria": None,
                "cls": "",
                "r": {"x": 0, "y": 0, "w": 10, "h": 10},
                "src": "https://imgs.hcaptcha.com/icon.png",
                "nw": 20,
                "nh": 20,
            },
        ],
        "bgs": [],
        "canvases": [],
    }
    fake = FakeCDP(info)
    box = {"x": 100, "y": 50, "w": 300, "h": 200}

    ok = jf.dump_challenge_visuals(fake, "sid", box, tmp_path)  # type: ignore[arg-type]

    assert ok
    dom = json.loads((tmp_path / "dom.json").read_text(encoding="utf8"))
    assert len(dom) == 1
    saved = dom[0]["saved"]
    assert [entry["kind"] for entry in saved] == ["img"]
    assert saved[0]["path"] == "img_00.png"
    assert (tmp_path / "img_00.png").exists()
    # Standard format "%.1f" in join_flow uses floats for the full frame shot.
    assert fake.clips[0] == {
        "x": 100.0, "y": 50.0, "width": 300.0, "height": 200.0, "scale": 1
    }
    assert (tmp_path / "frame_shot.png").exists()
    # The crop is shifted into page coordinates by the challenge box.
    assert fake.clips[1] == {
        "x": 110, "y": 70, "width": 100, "height": 80, "scale": 1
    }


def test_dump_ignores_non_challenge_targets(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(jf, "log", lambda *_a, **_k: None)

    class EmptyTargets:
        def send(self, method, params=None, timeout=20.0, session_id=None):  # noqa: ANN001
            assert method == "Target.getTargets"
            return {"targetInfos": [{"targetId": "x", "url": "about:blank"}]}

    assert not jf.dump_challenge_visuals(
        EmptyTargets(), "sid", {"x": 0, "y": 0, "w": 100, "h": 100}, tmp_path
    )  # type: ignore[arg-type]
    assert not (tmp_path / "dom.json").exists()
