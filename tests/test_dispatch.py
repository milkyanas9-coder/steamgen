"""Offline tests for challenge family dispatch helpers."""

import base64

import cv2
import numpy as np

from steamgen.agent.dispatch import (
    call_point_solver,
    classify_prompt,
    decode_canvas,
    page_point,
)


def test_classify_prompt_families():
    assert classify_prompt("Select the item related to sports and games") == "icons"
    assert classify_prompt("Select the item related to electricity") == "icons"
    assert classify_prompt("Click on all cells where two lines overlap") == "overlap"
    assert classify_prompt("Please click on the TWO lines that are shorter") == "lines"
    assert (
        classify_prompt("Drag the tile where it will line up three matching shapes") == "drag"
    )
    assert (
        classify_prompt("Please find ALL objects matching the provided number")
        == "countgrid"
    )
    assert classify_prompt("Select ALL animal icons according to the counts shown") == "countgrid"
    assert classify_prompt("") == "icons"


def test_page_point_canvas_scaling():
    box = {"x": 100, "y": 20, "w": 500, "h": 470, "iw": 1000, "ih": 940}
    # canvas (692,632) -> page (100 + 346, 20 + 316)
    x, y = page_point(box, 692, 632)
    assert abs(x - 446) < 0.6
    assert abs(y - 336) < 0.6
    # origin and bottom-right corner
    assert page_point(box, 0, 0) == (100.0, 20.0)
    x2, y2 = page_point(box, 1000, 940)
    assert abs(x2 - 600) < 0.6
    assert abs(y2 - 490) < 0.6


def test_call_point_solver_passes_prompt_only_when_supported():
    img = np.zeros((8, 8, 3), np.uint8)
    seen = {}

    def with_prompt(canvas, prompt=""):
        seen["prompt"] = prompt
        return [(1.0, 2.0)]

    def without_prompt(canvas):
        seen["plain"] = True
        return [(3.0, 4.0)]

    assert call_point_solver(with_prompt, img, "click the car") == [(1.0, 2.0)]
    assert seen["prompt"] == "click the car"
    assert call_point_solver(without_prompt, img, "click the car") == [(3.0, 4.0)]
    assert seen["plain"] is True


def test_decode_canvas_roundtrip():
    img = np.zeros((94, 100, 3), np.uint8)
    img[10:20, 30:40] = (0, 255, 0)
    ok, png = cv2.imencode(".png", img)
    assert ok
    data_url = "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()
    decoded = decode_canvas(data_url)
    assert decoded is not None
    assert decoded.shape == (94, 100, 3)
    assert decode_canvas(None) is None
    assert decode_canvas("garbage") is None
