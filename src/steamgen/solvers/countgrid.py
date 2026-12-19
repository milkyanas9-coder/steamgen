"""Solver for hCaptcha count-grid challenges.

This family draws a legend strip above a photo grid.  The legend shows pairs
such as ``1x [red panda]`` and ``1x [tiger]``; the grid contains several copies
of many animals.  The task is to click every tile whose icon appears in the
legend.  The counts match the number of copies in the grid, so selecting every
tile whose artwork matches a legend icon is sufficient.

Pipeline
--------
1. Detect grid tiles as bright rounded squares in the lower part of the canvas.
2. Detect legend icons as saturated blobs in the strip above the first tile row.
3. Embed legend icons and tile interiors with the shared CLIP backbone.
4. Select tiles whose cosine similarity to any legend icon is close to that
   icon's best match; click the tile centres.

``solve_count_grid(canvas_bgr) -> list[tuple[float, float]]`` returns absolute
canvas coordinates.  ``analyze_count_grid`` exposes the intermediate boxes for
debugging.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from steamgen.solvers.icons import _encode_patches, clip_available

MIN_TILE_AREA = 6000
MAX_TILE_AREA = 60000
MIN_TILE_SIDE = 70
MAX_TILE_SIDE = 220
MIN_LEGEND_AREA = 2000
MAX_LEGEND_AREA = 20000
LEGEND_SATURATION = 80
LEGEND_VALUE = 80
PILL_MIN_AREA = 4000
PILL_MAX_AREA = 15000
PILL_MIN_WIDTH = 70
PILL_MAX_WIDTH = 140
PILL_MIN_HEIGHT = 50
PILL_MAX_HEIGHT = 90
ICON_MIN_AREA = 1500
ICON_MIN_SIDE = 35
TILE_SHRINK = 0.10
MIN_MATCH_SIM = 0.70
MATCH_MARGIN = 0.06
MAX_CLICKS = 5
DEDUPE_IOU = 0.5


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = float(ix * iy)
    union = float(aw * ah + bw * bh) - inter
    return inter / union if union > 0 else 0.0


def _dedupe(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    kept: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda b: -b[2] * b[3]):
        if all(_iou(box, other) <= DEDUPE_IOU for other in kept):
            kept.append(box)
    return kept


def detect_grid_tiles(canvas: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bright rounded-square tiles in the grid region, top-left origin."""
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    h, _w = gray.shape
    mask = (gray > 120).astype(np.uint8) * 255
    contours, _hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if y < h * 0.40:
            continue
        if not (MIN_TILE_AREA <= bw * bh <= MAX_TILE_AREA):
            continue
        if not (0.7 <= bw / max(bh, 1) <= 1.4):
            continue
        if not (MIN_TILE_SIDE <= bw <= MAX_TILE_SIDE and MIN_TILE_SIDE <= bh <= MAX_TILE_SIDE):
            continue
        boxes.append((x, y, bw, bh))
    boxes = _dedupe(boxes)
    if not boxes:
        return []
    # Bright artwork inside a tile can register as its own contour.  A real
    # grid has uniform tile sizes, so drop boxes far from the median side.
    med_w = float(np.median([b[2] for b in boxes]))
    med_h = float(np.median([b[3] for b in boxes]))
    boxes = [
        b
        for b in boxes
        if 0.72 <= b[2] / med_w <= 1.35 and 0.72 <= b[3] / med_h <= 1.35
    ]
    return sorted(boxes, key=lambda b: (round(b[1] / 25), b[0]))


def _legend_pills(strip: np.ndarray, y0: int) -> list[tuple[int, int, int, int]]:
    """Black "1x" pills that precede every legend icon."""
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    mask = (gray < 90).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _hier = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pills: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if not (PILL_MIN_AREA <= bw * bh <= PILL_MAX_AREA):
            continue
        if not (
            PILL_MIN_WIDTH <= bw <= PILL_MAX_WIDTH
            and PILL_MIN_HEIGHT <= bh <= PILL_MAX_HEIGHT
        ):
            continue
        if not (1.1 <= bw / max(bh, 1) <= 2.2):
            continue
        pills.append((x, y + y0, bw, bh))
    return sorted(pills, key=lambda b: b[0])


def _icon_after_pill(
    strip: np.ndarray, y0: int, pill: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    """Blob to the right of a pill, robust to mostly-white artwork."""
    px, py, pw, ph = pill
    top = py - y0
    x0 = px + pw + 2
    x1 = min(strip.shape[1], px + pw + 150)
    yy0 = max(0, top - 30)
    yy1 = min(strip.shape[0], top + ph + 30)
    window = strip[yy0:yy1, x0:x1]
    if window.size == 0:
        return None
    gray = cv2.cvtColor(window, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(window, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 1] > 50) | (gray > 235) | (gray < 100)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _hier = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[int, int, int, int, int] | None = None
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw * bh < ICON_MIN_AREA or bw < ICON_MIN_SIDE or bh < 45:
            continue
        if not (0.55 <= bw / max(bh, 1) <= 2.0):
            continue
        if best is None or bw * bh > best[4]:
            best = (x, y, bw, bh, bw * bh)
    if best is None:
        return None
    x, y, bw, bh, _score = best
    return (x0 + x, yy0 + y + y0, bw, bh)


def detect_legend_icons(
    canvas: np.ndarray, grid_top: int
) -> list[tuple[int, int, int, int]]:
    """Icon blobs in the legend strip above the grid.

    The black "1x" pills anchor each target, including white artwork (chicken)
    that a saturation-only filter would miss.
    """
    h, _w = canvas.shape[:2]
    y0 = max(0, int(round(h * 0.24)))
    y1 = max(y0 + 40, grid_top - 20)
    if y1 - y0 < 40:
        return []
    strip = canvas[y0:y1]
    icons = []
    for pill in _legend_pills(strip, y0):
        icon = _icon_after_pill(strip, y0, pill)
        if icon is not None:
            icons.append(icon)
    if icons:
        return sorted(_dedupe(icons), key=lambda b: b[0])
    # Fallback for older layouts without visible "1x" pills.
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 1] > LEGEND_SATURATION) & (hsv[:, :, 2] > LEGEND_VALUE)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _hier = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = bw * bh
        if not (MIN_LEGEND_AREA <= area <= MAX_LEGEND_AREA):
            continue
        if not (0.5 <= bw / max(bh, 1) <= 2.0):
            continue
        if bh < 40:
            continue
        boxes.append((x, y + y0, bw, bh))
    return sorted(_dedupe(boxes), key=lambda b: b[0])


def _tile_crop(canvas: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, bw, bh = box
    pad = max(6, int(round(min(bw, bh) * TILE_SHRINK)))
    return canvas[y + pad : y + bh - pad, x + pad : x + bw - pad]


def _legend_crop(canvas: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, bw, bh = box
    pad = 2
    return canvas[y + pad : y + bh - pad, x + pad : x + bw - pad]


def analyze_count_grid(canvas: np.ndarray, debug_path: str | Path | None = None) -> dict[str, Any]:
    """Detect the legend/grid and return boxes, similarities and click points."""
    result: dict[str, Any] = {
        "tiles": [],
        "legend": [],
        "matches": [],
        "points": [],
        "error": "",
    }
    if canvas is None or not isinstance(canvas, np.ndarray):
        result["error"] = "canvas must be a numpy array"
        return result

    tiles = detect_grid_tiles(canvas)
    result["tiles"] = tiles
    if not tiles:
        result["error"] = "no grid tiles detected"
        return result

    grid_top = min(box[1] for box in tiles)
    legend = detect_legend_icons(canvas, grid_top)
    result["legend"] = legend
    if not legend:
        result["error"] = "no legend icons detected"
        return result
    if not clip_available():
        result["error"] = "CLIP unavailable"
        return result

    legend_patches = [_legend_crop(canvas, box) for box in legend]
    tile_patches = [_tile_crop(canvas, box) for box in tiles]
    try:
        feats = _encode_patches(legend_patches + tile_patches)
    except Exception as exc:  # pragma: no cover - environment dependent
        result["error"] = f"CLIP encoding failed: {exc!r}"
        return result
    sim = (feats[: len(legend_patches)] @ feats[len(legend_patches) :].T).cpu().numpy()

    chosen: set[int] = set()
    matches: list[dict[str, Any]] = []
    for legend_idx in range(len(legend)):
        row = sim[legend_idx]
        best_idx = int(row.argmax())
        best = float(row[best_idx])
        selected: list[int] = []
        if best >= MIN_MATCH_SIM:
            cutoff = max(MIN_MATCH_SIM, best - MATCH_MARGIN)
            selected = [int(i) for i in np.nonzero(row >= cutoff)[0]]
        for tile_idx in selected:
            chosen.add(tile_idx)
        matches.append(
            {
                "legend_index": legend_idx,
                "best_tile": best_idx,
                "best_sim": round(best, 4),
                "selected": selected,
            }
        )
    result["matches"] = matches

    points: list[tuple[float, float]] = []
    # Highest-confidence tiles first when the cap trims a large selection.
    scores = {
        tile_idx: max(float(sim[i, tile_idx]) for i in range(len(legend))) for tile_idx in chosen
    }
    for tile_idx in sorted(chosen, key=lambda i: -scores[i])[:MAX_CLICKS]:
        x, y, bw, bh = tiles[tile_idx]
        points.append((float(x + bw / 2), float(y + bh / 2)))
    result["points"] = points

    if debug_path is not None:
        overlay = canvas.copy()
        for i, (x, y, bw, bh) in enumerate(tiles):
            color = (0, 255, 0) if i in chosen else (160, 160, 160)
            cv2.rectangle(overlay, (x, y), (x + bw, y + bh), color, 2)
        for x, y, bw, bh in legend:
            cv2.rectangle(overlay, (x, y), (x + bw, y + bh), (255, 0, 255), 2)
        for px, py in points:
            cv2.circle(overlay, (int(px), int(py)), 9, (0, 0, 255), -1)
        path = Path(debug_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), overlay)

    return result


def solve_count_grid(canvas: np.ndarray, prompt: str = "") -> list[tuple[float, float]]:
    """Return click points for every tile whose icon appears in the legend."""
    del prompt  # the targets are drawn in the canvas, not named in the prompt
    return analyze_count_grid(canvas)["points"]
