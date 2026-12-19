"""Solver for hCaptcha's "Click on all cells where two lines overlap" puzzle.

The challenge paints an 8x8 lattice of clickable points on a rounded dark board.
Thick pastel horizontal/vertical strokes run between lattice points; the answer is
the set of lattice points where two differently coloured strokes cross.

The key observation is that the top stroke covers the crossing centre, so looking at
the centre pixel is useless.  Instead we sample a small patch 26 px away along each
of the four arms (-x, +x, -y, +y).  A patch that lies on a stroke is almost entirely
vivid, and its dominant hue identifies the stroke colour.  A lattice point is a
crossing when at least two valid arms disagree in hue by >= 22 degrees.

The lattice is hardcoded from the reference capture (1000x940 backing store) and
scaled for smaller canvases.  A cheap, deterministic refinement estimates the
stroke row/column centres and only applies a non-zero offset when it measurably
improves an arm-contrast confidence metric.

Public API
----------
``solve_overlap_grid(canvas_bgr, prompt="") -> list[tuple[float, float]]``
    Absolute canvas coordinates, best first, capped at 6.

``analyze_overlap_grid(canvas_bgr, prompt="", debug_path=None) -> dict``
    Full diagnostic analysis (lattice, per-cell arm hues, scores, chosen points).

``annotate_overlap_grid(canvas_bgr, analysis) -> np.ndarray``
    Green markers for chosen points, red boxes for every overlap candidate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Reference geometry (1000x940 canvas backing store).
CANVAS_W = 1000.0
CANVAS_H = 940.0
ROI_LEFT = 20.0
ROI_TOP = 270.0
ROI_RIGHT = 980.0
ROI_BOTTOM = 910.0

GRID_N = 8
GRID_X0 = 220.5  # ROI coordinates of the first lattice column
GRID_Y0 = 65.5  # ROI coordinates of the first lattice row
GRID_DX = 74.0
GRID_DY = 73.6

ARM_DIST = 26.0  # distance from the lattice point to the arm patch centre
PATCH_RADIUS = 4  # 9x9 patch on the reference canvas
VIVID_S_MIN = 40
VIVID_V_MIN = 140
MIN_VIVID_PIXELS = 8
HUE_BINS = 180  # OpenCV hue range
HUE_SMOOTH_BINS = 7
MIN_HUE_DIFF = 22.0
FOUR_ARM_MIN_HUE_DIFF = 18.0
MAX_POINTS = 6

# Dynamic refinement.
REFINE_RADIUS = 12  # pixels searched around the hardcoded lattice
REFINE_STEP = 2
REFINE_MIN_GAIN = 0.06  # relative gain required before adopting an offset
REFINE_MIN_ROWS = 3

# Arm unit vectors in (dx, dy) order.
_ARM_DIRS: tuple[tuple[str, float, float], ...] = (
    ("L", -1.0, 0.0),
    ("R", 1.0, 0.0),
    ("U", 0.0, -1.0),
    ("D", 0.0, 1.0),
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_bgr(canvas: Any) -> np.ndarray:
    if canvas is None or not isinstance(canvas, np.ndarray):
        raise TypeError("canvas_bgr must be a numpy array")
    if canvas.ndim == 2:
        return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    if canvas.shape[2] == 4:
        return cv2.cvtColor(canvas, cv2.COLOR_BGRA2BGR)
    return canvas[:, :, :3]


def _circular_hue_distance(a: float, b: float) -> float:
    """Distance between two OpenCV hues (0..179), wrapped at 180."""
    d = abs(float(a) - float(b)) % HUE_BINS
    return float(min(d, HUE_BINS - d))


def _hue_mode(hues: np.ndarray, min_count: int = 1) -> int | None:
    """Dominant OpenCV hue of ``hues`` via a 7-bin circular-smoothed histogram."""
    values = np.asarray(hues, dtype=np.int32).ravel()
    values = values[(values >= 0) & (values < HUE_BINS)]
    if values.size < max(1, int(min_count)):
        return None
    hist = np.bincount(values, minlength=HUE_BINS).astype(np.float32)
    pad = HUE_SMOOTH_BINS // 2
    kernel = np.ones(HUE_SMOOTH_BINS, dtype=np.float32) / HUE_SMOOTH_BINS
    smooth = np.convolve(np.concatenate([hist[-pad:], hist, hist[:pad]]), kernel, mode="same")[pad:-pad]
    return int(np.argmax(smooth))


def _arm_hue_from_patch(
    patch_hsv: np.ndarray,
    min_vivid: int = MIN_VIVID_PIXELS,
) -> tuple[int | None, float, int]:
    """Dominant hue and vivid coverage of an arm patch.

    Args:
        patch_hsv: HxWx3 uint8 OpenCV HSV patch.
        min_vivid: minimum number of vivid pixels required to accept the patch.

    Returns:
        ``(hue_mode, coverage, n_vivid)``; hue is ``None`` when the patch is not
        a stroke.
    """
    if patch_hsv.size == 0:
        return None, 0.0, 0
    sat = patch_hsv[..., 1].astype(np.int32)
    val = patch_hsv[..., 2].astype(np.int32)
    vivid = (sat > VIVID_S_MIN) & (val > VIVID_V_MIN)
    n_vivid = int(vivid.sum())
    coverage = float(n_vivid / max(1, vivid.size))
    if n_vivid < min_vivid:
        return None, coverage, n_vivid
    hue = _hue_mode(patch_hsv[..., 0][vivid])
    return hue, coverage, n_vivid


def _max_hue_pair(arms: dict[str, dict[str, Any]]) -> tuple[float, tuple[str, str] | None]:
    """Largest pairwise circular hue distance among valid arms."""
    keys = list(arms)
    best = 0.0
    pair: tuple[str, str] | None = None
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            d = _circular_hue_distance(arms[keys[a]]["hue"], arms[keys[b]]["hue"])
            if d > best:
                best = d
                pair = (keys[a], keys[b])
    return float(best), pair


# ---------------------------------------------------------------------------
# Geometry / arm sampling
# ---------------------------------------------------------------------------


def _scaled_geometry(shape: tuple[int, int]) -> dict[str, Any]:
    """Scale the reference geometry to the actual canvas size."""
    h, w = shape
    sx = float(w) / CANVAS_W
    sy = float(h) / CANVAS_H
    x0 = int(round(ROI_LEFT * sx))
    y0 = int(round(ROI_TOP * sy))
    x1 = int(round(ROI_RIGHT * sx))
    y1 = int(round(ROI_BOTTOM * sy))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 32 or y1 - y0 < 32:
        # Degenerate crop: fall back to the full canvas so the solver still runs.
        x0, y0, x1, y1 = 0, 0, w, h
    scale = float(min(sx, sy))
    radius = max(2, int(round(PATCH_RADIUS * scale)))
    return {
        "roi": (x0, y0, x1, y1),
        "scale": (sx, sy),
        "arm_dx": ARM_DIST * sx,
        "arm_dy": ARM_DIST * sy,
        "patch_radius": radius,
        "min_vivid": max(3, int(round(MIN_VIVID_PIXELS * (2 * radius + 1) ** 2 / 81.0))),
    }


def _base_lattice(geom: dict[str, Any]) -> tuple[list[float], list[float]]:
    sx, sy = geom["scale"]
    x0 = GRID_X0 * sx
    y0 = GRID_Y0 * sy
    xs = [x0 + GRID_DX * sx * i for i in range(GRID_N)]
    ys = [y0 + GRID_DY * sy * j for j in range(GRID_N)]
    return xs, ys


def _sample_arm(
    hsv: np.ndarray,
    x: float,
    y: float,
    ux: float,
    uy: float,
    geom: dict[str, Any],
) -> tuple[int | None, float, int]:
    """Sample the arm patch for a lattice point and return its hue evidence."""
    h, w = hsv.shape[:2]
    px = int(round(x + ux * geom["arm_dx"]))
    py = int(round(y + uy * geom["arm_dy"]))
    r = int(geom["patch_radius"])
    x0, x1 = max(0, px - r), min(w, px + r + 1)
    y0, y1 = max(0, py - r), min(h, py + r + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None, 0.0, 0
    patch = hsv[y0:y1, x0:x1]
    return _arm_hue_from_patch(patch, int(geom["min_vivid"]))


# ---------------------------------------------------------------------------
# Cheap dynamic lattice refinement
# ---------------------------------------------------------------------------


def _axis_stroke_offset(profile: np.ndarray, centers: list[float], radius: int) -> tuple[float, int]:
    """Median offset between expected lattice rows/cols and stroke centroids."""
    offsets: list[float] = []
    for center in centers:
        p = int(round(center))
        lo, hi = max(0, p - radius), min(len(profile), p + radius + 1)
        if hi - lo < 5:
            continue
        seg = profile[lo:hi].astype(np.float64)
        baseline = float(np.percentile(seg, 25))
        weights = np.maximum(seg - baseline, 0.0)
        if weights.sum() <= 1e-6:
            continue
        pos = np.arange(lo, hi, dtype=np.float64)
        centroid = float((pos * weights).sum() / weights.sum())
        offsets.append(centroid - center)
    if not offsets:
        return 0.0, 0
    return float(np.median(offsets)), len(offsets)


def _peak_offset(hsv: np.ndarray, xs: list[float], ys: list[float]) -> tuple[float, float, dict[str, Any]]:
    """Estimate a lattice offset from long horizontal/vertical stroke profiles."""
    sat = hsv[..., 1].astype(np.int32)
    val = hsv[..., 2].astype(np.int32)
    vivid = ((sat > VIVID_S_MIN) & (val > VIVID_V_MIN)).astype(np.uint8)
    h, w = vivid.shape[:2]
    kw = max(9, int(round(35 * w / 960.0)))
    kh = max(9, int(round(35 * h / 640.0)))
    horizontal = cv2.morphologyEx(
        vivid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
    )
    vertical = cv2.morphologyEx(
        vivid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kh))
    )
    row_profile = horizontal.sum(axis=1).astype(np.float64)
    col_profile = vertical.sum(axis=0).astype(np.float64)
    dy, n_rows = _axis_stroke_offset(row_profile, ys, REFINE_RADIUS + 2)
    dx, n_cols = _axis_stroke_offset(col_profile, xs, REFINE_RADIUS + 2)
    if n_rows < REFINE_MIN_ROWS or n_cols < REFINE_MIN_ROWS:
        return 0.0, 0.0, {"n_rows": n_rows, "n_cols": n_cols, "reliable": False}
    return float(np.clip(dx, -REFINE_RADIUS, REFINE_RADIUS)), float(
        np.clip(dy, -REFINE_RADIUS, REFINE_RADIUS)
    ), {"n_rows": n_rows, "n_cols": n_cols, "reliable": True}


def _arm_confidence(
    hsv: np.ndarray,
    xs: list[float],
    ys: list[float],
    geom: dict[str, Any],
) -> float:
    """Fast vectorised stroke-contrast metric used only for lattice refinement.

    Patches are small (5x5) and must be mostly vivid.  The metric rewards cells
    with several strong arms whose dominant hues differ; a misaligned lattice
    loses arms and therefore scores lower.
    """
    cell_x = np.tile(np.asarray(xs, dtype=np.float64), len(ys))
    cell_y = np.repeat(np.asarray(ys, dtype=np.float64), len(xs))
    dirs = np.asarray([(ux, uy) for _n, ux, uy in _ARM_DIRS], dtype=np.float64)
    cx = cell_x[:, None] + dirs[None, :, 0] * geom["arm_dx"]
    cy = cell_y[:, None] + dirs[None, :, 1] * geom["arm_dy"]
    h, w = hsv.shape[:2]
    r = 2
    off = np.arange(-r, r + 1, dtype=np.int32)
    px = np.rint(cx).astype(np.int32)[:, :, None, None] + off[None, None, None, :]
    py = np.rint(cy).astype(np.int32)[:, :, None, None] + off[None, None, :, None]
    np.clip(px, 0, w - 1, out=px)
    np.clip(py, 0, h - 1, out=py)
    hue = hsv[..., 0][py, px].astype(np.float32)
    sat = hsv[..., 1][py, px]
    val = hsv[..., 2][py, px]
    vivid = (sat > VIVID_S_MIN) & (val > VIVID_V_MIN)
    area = float((2 * r + 1) ** 2)
    count = vivid.sum(axis=(-1, -2)).astype(np.float32)
    valid = count >= 0.80 * area
    angles = hue * (np.pi / 90.0)  # OpenCV hue units -> radians
    sin_sum = np.where(vivid, np.sin(angles), 0.0).sum(axis=(-1, -2))
    cos_sum = np.where(vivid, np.cos(angles), 0.0).sum(axis=(-1, -2))
    mean_hue = (np.arctan2(sin_sum, cos_sum) * (90.0 / np.pi)) % HUE_BINS
    best = np.zeros(len(cx), dtype=np.float64)
    n_valid = valid.sum(axis=1)
    for a in range(4):
        for b in range(a + 1, 4):
            d = np.abs(mean_hue[:, a] - mean_hue[:, b])
            d = np.minimum(d, HUE_BINS - d)
            both = valid[:, a] & valid[:, b]
            best = np.maximum(best, np.where(both, d, 0.0))
    contrast = np.where(n_valid >= 2, best, 0.0)
    return float((contrast * n_valid).sum() + 4.0 * float(valid.sum()))


def _refine_lattice(
    hsv: np.ndarray,
    xs: list[float],
    ys: list[float],
    geom: dict[str, Any],
) -> dict[str, Any]:
    """Try the peak-derived offset (and nearby offsets); keep it only on gain."""
    base_metric = _arm_confidence(hsv, xs, ys, geom)
    dx0, dy0, peak_info = _peak_offset(hsv, xs, ys)
    if not peak_info.get("reliable") or (abs(dx0) < 0.5 and abs(dy0) < 0.5):
        return {
            "offset": (0.0, 0.0),
            "base_metric": base_metric,
            "refined_metric": base_metric,
            "refined": False,
            "peak": peak_info,
            "gate": "base",
        }
    best_dx, best_dy = 0, 0
    best_metric = base_metric
    center_x, center_y = int(round(dx0)), int(round(dy0))
    for dy in range(center_y - REFINE_STEP, center_y + REFINE_STEP + 1, 1):
        for dx in range(center_x - REFINE_STEP, center_x + REFINE_STEP + 1, 1):
            if abs(dx) > REFINE_RADIUS or abs(dy) > REFINE_RADIUS:
                continue
            metric = _arm_confidence(hsv, [x + dx for x in xs], [y + dy for y in ys], geom)
            if metric > best_metric:
                best_metric = metric
                best_dx, best_dy = dx, dy
    gain = (best_metric - base_metric) / max(base_metric, 1e-6)
    adopt = (best_dx != 0 or best_dy != 0) and gain >= REFINE_MIN_GAIN
    return {
        "offset": (float(best_dx), float(best_dy)) if adopt else (0.0, 0.0),
        "base_metric": float(base_metric),
        "refined_metric": float(best_metric),
        "candidate_offset": (int(best_dx), int(best_dy)),
        "refined": bool(adopt),
        "peak": peak_info,
        "gate": "gain" if adopt else "base",
    }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _analyse_cells(
    hsv: np.ndarray,
    xs: list[float],
    ys: list[float],
    geom: dict[str, Any],
) -> list[dict[str, Any]]:
    rx0, ry0 = geom["roi"][0], geom["roi"][1]
    cells: list[dict[str, Any]] = []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            arms: dict[str, dict[str, Any]] = {}
            for name, ux, uy in _ARM_DIRS:
                hue, coverage, n_vivid = _sample_arm(hsv, x, y, ux, uy, geom)
                if hue is not None:
                    arms[name] = {
                        "hue": int(hue),
                        "coverage": round(float(coverage), 3),
                        "n_vivid": int(n_vivid),
                    }
            maxdiff, pair = _max_hue_pair(arms)
            n_valid = len(arms)
            four_arm_cross = n_valid == 4 and maxdiff >= FOUR_ARM_MIN_HUE_DIFF
            is_candidate = n_valid >= 2 and (maxdiff >= MIN_HUE_DIFF or four_arm_cross)
            mean_cov = float(np.mean([a["coverage"] for a in arms.values()])) if arms else 0.0
            score = maxdiff + 4.0 * n_valid + 2.0 * mean_cov if is_candidate else 0.0
            cells.append(
                {
                    "i": int(i),
                    "j": int(j),
                    "roi_x": round(float(x), 2),
                    "roi_y": round(float(y), 2),
                    "x": round(float(x + rx0), 2),
                    "y": round(float(y + ry0), 2),
                    "arms": arms,
                    "arm_hues": {k: int(v["hue"]) for k, v in arms.items()},
                    "n_valid": int(n_valid),
                    "maxdiff": round(float(maxdiff), 2),
                    "hue_pair": list(pair) if pair else None,
                    "mean_coverage": round(mean_cov, 3),
                    "is_candidate": bool(is_candidate),
                    "score": round(float(score), 3),
                }
            )
    return cells


def analyze_overlap_grid(
    canvas: np.ndarray,
    prompt: str = "",
    debug_path: Path | None = None,
) -> dict[str, Any]:
    """Analyse an overlap-grid challenge canvas.

    Args:
        canvas: Full canvas BGR (or BGRA) array, typically 1000x940.
        prompt: Challenge prompt (informational).
        debug_path: If given, write the annotated overlay here.

    Returns:
        Analysis dict with scaled lattice geometry, refinement diagnostics,
        all 64 cells (arm hues, maxdiff, score) and the capped chosen points.
    """
    bgr = _as_bgr(canvas)
    geom = _scaled_geometry(bgr.shape[:2])
    x0, y0, x1, y1 = geom["roi"]
    roi = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    base_xs, base_ys = _base_lattice(geom)
    refine = _refine_lattice(hsv, base_xs, base_ys, geom)
    dx, dy = refine["offset"]
    xs = [x + dx for x in base_xs]
    ys = [y + dy for y in base_ys]
    cells = _analyse_cells(hsv, xs, ys, geom)

    candidates = [c for c in cells if c["is_candidate"]]
    candidates.sort(key=lambda c: (-c["score"], c["j"], c["i"]))
    chosen = candidates[:MAX_POINTS]
    points = [(float(c["x"]), float(c["y"])) for c in chosen]

    analysis: dict[str, Any] = {
        "prompt": str(prompt or ""),
        "canvas_size": (int(bgr.shape[1]), int(bgr.shape[0])),
        "roi": (int(x0), int(y0), int(x1), int(y1)),
        "lattice": {
            "n": GRID_N,
            "origin_roi": (float(xs[0]), float(ys[0])),
            "step": (float(GRID_DX * geom["scale"][0]), float(GRID_DY * geom["scale"][1])),
            "offset": (float(dx), float(dy)),
            "refinement": refine,
            "patch_radius": int(geom["patch_radius"]),
            "arm_distance": (float(geom["arm_dx"]), float(geom["arm_dy"])),
        },
        "cells": cells,
        "candidates": candidates,
        "chosen": chosen,
        "points": points,
        "n_candidates": len(candidates),
        "n_chosen": len(chosen),
        "debug_path": str(debug_path) if debug_path is not None else None,
    }
    if debug_path is not None:
        out = annotate_overlap_grid(bgr, analysis)
        path = Path(debug_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), out)
    return analysis


def solve_overlap_grid(canvas: np.ndarray, prompt: str = "") -> list[tuple[float, float]]:
    """Return absolute canvas coordinates of up to six overlap crossings.

    Points are ordered by descending confidence (stroke hue contrast and number
    of supporting arms).  The return values are floats in canvas pixel space.
    """
    analysis = analyze_overlap_grid(canvas, prompt=prompt)
    return [(float(x), float(y)) for x, y in analysis["points"]][:MAX_POINTS]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def annotate_overlap_grid(canvas: np.ndarray, analysis: dict[str, Any]) -> np.ndarray:
    """Draw the lattice, candidate boxes (red) and chosen points (green)."""
    out = _as_bgr(canvas).copy()
    x0, y0, x1, y1 = analysis["roi"]
    cv2.rectangle(out, (int(x0), int(y0)), (int(x1 - 1), int(y1 - 1)), (90, 90, 90), 1)

    lattice = analysis["lattice"]
    xs = [c["x"] for c in analysis["cells"] if c["j"] == 0]
    ys = [c["y"] for c in analysis["cells"] if c["i"] == 0]
    for x in xs:
        cv2.line(out, (int(round(x)), int(y0)), (int(round(x)), int(y1 - 1)), (60, 60, 60), 1)
    for y in ys:
        cv2.line(out, (int(x0), int(round(y))), (int(x1 - 1), int(round(y))), (60, 60, 60), 1)

    chosen_keys = {(c["i"], c["j"]) for c in analysis["chosen"]}
    for cell in analysis["cells"]:
        x, y = int(round(cell["x"])), int(round(cell["y"]))
        if cell["is_candidate"]:
            cv2.rectangle(out, (x - 30, y - 30), (x + 30, y + 30), (0, 0, 255), 2)
            label = f"{cell['i']},{cell['j']} d{cell['maxdiff']:.0f}"
            cv2.putText(
                out, label, (x - 29, y - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA
            )
        cv2.circle(out, (x, y), 3, (200, 200, 200), -1, cv2.LINE_AA)
        if (cell["i"], cell["j"]) in chosen_keys:
            cv2.circle(out, (x, y), 15, (0, 220, 0), 2, cv2.LINE_AA)
            cv2.drawMarker(out, (x, y), (0, 220, 0), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)

    header = (
        f"overlap grid {GRID_N}x{GRID_N} | offset={lattice['offset']} "
        f"| candidates={analysis['n_candidates']} | chosen={analysis['n_chosen']}"
    )
    cv2.putText(out, header, (int(x0), max(24, int(y0) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


__all__ = [
    "analyze_overlap_grid",
    "annotate_overlap_grid",
    "solve_overlap_grid",
]
