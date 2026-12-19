"""Offline solver for hCaptcha's "drag the tile to line up three matching shapes" puzzle.

The challenge renders a sparse match-3 style board (default 4 rows x 5 cols) plus a
spare draggable tile in a tray on the right.  Boards, tokens and the "Move" hint are
painted onto a 1000x940 canvas (500x470 CSS px, 2x backing store); the draggable tile
is drawn as a separate sprite (seen in ``window.__hc_draws``).

The solver is pure OpenCV/numpy.  It detects the grid, the coloured badge tokens,
classifies their white glyphs against plus/star templates, locates the spare tile and
ranks every empty cell by the length of the matching line it would complete.

A CLIP fallback (CPU, lazy, optional) is used only when a glyph does not match the
known templates and a real animal label is needed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

# hCaptcha canvas logical size; drawImage coordinates in __hc_draws use this space.
LOGICAL_W = 500.0
LOGICAL_H = 470.0

# Fallback task-image rectangle (drawImage args for the board texture), logical px.
DEFAULT_TASK_RECT = (10.0, 130.0, 480.0, 330.0)

# Known glyph templates; only these two appear in the reference capture.
_TEMPLATE_SIZE = 64
_TEMPLATES: dict[str, np.ndarray] | None = None
_TPL_CONTOURS: dict[str, np.ndarray] | None = None

_CLIP_CACHE: Any = None  # False => unavailable, tuple => (model, preprocess, tokenizer, texts)

_EMPTY = ""


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class Badge:
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    radius: float
    label: str
    confidence: float
    hue: float
    bgr: tuple[float, float, float]
    icon_frac: float
    icon: np.ndarray | None = field(default=None, repr=False)

    @property
    def cx(self) -> float:
        return self.center[0]

    @property
    def cy(self) -> float:
        return self.center[1]

    def area(self) -> int:
        return int(self.bbox[2] * self.bbox[3])


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_bgr(canvas: np.ndarray) -> np.ndarray:
    if canvas is None or not isinstance(canvas, np.ndarray):
        raise TypeError("canvas_bgr must be a numpy array")
    if canvas.ndim == 2:
        return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    if canvas.shape[2] == 4:
        return cv2.cvtColor(canvas, cv2.COLOR_BGRA2BGR)
    return canvas[:, :, :3]


def _normalise_draws(draws: Any) -> list[dict]:
    if draws is None:
        return []
    if isinstance(draws, dict):
        draws = draws.get("draws") or draws.get("__hc_draws") or []
    out: list[dict] = []
    for d in draws:
        try:
            if isinstance(d, dict):
                args = d.get("args")
                if args is None:
                    args = [d.get("x"), d.get("y"), d.get("w"), d.get("h")]
                args = [float(a) for a in args[:4]]
                w = float(d.get("w") or abs(args[2]) or 1.0)
                h = float(d.get("h") or abs(args[3]) or 1.0)
                src = str(d.get("src") or "")
            elif isinstance(d, (list, tuple)):
                if len(d) < 4:
                    continue
                # [x, y, w, h] or [w, h, src, args] -- best effort
                if isinstance(d[0], (int, float)):
                    args = [float(a) for a in d[:4]]
                    w, h, src = abs(args[2]) or 1.0, abs(args[3]) or 1.0, ""
                else:
                    w, h = float(d[0]), float(d[1])
                    src = str(d[2])
                    args = [float(a) for a in d[3][:4]]
            else:
                continue
            if not all(math.isfinite(a) for a in args):
                continue
            out.append({"w": w, "h": h, "src": src, "args": args})
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Glyph templates (empirically tuned on the reference capture)
# ---------------------------------------------------------------------------


def _norm_icon(mask: np.ndarray, size: int = _TEMPLATE_SIZE) -> np.ndarray | None:
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    crop = (mask[y0 : y1 + 1, x0 : x1 + 1] > 0).astype(np.uint8) * 255
    h, w = crop.shape
    s = max(h, w)
    pad = np.zeros((s, s), np.uint8)
    pad[(s - h) // 2 : (s - h) // 2 + h, (s - w) // 2 : (s - w) // 2 + w] = crop
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)


def _synth_plus(size: int = _TEMPLATE_SIZE) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    a = int(size * 0.12)
    b = int(size * 0.38)
    c = size // 2
    m[c - b : c + b, c - a : c + a] = 255
    m[c - a : c + a, c - b : c + b] = 255
    return m


def _synth_star(size: int = _TEMPLATE_SIZE) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    c = size / 2 - 0.5
    radius = size * 0.47
    inner = radius * 0.45
    pts = []
    for k in range(10):
        ang = -np.pi / 2 + k * np.pi / 5
        r = radius if k % 2 == 0 else inner
        pts.append((c + r * np.cos(ang), c + r * np.sin(ang)))
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
    return m


def _templates() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    global _TEMPLATES, _TPL_CONTOURS
    if _TEMPLATES is None:
        raw = {"plus": _synth_plus(), "star": _synth_star()}
        _TEMPLATES = {k: _norm_icon(v) for k, v in raw.items()}
        _TPL_CONTOURS = {}
        for k, v in raw.items():
            cnts, _ = cv2.findContours((v > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            _TPL_CONTOURS[k] = max(cnts, key=cv2.contourArea)
    assert _TEMPLATES is not None and _TPL_CONTOURS is not None
    return _TEMPLATES, _TPL_CONTOURS


# ---------------------------------------------------------------------------
# Badge / token detection and classification
# ---------------------------------------------------------------------------


def _colored_mask(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    m = ((sat > 80) & (val > 60)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m, hsv


def _extract_icon(bgr: np.ndarray, center: tuple[float, float], radius: float) -> tuple[np.ndarray | None, float]:
    """White glyph mask inside a badge, normalised to 64x64. Returns (icon, area_frac)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    white = ((val > 190) & (sat < 55)).astype(np.uint8)
    h, w = white.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = center
    inside = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (0.96 * radius) ** 2
    white = (white & inside).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    if n < 2:
        return None, 0.0
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == i).astype(np.uint8)
    area = float(stats[i, cv2.CC_STAT_AREA])
    frac = area / max(math.pi * radius * radius, 1.0)
    return _norm_icon(m), frac


def _classify_icon(icon: np.ndarray | None, icon_frac: float) -> tuple[str, float, dict[str, float]]:
    """Classify a normalised white glyph. Returns (label, confidence, scores)."""
    if icon is None or icon_frac < 0.015:
        return "unknown", 0.0, {}
    templates, contours = _templates()
    ncc: dict[str, float] = {}
    iou: dict[str, float] = {}
    cn, _ = cv2.findContours((icon > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cn:
        return "unknown", 0.0, {}
    cnt = max(cn, key=cv2.contourArea)
    for name, tpl in templates.items():
        ncc[name] = float(cv2.matchTemplate(icon, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
        inter = int(np.logical_and(icon > 0, tpl > 0).sum())
        union = int(np.logical_or(icon > 0, tpl > 0).sum())
        iou[name] = inter / union if union else 0.0
        # Hu-moment distance is robust to minor anti-aliasing; kept as debug info.
        try:
            hu = cv2.matchShapes(cnt, contours[name], cv2.CONTOURS_MATCH_I1, 0.0)
        except cv2.error:
            hu = float("nan")
        iou[name + "_hu"] = float(hu)

    plus_ncc, star_ncc = ncc.get("plus", 0.0), ncc.get("star", 0.0)
    if plus_ncc >= 0.80 and plus_ncc > star_ncc + 0.10:
        return "plus", plus_ncc, {**ncc, **iou}
    if star_ncc >= 0.55 and star_ncc > plus_ncc + 0.05:
        return "star", star_ncc, {**ncc, **iou}
    if plus_ncc >= 0.80:
        return "plus", plus_ncc, {**ncc, **iou}
    return "unknown", max(plus_ncc, star_ncc), {**ncc, **iou}


def _badge_from_component(bgr: np.ndarray, x: int, y: int, w: int, h: int, comp_mask: np.ndarray) -> Badge | None:
    cx, cy = x + w / 2.0, y + h / 2.0
    radius = max(w, h) / 2.0
    pad = int(radius * 0.15) + 2
    H, W = bgr.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    crop = bgr[y0:y1, x0:x1]
    icon, frac = _extract_icon(crop, (cx - x0, cy - y0), radius)

    hsv_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv_full[..., 1]
    val = hsv_full[..., 2]
    sel = comp_mask[y : y + h, x : x + w] > 0
    if not sel.any():
        return None
    hues = hsv_full[y : y + h, x : x + w, 0][sel].astype(np.float32) * 2.0
    # circular mean avoids the red/magenta 0/360 wrap splitting the plus badges
    rad = np.deg2rad(hues)
    hue_mean = float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)
    bgr_px = bgr[y : y + h, x : x + w][sel]
    label, conf, _scores = _classify_icon(icon, frac)
    return Badge(
        bbox=(int(x), int(y), int(w), int(h)),
        center=(float(cx), float(cy)),
        radius=float(radius),
        label=label,
        confidence=float(conf),
        hue=hue_mean,
        bgr=tuple(float(v) for v in bgr_px.mean(axis=0)),
        icon_frac=float(frac),
        icon=icon,
    )


def _detect_badges(bgr: np.ndarray, task: tuple[float, float, float, float]) -> list[Badge]:
    """Find colourful badge tokens inside the task image area."""
    H, W = bgr.shape[:2]
    tx0, ty0, tx1, ty1 = task
    mask, _ = _colored_mask(bgr)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    badges: list[Badge] = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        # Plus/star badges are round (~125 px) but animal faces are wide ovals
        # (~118x70), so accept a broader size/aspect range.
        if w < 0.045 * W or w > 0.20 * W or h < 0.040 * H or h > 0.20 * H:
            continue
        if max(w, h) > 2.4 * max(1, min(w, h)):
            continue
        if area < 0.30 * w * h:
            continue
        cx, cy = cents[i]
        if not (tx0 - W * 0.01 <= cx <= tx1 + W * 0.01):
            continue
        if not (ty0 - H * 0.01 <= cy <= ty1 + H * 0.01):
            continue
        badge = _badge_from_component(bgr, x, y, w, h, (lab == i).astype(np.uint8))
        if badge is not None:
            badges.append(badge)
    badges.sort(key=lambda b: b.area(), reverse=True)
    return badges


# ---------------------------------------------------------------------------
# Grid detection
# ---------------------------------------------------------------------------


def _task_rect(shape: tuple[int, int], draws: list[dict]) -> tuple[float, float, float, float]:
    H, W = shape
    if draws:
        def area(d: dict) -> float:
            return abs(d["args"][2] * d["args"][3]) or d["w"] * d["h"]

        bg = max(draws, key=area)
        dx, dy, dw, dh = bg["args"]
        sx, sy = W / LOGICAL_W, H / LOGICAL_H
        rect = (dx * sx, dy * sy, (dx + dw) * sx, (dy + dh) * sy)
        # sanity: must cover a reasonable part of the canvas
        if (rect[2] - rect[0]) > 0.5 * W and (rect[3] - rect[1]) > 0.3 * H:
            return (
                max(0.0, rect[0]),
                max(0.0, rect[1]),
                min(float(W), rect[2]),
                min(float(H), rect[3]),
            )
    sx, sy = W / LOGICAL_W, H / LOGICAL_H
    dx, dy, dw, dh = DEFAULT_TASK_RECT
    return (
        max(0.0, dx * sx),
        max(0.0, dy * sy),
        min(float(W), (dx + dw) * sx),
        min(float(H), (dy + dh) * sy),
    )


def _cluster_1d(values: Sequence[float], tol: float) -> list[float]:
    vals = sorted(float(v) for v in values)
    if not vals:
        return []
    groups: list[list[float]] = [[vals[0]]]
    for v in vals[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.median(g)) for g in groups]


def _detect_grid(
    bgr: np.ndarray,
    task: tuple[float, float, float, float],
    badges: list[Badge],
    rows_hint: int | None,
    cols_hint: int | None,
) -> dict:
    H, W = bgr.shape[:2]
    tx0, ty0, tx1, ty1 = task
    x0, y0 = int(max(0, tx0)), int(max(0, ty0))
    x1, y1 = int(min(W, tx1)), int(min(H, ty1))
    roi = bgr[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    cellness = ((sat < 50) & (val > 200)).astype(np.uint8)
    cellness = cv2.morphologyEx(cellness, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # Scale estimate comes from the badge tokens (all tokens share the badge size).
    if badges:
        badge_w = float(np.median([b.bbox[2] for b in badges]))
        badge_h = float(np.median([b.bbox[3] for b in badges]))
    else:
        badge_w, badge_h = W * 0.128, H * 0.128
    pitch_guess = 1.09 * max(badge_w, badge_h)

    # 1) Largest cell-coloured blob inside the task area => outer grid bbox.
    grid_bbox: tuple[int, int, int, int] | None = None
    n, lab, stats, cents = cv2.connectedComponentsWithStats(cellness, 8)
    best_area = 0
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if w < 0.45 * rw or h < 0.35 * rh:
            continue
        if x <= 1 or y <= 1 or x + w >= rw - 1 or y + h >= rh - 1:
            # component touches the ROI border -> background, not the board frame
            if w > 0.85 * rw or h > 0.85 * rh:
                continue
        if area > best_area:
            best_area = area
            grid_bbox = (x + x0, y + y0, w, h)

    # 2) Cells (empty ones show up as bright rounded rectangles after erosion).
    er = cv2.erode(cellness, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(er, 8)
    cell_boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        cx, cy = x + w / 2 + x0, y + h / 2 + y0
        if not (0.80 * badge_w <= w <= 1.22 * badge_w and 0.80 * badge_h <= h <= 1.22 * badge_h):
            continue
        if abs(w - h) > 0.25 * max(w, h):
            continue
        if area < 0.55 * w * h:
            continue
        if not (tx0 <= cx <= tx1 and ty0 <= cy <= ty1):
            continue
        cell_boxes.append((x + x0, y + y0, w, h))

    if grid_bbox is None:
        # fall back to union of cell boxes (plus half a gap)
        if cell_boxes:
            cx0 = min(b[0] for b in cell_boxes)
            cy0 = min(b[1] for b in cell_boxes)
            cx1 = max(b[0] + b[2] for b in cell_boxes)
            cy1 = max(b[1] + b[3] for b in cell_boxes)
            m = int(0.05 * pitch_guess)
            grid_bbox = (cx0 - m, cy0 - m, (cx1 + m) - (cx0 - m), (cy1 + m) - (cy0 - m))
        else:
            gw, gh = int(0.70 * rw), int(0.83 * rh)
            grid_bbox = (x0 + int(0.03 * rw), y0 + int(0.07 * rh), gw, gh)

    gx, gy, gw, gh = grid_bbox

    # 3) Lattice from evidence centres (empty cell boxes + badges inside the grid).
    evidence_x: list[float] = [b[0] + b[2] / 2 for b in cell_boxes if gx - 2 <= b[0] and b[0] + b[2] <= gx + gw + 2]
    evidence_y: list[float] = [b[1] + b[3] / 2 for b in cell_boxes if gy - 2 <= b[1] and b[1] + b[3] <= gy + gh + 2]
    for b in badges:
        if gx <= b.cx <= gx + gw and gy <= b.cy <= gy + gh:
            evidence_x.append(b.cx)
            evidence_y.append(b.cy)

    tol = 0.42 * pitch_guess
    clusters_x = _cluster_1d(evidence_x, tol)
    clusters_y = _cluster_1d(evidence_y, tol)

    def axis_pitch(clusters: list[float]) -> float:
        if len(clusters) >= 2:
            diffs = [b - a for a, b in zip(clusters, clusters[1:]) if b - a > 0.5 * pitch_guess]
            if diffs:
                return float(np.median(diffs))
        return float(pitch_guess)

    pitch_x = axis_pitch(clusters_x) if clusters_x else pitch_guess
    pitch_y = axis_pitch(clusters_y) if clusters_y else pitch_guess
    n_cols = int(cols_hint) if cols_hint else max(1, int(round(gw / pitch_x)))
    n_rows = int(rows_hint) if rows_hint else max(1, int(round(gh / pitch_y)))

    cell_w = gw / n_cols
    cell_h = gh / n_rows
    centers_x: list[float] = []
    centers_y: list[float] = []
    for i in range(n_cols):
        expect = gx + (i + 0.5) * cell_w
        centers_x.append(_snap(expect, clusters_x, 0.35 * cell_w))
    for i in range(n_rows):
        expect = gy + (i + 0.5) * cell_h
        centers_y.append(_snap(expect, clusters_y, 0.35 * cell_h))

    # refine cell size from snapped centres when available
    if len(centers_x) >= 2:
        cell_w = float(np.median(np.diff(centers_x)))
    if len(centers_y) >= 2:
        cell_h = float(np.median(np.diff(centers_y)))

    return {
        "bbox": (float(gx), float(gy), float(gx + gw), float(gy + gh)),
        "rows": int(n_rows),
        "cols": int(n_cols),
        "cell_w": float(cell_w),
        "cell_h": float(cell_h),
        "centers_x": [float(v) for v in centers_x],
        "centers_y": [float(v) for v in centers_y],
        "grid_rect": (float(gx), float(gy), float(gw), float(gh)),
        "n_cell_boxes": len(cell_boxes),
    }


def _snap(expected: float, clusters: Sequence[float], tol: float) -> float:
    if not clusters:
        return float(expected)
    best = min(clusters, key=lambda c: abs(c - expected))
    return float(best) if abs(best - expected) <= tol else float(expected)


# ---------------------------------------------------------------------------
# Optional CLIP fallback for animal glyphs
# ---------------------------------------------------------------------------


def _get_clip() -> tuple[Any, Any, Any, Any] | None:
    global _CLIP_CACHE
    if _CLIP_CACHE is not None:
        return _CLIP_CACHE if _CLIP_CACHE is not False else None
    try:
        import torch  # type: ignore

        # Use the repo loader: the local weights/clip/*.pt files are TorchScript
        # image-only archives and cannot encode text.
        from steamgen.models.clip_backbone import load_clip

        model, preprocess, tokenizer = load_clip()
        phrases = [
            ("plus", "an icon of a plus sign"),
            ("star", "an icon of a five pointed star"),
            ("frog", "an icon of a frog"),
            ("turtle", "an icon of a turtle"),
            ("fish", "an icon of a fish"),
            ("flower", "an icon of a flower"),
            ("heart", "an icon of a heart"),
            ("leaf", "an icon of a leaf"),
            ("mushroom", "an icon of a mushroom"),
            ("paw", "an icon of an animal paw print"),
        ]
        tokens = tokenizer([p for _, p in phrases])
        with torch.inference_mode():
            text = model.encode_text(tokens)
            text = torch.nn.functional.normalize(text.float(), dim=-1)
        _CLIP_CACHE = (model, preprocess, phrases, text)
    except Exception:
        _CLIP_CACHE = False
    return _CLIP_CACHE if _CLIP_CACHE is not False else None


def _clip_label(crops: list[np.ndarray]) -> list[tuple[str, float]]:
    """Zero-shot labels for ambiguous glyph crops (CPU, only when CV fails)."""
    out: list[tuple[str, float]] = [("animal", 0.0)] * len(crops)
    if not crops:
        return out
    bundle = _get_clip()
    if bundle is None:
        return out
    try:
        import torch  # type: ignore

        model, preprocess, phrases, text = bundle
        from PIL import Image

        batch = torch.stack([preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops])
        with torch.inference_mode():
            img = model.encode_image(batch)
            img = torch.nn.functional.normalize(img.float(), dim=-1)
            sim = (img @ text.T).softmax(dim=-1).max(dim=-1)
            probs = sim.values.cpu().numpy()
            idxs = sim.indices.cpu().numpy()
        for i, (p, idx) in enumerate(zip(probs, idxs)):
            out[i] = (phrases[int(idx)][0], float(p))
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# Board analysis
# ---------------------------------------------------------------------------


def analyze_drag_board(
    canvas_bgr: np.ndarray,
    draws: Any = None,
    *,
    rows: int | None = None,
    cols: int | None = None,
    use_clip: bool = True,
) -> dict:
    """Reconstruct a drag-board challenge from a captured canvas.

    Parameters
    ----------
    canvas_bgr:
        1000x940 (or 500x470) challenge canvas, BGR/BGRA numpy array.
    draws:
        ``window.__hc_draws`` from the hCaptcha telemetry (list of dicts with
        ``w``/``h``/``src``/``args``) or the full dump dict. Optional.
    rows, cols:
        Optional grid overrides (this challenge family is 4x5).

    Returns
    -------
    dict with ``grid``, ``cells`` (row/col/token/canvas centre), ``matrix``,
    ``spare_token``, ``spare_center``, ``suggested_cell``, ``candidates``,
    ``win_rule`` and diagnostic fields.
    """
    bgr = _as_bgr(canvas_bgr)
    H, W = bgr.shape[:2]
    draw_list = _normalise_draws(draws)
    task = _task_rect((H, W), draw_list)
    badges = _detect_badges(bgr, task)
    # This challenge family renders a fixed 4x5 board; animal tokens make the
    # cell-interior detector unreliable, so use the family size unless overridden.
    if rows is None:
        rows = 4
    if cols is None:
        cols = 5
    grid = _detect_grid(bgr, task, badges, rows, cols)
    n_rows, n_cols = grid["rows"], grid["cols"]
    centers_x, centers_y = grid["centers_x"], grid["centers_y"]
    cell_w, cell_h = grid["cell_w"], grid["cell_h"]
    gx0, gy0, gx1, gy1 = grid["bbox"]

    # Board badges: centres inside the grid bbox.
    board_badges: list[Badge] = []
    spare_candidates: list[Badge] = []
    for b in badges:
        if gx0 - 2 <= b.cx <= gx1 + 2 and gy0 - 2 <= b.cy <= gy1 + 2:
            board_badges.append(b)
        else:
            spare_candidates.append(b)

    matrix: list[list[str]] = [[_EMPTY for _ in range(n_cols)] for _ in range(n_rows)]
    cells: list[dict] = []
    assigned: dict[tuple[int, int], Badge] = {}
    for b in board_badges:
        col = int(round((b.cx - centers_x[0]) / max(cell_w, 1e-6)))
        row = int(round((b.cy - centers_y[0]) / max(cell_h, 1e-6)))
        if not (0 <= row < n_rows and 0 <= col < n_cols):
            continue
        # nearest-centre sanity check
        ex, ey = centers_x[col], centers_y[row]
        if abs(b.cx - ex) > 0.48 * cell_w or abs(b.cy - ey) > 0.48 * cell_h:
            continue
        prev = assigned.get((row, col))
        if prev is None or b.confidence > prev.confidence:
            assigned[(row, col)] = b

    # Spare tile: the tray can be right of the grid (plus/star rounds) or left
    # of it (animal rounds).  Prefer a side tray, then any unassigned badge.
    spare: Badge | None = None
    tray_right = [b for b in spare_candidates if b.cx > gx1]
    tray_left = [b for b in spare_candidates if b.cx < gx0]
    if tray_right:
        spare = max(tray_right, key=lambda b: b.cx)
    elif tray_left:
        # closest to the grid edge
        spare = max(tray_left, key=lambda b: b.cx)
    else:
        rest = [b for b in spare_candidates if b.icon_frac > 0.005]
        if rest:
            spare = max(rest, key=lambda b: b.radius * 2)
    if spare is None and draw_list:
        spare = _spare_from_draws(bgr, draw_list, (H, W), grid)
        if spare is not None:
            spare_candidates.append(spare)

    # Loosen unknown/animal labels into visual clusters so matching still works.
    unknowns = [b for b in list(assigned.values()) + ([spare] if spare else []) if b.label == "unknown"]
    if unknowns:
        crops = []
        for b in unknowns:
            x, y, w, h = b.bbox
            crops.append(bgr[max(0, y - 2) : y + h + 2, max(0, x - 2) : x + w + 2])
        clip_labels = _clip_label(crops) if use_clip else [("animal", 0.0)] * len(crops)
        for b, (lbl, conf) in zip(unknowns, clip_labels):
            if lbl != "animal":
                b.label = lbl
                b.confidence = float(conf)
        # Cluster any remaining identical glyphs by icon-mask similarity.
        leftovers = [b for b in unknowns if b.label == "unknown"]
        groups: list[list[Badge]] = []
        for b in leftovers:
            if b.icon is None:
                b.label = "unknown"
                continue
            placed = False
            for grp in groups:
                ref = grp[0].icon
                if ref is None:
                    continue
                ncc = float(cv2.matchTemplate(b.icon, ref, cv2.TM_CCOEFF_NORMED)[0, 0])
                if ncc >= 0.78:
                    grp.append(b)
                    placed = True
                    break
            if not placed:
                groups.append([b])
        for gi, grp in enumerate(groups):
            for b in grp:
                b.label = f"shape_{gi}"

    for row in range(n_rows):
        for col in range(n_cols):
            b = assigned.get((row, col))
            token = b.label if b is not None else None
            if token is not None:
                matrix[row][col] = token
            cells.append(
                {
                    "row": row,
                    "col": col,
                    "cx": float(centers_x[col]),
                    "cy": float(centers_y[row]),
                    "token": token,
                    "confidence": float(b.confidence) if b is not None else 0.0,
                    "hue": float(b.hue) if b is not None else None,
                    "bbox": b.bbox if b is not None else None,
                }
            )

    candidates = _rank_candidates(matrix, spare.label if spare else None, centers_x, centers_y, spare)
    winning = [c for c in candidates if c["is_win"]]
    suggested = winning[0] if winning else None
    suggested_rc = (suggested["row"], suggested["col"]) if suggested else None

    # Optional telemetry-derived spare rectangle (sprite draw position).
    spare_rect = None
    spare_source = "cv"
    if spare is not None:
        spare_rect = [int(spare.cx - spare.radius), int(spare.cy - spare.radius), int(2 * spare.radius), int(2 * spare.radius)]
    if draw_list and spare is not None:
        cand = _spare_draw_near(draw_list, (H, W), spare.center, spare.radius)
        if cand:
            spare_rect = [int(round(cand[0])), int(round(cand[1])), int(round(cand[2])), int(round(cand[3]))]
            spare_source = "draws+cv"

    return {
        "prompt": "Drag the tile where it will line up three matching shapes",
        "win_rule": (
            "Place the spare tile in an empty cell so that it forms a horizontal or "
            "vertical run of at least three identical shapes."
        ),
        "grid": grid,
        "matrix": matrix,
        "cells": cells,
        "spare_token": spare.label if spare else None,
        "spare_confidence": float(spare.confidence) if spare else 0.0,
        "spare_hue": float(spare.hue) if spare else None,
        "spare_center": (float(spare.cx), float(spare.cy)) if spare else None,
        "spare_rect": spare_rect,
        "spare_source": spare_source,
        "n_tokens": sum(1 for row in matrix for v in row if v),
        "n_empty": sum(1 for row in matrix for v in row if not v),
        "candidates": candidates,
        "winning_candidates": winning,
        "suggested_cell": suggested,
        "suggested_rc": suggested_rc,
        "ambiguous": len(winning) > 1,
        "task_rect": task,
        "n_badges": len(badges),
    }


def _spare_draw_near(
    draw_list: list[dict], shape: tuple[int, int], center: tuple[float, float], radius: float
) -> tuple[float, float, float, float] | None:
    H, W = shape
    sx, sy = W / LOGICAL_W, H / LOGICAL_H
    best = None
    best_d = 1e9
    for d in draw_list:
        if d["w"] * d["h"] > 0.05 * LOGICAL_W * LOGICAL_H:
            continue  # background
        dx, dy, dw, dh = d["args"]
        cx, cy = (dx + dw / 2) * sx, (dy + dh / 2) * sy
        dist = math.hypot(cx - center[0], cy - center[1])
        if dist < max(radius, 0.6 * max(dw * sx, dh * sy)) and dist < best_d:
            best_d = dist
            best = (dx * sx, dy * sy, dw * sx, dh * sy)
    return best


def _spare_from_draws(
    bgr: np.ndarray, draw_list: list[dict], shape: tuple[int, int], grid: dict
) -> Badge | None:
    H, W = shape
    sx, sy = W / LOGICAL_W, H / LOGICAL_H
    gx0, gy0, gx1, gy1 = grid["bbox"]
    best: Badge | None = None
    for d in draw_list:
        if d["w"] * d["h"] > 0.05 * LOGICAL_W * LOGICAL_H:
            continue
        dx, dy, dw, dh = d["args"]
        x0, y0 = int(dx * sx), int(dy * sy)
        w, h = int(dw * sx), int(dh * sy)
        cx, cy = x0 + w / 2, y0 + h / 2
        if not (gx0 - 5 <= cx <= gx1 + 5 and gy0 - 5 <= cy <= gy1 + 5):
            x0 = max(0, min(W - 2, x0))
            y0 = max(0, min(H - 2, y0))
            x1, y1 = min(W, x0 + max(2, w)), min(H, y0 + max(2, h))
            crop = bgr[y0:y1, x0:x1]
            c2 = (cx - x0, cy - y0)
            r = max(w, h) / 2
            icon, frac = _extract_icon(crop, c2, r)
            label, conf, _ = _classify_icon(icon, frac)
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            m = (hsv[..., 1] > 80) & (hsv[..., 2] > 60)
            if m.any():
                rad = np.deg2rad(hsv[..., 0][m].astype(np.float32) * 2.0)
                hue_mean = float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)
            else:
                hue_mean = 0.0
            b = Badge(
                bbox=(x0, y0, x1 - x0, y1 - y0),
                center=(cx, cy),
                radius=r,
                label=label,
                confidence=conf,
                hue=hue_mean,
                bgr=(0.0, 0.0, 0.0),
                icon_frac=frac,
                icon=icon,
            )
            if best is None or b.confidence >= best.confidence:
                best = b
    return best


def _rank_candidates(
    matrix: list[list[str]],
    spare_label: str | None,
    centers_x: Sequence[float],
    centers_y: Sequence[float],
    spare: Badge | None,
) -> list[dict]:
    n_rows, n_cols = len(matrix), len(matrix[0]) if matrix else 0
    out: list[dict] = []
    for r in range(n_rows):
        for c in range(n_cols):
            if matrix[r][c]:
                continue
            run_h = _run_len(matrix, r, c, 0, 1, spare_label)
            run_v = _run_len(matrix, r, c, 1, 0, spare_label)
            completed = int(run_h >= 3) + int(run_v >= 3)
            is_win = spare_label is not None and completed > 0
            dist = 1e9
            if spare is not None:
                dist = math.hypot(centers_x[c] - spare.cx, centers_y[r] - spare.cy)
            out.append(
                {
                    "row": r,
                    "col": c,
                    "cx": float(centers_x[c]),
                    "cy": float(centers_y[r]),
                    "run_h": int(run_h),
                    "run_v": int(run_v),
                    "best_run": int(max(run_h, run_v)),
                    "lines_completed": int(completed),
                    "is_win": bool(is_win),
                    "distance_to_spare": float(dist),
                    "score": (int(is_win), int(completed), int(max(run_h, run_v))),
                }
            )
    out.sort(key=lambda d: (d["score"], -d["distance_to_spare"]), reverse=True)
    return out


def _run_len(matrix: list[list[str]], r: int, c: int, dr: int, dc: int, token: str | None) -> int:
    """Length of the identical-token run through (r,c) after hypothetically placing token."""
    if not token:
        return 0
    n_rows, n_cols = len(matrix), len(matrix[0]) if matrix else 0
    total = 1
    for sign in (1, -1):
        rr, cc = r + sign * dr, c + sign * dc
        while 0 <= rr < n_rows and 0 <= cc < n_cols and matrix[rr][cc] == token:
            total += 1
            rr += sign * dr
            cc += sign * dc
    return total


# ---------------------------------------------------------------------------
# Interaction solving
# ---------------------------------------------------------------------------


def _detect_move_handle(bgr: np.ndarray, spare: Badge) -> tuple[tuple[float, float], bool]:
    """Locate the dark 'Move' pill above the tray; fall back to a fixed offset."""
    H, W = bgr.shape[:2]
    r = spare.radius
    x0 = int(max(0, spare.cx - 1.25 * r))
    x1 = int(min(W, spare.cx + 1.25 * r))
    y0 = int(max(0, spare.cy - 1.60 * r))
    # stop right above the badge; the pill often touches the tile outline, which
    # would otherwise merge both dark blobs
    y1 = int(min(H, spare.cy - 0.94 * r))
    fallback = (float(spare.cx), float(spare.cy - 1.26 * r))
    if x1 - x0 < 10 or y1 - y0 < 8:
        return fallback, False
    crop = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    m = (gray < 110).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    best = None
    best_area = 0
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 0.012 * max(1, x1 - x0) * max(1, y1 - y0):
            continue
        if w < 1.5 * h or w < 0.5 * (x1 - x0):
            continue
        if area > best_area:
            best_area = area
            best = (x, y, w, h)
    if best is None:
        return fallback, False
    x, y, w, h = best
    return (float(x + w / 2 + x0), float(y + h / 2 + y0)), True


def solve_drag(canvas_bgr: np.ndarray, draws: Any = None, **kwargs) -> dict:
    """Return the drag action for the captured board.

    Result keys: ``from``/``to`` (canvas pixels in the captured 1000x940 frame),
    ``action`` (``'drag'`` or ``None``), ``path``, ``handle`` and click-based
    alternative sequences for click-to-select implementations.
    """
    info = analyze_drag_board(canvas_bgr, draws, **kwargs)
    bgr = _as_bgr(canvas_bgr)
    spare = None
    if info["spare_center"] is not None:
        spare = Badge(
            bbox=tuple(info["spare_rect"]) if info["spare_rect"] else (0, 0, 1, 1),
            center=info["spare_center"],
            radius=(info["spare_rect"][2] / 2 if info["spare_rect"] else 10.0),
            label=info["spare_token"] or "unknown",
            confidence=info["spare_confidence"],
            hue=info["spare_hue"] or 0.0,
            bgr=(0.0, 0.0, 0.0),
            icon_frac=0.0,
        )
    suggested = info["suggested_cell"]
    result: dict = {
        "action": None,
        "from": info["spare_center"],
        "to": None,
        "path": [],
        "handle": None,
        "handle_detected": False,
        "click_sequence": [],
        "handle_sequence": [],
        "board": info["matrix"],
        "spare_token": info["spare_token"],
        "suggested_cell": suggested,
        "suggested_rc": info["suggested_rc"],
        "candidates": info["candidates"],
        "winning_candidates": info["winning_candidates"],
        "ambiguous": info["ambiguous"],
        "analysis": info,
    }
    if spare is None:
        return result
    handle, found = _detect_move_handle(bgr, spare)
    result["handle"] = (round(handle[0], 1), round(handle[1], 1))
    result["handle_detected"] = found
    if not suggested:
        result["click_sequence"] = [result["from"]]
        result["handle_sequence"] = [result["handle"]]
        return result

    frm = (round(float(spare.cx), 1), round(float(spare.cy), 1))
    to = (round(float(suggested["cx"]), 1), round(float(suggested["cy"]), 1))
    mid = (round((frm[0] + to[0]) / 2, 1), round((frm[1] + to[1]) / 2, 1))
    result.update(
        {
            "action": "drag",
            "from": frm,
            "to": to,
            "path": [frm, mid, to],
            "click_sequence": [frm, to],
            "handle_sequence": [result["handle"], to],
        }
    )
    return result


# ---------------------------------------------------------------------------
# Rendering helper (used by scripts/check_drag.py)
# ---------------------------------------------------------------------------


def annotate_board(canvas_bgr: np.ndarray, analysis: dict, solution: dict | None = None) -> np.ndarray:
    """Draw grid, cell labels, tokens, spare tile and suggested move."""
    out = _as_bgr(canvas_bgr).copy()
    grid = analysis["grid"]
    gx0, gy0, gx1, gy1 = grid["bbox"]
    cell_w, cell_h = grid["cell_w"], grid["cell_h"]
    n_rows, n_cols = grid["rows"], grid["cols"]
    centers_x, centers_y = grid["centers_x"], grid["centers_y"]

    green = (60, 180, 60)
    dark = (30, 30, 30)
    white = (255, 255, 255)
    cv2.rectangle(out, (int(gx0), int(gy0)), (int(gx1), int(gy1)), green, 2)
    for r in range(n_rows + 1):
        y = int(gy0 + r * cell_h)
        cv2.line(out, (int(gx0), y), (int(gx1), y), green, 1)
    for c in range(n_cols + 1):
        x = int(gx0 + c * cell_w)
        cv2.line(out, (x, int(gy0)), (x, int(gy1)), green, 1)

    for cell in analysis["cells"]:
        r, c = cell["row"], cell["col"]
        cx, cy = int(cell["cx"]), int(cell["cy"])
        cv2.putText(out, f"{r},{c}", (cx - 30, cy - int(cell_h * 0.34)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, dark, 1, cv2.LINE_AA)
        if cell["token"]:
            label = str(cell["token"])
            color = (60, 60, 220) if label.startswith("plus") else (0, 150, 255) if label.startswith("star") else (200, 80, 160)
            cv2.putText(out, label, (cx - 26, cy + int(cell_h * 0.33)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    suggested = analysis.get("suggested_cell")
    if suggested:
        x0 = int(centers_x[suggested["col"]] - cell_w / 2) + 3
        y0 = int(centers_y[suggested["row"]] - cell_h / 2) + 3
        x1 = int(centers_x[suggested["col"]] + cell_w / 2) - 3
        y1 = int(centers_y[suggested["row"]] + cell_h / 2) - 3
        cv2.rectangle(out, (x0, y0), (x1, y1), (40, 220, 40), 4)
        cv2.putText(out, "DROP", (x0 + 8, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 220, 40), 2, cv2.LINE_AA)

    if solution and solution.get("action") == "drag":
        frm = tuple(int(round(v)) for v in solution["from"])
        to = tuple(int(round(v)) for v in solution["to"])
        cv2.arrowedLine(out, frm, to, (0, 0, 255), 4, cv2.LINE_AA, tipLength=0.12)
        if solution.get("handle"):
            hx, hy = (int(round(v)) for v in solution["handle"])
            cv2.circle(out, (hx, hy), 8, (255, 120, 0), 2)
            cv2.putText(out, "handle", (hx + 10, hy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1, cv2.LINE_AA)
        cv2.circle(out, frm, 10, (255, 0, 255), 2)

    spare_rect = analysis.get("spare_rect")
    if spare_rect:
        x, y, w, h = spare_rect
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(
            out,
            f"spare: {analysis['spare_token']}",
            (x, min(out.shape[0] - 8, y + h + 26)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    header = f"{n_rows}x{n_cols} | spare={analysis['spare_token']} | suggested={analysis['suggested_rc']}"
    if analysis.get("ambiguous"):
        header += " | AMBIGUOUS"
    cv2.putText(out, header, (24, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, white, 2, cv2.LINE_AA)
    y = 110
    for row in analysis["matrix"]:
        text = " ".join(f"{v:>5}" if v else "    ." for v in row)
        cv2.putText(out, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, white, 1, cv2.LINE_AA)
        y += 28
    return out


# ---------------------------------------------------------------------------
# Capture loading convenience
# ---------------------------------------------------------------------------


def load_capture(directory: str | Path) -> tuple[np.ndarray, list[dict], dict]:
    """Load ``canvas.png``, ``dump.json`` draws and ``meta.json`` from a capture dir."""
    d = Path(directory)
    canvas_path = d / "canvas.png"
    if not canvas_path.exists():
        raise FileNotFoundError(canvas_path)
    canvas = cv2.imread(str(canvas_path), cv2.IMREAD_UNCHANGED)
    if canvas is None:
        raise ValueError(f"could not read {canvas_path}")
    draws: list[dict] = []
    dump_path = d / "dump.json"
    if dump_path.exists():
        try:
            dump = json.loads(dump_path.read_text(encoding="utf8"))
            draws = _normalise_draws(dump.get("draws"))
        except Exception:
            draws = []
    meta = {}
    meta_path = d / "meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf8"))
        except Exception:
            meta = {}
    return canvas, draws, meta
