"""Solver for hCaptcha's "Drag the letter to the place where it fits" board.

The board is a 500x470 CSS (1000x940 backing) challenge canvas.  A solid
movable letter sits under a dark "+ Move" pill; the background carries several
faint hatched letters.  The piece must be dragged onto the faint letter with
the same shape.

Four live layouts have been observed in the wild, and each is handled
without any paid/remote service:

1. tile/mosaic variant: a coloured preview tile under the Move pill holds a
   solid magenta letter, while the mosaic board carries several glitched
   look-alike letters built from desaturated fill patches and near-black
   neutral fragments.  The piece is extracted by its magenta HSV mask and
   located by multi-scale, multi-rotation normalised cross-correlation on a
   combined low-chroma / low-texture / dark-fragment feature map.
2. striped/hatched board with a Move pill: locate the pill and the solid
   piece below it, find hatched letters via the horizontal/vertical gradient
   ratio, and match the piece against every target glyph by shape (normalised
   mask IoU with a small rotation search).
3. dark-blue board with white letter and white slot: pick the solid/white
   letter component and the dense slot component.
4. striped crosshair variant: hCaptcha marks the start with a blue plus and
   the drop with a red plus; drag between those directly.

Everything is pure OpenCV/NumPy and deterministic; the solver fails closed
(``ok=False`` with a reason) when the layout is not recognised, so the caller
can dump the board and retry instead of guessing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

PILL_RGB = ((38, 45, 56), (42, 49, 59))  # hCaptcha "+ Move" pill colour
GLYPH_TEXTS = tuple(f'the capital letter "{chr(65 + i)}"' for i in range(26))


def looks_like_letter_drag(prompt: str) -> bool:
    low = (prompt or "").strip().lower()
    if "drag" not in low or "letter" not in low:
        return False
    return any(
        hint in low
        for hint in ("where it fits", "fits", "its place", "belongs", "matching place")
    )


def _components(mask: np.ndarray, min_area: int = 1) -> list[dict[str, Any]]:
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    out: list[dict[str, Any]] = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < min_area:
            continue
        out.append(
            {
                "x": x, "y": y, "w": w, "h": h, "area": area,
                "cx": float(centroids[i][0]), "cy": float(centroids[i][1]),
                "label": i,
            }
        )
    return out


def _component_mask(labels: np.ndarray, label: int) -> np.ndarray:
    return labels == label


def _fit_mask(mask: np.ndarray, size: int = 64, pad: int = 7) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros((size, size), np.float32)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    inner = size - 2 * pad
    h, w = crop.shape[:2]
    scale = inner / max(h, w)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), np.float32)
    oy = (size - nh) // 2
    ox = (size - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return (canvas > 0.35).astype(np.float32)


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a > 0, b > 0).sum())
    union = float(np.logical_or(a > 0, b > 0).sum())
    return inter / union if union > 0 else 0.0


def _rotated(mask: np.ndarray, angle: float) -> np.ndarray:
    size = mask.shape[0]
    if abs(angle) < 0.01:
        return mask
    mat = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle, 1.0)
    return cv2.warpAffine(mask, mat, (size, size), flags=cv2.INTER_NEAREST)


def _shape_match(
    piece_mask: np.ndarray, target_mask: np.ndarray
) -> tuple[float, float]:
    """Return (best IoU, best rotation) between two masks."""
    a = _fit_mask(piece_mask)
    b = _fit_mask(target_mask)
    if not a.any() or not b.any():
        return 0.0, 0.0
    best, best_ang = 0.0, 0.0
    for ang in (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0):
        score = _mask_iou(_rotated(a, ang), b)
        if score > best:
            best, best_ang = score, ang
    return best, best_ang


# ---------------------------------------------------------------------------
# Variant 3: coloured crosshair markers (striped/distorted board)
# ---------------------------------------------------------------------------


def _find_crosshair(
    image: np.ndarray, kind: str
) -> tuple[float, float] | None:
    h, w = image.shape[:2]
    scale = w / 500.0
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if kind == "blue":
        # #2196F3: hue ~104 in OpenCV's 0..179 scale
        mask = (hue >= 96) & (hue <= 114) & (sat >= 90) & (val >= 120)
    else:
        # #E53935: red wraps around 0/179
        mask = ((hue <= 7) | (hue >= 172)) & (sat >= 110) & (val >= 110)
    y0, y1 = int(h * 0.04), int(h * 0.96)
    mask[:y0] = False
    mask[y1:] = False
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area < max(8, int(12 * scale * scale)):
            continue
        side = max(bw, bh)
        if side > 48 * scale or min(bw, bh) < 8 * scale:
            continue
        if not (0.55 <= bw / max(1, bh) <= 1.8):
            continue
        comp = labels[y:y + bh, x:x + bw] == i
        # A plus/cross has strong coverage on the centre row and centre column.
        cy, cx = bh // 2, bw // 2
        row_cov = comp[max(0, cy - 1):cy + 2].any(0).mean()
        col_cov = comp[:, max(0, cx - 1):cx + 2].any(1).mean()
        if row_cov < 0.55 or col_cov < 0.55:
            continue
        score = area * row_cov * col_cov
        if best is None or score > best[0]:
            best = (score, float(centroids[i][0]), float(centroids[i][1]))
    return (best[1], best[2]) if best else None


def _solve_crosshair(image: np.ndarray) -> dict[str, Any] | None:
    start = _find_crosshair(image, "blue")
    end = _find_crosshair(image, "red")
    if not start or not end:
        return None
    if np.hypot(start[0] - end[0], start[1] - end[1]) < 20:
        return None
    return {
        "ok": True,
        "variant": "crosshair",
        "start": [round(start[0], 1), round(start[1], 1)],
        "end": [round(end[0], 1), round(end[1], 1)],
        "confidence": 1.0,
        "targets": 0,
    }


# ---------------------------------------------------------------------------
# Variant 2: dark-blue board with white letter + slot
# ---------------------------------------------------------------------------


def _solve_dark_blue(image: np.ndarray) -> dict[str, Any] | None:
    h, w = image.shape[:2]
    scale = w / 520.0
    # Only accept a genuinely dark-blue board.
    small = cv2.resize(image, (max(1, w // 8), max(1, h // 8)))
    med = np.median(small.reshape(-1, 3), axis=0)  # BGR
    if not (med[0] > med[2] + 15 and med[0] > med[1] + 10 and med[0] < 190):
        return None

    y_lo = int(h * 0.16)
    y_hi = int(h * 0.88)
    b, g, r = image[..., 0], image[..., 1], image[..., 2]
    mx = np.maximum(np.maximum(b, g), r)
    mn = np.minimum(np.minimum(b, g), r)
    bright = ((mx > 180) & ((mx.astype(np.int16) - mn.astype(np.int16)) < 50)).astype(np.uint8)
    bright[:y_lo] = 0
    bright[y_hi:] = 0
    k = max(3, int(round(3 * scale)) | 1)
    bright = cv2.morphologyEx(bright * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    comps = _components(bright > 0, max(20, int(60 * scale * scale)))
    if not comps:
        return None

    def density(c: dict[str, Any]) -> float:
        return c["area"] / max(1, c["w"] * c["h"])

    def pick_slot(cs: list[dict[str, Any]]) -> dict[str, Any] | None:
        cand = []
        for c in cs:
            d = density(c)
            blob = (
                d >= 0.7
                and 100 * scale * scale <= c["area"] <= 2500 * scale * scale
                and min(c["w"], c["h"]) >= 5 * scale
                and max(c["w"], c["h"]) <= 90 * scale
            )
            line = (
                d >= 0.55
                and 80 * scale * scale <= c["area"] <= 220 * 40 * scale * scale
                and 3 * scale <= c["h"] <= 16 * scale
                and 40 * scale <= c["w"] <= 220 * scale
                and c["w"] / max(1, c["h"]) >= 4.0
            )
            if blob or line:
                cand.append((d, c))
        if not cand:
            return None
        return max(cand, key=lambda t: t[0])[1]

    slot = pick_slot(comps)
    if slot is None:
        relaxed = ((mx > 150) & ((mx.astype(np.int16) - mn.astype(np.int16)) < 70)).astype(np.uint8)
        relaxed[:y_lo] = 0
        relaxed[y_hi:] = 0
        comps_r = _components(relaxed * 255, max(16, int(40 * scale * scale)))
        slot = pick_slot(comps_r)
    if slot is None:
        return None

    letters = [
        c for c in comps
        if (c["x"], c["y"]) != (slot["x"], slot["y"])
        and 14 * scale <= c["h"] <= 90 * scale
        and c["w"] / max(1, c["h"]) < 2.5
    ]
    if not letters:
        return None
    letter = max(letters, key=lambda c: c["area"])
    # Anchor the drag on the letter's stroke, not a hole in its centroid.
    lx, ly, lw, lh = letter["x"], letter["y"], letter["w"], letter["h"]
    sub = (bright[ly:ly + lh, lx:lx + lw] > 0)
    ys, xs = np.nonzero(sub)
    if len(xs):
        cx = letter["cx"] - lx
        cy = letter["cy"] - ly
        nearest = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        sx, sy = float(lx + xs[nearest]), float(ly + ys[nearest])
    else:
        sx, sy = float(letter["cx"]), float(letter["cy"])
    return {
        "ok": True,
        "variant": "dark-blue",
        "start": [round(sx, 1), round(sy, 1)],
        "end": [round(slot["cx"], 1), round(slot["cy"], 1)],
        "confidence": 1.0,
        "targets": 1,
    }


# ---------------------------------------------------------------------------
# Variant 4: coloured preview tile + glitched letters on a mosaic board
# ---------------------------------------------------------------------------


def _extract_tile_piece(
    image: np.ndarray, pill: dict[str, Any]
) -> dict[str, Any] | None:
    """Extract the solid magenta piece glyph shown in the tile below the pill."""
    h, w = image.shape[:2]
    px = max(0.5, w / 1000.0)
    x0 = max(0, int(pill["x"] - 10 * px))
    x1 = min(w, int(pill["x"] + pill["w"] + 22 * px))
    y0 = min(h - 1, int(pill["y"] + pill["h"] + 2 * px))
    y1 = min(h, int(pill["y"] + pill["h"] + 195 * px))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    crop = image[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (
        (hue >= 154) & (hue <= 170) & (sat > 70) & (val > 50)
    ).astype(np.uint8) * 255
    k = max(1, int(round(3 * px)) | 1)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    min_area = max(400, int(800 * px * px))
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area < min_area:
            continue
        if not (30 * px <= bw <= 190 * px and 30 * px <= bh <= 190 * px):
            continue
        aspect = bw / max(1, bh)
        if not (0.35 <= aspect <= 2.2):
            continue
        if best is None or area > best["area"]:
            best = {
                "area": area, "x": x, "y": y, "w": bw, "h": bh, "label": i,
            }
    if best is None:
        return None
    comp = labels == best["label"]
    ys, xs = np.nonzero(comp)
    if not len(xs):
        return None
    ty, tx = int(ys.min()), int(xs.min())
    piece = comp[ty:ys.max() + 1, tx:xs.max() + 1].astype(np.uint8)
    dist = cv2.distanceTransform(piece, cv2.DIST_L2, 3)
    ay, ax = np.unravel_index(int(np.argmax(dist)), dist.shape)
    abs_x = x0 + tx
    abs_y = y0 + ty
    return {
        "mask": piece,
        "abs_box": [abs_x, abs_y, int(piece.shape[1]), int(piece.shape[0])],
        "start": [float(abs_x + ax), float(abs_y + ay)],
    }


def _mosaic_board_region(
    image: np.ndarray, pills: list[dict[str, Any]]
) -> tuple[tuple[int, int, int, int], tuple[float, float, float, float]]:
    """Return ``((bx0, by0, bx1, by1), (tx0, ty0, tx1, ty1))``."""
    h, w = image.shape[:2]
    px = max(0.5, w / 1000.0)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bright = gray.mean(axis=1) > 35
    best = (0, 0)
    start = None
    for y, flag in enumerate(np.r_[bright, False]):
        if flag and start is None:
            start = y
        elif not flag and start is not None:
            if y - start > best[1] - best[0]:
                best = (start, y)
            start = None
    r0, r1 = best
    if r1 - r0 < 0.35 * h:
        by0, by1 = int(0.29 * h), int(0.96 * h)
    else:
        card_h = r1 - r0
        by0 = r0 + int(round(0.05 * card_h))
        by1 = r1 - int(round(0.03 * card_h))
    bx0, bx1 = int(0.02 * w), int(0.98 * w)
    pill = pills[0]
    cx = pill["x"] + pill["w"] / 2.0
    tx0, tx1 = cx - 0.14 * w, cx + 0.14 * w
    ty0 = pill["y"] - 10 * px
    ty1 = pill["y"] + pill["h"] + 215 * px
    return (bx0, by0, bx1, by1), (tx0, ty0, tx1, ty1)


def _mosaic_feature(
    image: np.ndarray,
    region: tuple[tuple[int, int, int, int], tuple[float, float, float, float]],
) -> np.ndarray:
    """Highlight desaturated, smooth, dark-fragmented glitch glyph areas."""
    h, w = image.shape[:2]
    px = max(0.5, w / 1000.0)
    (bx0, by0, bx1, by1), (tx0, ty0, tx1, ty1) = region
    b, g, r = [image[..., i].astype(np.float32) for i in range(3)]
    mx = np.maximum(np.maximum(b, g), r)
    mn = np.minimum(np.minimum(b, g), r)
    chroma = mx - mn
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = max(3, int(round(15 * px)) | 1)
    mean = cv2.blur(gray, (k, k))
    mean2 = cv2.blur(gray * gray, (k, k))
    sd = np.sqrt(np.clip(mean2 - mean * mean, 0, None))
    f_low = np.clip(38.0 - chroma, 0.0, 38.0) / 38.0
    f_smooth = np.clip(1.0 - sd / 14.0, 0.0, 1.0)
    f_dark = ((mx < 105) & ((mx - mn) < 26)).astype(np.float32)
    feature = f_low * f_smooth + 1.2 * f_dark
    mask = np.zeros((h, w), np.float32)
    mask[max(0, by0):min(h, by1), max(0, bx0):min(w, bx1)] = 1.0
    mask[
        max(0, int(ty0)):min(h, int(ty1)),
        max(0, int(tx0)):min(w, int(tx1)),
    ] = 0.0
    feature = cv2.GaussianBlur(
        feature, (0, 0), max(0.8, 2.0 * px)
    ) * mask
    return feature.astype(np.float32)


def _match_mosaic_glyph(
    feature: np.ndarray,
    piece_mask: np.ndarray,
    region: tuple[tuple[int, int, int, int], tuple[float, float, float, float]],
) -> list[dict[str, Any]]:
    """Multi-scale/rotation NCC peaks of the piece mask on the feature map."""
    h, w = feature.shape
    px = max(0.5, w / 1000.0)
    (bx0, by0, bx1, by1), (tx0, ty0, tx1, ty1) = region
    feature2 = feature * feature
    ii = cv2.integral(feature)
    ii2 = cv2.integral(feature2)
    candidates: list[dict[str, Any]] = []
    for scale in np.arange(0.7, 1.61, 0.1):
        base = cv2.resize(
            piece_mask, None, fx=float(scale), fy=float(scale),
            interpolation=cv2.INTER_AREA,
        )
        base = (base > 0)
        hh, ww = base.shape
        if hh >= h or ww >= w:
            continue
        s1 = ii[hh:, ww:] - ii[:-hh, ww:] - ii[hh:, :-ww] + ii[:-hh, :-ww]
        s2 = ii2[hh:, ww:] - ii2[:-hh, ww:] - ii2[hh:, :-ww] + ii2[:-hh, :-ww]
        var = s2 - s1 * s1 / (ww * hh)
        floor = max(1e-4, 0.00005 * ww * hh)
        ys, xs = np.mgrid[0:h - hh + 1, 0:w - ww + 1]
        cx = xs + ww / 2.0
        cy = ys + hh / 2.0
        valid = (
            (cx >= bx0 + ww * 0.42) & (cx <= bx1 - ww * 0.42)
            & (cy >= by0 + hh * 0.35) & (cy <= by1 - hh * 0.35)
        )
        valid &= ~((cx >= tx0) & (cx <= tx1) & (cy >= ty0) & (cy <= ty1))
        base_f = base.astype(np.float32)
        for rot in (-18, -12, -6, 0, 6, 12, 18):
            if rot == 0:
                rotated = base_f
            else:
                mat = cv2.getRotationMatrix2D((ww / 2, hh / 2), rot, 1.0)
                rotated = cv2.warpAffine(
                    base_f, mat, (ww, hh), flags=cv2.INTER_NEAREST
                )
            if rotated.sum() < 30 * px * px:
                continue
            tmpl = rotated - rotated.mean()
            st2 = float((tmpl * tmpl).sum())
            if st2 < 1.0:
                continue
            resp = cv2.matchTemplate(feature, tmpl, cv2.TM_CCORR)
            score = resp / (
                np.sqrt(st2 * np.maximum(var, floor)) + 1e-3 * st2 + 1e-6
            )
            score = np.where(valid, score, -1.0)
            idx = int(np.argmax(score))
            ty, tx = divmod(idx, score.shape[1])
            val = float(score[ty, tx])
            if val <= 0:
                continue
            candidates.append({
                "score": val,
                "scale": float(scale),
                "rot": rot,
                "x": int(tx),
                "y": int(ty),
                "w": ww,
                "h": hh,
                "rotated": rotated,
                "cx": int(tx + ww // 2),
                "cy": int(ty + hh // 2),
            })
    candidates.sort(key=lambda c: c["score"], reverse=True)
    nms = max(30.0, 0.055 * w)
    peaks: list[dict[str, Any]] = []
    for cand in candidates:
        if all(
            np.hypot(cand["cx"] - p["cx"], cand["cy"] - p["cy"]) > nms
            for p in peaks
        ):
            peaks.append(cand)
        if len(peaks) >= 5:
            break
    return peaks


def _solve_tile_mosaic(
    image: np.ndarray, debug_path: str | Path | None = None
) -> dict[str, Any] | None:
    pills = _find_pills(image)
    if not pills:
        return None
    piece = _extract_tile_piece(image, pills[0])
    if piece is None:
        return None
    region = _mosaic_board_region(image, pills)
    feature = _mosaic_feature(image, region)
    peaks = _match_mosaic_glyph(feature, piece["mask"], region)
    if not peaks:
        return None
    best = peaks[0]
    if best["score"] < 0.35:
        return None
    if len(peaks) > 1 and best["score"] - peaks[1]["score"] < 0.025:
        return None
    # Pick the target drop point inside the glyph mask nearest its centroid
    # (ring-shaped letters would otherwise drop into their hole).
    rotated = best["rotated"]
    ys, xs = np.nonzero(rotated > 0)
    if not len(xs):
        return None
    dist2 = (xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2
    nearest = int(np.argmin(dist2))
    end_x = float(best["x"] + xs[nearest])
    end_y = float(best["y"] + ys[nearest])
    scored = [
        {
            "center": [p["cx"], p["cy"]],
            "score": round(p["score"], 3),
            "scale": round(p["scale"], 2),
            "angle": p["rot"],
            "box": [p["x"], p["y"], p["w"], p["h"]],
        }
        for p in peaks
    ]
    if debug_path:
        try:
            vis = image.copy()
            px0, py0, pw, ph = piece["abs_box"]
            cv2.rectangle(vis, (px0, py0), (px0 + pw, py0 + ph), (255, 0, 0), 2)
            cv2.circle(
                vis, (int(round(piece["start"][0])), int(round(piece["start"][1]))),
                7, (255, 0, 0), 2,
            )
            for i, p in enumerate(peaks):
                colour = (0, 0, 255) if i == 0 else (0, 180, 0)
                cv2.rectangle(
                    vis, (p["x"], p["y"]),
                    (p["x"] + p["w"], p["y"] + p["h"]), colour, 2,
                )
                cv2.putText(
                    vis, f"{i}:{p['score']:.2f}", (p["x"], max(14, p["y"] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA,
                )
            cv2.circle(
                vis, (int(round(end_x)), int(round(end_y))), 7, (0, 0, 255), 2
            )
            Path(debug_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_path), vis)
        except Exception:
            pass
    return {
        "ok": True,
        "variant": "mosaic",
        "start": [round(piece["start"][0], 1), round(piece["start"][1], 1)],
        "end": [round(end_x, 1), round(end_y, 1)],
        "confidence": round(float(best["score"]), 3),
        "targets": len(peaks),
        "scores": scored,
        "pills": [
            {
                "box": [p["x"], p["y"], p["w"], p["h"]],
                "center": [round(p["cx"], 1), round(p["cy"], 1)],
            }
            for p in pills
        ],
        "piece_box": piece["abs_box"],
    }


# ---------------------------------------------------------------------------
# Variant 1: striped/hatched board with "- Move" pill
# ---------------------------------------------------------------------------


def _pill_mask(image: np.ndarray) -> np.ndarray:
    rgb = image[..., ::-1].astype(np.int16)
    hit = np.zeros(image.shape[:2], bool)
    for col in PILL_RGB:
        diff = np.abs(rgb - np.array(col, np.int16)).max(axis=2)
        hit |= diff <= 12
    return hit.astype(np.uint8)


def _find_pills(image: np.ndarray) -> list[dict[str, Any]]:
    h, w = image.shape[:2]
    mask = _pill_mask(image)
    # Close the white "+ Move" label holes inside the pill.
    k = max(3, int(round(w / 500.0 * 7)) | 1)
    closed = cv2.morphologyEx(
        mask * 255, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)),
    )
    comps = _components(closed > 0, max(20, int(w * h * 0.00015)))
    pills = []
    for c in comps:
        bw, bh = c["w"], c["h"]
        if not (0.06 * w <= bw <= 0.26 * w):
            continue
        if not (0.015 * h <= bh <= 0.10 * h):
            continue
        aspect = bw / max(1, bh)
        fill = c["area"] / max(1, bw * bh)
        if 1.4 <= aspect <= 5.5 and fill >= 0.45:
            pills.append(c)
    pills.sort(key=lambda c: c["x"])
    return pills


def _hatch_ratio(image: np.ndarray, r: int) -> np.ndarray:
    a = image.astype(np.float32)
    gx = np.abs(np.diff(a, axis=1)).sum(2)
    gy = np.abs(np.diff(a, axis=0)).sum(2)
    h, w = image.shape[:2]
    gx = cv2.copyMakeBorder(gx, 0, 0, 0, 1, cv2.BORDER_REPLICATE)
    gy = cv2.copyMakeBorder(gy, 0, 1, 0, 0, cv2.BORDER_REPLICATE)
    k = (2 * r + 1, 2 * r + 1)
    bx = cv2.blur(gx, k, borderType=cv2.BORDER_REPLICATE)
    by = cv2.blur(gy, k, borderType=cv2.BORDER_REPLICATE)
    return bx / (by + 1.0)


def _hatched_glyphs(
    image: np.ndarray, pills: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    h, w = image.shape[:2]
    scale = max(0.5, w / 500.0)
    r = max(2, int(round(3 * scale)))
    ratio = _hatch_ratio(image, r)
    # Hatching appears as sparse diagonal strokes.  Close the gaps between
    # strokes so each letter becomes one solid blob before component analysis.
    mask = (ratio > 0.45).astype(np.uint8) * 255
    close_k = max(3, int(round(5 * scale)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k)))
    min_area = max(80, int(120 * scale * scale))
    comps = _components(mask, min_area)
    out = []
    for c in comps:
        mx, my = max(c["w"], c["h"]), min(c["w"], c["h"])
        if not (22 * scale <= mx <= 150 * scale):
            continue
        if my < 14 * scale:
            continue
        if c["w"] / max(1, c["h"]) > 2.8 or c["h"] / max(1, c["w"]) > 4.0:
            continue
        cx, cy = c["cx"], c["cy"]
        blocked = False
        for p in pills:
            if (p["x"] - 18 * scale <= cx <= p["x"] + p["w"] + 18 * scale
                    and p["y"] - 8 * scale <= cy <= p["y"] + p["h"] + 88 * scale):
                blocked = True
                break
        if not blocked:
            out.append(c)
    return out


def _extract_piece(
    image: np.ndarray, pill: dict[str, Any], scale: float
) -> dict[str, Any] | None:
    h, w = image.shape[:2]
    cx = pill["x"] + pill["w"] / 2.0
    x0 = max(0, int(cx - 58 * scale))
    x1 = min(w, int(cx + 58 * scale))
    y0 = min(h - 1, int(pill["y"] + pill["h"] + 1 * scale))
    y1 = min(h, int(pill["y"] + pill["h"] + 112 * scale))
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    crop = image[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    # Horizontal stripes (the hCaptcha backdrop) vary row by row but are
    # constant across each row.  A per-row median removes the backdrop while
    # keeping the solid letter.  Fall back to the border median when the row
    # median produces nothing.
    row_bg = np.median(crop, axis=1)[:, None, :]
    backgrounds = [row_bg]
    edge = np.concatenate(
        [
            crop[: max(1, ch // 16)].reshape(-1, 3),
            crop[-max(1, ch // 16):].reshape(-1, 3),
            crop[:, : max(1, cw // 16)].reshape(-1, 3),
            crop[:, -max(1, cw // 16):].reshape(-1, 3),
        ]
    )
    backgrounds.append(np.median(edge, axis=0)[None, None, :])
    k = max(3, int(round(3 * scale)) | 1)
    open_k = max(1, int(round(1.5 * scale)) | 1)
    best_comp = None
    best_score = -1.0
    for bg in backgrounds:
        diff = np.abs(crop.astype(np.float32) - bg.astype(np.float32)).max(axis=2)
        mask = (diff > 42).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (open_k, open_k)))
        comps = _components(mask, max(40, int(80 * scale * scale)))
        for comp in comps:
            if comp["w"] > 100 * scale or comp["h"] > 100 * scale:
                continue
            if min(comp["w"], comp["h"]) < 12 * scale:
                continue
            # Prefer large, letter-like blobs centred under the Move pill.
            width_penalty = abs(comp["cx"] - cw / 2.0) / max(1.0, cw)
            aspect = max(comp["w"], comp["h"]) / max(1, min(comp["w"], comp["h"]))
            score = comp["area"] * (1.0 - 0.3 * width_penalty) / max(1.0, aspect)
            if score > best_score:
                best_score = score
                best_comp = comp
                best_comp_mask = (mask > 0)[
                    comp["y"]:comp["y"] + comp["h"], comp["x"]:comp["x"] + comp["w"]
                ].copy()
    if best_comp is None:
        return None
    comp = dict(best_comp)
    comp["abs_x"] = comp["x"] + x0
    comp["abs_y"] = comp["y"] + y0
    # The centroid of a ring-shaped letter (O, D, A) falls in its hole, so
    # pick the thickest-stroke pixel as the drag-start anchor instead.
    dist = cv2.distanceTransform(
        (best_comp_mask > 0).astype(np.uint8), cv2.DIST_L2, 3
    )
    ay, ax = np.unravel_index(int(np.argmax(dist)), dist.shape)
    comp["abs_cx"] = float(x0 + comp["x"] + ax)
    comp["abs_cy"] = float(y0 + comp["y"] + ay)
    comp["crop_mask"] = best_comp_mask
    return comp


def _solve_hatched(image: np.ndarray, debug_path: str | Path | None = None) -> dict[str, Any] | None:
    h, w = image.shape[:2]
    scale = w / 500.0
    pills = _find_pills(image)
    if not pills:
        return None
    piece = _extract_piece(image, pills[0], scale)
    if piece is None:
        return None
    glyphs = _hatched_glyphs(image, pills)
    if not glyphs:
        return None
    scale = max(0.5, w / 500.0)
    r = max(2, int(round(3 * scale)))
    ratio = _hatch_ratio(image, r)
    glyph_mask = (ratio > 0.45).astype(np.uint8) * 255
    close_k = max(3, int(round(5 * scale)) | 1)
    glyph_mask = cv2.morphologyEx(
        glyph_mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k)),
    )
    best = None
    scored = []
    for g in glyphs:
        x, y, gw, gh = g["x"], g["y"], g["w"], g["h"]
        sub = (glyph_mask[y:y + gh, x:x + gw] > 0).astype(np.uint8)
        score, ang = _shape_match(piece["crop_mask"], sub)
        scored.append({
            "box": [x, y, gw, gh],
            "center": [round(g["cx"], 1), round(g["cy"], 1)],
            "score": round(score, 3),
            "angle": ang,
        })
        if best is None or score > best[0]:
            best = (score, g)
    if best is None:
        return None
    score, target = best
    if debug_path:
        try:
            vis = image.copy()
            cv2.rectangle(
                vis,
                (int(piece["abs_x"]), int(piece["abs_y"])),
                (int(piece["abs_x"] + piece["w"]), int(piece["abs_y"] + piece["h"])),
                (255, 0, 0), 2,
            )
            cv2.circle(
                vis,
                (int(piece["abs_cx"]), int(piece["abs_cy"])),
                7, (255, 0, 0), 2,
            )
            for i, s in enumerate(scored):
                x, y, gw, gh = s["box"]
                colour = (0, 0, 255) if s["center"] == [round(target["cx"], 1), round(target["cy"], 1)] else (0, 180, 0)
                cv2.rectangle(vis, (x, y), (x + gw, y + gh), colour, 2)
                cv2.putText(
                    vis, f"{i}:{s['score']:.2f}", (x, max(14, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA,
                )
            for p in pills:
                cv2.rectangle(vis, (p["x"], p["y"]), (p["x"] + p["w"], p["y"] + p["h"]), (0, 255, 255), 2)
            Path(debug_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_path), vis)
        except Exception:
            pass
    return {
        "ok": True,
        "variant": "hatched",
        "start": [round(piece["abs_cx"], 1), round(piece["abs_cy"], 1)],
        "end": [round(target["cx"], 1), round(target["cy"], 1)],
        "confidence": round(float(score), 3),
        "targets": len(glyphs),
        "scores": scored,
        "pills": [{"box": [p["x"], p["y"], p["w"], p["h"]], "center": [round(p["cx"], 1), round(p["cy"], 1)]} for p in pills],
        "piece_box": [int(piece["abs_x"]), int(piece["abs_y"]), int(piece["w"]), int(piece["h"])],
    }


def analyze_letter_drag(
    image_bgr: np.ndarray | None,
    *,
    debug_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return ``{"ok", "start", "end", ...}`` in canvas pixels, fail closed."""
    if image_bgr is None or not isinstance(image_bgr, np.ndarray):
        return {"ok": False, "reason": "image missing"}
    if image_bgr.ndim != 3 or image_bgr.shape[2] < 3:
        return {"ok": False, "reason": "image is not a BGR colour array"}
    if image_bgr.shape[0] < 200 or image_bgr.shape[1] < 200:
        return {"ok": False, "reason": f"image too small: {image_bgr.shape[1]}x{image_bgr.shape[0]}"}
    image = np.ascontiguousarray(image_bgr[..., :3])
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    for solver in (_solve_crosshair, _solve_tile_mosaic, _solve_hatched, _solve_dark_blue):
        try:
            if solver in (_solve_tile_mosaic, _solve_hatched):
                result = solver(image, debug_path=debug_path)
            else:
                result = solver(image)
        except Exception as exc:  # noqa: BLE001 - fail closed
            result = {"ok": False, "reason": f"{solver.__name__} error: {exc!r}"}
        if result and result.get("ok"):
            h, w = image.shape[:2]
            sx, sy = result["start"]
            ex, ey = result["end"]
            if not (0 <= sx < w and 0 <= sy < h and 0 <= ex < w and 0 <= ey < h):
                return {"ok": False, "reason": "drag point outside canvas"}
            if np.hypot(sx - ex, sy - ey) < 8:
                return {"ok": False, "reason": "drag points coincide"}
            return result
    return {"ok": False, "reason": "letter board layout not recognised"}
