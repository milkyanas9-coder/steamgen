"""Solver for hCaptcha's "Drag each shape to its matching outline" board.

The challenge canvas (1000x940 backing store) has:

* a colourful left board with several white outline polyiamonds, and
* a grey right tray with a small number (usually two) of filled striped
  shape tiles, each with a "Move" pill.

Each tray shape has exactly one outline with the same silhouette and
orientation (translation only).  The task is to drag every tray shape onto
its matching outline.

Algorithm (pure OpenCV/NumPy, deterministic):

1. White outline strokes are isolated on the left board with a white top-hat
   on the max channel (bright, low-chroma lines).  Each connected outline is
   filled through its outer contour to obtain its silhouette mask.
2. Tray shapes are isolated by chroma (coloured stripes) inside the right
   tray, closed to bridge the white stripes, and filled through the outer
   contour.
3. Every silhouette is normalised by area and centroid to a canonical raster.
   Each piece/outline pair is scored by the best IoU over a small translation
   search (orientation is preserved by the challenge).
4. Pieces are assigned to distinct outlines best-first and the solver fails
   closed if the best match is weak or the runner-up is too close.
5. Start/end drag points are the deepest interior points of each silhouette,
   so the grab and drop always land inside the drawn shape.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROMPT_RE = re.compile(
    r"drag\s+each\s+shape\s+to\s+(?:its|the)\s+matching\s+outline",
    re.IGNORECASE,
)

# Regions of the 1000x940 challenge canvas (fractions of width/height).
# The top ~26% is the prompt bar (black in the canvas backing store); the
# left board ends around 65% width and the tray sits on the right.
_BOARD_X0, _BOARD_Y0, _BOARD_X1, _BOARD_Y1 = 0.028, 0.275, 0.645, 0.965
_TRAY_X0, _TRAY_Y0, _TRAY_X1, _TRAY_Y1 = 0.700, 0.285, 0.960, 0.950

NORM_SIZE = 128
NORM_TARGET = 95.0
MIN_IOU = 0.58
MIN_MARGIN = 0.05


def is_shape_outline_prompt(prompt: str) -> bool:
    """True for "Drag each shape to its matching outline" prompts."""
    return isinstance(prompt, str) and PROMPT_RE.search(prompt) is not None


def _clip_rect(rect: tuple[float, float, float, float], width: int, height: int):
    x0 = max(0, int(round(rect[0] * width)))
    y0 = max(0, int(round(rect[1] * height)))
    x1 = min(width, int(round(rect[2] * width)))
    y1 = min(height, int(round(rect[3] * height)))
    return x0, y0, x1, y1


def _odd(value: float, minimum: int = 3) -> int:
    n = max(minimum, int(round(value)))
    return n if n % 2 == 1 else n + 1


def _fill_silhouette(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 50:
        return None
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, [contour], -1, 1, -1)
    return out


def _interior_point(mask: np.ndarray) -> tuple[float, float]:
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, _, _, loc = cv2.minMaxLoc(dist)
    return float(loc[0]), float(loc[1])


def _normalize(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    area = int(len(xs))
    if area < 50:
        return None
    cx = float(xs.mean())
    cy = float(ys.mean())
    scale = NORM_TARGET / math.sqrt(float(area))
    h, w = mask.shape[:2]
    mat = np.float32(
        [
            [scale, 0.0, NORM_SIZE / 2.0 - scale * cx],
            [0.0, scale, NORM_SIZE / 2.0 - scale * cy],
        ]
    )
    warped = cv2.warpAffine(
        mask.astype(np.float32), mat, (NORM_SIZE, NORM_SIZE),
        flags=cv2.INTER_LINEAR,
    )
    out = (warped > 0.5).astype(np.uint8)
    if int(out.sum()) < 30:
        return None
    return out


def _iou_aligned(a: np.ndarray, b: np.ndarray) -> float:
    best = 0.0
    h, w = a.shape[:2]
    for dx in (-3, 0, 3):
        for dy in (-3, 0, 3):
            if dx == 0 and dy == 0:
                shifted = a
            else:
                mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
                shifted = cv2.warpAffine(
                    a, mat, (w, h), flags=cv2.INTER_NEAREST
                )
            inter = int(np.count_nonzero(shifted & b))
            if inter <= 0:
                continue
            union = int(np.count_nonzero(shifted | b))
            if union:
                best = max(best, inter / float(union))
    return best


def _extract_outlines(image: np.ndarray) -> list[dict[str, Any]]:
    height, width = image.shape[:2]
    b, g, r = [image[..., i].astype(np.int16) for i in range(3)]
    mx = np.maximum(np.maximum(b, g), r).astype(np.uint8)
    mn = np.minimum(np.minimum(b, g), r).astype(np.int16)
    chroma = np.maximum(np.maximum(b, g), r) - mn

    k_tophat = _odd(width * 0.011, 7)
    tophat = cv2.morphologyEx(
        mx, cv2.MORPH_TOPHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_tophat, k_tophat)),
    )
    lines = ((tophat > 22) & (chroma < 70)).astype(np.uint8)

    x0, y0, x1, y1 = _clip_rect(
        (_BOARD_X0, _BOARD_Y0, _BOARD_X1, _BOARD_Y1), width, height
    )
    region = np.zeros_like(lines)
    region[y0:y1, x0:x1] = lines[y0:y1, x0:x1]
    k_close = _odd(width * 0.005, 3)
    closed = cv2.morphologyEx(
        region, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    min_area = max(200, int(0.0006 * width * height))
    outlines: list[dict[str, Any]] = []
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx = int(stats[idx, cv2.CC_STAT_LEFT])
        by = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw < 0.04 * width or bh < 0.03 * height:
            continue
        sil = _fill_silhouette((labels == idx).astype(np.uint8))
        if sil is None:
            continue
        norm = _normalize(sil)
        if norm is None:
            continue
        px, py = _interior_point(sil)
        outlines.append(
            {
                "bbox": [bx, by, bw, bh],
                "mask": sil,
                "norm": norm,
                "point": (px, py),
                "area": int(sil.sum()),
            }
        )
    outlines.sort(key=lambda item: (item["bbox"][1] // 80, item["bbox"][0]))
    return outlines


def _tray_cards(image: np.ndarray) -> np.ndarray:
    """Mask covering the bright grey shape cards inside the right tray.

    The tray background is a darker textured grid, and only the card interior
    (plus the coloured shapes sitting on it) is bright and near-neutral.  The
    largest external contours of that bright area give the card region, which
    lets us ignore stray saturated pixels in the tray's lower background.
    """
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    x0, y0, x1, y1 = _clip_rect(
        (_TRAY_X0, _TRAY_Y0, _TRAY_X1, _TRAY_Y1), width, height
    )
    raw = np.zeros((height, width), np.uint8)
    region = hsv[y0:y1, x0:x1]
    raw[y0:y1, x0:x1] = (
        (region[..., 2] > 155) & (region[..., 1] < 20)
    ).astype(np.uint8)
    k = _odd(width * 0.02, 9)
    closed = cv2.morphologyEx(
        raw, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cards = np.zeros((height, width), np.uint8)
    min_area = 0.01 * width * height
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        cv2.drawContours(cards, [contour], -1, 1, -1)
    return cards


def _extract_pieces(image: np.ndarray) -> list[dict[str, Any]]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    cards = _tray_cards(image)
    # Shapes are tinted/striped tiles on the neutral grey card.  Saturation
    # (rather than max chroma) keeps pale cells of light-green themes together
    # while the brightness floor rejects the dark "Move" badges.
    raw = (
        (hsv[..., 1] > 12)
        & (hsv[..., 2] > 120)
        & (cards > 0)
    ).astype(np.uint8)
    k_close = _odd(width * 0.006, 5)
    closed = cv2.morphologyEx(
        raw, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    min_area = max(400, int(0.0012 * width * height))
    pieces: list[dict[str, Any]] = []
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx = int(stats[idx, cv2.CC_STAT_LEFT])
        by = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw < 0.05 * width or bh < 0.04 * height:
            continue
        sil = _fill_silhouette((labels == idx).astype(np.uint8))
        if sil is None:
            continue
        norm = _normalize(sil)
        if norm is None:
            continue
        px, py = _interior_point(sil)
        pieces.append(
            {
                "bbox": [bx, by, bw, bh],
                "mask": sil,
                "norm": norm,
                "point": (px, py),
                "area": int(sil.sum()),
            }
        )
    pieces.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    return pieces


def _fail_closed(reason: str, detail: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "moves": [], "reason": reason}
    if detail is not None:
        out["detail"] = detail
    return out


def _draw_debug(
    image: np.ndarray,
    debug_path: str | Path,
    pieces: list[dict[str, Any]],
    outlines: list[dict[str, Any]],
    moves: list[dict[str, Any]],
) -> None:
    try:
        vis = image.copy()
        for i, outline in enumerate(outlines):
            x, y, w, h = outline["bbox"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                vis, f"O{i}", (x, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA,
            )
            ox, oy = outline["point"]
            cv2.circle(vis, (int(round(ox)), int(round(oy))), 6, (0, 255, 0), -1)
        for i, piece in enumerate(pieces):
            x, y, w, h = piece["bbox"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 255, 0), 2)
            cv2.putText(
                vis, f"P{i}", (x, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA,
            )
            px, py = piece["point"]
            cv2.circle(vis, (int(round(px)), int(round(py))), 6, (255, 255, 0), -1)
        for move in moves:
            sx, sy = move["start"]
            ex, ey = move["end"]
            cv2.arrowedLine(
                vis, (int(round(sx)), int(round(sy))),
                (int(round(ex)), int(round(ey))), (0, 0, 255), 3,
                cv2.LINE_AA, tipLength=0.08,
            )
        Path(debug_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_path), vis)
    except Exception:  # noqa: BLE001 - debug output must not break solving
        pass


def analyze_shape_outline(
    image_bgr: np.ndarray | None,
    prompt: str = "",
    debug_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return drag moves for one "Drag each shape to its matching outline" board.

    ``moves`` is a list of ``{"start": [x, y], "end": [x, y], "piece": i,
    "outline": j, "iou": score}`` entries in canvas pixel coordinates.
    """
    if prompt and not is_shape_outline_prompt(prompt):
        return _fail_closed("prompt is not a shape-outline drag prompt")
    if image_bgr is None or not isinstance(image_bgr, np.ndarray):
        return _fail_closed("image missing")
    if image_bgr.ndim != 3 or image_bgr.shape[2] < 3:
        return _fail_closed("image is not a BGR colour array")
    if image_bgr.shape[0] < 200 or image_bgr.shape[1] < 200:
        return _fail_closed(
            f"image too small: {image_bgr.shape[1]}x{image_bgr.shape[0]}"
        )
    image = np.ascontiguousarray(image_bgr[..., :3])
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            image = np.clip(image, 0.0, 255.0).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)

    try:
        pieces = _extract_pieces(image)
        outlines = _extract_outlines(image)
    except cv2.error as exc:
        return _fail_closed(f"segmentation error: {exc}")

    if not pieces:
        return _fail_closed("no tray shapes found")
    if not outlines:
        return _fail_closed("no outlines found")
    if len(pieces) > len(outlines):
        return _fail_closed(
            f"more shapes ({len(pieces)}) than outlines ({len(outlines)})"
        )

    scores = np.zeros((len(pieces), len(outlines)), dtype=np.float64)
    for pi, piece in enumerate(pieces):
        for oi, outline in enumerate(outlines):
            scores[pi, oi] = _iou_aligned(piece["norm"], outline["norm"])

    candidates = sorted(
        (
            (float(scores[pi, oi]), pi, oi)
            for pi in range(len(pieces))
            for oi in range(len(outlines))
        ),
        reverse=True,
    )
    assigned_piece: dict[int, int] = {}
    assigned_outline: set[int] = set()
    for score, pi, oi in candidates:
        if pi in assigned_piece or oi in assigned_outline:
            continue
        assigned_piece[pi] = oi
        assigned_outline.add(oi)
        if len(assigned_piece) == len(pieces):
            break

    moves: list[dict[str, Any]] = []
    for pi in range(len(pieces)):
        oi = assigned_piece.get(pi)
        if oi is None:
            return _fail_closed("could not assign every shape to an outline")
        best = float(scores[pi, oi])
        alternatives = [
            float(scores[pi, other])
            for other in range(len(outlines))
            if other != oi
        ]
        runner_up = max(alternatives) if alternatives else 0.0
        margin = best - runner_up
        if best < MIN_IOU:
            return _fail_closed(
                f"shape P{pi} match too weak ({best:.3f} < {MIN_IOU})",
                {"scores": scores.tolist()},
            )
        if margin < MIN_MARGIN:
            return _fail_closed(
                f"shape P{pi} outline match ambiguous (margin {margin:.3f})",
                {"scores": scores.tolist()},
            )
        sx, sy = pieces[pi]["point"]
        ex, ey = outlines[oi]["point"]
        moves.append(
            {
                "start": [round(sx, 2), round(sy, 2)],
                "end": [round(ex, 2), round(ey, 2)],
                "piece": pi,
                "outline": oi,
                "iou": round(best, 3),
                "margin": round(margin, 3),
            }
        )

    if debug_path:
        _draw_debug(image, debug_path, pieces, outlines, moves)

    return {
        "ok": True,
        "moves": moves,
        "reason": "ok",
        "scores": [[round(float(v), 3) for v in row] for row in scores],
        "piece_boxes": [p["bbox"] for p in pieces],
        "outline_boxes": [o["bbox"] for o in outlines],
    }
