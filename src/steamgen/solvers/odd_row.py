"""Solver for the Riot "Click the object that is different from its row" board.

The challenge is a single 1000x940 canvas holding a perspective 4x4 grid of
voxel-style objects.  Exactly one row contains the odd object (three identical
objects and one different object); the other three rows are uniform sets of
four identical objects.  Only *one* object in the whole board is clicked.

Algorithm (pure OpenCV/NumPy, CPU-only, deterministic):

1. Detect the five vertical and five horizontal grid lines, intersect them to
   get the 5x5 grid corner lattice, and warp the board to an 800x800 square so
   every cell is 200x200.  Missing/implausible grids fail closed.
2. Describe every cell with local luminance structure: a high-pass map
   (``L - GaussianBlur(L, 6)``) and a gradient-magnitude map.  Under the
   plaid/contour backgrounds these track the opaque objects and their dark
   voxel outlines rather than the low-contrast backdrop.
3. For every pair of cells, align cell B to cell A over scale/rotation/
   translation using masked normalised cross-correlation (coarse-to-fine),
   then average the aligned high-pass and gradient NCC into a similarity
   matrix.
4. Normalise each pair by the strongest similarity that column pair attains
   in any row, so a row's shared background pattern cannot dominate.
5. Score every cell by (a) global uniqueness, its best normalised similarity
   to any other cell (lower = more unique) and (b) leave-one-out row oddity:
   how much the other three cells in its row agree with each other minus how
   much the cell agrees with its best in-row peer.  Both must agree on the
   same cell with clear margins, otherwise the solver fails closed.
6. Convert the chosen cell's edge-energy centroid to original canvas
   coordinates through the inverse homography.  That point lands on the odd
   object and is the single click target.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROMPT_RE = re.compile(
    r"\bdifferent\b[^.]{0,60}\b(row|column)\b"
    r"|\b(?:break(?:s|ing)?|fit(?:s|ting)?|does\s+not\s+fit|doesn't\s+fit)\b"
    r"[^.]{0,40}\b(row|column)\b",
    re.IGNORECASE,
)


def prompt_axis(prompt: str) -> str | None:
    """Return ``"row"`` or ``"column"`` for an odd-one-out prompt."""
    if not isinstance(prompt, str):
        return None
    match = PROMPT_RE.search(prompt)
    if not match:
        return None
    for group in match.groups():
        if group:
            return group.lower()
    return None

GRID = 4
BOARD = 800
CELL = BOARD // GRID  # 200

# Decision thresholds validated on two captured boards (both R1C2):
#   B1: global_gap=0.339, oddity_margin=0.245, top_oddity=0.440, top_uniq=0.362
#   B2: global_gap=0.192, oddity_margin=0.460, top_oddity=0.557, top_uniq=0.246
MIN_GLOBAL_GAP = 0.08
MIN_ODDITY_MARGIN = 0.08
MIN_TOP_ODDITY = 0.12
MAX_TOP_GLOBAL_UNIQ = 0.65

# Region inside a rectified cell that actually holds the object.
_YY, _XX = np.mgrid[0:CELL, 0:CELL].astype(np.float32)
_MASK = ((((_XX - CELL / 2.0) / 82.0) ** 2 + ((_YY - CELL / 2.0) / 86.0) ** 2) <= 1.0)
_MASK_F = _MASK.astype(np.float32)


def _half_mask_lattice() -> tuple[np.ndarray, np.ndarray]:
    half = CELL // 2
    mask2 = cv2.resize(_MASK_F, (half, half), interpolation=cv2.INTER_NEAREST) > 0.5
    return mask2, np.flatnonzero(mask2.ravel())


_MASK2, _IDX2 = _half_mask_lattice()
_IDX = np.flatnonzero(_MASK.ravel())

_WARP_MATRIX_CACHE: dict[tuple[float, float, float, float, int], np.ndarray] = {}


# ---------------------------------------------------------------------------
# Grid detection and rectification
# ---------------------------------------------------------------------------


def _line_responses(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 0.8)
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11))
    return (
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kv).astype(np.float32),
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kh).astype(np.float32),
    )


def _hough_lines(image: np.ndarray) -> dict[str, list[tuple[float, float, float]]]:
    bv, bh = _line_responses(image)
    height, width = bv.shape
    result: dict[str, list[tuple[float, float, float]]] = {}
    for tag, resp, min_len, angle_limit in (
        ("V", bv, 70, 0.5),
        ("H", bh, 90, 0.28),
    ):
        binary = (resp > 9).astype(np.uint8) * 255
        lines = cv2.HoughLinesP(
            binary, 1, np.pi / 360.0, threshold=45,
            minLineLength=min_len, maxLineGap=12,
        )
        segments: list[tuple[float, float, float]] = []
        if lines is not None:
            for raw in lines:
                x1, y1, x2, y2 = [float(v) for v in np.asarray(raw).ravel()[:4]]
                dx, dy = x2 - x1, y2 - y1
                length = float(np.hypot(dx, dy))
                if length <= 0:
                    continue
                if tag == "V":
                    if abs(dy) < 1e-6 or abs(dx / dy) > angle_limit:
                        continue
                    segments.append((x1 + dx * (height / 2.0 - y1) / dy, dx / dy, length))
                else:
                    if abs(dx) < 1e-6 or abs(dy / dx) > angle_limit:
                        continue
                    segments.append((y1 + dy * (width / 2.0 - x1) / dx, dy / dx, length))
        segments.sort(key=lambda s: -s[2])
        clusters: list[list[float]] = []
        for c, slope, length in segments:
            for cl in clusters:
                if abs(cl[0] - c) < 14.0:
                    weight = cl[2] + length
                    cl[0] = (cl[0] * cl[2] + c * length) / weight
                    cl[1] = (cl[1] * cl[2] + slope * length) / weight
                    cl[2] = weight
                    break
            else:
                clusters.append([c, slope, length])
        result[tag] = [(float(cl[0]), float(cl[1]), float(cl[2])) for cl in clusters[:6]]
    return result


def _detect_grid(image: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Return the 5x5 intersection lattice ``P[j, i] = (x, y)`` or ``None``."""
    height, width = image.shape[:2]
    try:
        raw = _hough_lines(image)
    except cv2.error as exc:  # pragma: no cover - defensive
        return None, f"line detection error: {exc}"
    # Keep the five longest clusters; clustering merges later segments into
    # earlier clusters, so list order is not reliably length order.
    v_longest = sorted(raw["V"], key=lambda item: -item[2])[:5]
    h_longest = sorted(raw["H"], key=lambda item: -item[2])[:5]
    vertical = [(s, c - s * (height / 2.0)) for c, s, _ in v_longest]
    horizontal = [(s, c - s * (width / 2.0)) for c, s, _ in h_longest]
    if len(vertical) != 5 or len(horizontal) != 5:
        return None, f"grid lines not found (vertical={len(vertical)}, horizontal={len(horizontal)})"

    vertical.sort(key=lambda line: line[0] * (height / 2.0) + line[1])
    horizontal.sort(key=lambda line: line[0] * (width / 2.0) + line[1])

    # Reject degenerate/implausibly narrow lattices.
    v_mid = [s * (height / 2.0) + b for s, b in vertical]
    h_mid = [s * (width / 2.0) + b for s, b in horizontal]
    if min(np.diff(v_mid)) < 15.0 or min(np.diff(h_mid)) < 15.0:
        return None, "grid line spacing too small"
    if v_mid[-1] - v_mid[0] < 0.25 * width or h_mid[-1] - h_mid[0] < 0.20 * height:
        return None, "grid span too small"

    points = np.zeros((5, 5, 2), dtype=np.float64)
    for j in range(5):
        ah, bh = horizontal[j]
        for i in range(5):
            av, bv = vertical[i]
            denom = 1.0 - av * ah
            if abs(denom) < 1e-6:
                return None, "degenerate grid line intersection"
            x = (av * bh + bv) / denom
            y = ah * x + bh
            points[j, i] = (x, y)
    if not np.all(np.isfinite(points)):
        return None, "non-finite grid intersections"

    # Sanity: corners form a convex quadrilateral inside/around the image and
    # cover a meaningful part of the canvas.
    corners = np.array(
        [points[0, 0], points[0, 4], points[4, 4], points[4, 0]], dtype=np.float64
    )
    margin_x, margin_y = 0.15 * width, 0.15 * height
    if (
        corners[:, 0].min() < -margin_x
        or corners[:, 0].max() > width + margin_x
        or corners[:, 1].min() < -margin_y
        or corners[:, 1].max() > height + margin_y
    ):
        return None, "grid lies outside the canvas"
    area = 0.5 * abs(
        sum(
            corners[k, 0] * corners[(k + 1) % 4, 1]
            - corners[(k + 1) % 4, 0] * corners[k, 1]
            for k in range(4)
        )
    )
    if area < 0.06 * width * height:
        return None, "grid quadrilateral too small"
    edge_vectors = [corners[(k + 1) % 4] - corners[k] for k in range(4)]
    crosses = [
        edge_vectors[k][0] * edge_vectors[(k + 1) % 4][1]
        - edge_vectors[k][1] * edge_vectors[(k + 1) % 4][0]
        for k in range(4)
    ]
    if not (all(c > 0 for c in crosses) or all(c < 0 for c in crosses)):
        return None, "grid quadrilateral is not convex"
    return points, "ok"


def _rectify_board(image: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    src = np.array(
        [points[0, 0], points[0, 4], points[4, 4], points[4, 0]], dtype=np.float32
    )
    dst = np.array([[0, 0], [BOARD, 0], [BOARD, BOARD], [0, BOARD]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(src, dst)
    board = cv2.warpPerspective(image, homography, (BOARD, BOARD), flags=cv2.INTER_CUBIC)
    return board, homography


# ---------------------------------------------------------------------------
# Per-cell features and pairwise alignment
# ---------------------------------------------------------------------------


def _cell_features(cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab_l = cv2.cvtColor(cell, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    highpass = lab_l - cv2.GaussianBlur(lab_l, (0, 0), 6.0)
    gx = cv2.Sobel(lab_l, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab_l, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 1.5)
    return highpass, grad


def _alignment_map(highpass: np.ndarray, grad: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(grad, (0, 0), 0.8)
    g_norm = g / (float(np.percentile(g, 99)) + 1e-6)
    hp_abs = np.abs(highpass)
    hp_norm = hp_abs / (float(np.percentile(hp_abs, 99)) + 1e-6)
    return (g_norm + 0.6 * hp_norm).astype(np.float32)


def _warp_matrix(scale: float, rot: float, dx: float, dy: float, size: int) -> np.ndarray:
    key = (round(scale, 6), round(rot, 6), round(dx, 6), round(dy, 6), size)
    cached = _WARP_MATRIX_CACHE.get(key)
    if cached is None:
        mat = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), rot, scale)
        mat[0, 2] += dx
        mat[1, 2] += dy
        cached = np.asarray(mat, dtype=np.float32)
        _WARP_MATRIX_CACHE[key] = cached
    return cached


def _ncc_masked(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> float:
    va = a.ravel()[idx].astype(np.float64)
    vb = b.ravel()[idx].astype(np.float64)
    va -= va.mean()
    vb -= vb.mean()
    denom = float(np.sqrt(np.dot(va, va) * np.dot(vb, vb)))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _align(align_a: np.ndarray, align_b: np.ndarray) -> tuple[float, np.ndarray]:
    """Coarse-to-fine rigid alignment of cell B onto cell A; returns NCC + matrix."""
    half = CELL // 2
    a2 = cv2.resize(align_a, (half, half), interpolation=cv2.INTER_AREA)
    b2 = cv2.resize(align_b, (half, half), interpolation=cv2.INTER_AREA)

    best = -2.0
    best_params = (1.0, 0.0, 0.0, 0.0)
    for scale in (0.92, 0.96, 1.0, 1.04, 1.08):
        for rot in (-4.0, 0.0, 4.0):
            for dx in (-6.0, 0.0, 6.0):
                for dy in (-6.0, 0.0, 6.0):
                    mat = _warp_matrix(scale, rot, dx, dy, half)
                    warped = cv2.warpAffine(b2, mat, (half, half), flags=cv2.INTER_LINEAR)
                    score = _ncc_masked(a2, warped, _IDX2)
                    if score > best:
                        best = score
                        best_params = (scale, rot, dx, dy)

    sc0, rot0, dx0, dy0 = best_params
    best = -2.0
    best_matrix: np.ndarray | None = None
    for scale in (sc0 * 0.97, sc0, sc0 * 1.03):
        for rot in (rot0 - 2.0, rot0, rot0 + 2.0):
            for dx in (2.0 * dx0 - 3.0, 2.0 * dx0, 2.0 * dx0 + 3.0):
                for dy in (2.0 * dy0 - 3.0, 2.0 * dy0, 2.0 * dy0 + 3.0):
                    mat = _warp_matrix(scale, rot, dx, dy, CELL)
                    warped = cv2.warpAffine(align_b, mat, (CELL, CELL), flags=cv2.INTER_LINEAR)
                    score = _ncc_masked(align_a, warped, _IDX)
                    if score > best:
                        best = score
                        best_matrix = mat
    if best_matrix is None:  # pragma: no cover - loops always set a matrix
        best_matrix = _warp_matrix(1.0, 0.0, 0.0, 0.0, CELL)
    return float(best), best_matrix


def _similarity_matrix(
    feats: list[list[tuple[np.ndarray, np.ndarray]]],
) -> np.ndarray:
    aligns = [
        [_alignment_map(feats[r][c][0], feats[r][c][1]) for c in range(GRID)]
        for r in range(GRID)
    ]
    sim = np.eye(GRID * GRID, dtype=np.float64)
    for i in range(GRID * GRID):
        r1, c1 = divmod(i, GRID)
        for j in range(i + 1, GRID * GRID):
            r2, c2 = divmod(j, GRID)
            _, mat = _align(aligns[r1][c1], aligns[r2][c2])
            hp_b = cv2.warpAffine(feats[r2][c2][0], mat, (CELL, CELL), flags=cv2.INTER_LINEAR)
            gr_b = cv2.warpAffine(feats[r2][c2][1], mat, (CELL, CELL), flags=cv2.INTER_LINEAR)
            s_hp = _ncc_masked(feats[r1][c1][0], hp_b, _IDX)
            s_gr = _ncc_masked(feats[r1][c1][1], gr_b, _IDX)
            value = 0.5 * (s_hp + s_gr)
            sim[i, j] = value
            sim[j, i] = value
    return sim


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _transpose_sim(sim: np.ndarray) -> np.ndarray:
    """Swap grid rows and columns in a flattened similarity matrix."""
    grid = sim.reshape(GRID, GRID, GRID, GRID)
    return grid.transpose(1, 0, 3, 2).reshape(GRID * GRID, GRID * GRID)


def _score_board(sim: np.ndarray) -> dict[str, Any]:
    n = GRID * GRID
    baseline = np.ones((GRID, GRID), dtype=np.float64)
    for a in range(GRID):
        for b in range(GRID):
            if a != b:
                baseline[a, b] = max(sim[r * GRID + a, r * GRID + b] for r in range(GRID))

    normalized = np.eye(n, dtype=np.float64)
    for i in range(n):
        _, ci = divmod(i, GRID)
        for j in range(n):
            if i == j:
                continue
            _, cj = divmod(j, GRID)
            normalized[i, j] = min(1.0, sim[i, j] / max(1e-6, baseline[ci, cj]))

    global_uniq = np.zeros(n, dtype=np.float64)
    for i in range(n):
        global_uniq[i] = max(normalized[i, j] for j in range(n) if j != i)

    support = np.zeros((GRID, GRID), dtype=np.float64)
    oddity = np.zeros((GRID, GRID), dtype=np.float64)
    for r in range(GRID):
        for c in range(GRID):
            cell = r * GRID + c
            peers = [r * GRID + j for j in range(GRID) if j != c]
            support[r, c] = max(normalized[cell, peer] for peer in peers)
            pair_values = [
                normalized[peers[a], peers[b]]
                for a in range(len(peers))
                for b in range(a + 1, len(peers))
            ]
            cohesion = float(np.mean(pair_values))
            oddity[r, c] = cohesion - support[r, c]

    uniq_order = sorted(range(n), key=lambda i: (float(global_uniq[i]), i))
    odd_order = sorted(
        [(r, c) for r in range(GRID) for c in range(GRID)],
        key=lambda rc: (-float(oddity[rc]), rc[0], rc[1]),
    )
    cand_uniq = (uniq_order[0] // GRID, uniq_order[0] % GRID)
    cand_odd = odd_order[0]

    global_gap = float(global_uniq[uniq_order[1]] - global_uniq[uniq_order[0]])
    oddity_margin = float(oddity[cand_odd] - oddity[odd_order[1]])
    top_oddity = float(oddity[cand_odd])
    top_global_uniq = float(global_uniq[uniq_order[0]])

    if cand_uniq != cand_odd:
        reason = (
            "global uniqueness picks R%dC%d but row oddity picks R%dC%d"
            % (cand_uniq[0] + 1, cand_uniq[1] + 1, cand_odd[0] + 1, cand_odd[1] + 1)
        )
        selected = None
    elif global_gap < MIN_GLOBAL_GAP:
        selected = None
        reason = f"global uniqueness margin too small ({global_gap:.3f} < {MIN_GLOBAL_GAP})"
    elif oddity_margin < MIN_ODDITY_MARGIN:
        selected = None
        reason = f"row oddity margin too small ({oddity_margin:.3f} < {MIN_ODDITY_MARGIN})"
    elif top_oddity < MIN_TOP_ODDITY:
        selected = None
        reason = f"row oddity too low ({top_oddity:.3f} < {MIN_TOP_ODDITY})"
    elif top_global_uniq > MAX_TOP_GLOBAL_UNIQ:
        selected = None
        reason = (
            f"odd cell still too similar to other cells "
            f"({top_global_uniq:.3f} > {MAX_TOP_GLOBAL_UNIQ})"
        )
    else:
        selected = cand_uniq
        reason = "ok"

    rows: list[dict[str, Any]] = []
    for r in range(GRID):
        idx = [r * GRID + c for c in range(GRID)]
        raw_mean = float(
            np.mean([sim[i, j] for i in idx for j in idx if i != j])
        )
        norm_mean = float(
            np.mean([normalized[i, j] for i in idx for j in idx if i != j])
        )
        rows.append(
            {
                "row": r + 1,
                "mean_similarity": norm_mean,
                "raw_mean_similarity": raw_mean,
                "cells": [
                    {
                        "col": c + 1,
                        "global_uniq": float(global_uniq[r * GRID + c]),
                        "row_support": float(support[r, c]),
                        "row_oddity": float(oddity[r, c]),
                        "oddity": float(oddity[r, c]),
                    }
                    for c in range(GRID)
                ],
            }
        )

    scores = {
        "matrix": sim.tolist(),
        "normalized": normalized.tolist(),
        "column_baseline": baseline.tolist(),
        "global_uniq": global_uniq.tolist(),
        "oddity": [float(oddity[r, c]) for r in range(GRID) for c in range(GRID)],
        "global_gap": global_gap,
        "oddity_margin": oddity_margin,
        "top_oddity": top_oddity,
        "top_global_uniq": top_global_uniq,
        "thresholds": {
            "min_global_gap": MIN_GLOBAL_GAP,
            "min_oddity_margin": MIN_ODDITY_MARGIN,
            "min_top_oddity": MIN_TOP_ODDITY,
            "max_top_global_uniq": MAX_TOP_GLOBAL_UNIQ,
        },
    }
    return {
        "rows": rows,
        "scores": scores,
        "selected": selected,
        "cand_uniq": cand_uniq,
        "cand_odd": cand_odd,
        "reason": reason,
    }


def _object_centroid(highpass: np.ndarray, grad: np.ndarray) -> tuple[float, float]:
    """Edge-energy centroid of the object inside a rectified cell."""
    p_hp = float(np.percentile(np.abs(highpass[_MASK]), 99)) + 1e-6
    p_gr = float(np.percentile(grad[_MASK], 95)) + 1e-6
    energy = np.abs(highpass) / p_hp + grad / p_gr
    cutoff = float(np.percentile(energy[_MASK], 60))
    weights = np.where(_MASK, np.maximum(energy - cutoff, 0.0), 0.0).astype(np.float64)
    total = float(weights.sum())
    if total <= 1e-9:
        return CELL / 2.0, CELL / 2.0
    cx = float((weights * _XX).sum() / total)
    cy = float((weights * _YY).sum() / total)
    return cx, cy


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _fail_closed(
    reason: str,
    *,
    rows: list[dict[str, Any]] | None = None,
    scores: dict[str, Any] | None = None,
    detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    info: dict[str, Any] = {"reason": reason}
    if detail:
        info.update(detail)
    return {
        "points": [],
        "rows": rows if rows is not None else [],
        "scores": scores if scores is not None else {},
        "detail": info,
        "ambiguous": True,
        "reason": reason,
    }


def _draw_debug(
    image: np.ndarray,
    debug_path: str | Path,
    points: np.ndarray | None,
    selected: tuple[int, int] | None,
    click: tuple[float, float] | None,
    scores: dict[str, Any] | None,
    axis: str = "row",
) -> str | None:
    try:
        vis = image.copy()
        height, width = vis.shape[:2]
        if points is not None:
            for j in range(5):
                for i in range(5):
                    px, py = points[j, i]
                    if 0 <= px < width and 0 <= py < height:
                        cv2.circle(vis, (int(round(px)), int(round(py))), 3, (0, 0, 255), -1)
        if selected is not None and points is not None:
            r, c = selected
            quad = np.array(
                [points[r, c], points[r, c + 1], points[r + 1, c + 1], points[r + 1, c]],
                dtype=np.float32,
            )
            cv2.polylines(vis, [np.round(quad).astype(np.int32)], True, (0, 255, 0), 2)
        if click is not None:
            cx, cy = int(round(click[0])), int(round(click[1]))
            cv2.drawMarker(vis, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
            cv2.circle(vis, (cx, cy), 12, (0, 0, 255), 2, cv2.LINE_AA)
        lines = ["odd_column" if axis == "column" else "odd_row"]
        if selected is not None:
            lines.append(f"selected R{selected[0] + 1}C{selected[1] + 1}")
        if scores:
            lines.append(f"gap={scores.get('global_gap', 0.0):.3f}")
            lines.append(f"oddity={scores.get('oddity_margin', 0.0):.3f}")
        if click is not None:
            lines.append(f"click=({click[0]:.1f}, {click[1]:.1f})")
        for k, line in enumerate(lines):
            cv2.putText(
                vis, line, (10, 22 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2, cv2.LINE_AA,
            )
        Path(debug_path).parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(debug_path), vis)
        return None if ok else "debug overlay could not be written"
    except Exception as exc:  # noqa: BLE001 - debug output must not break solving
        return f"debug overlay failed: {exc!r}"


def analyze_odd_row(
    image_bgr: np.ndarray | None,
    prompt: str,
    debug_path: str | Path | None = None,
) -> dict[str, Any]:
    """Find the single odd object on an odd-row/odd-column board.

    Returns ``{"points", "rows", "scores", "detail", "ambiguous", "reason"}``.
    ``points`` holds exactly one ``[x, y]`` canvas click target on success, or
    is empty when the solver fails closed (``ambiguous=True``).
    """
    axis = prompt_axis(prompt)
    if axis is None:
        return _fail_closed("prompt is not an odd-row/column prompt")

    if image_bgr is None or not isinstance(image_bgr, np.ndarray):
        return _fail_closed("image missing")
    if image_bgr.ndim != 3 or image_bgr.shape[2] < 3:
        return _fail_closed("image is not a BGR colour array")
    if image_bgr.shape[0] < 200 or image_bgr.shape[1] < 200:
        return _fail_closed(f"image too small: {image_bgr.shape[1]}x{image_bgr.shape[0]}")

    image = np.ascontiguousarray(image_bgr[..., :3])
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            image = np.clip(image, 0.0, 255.0).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)
    height, width = image.shape[:2]

    try:
        lattice, grid_reason = _detect_grid(image)
        if lattice is None:
            return _fail_closed(f"grid detection failed: {grid_reason}")

        board, homography = _rectify_board(image, lattice)
        if not np.all(np.isfinite(homography)) or abs(np.linalg.det(homography)) < 1e-9:
            return _fail_closed("rectifying homography is singular")

        cells = [
            [board[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] for c in range(GRID)]
            for r in range(GRID)
        ]
        feats = [[_cell_features(cells[r][c]) for c in range(GRID)] for r in range(GRID)]
        sim = _similarity_matrix(feats)
        if not np.all(np.isfinite(sim)):
            return _fail_closed("similarity matrix contains non-finite values")
        if axis == "column":
            scored = _score_board(_transpose_sim(sim))
        else:
            scored = _score_board(sim)
    except Exception as exc:  # noqa: BLE001 - solver contract is fail closed
        return _fail_closed(f"solver error: {exc!r}")

    def from_board(rc: tuple[int, int]) -> tuple[int, int]:
        r, c = rc
        return (c, r) if axis == "column" else (r, c)

    rows = scored["rows"]
    scores = scored["scores"]
    selected_board = scored["selected"]
    selected = from_board(selected_board) if selected_board is not None else None
    cand_uniq = from_board(scored["cand_uniq"])
    cand_odd = from_board(scored["cand_odd"])
    detail: dict[str, Any] = {
        "orientation": axis,
        "grid_points": [[[float(p[0]), float(p[1])] for p in row] for row in lattice],
        "candidate_global_uniq": [cand_uniq[0] + 1, cand_uniq[1] + 1],
        "candidate_row_oddity": [cand_odd[0] + 1, cand_odd[1] + 1],
        "selected": None,
        "cell_centroid": None,
        "click_point": None,
    }

    if selected is None:
        if debug_path:
            err = _draw_debug(image, debug_path, lattice, None, None, scores, axis)
            if err:
                detail["debug_error"] = err
        detail["reason"] = scored["reason"]
        return _fail_closed(scored["reason"], rows=rows, scores=scores, detail=detail)

    r, c = selected
    highpass, grad = feats[r][c]
    local_x, local_y = _object_centroid(highpass, grad)
    if not (np.isfinite(local_x) and np.isfinite(local_y)):
        return _fail_closed("non-finite object centroid", rows=rows, scores=scores, detail=detail)

    board_x = c * CELL + local_x
    board_y = r * CELL + local_y
    try:
        inverse = np.linalg.inv(homography)
        mapped = cv2.perspectiveTransform(
            np.array([[[board_x, board_y]]], dtype=np.float64), inverse
        )[0, 0]
        click_x, click_y = float(mapped[0]), float(mapped[1])
    except Exception as exc:  # noqa: BLE001
        return _fail_closed(f"point mapping failed: {exc!r}", rows=rows, scores=scores, detail=detail)
    if not (np.isfinite(click_x) and np.isfinite(click_y)):
        return _fail_closed("non-finite click point", rows=rows, scores=scores, detail=detail)

    # Clamp tiny out-of-bounds rounding at the canvas edge; reject real misses.
    if -2.0 <= click_x < 0.0:
        click_x = 0.0
    elif width <= click_x < width + 2.0:
        click_x = float(width - 1)
    if -2.0 <= click_y < 0.0:
        click_y = 0.0
    elif height <= click_y < height + 2.0:
        click_y = float(height - 1)
    if not (0.0 <= click_x < width and 0.0 <= click_y < height):
        return _fail_closed(
            f"click point outside canvas ({click_x:.1f}, {click_y:.1f})",
            rows=rows, scores=scores, detail=detail,
        )

    point = [round(click_x, 2), round(click_y, 2)]
    detail.update(
        {
            "selected": [r + 1, c + 1],
            "cell_centroid": [round(local_x, 2), round(local_y, 2)],
            "click_point": point,
            "grid_reason": grid_reason,
            "reason": scored["reason"],
        }
    )
    if debug_path:
        err = _draw_debug(image, debug_path, lattice, selected, (click_x, click_y), scores, axis)
        if err:
            detail["debug_error"] = err

    return {
        "points": [point],
        "rows": rows,
        "scores": scores,
        "detail": detail,
        "ambiguous": False,
        "reason": scored["reason"],
    }


def solve_odd_row(image_bgr: np.ndarray | None, prompt: str) -> list[list[float]]:
    """Return ``[[x, y]]`` for the single odd object, or ``[]`` if unsure."""
    result = analyze_odd_row(image_bgr, prompt)
    return [list(p) for p in result.get("points") or []]
