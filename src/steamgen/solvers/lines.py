"""Solver for hCaptcha's "click on the TWO lines that are shorter" area challenge.

The challenge paints several thick, rounded, coloured pen strokes over a photo and asks
for the shortest ones.  This module segments the task image with SAM (Ultralytics
``sam_b.pt``), measures every candidate stroke's centreline length with a skeleton
longest-path search, rejects photo patches/ridges using deterministic shape and
flat-paint cues, and returns the click points at the middle of the centreline of the
shortest strokes.

The canvas is 1000x940 BGR; the task image ROI is ``canvas[270:910, 20:980]`` (960x640).
All public coordinates are absolute canvas coordinates (ROI offsets are added back).
"""

from __future__ import annotations

import functools
import hashlib
import re
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

from steamgen.paths import ROOT, weight_path

# Task image rectangle inside the 1000x940 hCaptcha canvas (x0, y0, x1, y1).
ROI = (20, 270, 980, 910)
ROI_W = ROI[2] - ROI[0]
ROI_H = ROI[3] - ROI[1]

# SAM proposal filters (crop pixels).
MIN_AREA = 300
MAX_AREA = 30000
MIN_SK_LEN = 50.0
MAX_SK_LEN = 800.0
MIN_WIDTH = 19.0
MAX_WIDTH = 45.0
MIN_THICK = 15.0
MAX_THICK = 45.0
MAX_WIDTH_CV = 0.38
# Thick painted strokes often end in a flat, slightly tapered brush cap; 0.40 keeps
# them without admitting round photo blobs (which taper much more strongly).
MIN_END_RATIO = 0.40
# Smooth paint has almost no internal edge texture.  A high edge density means a
# textured photo ridge/grassy slope, not a painted stroke (live false positive at
# 0.49 vs 0.06..0.22 for every verified stroke).
MAX_EDGE = 0.30
MAX_DIR_RATIO = 0.48
MIN_ALONG_VARIATION = 9.0
MIN_CHROMA_IF_FLAT = 33.0
# A mask whose centreline is this fraction inside a clearly longer accepted mask is
# a SAM sub-segment of that stroke, not an independent short line.
SUBSEGMENT_OVERLAP = 0.50
SUBSEGMENT_LENGTH_RATIO = 1.15

# Soft click-point region inside the ROI.
CLICK_X = (55, 905)
CLICK_Y = (35, 605)

_NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

_PREDICTOR: Any = None
_PREDICTOR_FAILED = False
_MASK_CACHE: dict[str, list[np.ndarray]] = {}
_ANALYSIS_CACHE: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Prompt parsing
# ---------------------------------------------------------------------------


_NUM_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}


def count_from_prompt(prompt: str, default: int = 2) -> int:
    """Return how many lines the prompt asks for (defaults to 2)."""
    text = (prompt or "").lower()
    if not text:
        return default
    m = re.search(r"\b(one|two|three|four|five|six)\b", text)
    if m:
        return _NUM_WORDS[m.group(1)]
    m = re.search(r"\b([1-6])\b", text)
    if m:
        return int(m.group(1))
    return default


# ---------------------------------------------------------------------------
# Skeleton longest path
# ---------------------------------------------------------------------------


def longest_skeleton_path(skel: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    """Longest geodesic path through an 8-connected skeleton.

    Returns ``(length, path)`` where path is a list of ``(y, x)`` pixels ordered
    end-to-end.  A double BFS gives the exact diameter of the skeleton graph
    (unit steps cost 1, diagonals sqrt(2)).
    """
    ys, xs = np.nonzero(skel)
    nodes = {(int(y), int(x)) for y, x in zip(ys, xs)}
    if not nodes:
        return 0.0, []

    def bfs(start: tuple[int, int]):
        dist = {start: 0.0}
        prev: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        queue = deque([start])
        far = start
        while queue:
            y, x = queue.popleft()
            for dy, dx in _NEIGHBOURS:
                nxt = (y + dy, x + dx)
                if nxt not in nodes or nxt in dist:
                    continue
                dist[nxt] = dist[(y, x)] + (1.41421356 if dy and dx else 1.0)
                prev[nxt] = (y, x)
                queue.append(nxt)
                if dist[nxt] > dist[far]:
                    far = nxt
        return far, dist, prev

    start = next(iter(nodes))
    a, _, _ = bfs(start)
    b, dist, prev = bfs(a)
    path: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = b
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return float(dist[b]), path


# ---------------------------------------------------------------------------
# SAM proposals
# ---------------------------------------------------------------------------


def _get_predictor():
    """Lazily build a warm SAM predictor (CUDA only unless overridden)."""
    global _PREDICTOR, _PREDICTOR_FAILED
    if _PREDICTOR is not None:
        return _PREDICTOR
    if _PREDICTOR_FAILED:
        return None
    try:
        import torch
        from ultralytics.models.sam import Predictor

        checkpoint = weight_path("sam_b.pt")
        if not checkpoint.exists():
            _PREDICTOR_FAILED = True
            return None
        device: int | str = 0 if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            import os

            if os.environ.get("STEAMGEN_ALLOW_CPU_SAM") != "1":
                # A CPU SAM pass takes minutes; fail soft instead of stalling.
                _PREDICTOR_FAILED = True
                return None
        predictor = Predictor(
            overrides=dict(
                model=str(checkpoint),
                device=device,
                task="segment",
                mode="predict",
                conf=0.8,
                verbose=False,
                save=False,
                show=False,
            )
        )
        predictor.generate = functools.partial(
            predictor.generate,
            points_stride=48,
            points_batch_size=32,
            conf_thres=0.8,
            stability_score_thresh=0.85,
            min_mask_region_area=60,
        )
        _PREDICTOR = predictor
        return predictor
    except Exception:
        _PREDICTOR_FAILED = True
        return None


def _sam_masks(crop: np.ndarray) -> list[np.ndarray]:
    """Run SAM once on the ROI and return binary masks."""
    predictor = _get_predictor()
    if predictor is None:
        return []
    try:
        result = predictor(np.ascontiguousarray(crop))
    except Exception:
        return []
    if not result or result[0].masks is None:
        return []
    data = result[0].masks.data
    if data is None or len(data) == 0:
        return []
    masks = data.detach().cpu().numpy() > 0.5
    h, w = crop.shape[:2]
    out: list[np.ndarray] = []
    for mask in masks:
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        out.append(mask)
    return out


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def _bilinear(image: np.ndarray, x: float, y: float) -> np.ndarray:
    h, w = image.shape[:2]
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x0 = min(max(x0, 0), w - 2)
    y0 = min(max(y0, 0), h - 2)
    fx, fy = x - x0, y - y0
    return (
        image[y0, x0] * (1 - fx) * (1 - fy)
        + image[y0, x0 + 1] * fx * (1 - fy)
        + image[y0 + 1, x0] * (1 - fx) * fy
        + image[y0 + 1, x0 + 1] * fx * fy
    )


def _directional_color_variation(
    lab: np.ndarray, path: list[tuple[int, int]], dist: np.ndarray
) -> tuple[float, float, float]:
    """Colour variation across the stroke width vs along its centreline.

    Painted strokes are (approximately) one colour across their width, even when the
    paint has a colour gradient along the length.  Photo ridges and shading blobs vary
    mostly across their width, which keeps the returned ratio high.
    """
    if len(path) < 10:
        return 0.0, 0.0, 1.0
    pts = np.asarray(path, dtype=np.float32)
    ids = np.linspace(0, len(pts) - 1, min(40, len(pts))).astype(int)
    across: list[float] = []
    means: list[np.ndarray] = []
    for i in ids:
        if i < 3 or i >= len(pts) - 3:
            continue
        p = pts[i]
        tangent = pts[i + 3] - pts[i - 3]
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal /= norm
        radius = float(dist[int(p[0]), int(p[1])])
        if radius < 2.0:
            continue
        offsets = np.linspace(-0.55, 0.55, 5) * radius
        samples = np.stack(
            [_bilinear(lab, p[1] + normal[0] * o, p[0] + normal[1] * o) for o in offsets]
        )
        across.append(float(samples.std(0).mean()))
        means.append(samples.mean(0))
    if not across:
        return 0.0, 0.0, 1.0
    across_sd = float(np.mean(across))
    along_sd = float(np.std(np.stack(means), 0).mean())
    ratio = across_sd / (along_sd + 1e-6)
    return across_sd, along_sd, ratio


def _mask_features(
    crop: np.ndarray,
    gray: np.ndarray,
    gray_grad: np.ndarray,
    lab: np.ndarray,
    mask: np.ndarray,
    index: int,
    offx: int,
    offy: int,
) -> dict:
    """Compute stroke features for one SAM proposal (crop coordinates internally)."""
    bx, by, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
    x0, y0, x1, y1 = bx, by, bx + bw, by + bh
    pad = 6
    lx0, ly0 = max(0, x0 - pad), max(0, y0 - pad)
    lx1, ly1 = min(mask.shape[1], x1 + pad), min(mask.shape[0], y1 + pad)
    local_mask = mask[ly0:ly1, lx0:lx1].astype(np.uint8)
    area = int(local_mask.sum())
    touch = x0 <= 1 or y0 <= 1 or x1 >= mask.shape[1] - 1 or y1 >= mask.shape[0] - 1

    dist = cv2.distanceTransform(local_mask, cv2.DIST_L2, 5)
    skel = skeletonize(local_mask > 0)
    sk_len, local_path = longest_skeleton_path(skel)
    widths = np.array([dist[y, x] * 2.0 for y, x in local_path]) if local_path else np.empty(0)
    width = float(np.percentile(widths, 90)) if widths.size else 0.0
    width_cv = float(widths.std() / max(widths.mean(), 1e-6)) if widths.size else 9.9
    if widths.size >= 8:
        k = max(2, len(widths) // 8)
        end_ratio = float(np.median(np.r_[widths[:k], widths[-k:]]) / max(width, 1e-6))
    else:
        end_ratio = 0.0
    thick = area / max(sk_len, 1.0)

    path = [(y + ly0, x + lx0) for y, x in local_path]
    click_local = path[len(path) // 2] if path else (y0 + (y1 - y0) // 2, x0 + (x1 - x0) // 2)
    click = (int(click_local[1] + offx), int(click_local[0] + offy))

    pixels = mask[y0:y1, x0:x1]
    mean_bgr = crop[y0:y1, x0:x1][pixels].mean(0)
    chroma = float(mean_bgr.max() - mean_bgr.min())
    core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(core.sum()) < 20:
        core = mask
    edge_density = float((gray_grad[core] > 60).mean())
    across, along, dir_ratio = _directional_color_variation(lab, local_path, dist)

    return dict(
        idx=int(index),
        bbox=(int(x0 + offx), int(y0 + offy), int(bw), int(bh)),
        bbox_rel=(int(x0), int(y0)),
        area=area,
        touch=bool(touch),
        sk_len=round(float(sk_len), 1),
        width=round(width, 1),
        width_cv=round(width_cv, 3),
        end_ratio=round(end_ratio, 3),
        thick=round(float(thick), 1),
        edge=round(edge_density, 3),
        chroma=round(chroma, 1),
        bgr=[int(v) for v in mean_bgr],
        across=round(across, 2),
        along=round(along, 2),
        ratio=round(dir_ratio, 3),
        click=click,
    )


def _reject_reason(c: dict) -> str | None:
    """Return a human-readable rejection reason, or None if the proposal is a stroke."""
    if not (MIN_AREA <= c["area"] <= MAX_AREA):
        return "area"
    if c["touch"]:
        return "border"
    if not (MIN_SK_LEN <= c["sk_len"] <= MAX_SK_LEN):
        return "sk_len"
    if not (MIN_WIDTH <= c["width"] <= MAX_WIDTH):
        return "width"
    if not (MIN_THICK <= c["thick"] <= MAX_THICK):
        return "thickness"
    if c["width_cv"] > MAX_WIDTH_CV:
        return "width_cv"
    if c["end_ratio"] < MIN_END_RATIO:
        return "tapered_ends"
    cx, cy = c["click"]
    rx, ry = cx - ROI[0], cy - ROI[1]
    if not (CLICK_X[0] <= rx <= CLICK_X[1] and CLICK_Y[0] <= ry <= CLICK_Y[1]):
        return "off_center"
    if c["ratio"] > MAX_DIR_RATIO:
        return "photo_shading"
    if c["edge"] > MAX_EDGE:
        return "textured_photo"
    if c["along"] < MIN_ALONG_VARIATION and c["chroma"] < MIN_CHROMA_IF_FLAT:
        return "no_paint_gradient"
    return None


def _paint_score(c: dict) -> float:
    """Higher = more likely a painted pen stroke (used for tie-breaks only)."""
    return float(c["along"] * (1.0 - min(c["ratio"], 1.0)) + 0.25 * c["chroma"] / 25.0)


def _dedupe_candidates(
    accepted: list[dict], masks: dict[int, np.ndarray]
) -> tuple[list[dict], list[dict]]:
    """Drop SAM sub-segments that lie along a longer accepted stroke.

    Masks are examined longest first.  A candidate is a sub-segment when at least
    ``SUBSEGMENT_OVERLAP`` of its longest skeleton path falls inside a stroke that is
    at least ``SUBSEGMENT_LENGTH_RATIO`` times longer.  Using the centreline (rather
    than raw mask area) means a genuine short stroke merely crossing a longer one is
    kept: only the small crossing portion of its skeleton is shared.
    """
    kept: list[dict] = []
    dropped: list[dict] = []
    dilated: dict[int, np.ndarray] = {}
    for cand in sorted(accepted, key=lambda c: c["sk_len"], reverse=True):
        skel = skeletonize(masks[cand["idx"]] > 0)
        _, path = longest_skeleton_path(skel)
        pts = np.asarray(path)
        duplicate: tuple[int, float] | None = None
        for other in kept:
            if other["sk_len"] < SUBSEGMENT_LENGTH_RATIO * cand["sk_len"]:
                continue
            other_idx = other["idx"]
            other_mask = dilated.get(other_idx)
            if other_mask is None:
                other_mask = (
                    cv2.dilate(
                        masks[other_idx].astype(np.uint8), np.ones((5, 5), np.uint8)
                    )
                    > 0
                )
                dilated[other_idx] = other_mask
            inside = float(other_mask[pts[:, 0], pts[:, 1]].mean()) if len(pts) else 0.0
            if inside >= SUBSEGMENT_OVERLAP:
                duplicate = (other_idx, round(inside, 2))
                break
        if duplicate is not None:
            dropped.append(
                {
                    "idx": cand["idx"],
                    "reason": "sub_segment",
                    "parent": duplicate[0],
                    "overlap": duplicate[1],
                }
            )
        else:
            kept.append(cand)
    kept.sort(key=lambda c: c["sk_len"])
    return kept, dropped


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_short_lines(
    canvas: np.ndarray, prompt: str = "", debug_path: Path | None = None
) -> dict:
    """Run the full analysis and return candidates plus the chosen click points.

    ``candidates`` are plausible painted strokes sorted by centreline length (shortest
    first); ``chosen`` contains up to ``count_from_prompt(prompt)`` absolute points.
    """
    if not isinstance(canvas, np.ndarray) or canvas.size == 0:
        raise TypeError("canvas must be a non-empty numpy array")
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    if canvas.shape[2] == 4:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGRA2BGR)
    canvas = np.ascontiguousarray(canvas, dtype=np.uint8)

    count = count_from_prompt(prompt, 2)
    digest = hashlib.blake2b(canvas.tobytes(), digest_size=16).hexdigest()
    cache_key = f"{digest}:{count}"
    cached = _ANALYSIS_CACHE.get(cache_key)

    x0, y0, x1, y1 = ROI
    crop = canvas[y0:y1, x0:x1]
    offx, offy = x0, y0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gray_grad = cv2.magnitude(grad_x, grad_y)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)

    if cached is None:
        masks = _MASK_CACHE.get(digest)
        if masks is None:
            masks = _sam_masks(crop)
            _MASK_CACHE[digest] = masks
            if len(_MASK_CACHE) > 2:
                _MASK_CACHE.pop(next(iter(_MASK_CACHE)))
        candidates: list[dict] = []
        rejected: list[dict] = []
        raw_masks: dict[int, np.ndarray] = {}
        for index, mask in enumerate(masks):
            if index >= 400:
                break
            area = int(mask.sum())
            if not (MIN_AREA <= area <= MAX_AREA):
                continue
            feat = _mask_features(crop, gray, gray_grad, lab, mask, index, offx, offy)
            reason = _reject_reason(feat)
            if reason is not None:
                rejected.append({"idx": index, "reason": reason})
                continue
            raw_masks[index] = mask
            candidates.append(feat)

        accepted, duplicates = _dedupe_candidates(candidates, raw_masks)
        accepted.sort(key=lambda c: c["sk_len"])
        for rank, cand in enumerate(accepted):
            cand["rank"] = rank
            cand["score"] = round(_paint_score(cand), 2)
        rejected.extend(duplicates)
        total_proposals = len(masks)

        chosen = [c["click"] for c in accepted[:count]]
        analysis = {
            "count": count,
            "roi": list(ROI),
            "n_proposals": total_proposals,
            "candidates": accepted,
            "chosen": chosen,
            "rejected": rejected,
        }
        _ANALYSIS_CACHE[cache_key] = analysis
        if len(_ANALYSIS_CACHE) > 4:
            _ANALYSIS_CACHE.pop(next(iter(_ANALYSIS_CACHE)))
    else:
        analysis = cached

    if debug_path is not None:
        path = Path(debug_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), annotate_short_lines(canvas, analysis))
    return analysis


def solve_short_lines(canvas: np.ndarray, prompt: str = "") -> list[tuple[float, float]]:
    """Return absolute canvas click points for the shortest painted lines."""
    analysis = analyze_short_lines(canvas, prompt)
    return [(float(x), float(y)) for x, y in analysis["chosen"]]


def annotate_short_lines(canvas: np.ndarray, analysis: dict) -> np.ndarray:
    """Draw candidate boxes, length ranks and the chosen points on a canvas copy."""
    vis = np.ascontiguousarray(canvas).copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    if vis.shape[2] == 4:
        vis = cv2.cvtColor(vis, cv2.COLOR_BGRA2BGR)

    x0, y0, x1, y1 = analysis.get("roi", ROI)
    cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (180, 180, 180), 1)

    chosen = {tuple(int(v) for v in p) for p in analysis.get("chosen", [])}
    for cand in analysis.get("candidates", []):
        bx, by, bw, bh = cand["bbox"]
        is_chosen = tuple(cand["click"]) in chosen
        color = (0, 0, 255) if is_chosen else (0, 170, 0)
        thick = 2 if is_chosen else 1
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), color, thick)
        label = f"#{cand.get('rank', 0)} sk={cand['sk_len']:.0f}"
        cv2.putText(
            vis,
            label,
            (bx, max(12, by - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        cx, cy = cand["click"]
        cv2.circle(vis, (int(cx), int(cy)), 4, color, -1, cv2.LINE_AA)

    for i, (px, py) in enumerate(analysis.get("chosen", [])):
        cv2.circle(vis, (int(px), int(py)), 16, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.putText(
            vis,
            str(i + 1),
            (int(px) + 18, int(py) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return vis


# ---------------------------------------------------------------------------
# Debug entry point
# ---------------------------------------------------------------------------


def _main() -> None:
    base = ROOT / "artifacts" / "live" / "20261210_191643"
    out_dir = ROOT / "artifacts" / "lines_agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    for scene in ("02_discord", "06_discord"):
        canvas_path = base / scene / "canvas.png"
        canvas = cv2.imread(str(canvas_path))
        if canvas is None:
            print(f"missing capture: {canvas_path}")
            continue
        prompt_path = canvas_path.parent / "prompt.txt"
        prompt = prompt_path.read_text(encoding="utf8") if prompt_path.exists() else "TWO"
        analysis = analyze_short_lines(canvas, prompt)
        print("=" * 22, scene, f"proposals={analysis['n_proposals']} "
              f"accepted={len(analysis['candidates'])}")
        for cand in analysis["candidates"]:
            print(
                f"  #{cand['rank']:2d} idx={cand['idx']:3d} sk={cand['sk_len']:6.1f} "
                f"box={cand['bbox']} w={cand['width']:5.1f} wcv={cand['width_cv']:.2f} "
                f"endr={cand['end_ratio']:.2f} th={cand['thick']:5.1f} "
                f"edge={cand['edge']:.2f} chroma={cand['chroma']:5.1f} "
                f"along={cand['along']:5.1f} ratio={cand['ratio']:.2f} "
                f"bgr={cand['bgr']} click={cand['click']}"
            )
        print("  chosen:", analysis["chosen"])
        overlay = annotate_short_lines(canvas, analysis)
        out = out_dir / f"{scene.split('_')[0]}_debug.png"
        cv2.imwrite(str(out), overlay)
        print("  overlay:", out)


if __name__ == "__main__":
    _main()
