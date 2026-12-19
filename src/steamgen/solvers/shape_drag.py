"""Solver for hCaptcha's "Move the <object> into the empty slot matching its
shape" drag boards (Riot sign-in challenges).

The board is a 1000x940 canvas-backed drawing:

* a small translucent ``Move`` card holds the movable object (below a dark
  pill-shaped ``Move`` badge);
* a tray holds four slots in a 2x2 grid.  Two slots show filled potion
  shapes, the other two are empty silhouettes - one of them matches the
  movable object's silhouette.

The solver uses SAM's automatic mask proposals to isolate the badge, the
movable object and the four slot silhouettes.  Each mask is then completed
to the full drawn silhouette via its local dark outline (SAM may return only
the interior of a contour-only slot plus a separate cap proposal).  It
classifies empty slots by looking for coloured liquid inside the mask,
normalises the container body (ignoring the cap/rim band, whose width
differs between the coloured mover and the outline stencils) into a common
square preserving aspect ratio, and picks the empty slot with the highest
body mask IoU against the movable object, falling back to all slots when a
filled candidate is clearly the better shape match.  It returns the drag
start point (inside the movable object) and drop point (inside the matching
empty slot) in canvas-backing coordinates.

No DOM or network access; the runner maps the points into page coordinates
and performs a humanised drag.
"""

from __future__ import annotations

import re
from typing import Any

PROMPT_RE = re.compile(r"\bmove\b.*\bempty slot\b.*\bshape\b", re.IGNORECASE | re.DOTALL)

# SAM proposal filters (canvas-backing pixels for 1000x940 boards).
BADGE_W = (100, 155)
BADGE_H = (30, 60)
BADGE_ASPECT = (2.1, 3.8)
BADGE_MAX_LUMA = 115.0

SHAPE_W = (45, 140)
SHAPE_H = (140, 210)
SHAPE_AREA = (5500, 21000)

# SAM sometimes splits a slot into cap + body proposals; merge touching parts
# into one silhouette, but prefer a single proposal that already spans the shape.
PART_W = (35, 145)
PART_H = (35, 205)
PART_AREA = (1500, 20000)
PART_MIN_AREA = 5500
PART_H_GAP = 16
PART_X_OVERLAP = 0.45
PART_CONTAINMENT = 0.55

DEDUPE_CONTAINMENT = 0.55
# Empty slots are pale stencils on the translucent tray card; loosely
# saturated liquid marks a filled slot (the card lets some scene colour
# bleed through, so the thresholds are loose).
CHROMA_THRESHOLD = 45.0
WHITE_CORE_BRIGHT = 195.0
WHITE_CORE_SAT = 35.0
EMPTY_CHROMA_FRAC = 0.05
EMPTY_WHITE_CORE = 0.40
# If the best overall match clearly beats the best empty one, the empty
# classification is suspect and shape matching wins across all slots.
EMPTY_FALLBACK_MARGIN = 0.08

# Local dark-outline refinement of SAM masks.
REFINE_PAD = 16
REFINE_DARK_MAX = 140
REFINE_NEAR_KERNEL = 11

# Shape matching ignores the top cap/rim band: tray stencils draw wide caps
# while the movable object has a small cap, so the top band would dominate
# the score; the container body below it is what distinguishes the shapes.
MATCH_DROP_TOP = 0.26

NORM_SIZE = 160
NORM_PAD = 4


def is_shape_drag_prompt(prompt: str) -> bool:
    """True for "Move the <object> into the empty slot matching its shape"."""
    return bool(PROMPT_RE.search(prompt or ""))


def _containment(inner: list[int], outer: list[int]) -> float:
    """Fraction of ``inner`` bbox area covered by ``outer`` bbox."""
    ix0, iy0, iw, ih = inner
    ox0, oy0, ow, oh = outer
    if iw <= 0 or ih <= 0:
        return 0.0
    x0 = max(ix0, ox0)
    y0 = max(iy0, oy0)
    x1 = min(ix0 + iw, ox0 + ow)
    y1 = min(iy0 + ih, oy0 + oh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return ((x1 - x0) * (y1 - y0)) / float(iw * ih)


def _bbox_center(bbox: list[int]) -> tuple[float, float]:
    x, y, w, h = bbox
    return (x + w / 2.0, y + h / 2.0)


def _dedupe_by_containment(candidates: list[dict], limit: float = DEDUPE_CONTAINMENT) -> list[dict]:
    """Keep the largest proposal when a smaller one sits inside its bbox."""
    kept: list[dict] = []
    for prop in sorted(candidates, key=lambda p: int(p.get("area") or 0), reverse=True):
        bbox = list(prop["bbox"])
        x, y, w, h = bbox
        center = (x + w / 2.0, y + h / 2.0)
        duplicate = False
        for other in kept:
            obox = list(other["bbox"])
            if _containment(bbox, obox) > limit:
                duplicate = True
                break
            ox, oy, ow, oh = obox
            if ox <= center[0] <= ox + ow and oy <= center[1] <= oy + oh:
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(prop)
    return kept


def _select_tray_quad(candidates: list[dict]) -> list[dict]:
    """Pick the four slot proposals arranged as a 2x2 grid."""
    if len(candidates) == 4:
        return list(candidates)
    if len(candidates) < 4:
        return []
    pool = sorted(candidates, key=lambda p: int(p.get("area") or 0), reverse=True)[:8]
    from itertools import combinations  # noqa: PLC0415

    best: tuple[float, list[dict]] | None = None
    for combo in combinations(pool, 4):
        centers = [_bbox_center(list(p["bbox"])) for p in combo]
        xs = sorted(c[0] for c in centers)
        ys = sorted(c[1] for c in centers)
        # A 2x2 grid has two close x pairs separated by a wide column gap and
        # two close y pairs separated by a wide row gap.
        within_x = [xs[1] - xs[0], xs[3] - xs[2]]
        within_y = [ys[1] - ys[0], ys[3] - ys[2]]
        col_gap = xs[2] - xs[1]
        row_gap = ys[2] - ys[1]
        if max(within_x) > 50 or col_gap < 60:
            continue
        if max(within_y) > 60 or row_gap < 90:
            continue
        spread = abs(within_x[0] - within_x[1]) + abs(within_y[0] - within_y[1])
        area = sum(int(p.get("area") or 0) for p in combo)
        score = float(area) - 4.0 * spread + 0.5 * (col_gap + row_gap)
        if best is None or score > best[0]:
            best = (score, list(combo))
    if best is not None:
        return best[1]
    # Fallback: the four largest proposals
    return pool[:4]


def _interior_features(image_bgr: Any, mask: Any) -> dict:
    """Colour features of a mask interior: coloured liquid vs blank slot."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    rgb = image_bgr[..., ::-1].astype(np.int16)
    kernel = np.ones((15, 15), np.uint8)
    interior = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
    if int(interior.sum()) < 50:
        interior = mask.astype(bool)
    if not interior.any():
        return {"chroma": 1.0, "white_core": 0.0}
    pixels = rgb[interior]
    saturation = pixels.max(axis=1) - pixels.min(axis=1)
    luminance = pixels.mean(axis=1)
    return {
        "chroma": float((saturation > CHROMA_THRESHOLD).mean()),
        "white_core": float(
            ((saturation < WHITE_CORE_SAT) & (luminance > WHITE_CORE_BRIGHT)).mean()
        ),
    }


def normalise_mask(
    mask: Any,
    bbox: list[int],
    size: int = NORM_SIZE,
    pad: int = NORM_PAD,
    drop_top: float = 0.0,
) -> Any:
    """Crop a mask to its bbox and fit it into a square, preserving aspect.

    ``drop_top`` discards that fraction of the top of the bbox before
    tight-cropping (used to compare container bodies below the cap/rim).
    """
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    x, y, w, h = [int(v) for v in bbox]
    w = max(1, w)
    h = max(1, h)
    crop = mask[y : y + h, x : x + w].astype(np.uint8)
    if drop_top > 0.0 and crop.size:
        cut = min(h - 1, int(round(h * drop_top)))
        crop = crop[cut:]
        ys, xs = np.where(crop > 0)
        if len(ys) > 0:
            crop = crop[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    ch, cw = crop.shape[:2]
    crop = crop * 255
    target_w = max(1, size - 2 * pad)
    target_h = max(1, size - 2 * pad)
    scale = min(target_w / max(1, cw), target_h / max(1, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((size, size), np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    out[oy : oy + nh, ox : ox + nw] = resized
    return out


def _mask_bbox(mask: Any) -> list[int]:
    """Tight bbox ``[x, y, w, h]`` of a non-empty mask."""
    import numpy as np  # noqa: PLC0415

    ys, xs = np.where(np.asarray(mask).astype(bool))
    if len(ys) == 0:
        return [0, 0, 0, 0]
    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max() - xs.min() + 1),
        int(ys.max() - ys.min() + 1),
    ]


def refine_silhouette(image_bgr: Any, mask: Any) -> Any:
    """Complete a SAM mask to the full drawn silhouette via its dark outline.

    SAM sometimes returns only the interior of a contour-only slot plus a
    separate cap proposal.  Dark outline pixels near the mask are added, the
    component overlapping the mask is closed, and its outer contour is
    filled so the result spans the whole drawn shape.
    """
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    m_full = mask.astype(bool)
    ys, xs = np.where(m_full)
    if len(ys) == 0:
        return m_full
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    height, width = m_full.shape
    rx0 = max(0, int(xs.min()) - REFINE_PAD)
    ry0 = max(0, int(ys.min()) - REFINE_PAD)
    rx1 = min(width, int(xs.max()) + 1 + REFINE_PAD)
    ry1 = min(height, int(ys.max()) + 1 + REFINE_PAD)
    m = m_full[ry0:ry1, rx0:rx1].astype(np.uint8)
    g = gray[ry0:ry1, rx0:rx1]
    dark = (g < REFINE_DARK_MAX).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    near = cv2.dilate(m, np.ones((REFINE_NEAR_KERNEL, REFINE_NEAR_KERNEL), np.uint8))
    grown = ((m > 0) | ((dark > 0) & (near > 0))).astype(np.uint8)
    grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels = cv2.connectedComponents(grown, connectivity=8)
    best_label = 0
    best_overlap = -1
    for label in range(1, count):
        overlap = int(((labels == label) & (m > 0)).sum())
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = label
    if best_label == 0:
        return m_full
    component = (labels == best_label).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(component)
    cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    out = np.zeros((height, width), bool)
    out[ry0:ry1, rx0:rx1] = filled.astype(bool)
    return out


def mask_iou(a: Any, b: Any) -> float:
    """Intersection over union of two boolean/uint8 masks."""
    import numpy as np  # noqa: PLC0415

    ba = np.asarray(a).astype(bool)
    bb = np.asarray(b).astype(bool)
    union = int((ba | bb).sum())
    if union <= 0:
        return 0.0
    return float((ba & bb).sum()) / float(union)


def _clickable_point(mask: Any) -> list[float]:
    """Interior point of a mask: maximum distance-transform pixel."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    idx = int(np.argmax(dist))
    if float(dist.ravel()[idx]) <= 0:
        ys, xs = np.where(mask)
        return [float(xs.mean()), float(ys.mean())]
    y, x = np.unravel_index(idx, dist.shape)
    return [float(x), float(y)]


def _mean_luma(image_bgr: Any, mask: Any) -> float:
    import numpy as np  # noqa: PLC0415

    rgb = image_bgr[..., ::-1].astype(np.float32)
    if not mask.any():
        return 255.0
    lum = rgb[mask].mean(axis=1)
    return float(lum.mean())


def _find_badge(props: list[dict], unpack, image_bgr: Any) -> dict | None:
    best = None
    best_score = -1e9
    for prop in props:
        x, y, w, h = prop["bbox"]
        if not (BADGE_W[0] <= w <= BADGE_W[1] and BADGE_H[0] <= h <= BADGE_H[1]):
            continue
        aspect = w / float(max(h, 1))
        if not (BADGE_ASPECT[0] <= aspect <= BADGE_ASPECT[1]):
            continue
        mask = unpack(prop)
        luma = _mean_luma(image_bgr, mask)
        if luma > BADGE_MAX_LUMA:
            continue
        # Prefer the most badge-like aspect (~2.8) and largest area
        score = float(prop.get("area") or 0) - 500.0 * abs(aspect - 2.8)
        if score > best_score:
            best_score = score
            best = prop
    return best


def _shape_parts(props: list[dict], badge_bbox: list[int]) -> list[dict]:
    """Candidate SAM masks that can be a slot body, a cap or a movable object."""
    out = []
    for prop in props:
        x, y, w, h = prop["bbox"]
        area = int(prop.get("area") or 0)
        if not (PART_W[0] <= w <= PART_W[1] and PART_H[0] <= h <= PART_H[1]):
            continue
        if not (PART_AREA[0] <= area <= PART_AREA[1]):
            continue
        # Skip the Move overlay card / badge itself.
        if _containment(badge_bbox, list(prop["bbox"])) > 0.8:
            continue
        if list(prop["bbox"]) == list(badge_bbox):
            continue
        out.append(prop)
    return out


def _same_shape_part(a: list[int], b: list[int]) -> bool:
    """True when two SAM proposals are parts of the same drawn object."""
    if _containment(a, b) > PART_CONTAINMENT or _containment(b, a) > PART_CONTAINMENT:
        return True
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x_overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    min_width = float(min(aw, bw))
    if min_width <= 0:
        return False
    vertical_gap = max(0, max(ay, by) - min(ay + ah, by + bh))
    return (x_overlap / min_width) >= PART_X_OVERLAP and vertical_gap <= PART_H_GAP


def _full_shape_ok(bbox: list[int], area: int) -> bool:
    x, y, w, h = bbox
    return (
        SHAPE_W[0] <= w <= SHAPE_W[1]
        and SHAPE_H[0] <= h <= SHAPE_H[1]
        and SHAPE_AREA[0] <= area <= SHAPE_AREA[1]
    )


def _shape_silhouettes(parts: list[dict], unpack) -> list[dict]:
    """Group SAM parts into complete object silhouettes.

    Prefers a single proposal that already spans the whole object; only falls
    back to unioning a cap + body pair when SAM split the object.
    """
    import numpy as np  # noqa: PLC0415

    n = len(parts)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _same_shape_part(list(parts[i]["bbox"]), list(parts[j]["bbox"])):
                parent[find(i)] = find(j)

    groups: dict[int, list[dict]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(parts[i])

    silhouettes: list[dict] = []
    for group in groups.values():
        complete = [
            p for p in group if _full_shape_ok(list(p["bbox"]), int(p.get("area") or 0))
        ]
        if complete:
            best = max(complete, key=lambda p: int(p.get("area") or 0))
            silhouettes.append(
                {
                    "bbox": [int(v) for v in best["bbox"]],
                    "area": int(best.get("area") or 0),
                    "mask": unpack(best),
                    "source": "proposal",
                }
            )
            continue
        union = None
        for prop in group:
            mask = unpack(prop).astype(bool)
            union = mask if union is None else (union | mask)
        if union is None or not union.any():
            continue
        ys, xs = np.where(union)
        bbox = [
            int(xs.min()),
            int(ys.min()),
            int(xs.max() - xs.min() + 1),
            int(ys.max() - ys.min() + 1),
        ]
        area = int(union.sum())
        if not _full_shape_ok(bbox, area):
            continue
        silhouettes.append(
            {
                "bbox": bbox,
                "area": area,
                "mask": union,
                "source": "union",
            }
        )
    return silhouettes


def analyze_shape_drag(image_bgr: Any, prompt: str = "", debug_path: str | None = None) -> dict:
    """Analyse one shape-drag board.

    Returns ``{prompt, drag: {from: [x, y], to: [x, y]}, detail}`` with points
    in canvas-backing coordinates, or an empty ``drag`` when the board cannot
    be read confidently.
    """
    if image_bgr is None:
        return {"prompt": prompt, "drag": {}, "detail": {"reason": "no image"}}
    if prompt and not is_shape_drag_prompt(prompt):
        return {"prompt": prompt, "drag": {}, "detail": {"reason": "unsupported prompt"}}

    try:
        import numpy as np  # noqa: PLC0415
        from steamgen.solvers import icons  # noqa: PLC0415

        props = icons._sam_proposals(image_bgr)
        unpack = icons._unpack
    except Exception as exc:  # noqa: BLE001
        return {
            "prompt": prompt,
            "drag": {},
            "detail": {"reason": f"SAM unavailable: {exc!r}"},
        }

    badge = _find_badge(props, unpack, image_bgr)
    if badge is None:
        return {"prompt": prompt, "drag": {}, "detail": {"reason": "Move badge not found"}}

    bx, by, bw, bh = [int(v) for v in badge["bbox"]]
    badge_cx = bx + bw / 2.0
    badge_bbox = [bx, by, bw, bh]
    parts = _shape_parts(props, badge_bbox)
    shapes = _shape_silhouettes(parts, unpack)

    mover_candidates = []
    tray_candidates = []
    for item in shapes:
        x, y, w, h = item["bbox"]
        cx, cy = _bbox_center(list(item["bbox"]))
        in_mover_zone = (
            badge_cx - 70 <= cx <= badge_cx + 70
            and by + bh - 20 <= y <= by + bh + 260
        )
        if in_mover_zone:
            mover_candidates.append(item)
        else:
            tray_candidates.append(item)

    if not mover_candidates:
        return {"prompt": prompt, "drag": {}, "detail": {"reason": "movable object not found"}}
    mover = max(mover_candidates, key=lambda item: int(item.get("area") or 0))
    tray = _select_tray_quad(_dedupe_by_containment(tray_candidates))
    if len(tray) != 4:
        return {
            "prompt": prompt,
            "drag": {},
            "detail": {
                "reason": f"expected 4 tray slots, found {len(tray)}",
                "badge_bbox": [bx, by, bw, bh],
                "mover_bbox": list(mover["bbox"]),
            },
        }

    mover_mask = mover["mask"]
    mover_refined = refine_silhouette(image_bgr, mover_mask)
    mover_refined_bbox = _mask_bbox(mover_refined)
    mover_norm = normalise_mask(
        mover_refined, mover_refined_bbox, drop_top=MATCH_DROP_TOP
    )

    slots = []
    for item in tray:
        mask = item["mask"]
        features = _interior_features(image_bgr, mask)
        refined = refine_silhouette(image_bgr, mask)
        refined_bbox = _mask_bbox(refined)
        norm = normalise_mask(refined, refined_bbox, drop_top=MATCH_DROP_TOP)
        iou = mask_iou(mover_norm, norm)
        is_empty = (
            features["chroma"] < EMPTY_CHROMA_FRAC
            and features["white_core"] > EMPTY_WHITE_CORE
        )
        slots.append(
            {
                "bbox": [int(v) for v in item["bbox"]],
                "refined_bbox": refined_bbox,
                "area": int(item.get("area") or 0),
                "source": item.get("source", "proposal"),
                "chroma": round(features["chroma"], 4),
                "white_core": round(features["white_core"], 4),
                "empty": bool(is_empty),
                "iou": round(iou, 4),
                "point": _clickable_point(mask),
                "refined": refined,
                "item": item,
            }
        )

    empty_slots = [slot for slot in slots if slot["empty"]]
    ranked_all = sorted(slots, key=lambda slot: slot["iou"], reverse=True)
    ranked_empty = sorted(empty_slots, key=lambda slot: slot["iou"], reverse=True)
    if ranked_empty and (
        ranked_all[0]["empty"]
        or float(ranked_all[0]["iou"]) - float(ranked_empty[0]["iou"])
        <= EMPTY_FALLBACK_MARGIN
    ):
        # Trust empty-slot matching; fall back to all slots only when a
        # non-empty candidate is clearly the better shape match.
        ranked = ranked_empty
    else:
        ranked = ranked_all
    chosen = ranked[0]
    runner_up = ranked[1]["iou"] if len(ranked) > 1 else 0.0
    margin = float(chosen["iou"]) - float(runner_up)

    start = _clickable_point(mover_mask)
    end = list(chosen["point"])

    if debug_path:
        try:
            import cv2  # noqa: PLC0415

            debug = image_bgr.copy()
            cv2.rectangle(debug, (bx, by), (bx + bw, by + bh), (255, 0, 255), 3)
            mover_contours, _ = cv2.findContours(
                mover_refined.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            cv2.drawContours(debug, mover_contours, -1, (255, 255, 0), 1)
            mx, my, mw, mh = [int(v) for v in mover["bbox"]]
            cv2.rectangle(debug, (mx, my), (mx + mw, my + mh), (0, 255, 0), 3)
            for slot in slots:
                sx, sy, sw, sh = slot["bbox"]
                color = (0, 200, 255) if slot["empty"] else (150, 150, 150)
                if slot is chosen:
                    color = (0, 255, 0)
                cv2.rectangle(debug, (sx, sy), (sx + sw, sy + sh), color, 3)
                slot_contours, _ = cv2.findContours(
                    slot["refined"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                )
                cv2.drawContours(debug, slot_contours, -1, (255, 255, 0), 1)
                cv2.putText(
                    debug,
                    f"{slot['iou']:.2f}{'E' if slot['empty'] else 'F'}",
                    (sx, max(20, sy - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )
            cv2.arrowedLine(
                debug,
                (int(start[0]), int(start[1])),
                (int(end[0]), int(end[1])),
                (0, 0, 255),
                4,
                tipLength=0.04,
            )
            cv2.circle(debug, (int(end[0]), int(end[1])), 8, (0, 0, 255), -1)
            cv2.imwrite(debug_path, debug)
        except Exception:  # noqa: BLE001
            pass

    detail = {
        "prompt": prompt,
        "badge_bbox": [bx, by, bw, bh],
        "mover": {
            "bbox": [int(v) for v in mover["bbox"]],
            "refined_bbox": mover_refined_bbox,
            "area": int(mover.get("area") or 0),
        },
        "slots": [
            {k: v for k, v in slot.items() if k not in ("item", "point", "refined")}
            for slot in slots
        ],
        "empty_count": len(empty_slots),
        "chosen_bbox": list(chosen["bbox"]),
        "iou_margin": round(margin, 4),
        "from": [round(float(start[0]), 1), round(float(start[1]), 1)],
        "to": [round(float(end[0]), 1), round(float(end[1]), 1)],
        "reason": "",
    }
    return {
        "prompt": prompt,
        "drag": {
            "from": [round(float(start[0]), 1), round(float(start[1]), 1)],
            "to": [round(float(end[0]), 1), round(float(end[1]), 1)],
        },
        "detail": detail,
    }
