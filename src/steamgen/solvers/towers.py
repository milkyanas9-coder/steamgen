"""Solver for hCaptcha's "Click on the TWO shortest towers" canvas board.

The canvas shows several stacks of blocks ("towers") over the same patterned
background used by the other Riot boards.  The prompt asks for the N shortest
(or tallest) towers.  SAM segments each complete stack cleanly; the solver
keeps tower-shaped masks, ranks them by pixel height (bounding-box height) and
clicks the centre of the largest inscribed circle inside each selected mask.

Coordinates are 1000x940 canvas backing coordinates, ROI ``(20, 270, 980, 910)``
matching the other Riot canvas families.
"""

from __future__ import annotations

import re
from typing import Any, Callable

import cv2
import numpy as np

ROI = (20, 270, 980, 910)
ROI_X0, ROI_Y0 = ROI[0], ROI[1]
ROI_W = ROI[2] - ROI[0]
ROI_H = ROI[3] - ROI[1]

# Tower-shaped SAM masks (ROI pixels).  A single-block tower is roughly
# 100x75 with ~0.75 fill, so the lower bounds must include it; per-block
# proposals inside taller stacks collapse onto the stack mask via overlap.
MIN_WIDTH = 75
MAX_WIDTH = 175
MIN_HEIGHT = 45
MAX_HEIGHT = 330
MIN_AREA = 2500
MAX_AREA = 45000
MIN_FILL = 0.70
# Tower masks contain the high-contrast block outlines/texture (live masks
# average Sobel magnitude 70-100); patterned-background SAM patches average
# ~16-24 and are rejected here even when their bbox/fill looks plausible.
MIN_EDGE = 45.0
BORDER = 10

_COUNT_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}
_TOWER_RE = re.compile(r"\btowers?\b", re.IGNORECASE)
_SHORT_RE = re.compile(
    r"\b(?:shortest|shorter|short|lowest|smallest)\b", re.IGNORECASE
)
_TALL_RE = re.compile(
    r"\b(?:tallest|taller|tall|longest|largest|highest)\b", re.IGNORECASE
)

__all__ = ["analyze_towers", "parse_tower_prompt"]


def parse_tower_prompt(prompt: str) -> tuple[str, int]:
    """Return ``("shortest"|"tallest", count)`` or ``("", 0)`` if unsupported."""
    text = prompt or ""
    if not _TOWER_RE.search(text):
        return "", 0
    if _SHORT_RE.search(text):
        direction = "shortest"
    elif _TALL_RE.search(text):
        direction = "tallest"
    else:
        return "", 0
    match = re.search(r"\b(one|two|three|four|five|six)\b", text, re.IGNORECASE)
    if match:
        count = _COUNT_WORDS[match.group(1).lower()]
    else:
        match = re.search(r"\b([1-6])\b", text)
        count = int(match.group(1)) if match else 2
    return direction, max(1, count)


def _mask_overlap(first: np.ndarray, second: np.ndarray) -> float:
    intersection = int(np.logical_and(first, second).sum())
    if intersection <= 0:
        return 0.0
    smaller = min(int(first.sum()), int(second.sum()))
    return intersection / float(max(smaller, 1))


def _default_masks_provider(roi: np.ndarray) -> list[np.ndarray]:
    from steamgen.solvers.lines import _sam_masks  # noqa: PLC0415

    return _sam_masks(roi)


def _click_point(mask: np.ndarray) -> tuple[float, float]:
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return float(x + ROI_X0), float(y + ROI_Y0)


def analyze_towers(
    canvas_bgr: np.ndarray,
    prompt: str,
    *,
    masks_provider: Callable[[np.ndarray], list[np.ndarray]] | None = None,
    debug_path: str | None = None,
) -> dict[str, Any]:
    """Rank tower masks by height and return click points for the extremes."""
    direction, count = parse_tower_prompt(prompt)
    detail: dict[str, Any] = {
        "prompt": prompt,
        "direction": direction,
        "count": count,
        "candidates": [],
        "selected": [],
        "points": [],
        "reason": "",
    }
    if not direction:
        detail["reason"] = "unsupported towers prompt"
        return detail
    if canvas_bgr is None or getattr(canvas_bgr, "size", 0) == 0:
        detail["reason"] = "canvas image missing"
        return detail
    if canvas_bgr.shape[0] < ROI[3] or canvas_bgr.shape[1] < ROI[2]:
        detail["reason"] = "canvas smaller than expected"
        return detail

    roi = np.ascontiguousarray(canvas_bgr[ROI_Y0:ROI[3], ROI_X0:ROI[2]])
    provider = masks_provider or _default_masks_provider
    try:
        masks = provider(roi)
    except Exception as exc:  # noqa: BLE001 - fail closed when SAM is unavailable
        detail["reason"] = f"tower masks unavailable: {type(exc).__name__}"
        return detail
    if not masks:
        detail["reason"] = "no tower masks"
        return detail

    raw: list[dict[str, Any]] = []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    grad = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    for mask in masks:
        mask = np.asarray(mask).astype(bool)
        if mask.shape != (ROI_H, ROI_W):
            continue
        area = int(mask.sum())
        if not (MIN_AREA <= area <= MAX_AREA):
            continue
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        if not (MIN_WIDTH <= w <= MAX_WIDTH and MIN_HEIGHT <= h <= MAX_HEIGHT):
            continue
        fill = area / float(max(w * h, 1))
        if fill < MIN_FILL:
            continue
        if (
            x <= BORDER
            or y <= BORDER
            or x + w >= ROI_W - BORDER
            or y + h >= ROI_H - BORDER
        ):
            continue
        edge = float(grad[mask].mean())
        if edge < MIN_EDGE:
            continue
        raw.append(
            {
                "mask": mask,
                "bbox": [int(x), int(y), int(w), int(h)],
                "area": area,
                "fill": round(fill, 4),
                "edge": round(edge, 1),
                "height": int(h),
            }
        )

    # Collapse duplicate/contained proposals, largest first.
    kept: list[dict[str, Any]] = []
    for candidate in sorted(raw, key=lambda item: -item["area"]):
        if any(_mask_overlap(candidate["mask"], other["mask"]) >= 0.70 for other in kept):
            continue
        kept.append(candidate)

    if len(kept) < count:
        detail["reason"] = f"found {len(kept)} towers but prompt asks for {count}"
        return detail

    reverse = direction == "tallest"
    ordered = sorted(kept, key=lambda item: item["height"], reverse=reverse)
    chosen = ordered[:count]

    for index, candidate in enumerate(kept):
        x, y, w, h = candidate["bbox"]
        detail["candidates"].append(
            {
                "index": index,
                "bbox": [x, y, w, h],
                "height": candidate["height"],
                "area": candidate["area"],
                "fill": candidate["fill"],
                "edge": candidate["edge"],
                "click": [
                    round(value, 1) for value in _click_point(candidate["mask"])
                ],
            }
        )

    # Return clicks in x order so the plan is deterministic and human-like.
    chosen_sorted = sorted(chosen, key=lambda item: item["bbox"][0])
    for candidate in chosen_sorted:
        point = _click_point(candidate["mask"])
        candidate["click"] = [round(point[0], 1), round(point[1], 1)]
        detail["points"].append([round(point[0], 1), round(point[1], 1)])
        detail["selected"].append(
            {
                "bbox": candidate["bbox"],
                "height": candidate["height"],
                "click": candidate["click"],
            }
        )

    if debug_path:
        import os  # noqa: PLC0415

        os.makedirs(os.path.dirname(os.path.abspath(debug_path)), exist_ok=True)
        vis = roi.copy()
        for candidate in kept:
            x, y, w, h = candidate["bbox"]
            is_chosen = any(candidate is item for item in chosen)
            colour = (0, 0, 255) if is_chosen else (255, 180, 0)
            cv2.rectangle(vis, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(
                vis,
                str(h),
                (x + 4, max(18, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                colour,
                2,
            )
        for point in detail["points"]:
            cv2.circle(
                vis,
                (int(round(point[0] - ROI_X0)), int(round(point[1] - ROI_Y0))),
                7,
                (0, 0, 255),
                -1,
            )
        cv2.imwrite(debug_path, vis)

    return detail
