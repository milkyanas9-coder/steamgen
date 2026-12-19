"""Electricity point-board solver: SAM proposals + iron prototypes + CLIP mass.

Point tasks (request_type=image_label_area_select, shape_type=point) render a
520x570 widget: prompt bar at the top, an image strip at (20,140,480,320), and a
footer with Verify/Next.  The image strip is scaled 2x into the solver's
1000x940 canvas ROI (20,270,980,910), so clicks map back with

    frame_x = rect_x + (canvas_x - ox) / scale
    frame_y = rect_y + (canvas_y - oy) / scale

Selection is a union of two signals:

* near-exact matches to the captured iron/robot/battery/vacuum prototypes
  (the iron variants seen in real boards score 0.93-0.94; decoys stay <0.80),
* CLIP class-softmax electric mass over the 21 electricity classes (catches
  lamps, toothbrushes, flashlights and unseen appliances; threshold 0.70 keeps
  the strongest known decoys - suitcase 0.675, bucket 0.0 - out).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from steamgen.solvers.icons import (
    ROI_BOTTOM,
    ROI_LEFT,
    ROI_RIGHT,
    ROI_TOP,
    _encode_patches,
    _encode_texts,
    _normalize,
    analyze_icons,
)

CANVAS_W, CANVAS_H = 1000, 940
ROI_W = ROI_RIGHT - ROI_LEFT
ROI_H = ROI_BOTTOM - ROI_TOP

PROTO_FLOOR = 0.86
PROTO_STRONG = 0.90
MASS_FLOOR = 0.70
MARGIN_FLOOR = 0.65
TOP_ELECTRIC_FLOOR = 0.25
MIN_SHARP = 25.0
MIN_BBOX_AREA = 6000
MAX_BBOX_AREA = 45000
MAX_BBOX_SIDE = 230
# Trusted prototype kinds.  Hangers are captured prototypes too, but only to
# veto them; they are a recurring non-electric decoy on these boards.
ELECTRIC_KINDS = {"iron", "robot", "battery", "vacuum", "controller"}
BLACKLIST_KINDS = {"hanger"}
BLACKLIST_FLOOR = 0.80

CLASSES: dict[str, list[str]] = {
    "microwave": ["a photo of a microwave oven", "a cartoon microwave", "a microwave"],
    "grater": ["a photo of a cheese grater", "a cartoon cheese grater", "a grater"],
    "iron": ["a photo of an electric iron", "a cartoon clothes iron", "a clothes iron"],
    "boot": ["a photo of a rain boot", "a cartoon boot", "a boot"],
    "hammer": ["a photo of a hammer", "a cartoon hammer", "a hammer"],
    "salt shaker": ["a photo of a salt shaker", "a cartoon salt shaker", "a salt shaker"],
    "squeezer": ["a photo of a citrus squeezer", "a cartoon lemon squeezer", "a manual juicer"],
    "bucket": ["a photo of a bucket", "a cartoon bucket", "a bucket"],
    "lamp": ["a photo of a hanging lamp", "a cartoon lamp", "a lamp"],
    "flashlight": ["a photo of a flashlight", "a cartoon flashlight", "a flashlight"],
    "fan": ["a photo of an electric fan", "a cartoon fan", "a fan"],
    "kettle": ["a photo of an electric kettle", "a cartoon kettle", "a kettle"],
    "vacuum": ["a photo of a vacuum cleaner", "a cartoon vacuum", "a vacuum cleaner"],
    "radio": ["a photo of a radio", "a cartoon radio", "a radio"],
    "battery": ["a photo of a battery", "a cartoon battery", "a battery"],
    "clock": ["a photo of a clock", "a cartoon clock", "a clock"],
    "camera": ["a photo of a camera", "a cartoon camera", "a camera"],
    "phone": ["a photo of a telephone", "a cartoon telephone", "a telephone"],
    "hair dryer": ["a photo of a hair dryer", "a cartoon hair dryer", "a hair dryer"],
    "robot": ["a photo of a robot", "a cartoon robot", "a toy robot that runs on electricity"],
    # Recurring decoys on the point boards.  The toothbrush sticker is a
    # manual toothbrush; CLIP otherwise calls it "electric" purely from shape.
    "controller": [
        "a photo of a video game controller",
        "a cartoon game controller",
        "a game controller",
    ],
    "clothes hanger": [
        "a photo of a clothes hanger",
        "a cartoon clothes hanger",
        "a clothes hanger with a hook",
    ],
    "toothbrush": ["a photo of a manual toothbrush", "a cartoon toothbrush", "a toothbrush"],
    "suitcase": ["a photo of a suitcase", "a cartoon suitcase", "a suitcase"],
    "milk carton": ["a photo of a milk carton", "a cartoon milk carton", "a milk carton"],
}
ELECTRIC = {
    "microwave", "iron", "lamp", "flashlight", "fan", "kettle",
    "vacuum", "radio", "battery", "clock", "camera", "phone", "hair dryer",
    "robot", "controller",
}
_EVERY_RE = None

_CLASS_NAMES: list[str] | None = None
_CLASS_EMB: torch.Tensor | None = None
_ELECTRIC_IDX: list[int] | None = None


def detect_image_rect(frame: np.ndarray) -> tuple[int, int, int, int]:
    """Find the photo strip inside a point-task widget screenshot.

    The widget has a teal prompt bar on top, a white gap, then the collage.
    Saturation isolates the collage from both the flat header and the white
    footer; the threshold is deliberately low because some boards use pastel
    photos.  520x570 Steam boards resolve to the exact (20, 145, 480, 320)
    strip, while demo/other layouts are measured from the pixels.
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].astype(np.float32)
    margin = max(2, int(w * 0.04))
    rows = sat[:, margin : w - margin].mean(1)

    segs: list[tuple[int, int]] = []
    start = None
    for y in range(max(80, int(h * 0.12)), h):
        if rows[y] > 25:
            if start is None:
                start = y
        elif start is not None:
            if y - start >= 120:
                segs.append((start, y - 1))
            start = None
    if start is not None and h - start >= 120:
        segs.append((start, h - 1))

    fallback_h = min(320, max(120, h - 150))
    if not segs:
        return (20, max(120, h // 3), max(300, w - 40), fallback_h)

    y0, y1 = max(segs, key=lambda s: s[1] - s[0])

    band = sat[y0 : y1 + 1]
    cols = band.mean(0)
    xs = np.where(cols > 25)[0]
    if len(xs) == 0:
        return (20, y0, w - 40, y1 - y0 + 1)
    x0, x1 = int(xs.min()), int(xs.max())

    rect = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    if rect[2] < 300 or rect[3] < 180:
        return (20, max(120, h // 3), max(300, w - 40), fallback_h)
    return rect


def _class_embeddings():
    global _CLASS_NAMES, _CLASS_EMB, _ELECTRIC_IDX
    if _CLASS_EMB is not None:
        return _CLASS_NAMES, _CLASS_EMB, _ELECTRIC_IDX
    names = list(CLASSES)
    texts, owner = [], []
    for cls, prompts in CLASSES.items():
        texts.extend(prompts)
        owner.extend([cls] * len(prompts))
    with torch.inference_mode():
        emb = _encode_texts(tuple(texts))
    class_emb = torch.stack(
        [
            _normalize(emb[[i for i, o in enumerate(owner) if o == cls]].mean(0, keepdim=True))
            for cls in names
        ]
    ).squeeze(1)
    _CLASS_NAMES = names
    _CLASS_EMB = class_emb
    _ELECTRIC_IDX = [i for i, c in enumerate(names) if c in ELECTRIC]
    return names, class_emb, _ELECTRIC_IDX


def fit_image(
    frame: np.ndarray, rect: tuple[int, int, int, int]
) -> tuple[np.ndarray, dict[str, Any]]:
    """Letterbox the point image strip into the solver canvas ROI (2x for 480x320)."""
    x, y, w, h = rect
    crop = frame[y : y + h, x : x + w]
    scale = min(ROI_W / crop.shape[1], ROI_H / crop.shape[0])
    nw, nh = int(round(crop.shape[1] * scale)), int(round(crop.shape[0] * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((CANVAS_H, CANVAS_W, 3), 120, np.uint8)
    ox = ROI_LEFT + (ROI_W - nw) // 2
    oy = ROI_TOP + (ROI_H - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas, {"scale": scale, "ox": ox, "oy": oy, "rect": rect}


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / max(1, aw * ah + bw * bh - inter)


def _contains(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> bool:
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    return ox <= ix and oy <= iy and ox + ow >= ix + iw and oy + oh >= iy + ih


def _dedupe(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keep: list[dict[str, Any]] = []
    for cand in cands:
        bb = cand["bbox"]
        drop = False
        for other in keep:
            ob = other["bbox"]
            if _iou(bb, ob) > 0.20:
                drop = True
                break
            if _contains(ob, bb) or _contains(bb, ob):
                drop = True
                break
        if not drop:
            keep.append(cand)
    return keep


def _bbox_patch(canvas: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 6) -> np.ndarray:
    x, y, w, h = bbox
    hgt, wid = canvas.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(wid, x + w + pad), min(hgt, y + h + pad)
    return canvas[y0:y1, x0:x1]


def analyze_point_board(
    frame: np.ndarray,
    prompt: str,
    rect: tuple[int, int, int, int] | None = None,
    *,
    debug_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return selections for a point board in frame and canvas coordinates."""
    if rect is None:
        rect = detect_image_rect(frame)
    canvas, mapping = fit_image(frame, rect)
    analysis = analyze_icons(canvas, prompt)
    proposals = analysis.get("proposals", [])
    if not proposals:
        return {"prompt": prompt, "mapping": mapping, "picks": [], "proposals": []}

    patches = [_bbox_patch(canvas, p["bbox"]) for p in proposals]
    names, class_emb, eidx = _class_embeddings()
    with torch.inference_mode():
        feats = _encode_patches(patches)
        probs = (100.0 * feats @ class_emb.T).softmax(-1).cpu().numpy()

    mass = probs[:, eidx].sum(1)
    top = probs.argmax(1)
    top_electric = np.array(
        [max(float(probs[k, j]) for j in eidx) for k in range(len(proposals))]
    )

    # High-confidence decoy ROIs (e.g. a captured clothes hanger).  SAM often
    # proposes a smaller sub-region inside the decoy whose own prototype score
    # is below the blacklist floor; veto anything centred in a decoy ROI.
    black_rois: list[tuple[int, int, int, int]] = []
    for prop in proposals:
        _x, _y, _w, _h = prop["bbox"]
        if (
            str(prop.get("proto_kind", "")) in BLACKLIST_KINDS
            and float(prop.get("proto_sim", -1.0)) >= BLACKLIST_FLOOR
        ):
            black_rois.append(prop["bbox"])
    black_rois_roi = [
        p.get("roi_bbox", p["bbox"])
        for p in proposals
        if str(p.get("proto_kind", "")) in BLACKLIST_KINDS
        and float(p.get("proto_sim", -1.0)) >= BLACKLIST_FLOOR
    ]

    def _inside_decoy(r: tuple[int, int, int, int]) -> bool:
        cx, cy = r[0] + r[2] / 2.0, r[1] + r[3] / 2.0
        for bx, by, bw, bh in black_rois + black_rois_roi:
            if bx - 4 <= cx <= bx + bw + 4 and by - 4 <= cy <= by + bh + 4:
                return True
        return False

    cands: list[dict[str, Any]] = []
    for k, prop in enumerate(proposals):
        proto = float(prop.get("proto_sim", -1.0))
        kind = str(prop.get("proto_kind", ""))
        _x, _y, _w, _h = prop["bbox"]
        if float(prop.get("sharpness", 0.0)) < MIN_SHARP:
            continue
        if _w * _h < MIN_BBOX_AREA:
            continue
        if kind in BLACKLIST_KINDS and proto >= BLACKLIST_FLOOR:
            continue
        if _inside_decoy(prop["bbox"]):
            continue
        proto_hit = proto >= PROTO_FLOOR and (not kind or kind in ELECTRIC_KINDS)
        mass_hit = float(mass[k]) >= MASS_FLOOR and float(top_electric[k]) >= 0.12
        if not (proto_hit or mass_hit):
            continue
        x, y, w, h = prop["bbox"]
        cands.append(
            {
                "bbox": prop["bbox"],
                "roi_bbox": prop.get("roi_bbox", prop["bbox"]),
                "proto_kind": kind,
                "proto_sim": proto,
                "mass": float(mass[k]),
                "top": names[int(top[k])],
                "top_p": float(probs[k, top[k]]),
                "top_electric": float(top_electric[k]),
                "area": int(prop.get("area", w * h)),
                "proto_hit": proto_hit,
                "mass_hit": mass_hit,
                "point": (x + w / 2.0, y + h / 2.0),
            }
        )

    every = bool(__import__("re").search(r"\b(every|all|each)\b", prompt or "", __import__("re").I))
    if every:
        cands.sort(key=lambda c: (-c["proto_sim"], -c["mass"], -c["area"]))
        picks = _dedupe(cands)
    else:
        strong = [c for c in cands if c["proto_hit"] and c["proto_sim"] >= PROTO_STRONG]
        if strong:
            pool = strong
            picks = [max(pool, key=lambda c: c["proto_sim"])]
        elif cands:
            picks = [max(cands, key=lambda c: (c["mass"], c["proto_sim"]))]
        else:
            picks = []

    if not picks and proposals:
        # min_shapes_per_image == 1: never submit an empty board.  Pick the
        # single most electricity-looking proposal and let hCaptcha grade it.
        best = max(
            (
                {
                    "bbox": p["bbox"],
                    "roi_bbox": p.get("roi_bbox", p["bbox"]),
                    "proto_kind": str(p.get("proto_kind", "")),
                    "proto_sim": float(p.get("proto_sim", -1.0)),
                    "mass": float(mass[k]),
                    "top": names[int(top[k])],
                    "top_p": float(probs[k, top[k]]),
                    "top_electric": float(top_electric[k]),
                    "area": int(p.get("area", p["bbox"][2] * p["bbox"][3])),
                    "proto_hit": float(p.get("proto_sim", -1.0)) >= PROTO_FLOOR,
                    "mass_hit": float(mass[k]) >= MASS_FLOOR,
                    "point": (
                        p["bbox"][0] + p["bbox"][2] / 2.0,
                        p["bbox"][1] + p["bbox"][3] / 2.0,
                    ),
                }
                for k, p in enumerate(proposals)
            ),
            key=lambda c: (c["mass"], c["proto_sim"]),
        )
        picks = [best]

    # canvas click point -> frame coordinates
    for pick in picks:
        cx, cy = pick["point"]
        pick["frame_point"] = (
            round(rect[0] + (cx - mapping["ox"]) / mapping["scale"], 2),
            round(rect[1] + (cy - mapping["oy"]) / mapping["scale"], 2),
        )

    if debug_path is not None:
        vis = canvas.copy()
        for prop in proposals:
            x, y, w, h = prop["bbox"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (150, 150, 150), 1)
        for pick in picks:
            x, y, w, h = pick["bbox"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 220, 0), 3)
            cv2.circle(vis, (int(pick["point"][0]), int(pick["point"][1])), 6, (0, 0, 255), -1)
            cv2.putText(
                vis,
                f"{pick['proto_kind']} {pick['proto_sim']:.2f} m={pick['mass']:.2f}",
                (x, max(14, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        Path(debug_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_path), vis)

    return {
        "prompt": prompt,
        "mapping": mapping,
        "every": every,
        "picks": picks,
        "proposals": proposals,
    }


def main(argv: list[str]) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--rect", default=None)
    ap.add_argument("--debug", default=None)
    args = ap.parse_args(argv)

    rect = tuple(int(v) for v in args.rect.split(",")) if args.rect else None
    frame = cv2.imread(args.board)
    if frame is None:
        raise SystemExit(f"cannot read {args.board}")
    res = analyze_point_board(frame, args.prompt, rect, debug_path=args.debug)
    slim = {
        "every": res["every"],
        "mapping": res["mapping"],
        "picks": [
            {
                "rel": p["point"],
                "frame": p["frame_point"],
                "bbox": p["bbox"],
                "proto": [p["proto_kind"], round(p["proto_sim"], 3)],
                "mass": round(p["mass"], 3),
                "top": p["top"],
                "top_p": round(p["top_p"], 3),
            }
            for p in res["picks"]
        ],
    }
    print(json.dumps(slim, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
