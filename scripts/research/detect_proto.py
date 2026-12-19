"""Prototype sticker detector for hCaptcha photo-scene area-select tasks."""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path

ROI = (20, 260, 980, 920)  # canvas px


def stretch(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.float32)
    lo, hi = np.percentile(m, 1), np.percentile(m, 99)
    return np.clip((m - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def local_std(gray: np.ndarray, k: int = 9) -> np.ndarray:
    g = gray.astype(np.float32)
    m = cv2.blur(g, (k, k))
    m2 = cv2.blur(g * g, (k, k))
    return np.sqrt(np.maximum(m2 - m * m, 0))


def whiteness(bgr: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(bgr.astype(np.float32))
    mn = np.minimum(np.minimum(b, g), r)
    mx = np.maximum(np.maximum(b, g), r)
    sat = (mx - mn) / (mx + 1e-3)
    return np.clip((mn - 110) / 110.0, 0, 1) * np.clip((0.55 - sat) / 0.55, 0, 1)


def sticker_score(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ls = local_std(gray, 9)
    flat = 1.0 - np.clip(ls / 20.0, 0, 1)
    wh = whiteness(bgr)
    # stickers are flat/translucent and often white-edged; soften edges
    score = flat * (0.35 + 0.65 * wh)
    return cv2.GaussianBlur(score, (0, 0), 3)


def detect(canvas: np.ndarray, debug: Path | None = None) -> list[dict]:
    x0, y0, x1, y1 = ROI
    roi = canvas[y0:y1, x0:x1]
    score = sticker_score(roi)
    m = stretch(score)
    # threshold: keep strongest ~; tune
    th = max(120, int(np.percentile(m, 92)))
    mask = (m >= th).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw < 45 or bh < 45 or bw > 260 or bh > 260:
            continue
        if area < 1800 or area > 40000:
            continue
        ar = bw / max(bh, 1)
        if ar < 0.45 or ar > 2.2:
            continue
        # click point: max score inside component
        comp = labels == i
        ys, xs = np.nonzero(comp)
        if len(xs) == 0:
            continue
        vals = m[ys, xs]
        k = int(np.argmax(vals))
        cx, cy = float(xs[k] + x0), float(ys[k] + y0)
        out.append(
            {
                "bbox": (int(x + x0), int(y + y0), int(bw), int(bh)),
                "center": (cx, cy),
                "area": int(area),
                "score": float(vals[k]),
            }
        )
    # merge heavily overlapping boxes
    merged: list[dict] = []
    for b in sorted(out, key=lambda d: -d["area"]):
        bx, by, bw, bh = b["bbox"]
        keep = True
        for o in merged:
            ox, oy, ow, oh = o["bbox"]
            ix = max(0, min(bx + bw, ox + ow) - max(bx, ox))
            iy = max(0, min(by + bh, oy + oh) - max(by, oy))
            inter = ix * iy
            if inter > 0.5 * min(bw * bh, ow * oh):
                keep = False
                break
        if keep:
            merged.append(b)
    if debug is not None:
        vis = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
        for b in merged:
            bx, by, bw, bh = b["bbox"]
            cv2.rectangle(vis, (bx - x0, by - y0), (bx - x0 + bw, by - y0 + bh), (0, 255, 0), 2)
            cv2.circle(vis, (int(b["center"][0] - x0), int(b["center"][1] - y0)), 5, (0, 0, 255), -1)
        cv2.imwrite(str(debug), vis)
    return merged


def run(scenes: list[Path], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in scenes:
        canvas = cv2.imread(str(p))
        if canvas is None:
            continue
        dets = detect(canvas, out_dir / f"{p.parent.name}_det.png")
        print(p.parent.name, "->", len(dets), [tuple(round(v) for v in d["center"]) for d in dets])


if __name__ == "__main__":
    base = Path("artifacts/live/20261210_191643")
    scenes = [base / f"{n}/canvas.png" for n in ["00_easy", "05_moderate", "08_easy", "11_hcaptcha", "13_moderate", "15_hcaptcha"]]
    scenes.append(Path("artifacts/oracle/20261210_193830/before.png"))
    run(scenes, Path("artifacts/analysis/detect_proto"))
