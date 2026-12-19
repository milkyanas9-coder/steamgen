"""Segment smooth thick strokes from textured landscape backgrounds."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path("artifacts/collected/canvas")


def body_of(name: str) -> np.ndarray:
    img = cv2.imread(str(ROOT / name / "canvas.png"))
    return img[116:]


def smooth_mask(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = cv2.blur(gray, (7, 7))
    m2 = cv2.blur(gray * gray, (7, 7))
    std = np.sqrt(np.maximum(m2 - m * m, 0))
    # local gradient magnitude
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.blur(np.abs(gx) + np.abs(gy), (3, 3))
    mask = ((std < 7.5) & (grad < 26)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def components(img: np.ndarray, mask: np.ndarray, tag: str):
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 350 or w < 18 or h < 12:
            continue
        if w > 320 or h > 320:
            continue
        pix = img[labels == i].astype(np.float32)
        std = pix.std(axis=0).mean()
        mean = pix.mean(axis=0)
        # fill ratio
        fill = area / (w * h)
        out.append(
            {
                "bbox": [int(x), int(y), int(w), int(h)],
                "area": int(area),
                "std": round(float(std), 1),
                "mean_bgr": [round(float(v), 1) for v in mean],
                "fill": round(float(fill), 2),
            }
        )
    out.sort(key=lambda d: -d["area"])
    print(f"== {tag}: {len(out)} comps ==")
    for d in out[:30]:
        print(d)
    vis = img.copy()
    canvas = mask.copy()
    for i, d in enumerate(out[:40]):
        x, y, w, h = d["bbox"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(vis, str(i), (x + 1, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.imwrite(str(ROOT / f"texture_{tag}.png"), vis)
    cv2.imwrite(str(ROOT / f"texture_mask_{tag}.png"), canvas)
    return out


if __name__ == "__main__":
    img = body_of("discord")
    mask = smooth_mask(img)
    components(img, mask, "discord")
    # also grid puzzle
    img2 = body_of("easy")
    mask2 = smooth_mask(img2)
    components(img2, mask2, "easy")
