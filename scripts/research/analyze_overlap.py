"""Analyze the 'cells where two lines overlap' puzzle: thick-line segmentation + grid mapping."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path("artifacts/collected/canvas")


def task_crop(name: str) -> np.ndarray:
    img = cv2.imread(str(ROOT / name / "canvas.png"))
    return img[130:460, 10:490]


def line_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    mask = ((v > 125) & (s > 55)).astype(np.uint8) * 255
    # thick lines survive opening, thin background swirls die
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask


def analyze():
    img = task_crop("easy")
    cv2.imwrite(str(ROOT / "overlap_task.png"), img)
    mask = line_mask(img)
    cv2.imwrite(str(ROOT / "overlap_mask.png"), mask)

    n, cc, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 400:
            continue
        pix = img[cc == i].astype(np.float32)
        hsv = cv2.cvtColor(pix.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        comps.append(
            {
                "id": i,
                "bbox": [int(x), int(y), int(w), int(h)],
                "area": int(area),
                "mean_bgr": [round(float(v), 1) for v in pix.mean(axis=0)],
                "hsv": [round(float(v), 1) for v in hsv.mean(axis=0)],
            }
        )
    comps.sort(key=lambda c: -c["area"])
    print("components:", len(comps))
    for c in comps[:30]:
        print(c)

    vis = img.copy()
    for c in comps:
        x, y, w, h = c["bbox"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
        cv2.putText(vis, str(c["id"]), (x, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.imwrite(str(ROOT / "overlap_components.png"), vis)

    # hue histogram of vivid pixels
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sel = (hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 125) & (mask > 0)
    hues = hsv[:, :, 0][sel]
    hist = np.bincount(hues, minlength=180)
    peaks = np.argsort(hist)[::-1][:12]
    print("top hue bins:", [(int(p), int(hist[p])) for p in peaks])


if __name__ == "__main__":
    analyze()
