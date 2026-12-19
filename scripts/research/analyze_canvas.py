"""Exploratory CV analysis of captured canvas challenges."""

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("artifacts/collected/canvas")


def header_end(img: np.ndarray) -> int:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # teal header: hue ~90, sat high, val high
    teal = (hsv[:, :, 0] > 80) & (hsv[:, :, 0] < 100) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 80)
    rows = teal.mean(axis=1)
    ys = np.where(rows > 0.5)[0]
    return int(ys.max() + 1) if len(ys) else 0


def color_components(img: np.ndarray, min_area=120):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 2] >= 110) & (hsv[:, :, 1] >= 45)
    mask = mask.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    comps = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h = stats[i, :4]
        pix = img[labels == i]
        mean = pix.mean(axis=0)
        hsv_mean = hsv[labels == i].mean(axis=0)
        comps.append(
            {
                "area": area,
                "bbox": [int(x), int(y), int(w), int(h)],
                "mean_bgr": [round(float(v), 1) for v in mean],
                "hsv": [round(float(v), 1) for v in hsv_mean],
                "centroid": [round(float(v), 1) for v in cents[i]],
            }
        )
    comps.sort(key=lambda c: -c["area"])
    return comps, mask, labels


def analyze(name: str):
    p = ROOT / name / "canvas.png"
    img = cv2.imread(str(p))
    print(f"== {name} {img.shape} ==")
    he = header_end(img)
    print("header_end", he)
    body = img[he + 8 :]
    # save body
    cv2.imwrite(str(ROOT / name / "body.png"), body)
    comps, mask, labels = color_components(body)
    print("components:", len(comps))
    for c in comps[:20]:
        print(" ", c)
    # cluster saturated pixels
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    sel = (hsv[:, :, 2] >= 110) & (hsv[:, :, 1] >= 45)
    pixels = body[sel].astype(np.float32)
    if len(pixels) > 10:
        k = min(8, max(2, len(pixels) // 500))
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1.0)
        _, lab, centers = cv2.kmeans(pixels, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(lab.ravel(), minlength=k)
        print("kmeans k", k)
        for i in range(k):
            b, g, r = centers[i]
            print(f"  cluster {i}: n={counts[i]} bgr=({b:.0f},{g:.0f},{r:.0f})")
        vis = body.copy()
        vis[sel] = centers[lab.ravel()].astype(np.uint8)
        cv2.imwrite(str(ROOT / name / "clusters.png"), vis)
    # edge contours for item segmentation
    gray = cv2.cvtColor(body, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if 25 <= w <= 160 and 25 <= h <= 160 and area >= 700:
            boxes.append([int(x), int(y), int(w), int(h)])
    boxes.sort(key=lambda b: b[1] * 1000 + b[0])
    print("edge boxes:", len(boxes), boxes[:15])
    vis = body.copy()
    for b in boxes:
        cv2.rectangle(vis, (b[0], b[1]), (b[0] + b[2], b[1] + b[3]), (0, 255, 0), 2)
    cv2.imwrite(str(ROOT / name / "boxes.png"), vis)


if __name__ == "__main__":
    for n in ("easy", "moderate", "discord"):
        analyze(n)
