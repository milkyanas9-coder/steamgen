"""Explore stroke segmentation for the 'click the shorter lines' puzzle."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path("artifacts/collected/canvas")


def contour_candidates(img, tag):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 110)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 80 or area > 12000:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (15 <= w <= 300 and 15 <= h <= 300):
            continue
        per = cv2.arcLength(c, True)
        if per < 60:
            continue
        elong = per * per / (4 * np.pi * max(area, 1))
        # colour uniformity inside contour
        mask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask, [c], -1, 255, -1)
        pix = img[mask > 0].astype(np.float32)
        if len(pix) < 20:
            continue
        std = float(pix.std(axis=0).mean())
        mean = pix.mean(axis=0)
        out.append(
            {
                "area": round(float(area), 1),
                "bbox": [int(x), int(y), int(w), int(h)],
                "per": round(float(per), 1),
                "elong": round(float(elong), 1),
                "std": round(std, 1),
                "mean_bgr": [round(float(v), 1) for v in mean],
                "contour": c,
            }
        )
    out.sort(key=lambda d: -d["elong"])
    print(f"== {tag}: {len(out)} candidates ==")
    for d in out[:30]:
        print({k: d[k] for k in ("area", "bbox", "per", "elong", "std", "mean_bgr")})
    vis = img.copy()
    for i, d in enumerate(out[:30]):
        x, y, w, h = d["bbox"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
        cv2.putText(vis, f"{i}", (x, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.imwrite(str(ROOT / f"strokes_{tag}.png"), vis)


def color_cluster_candidates(img, tag, k=20):
    from sklearn.cluster import KMeans

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(0)
    sample = lab[rng.choice(len(lab), size=min(40000, len(lab)), replace=False)]
    km = KMeans(n_clusters=k, n_init=2, random_state=0).fit(sample)
    labels = km.predict(lab).reshape(img.shape[:2])
    out = []
    for ci in range(k):
        mask = (labels == ci).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, cc, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 150 or area > 8000:
                continue
            if not (15 <= w <= 300 and 15 <= h <= 300):
                continue
            pix = img[cc == i].astype(np.float32)
            std = float(pix.std(axis=0).mean())
            out.append(
                {
                    "area": int(area),
                    "bbox": [int(x), int(y), int(w), int(h)],
                    "std": round(std, 1),
                    "mean_bgr": [round(float(v), 1) for v in pix.mean(axis=0)],
                    "cluster": ci,
                }
            )
    out.sort(key=lambda d: -d["area"])
    print(f"== {tag} clusters: {len(out)} comps ==")
    for d in out[:25]:
        print(d)
    vis = img.copy()
    for d in out[:25]:
        x, y, w, h = d["bbox"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 1)
    cv2.imwrite(str(ROOT / f"clusters_{tag}.png"), vis)


if __name__ == "__main__":
    body = cv2.imread(str(ROOT / "discord" / "body.png"))
    contour_candidates(body, "discord")
    color_cluster_candidates(body, "discord")
