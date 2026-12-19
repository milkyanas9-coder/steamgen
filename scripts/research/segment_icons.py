"""Prototype icon segmentation + per-icon CLIP scoring."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from steamgen.models.clip_backbone import load_clip

ROOT = Path("artifacts/collected/canvas")


def segment_icons(img, tag):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    masks = {
        "bright": ((hsv[:, :, 2] > 110) & (hsv[:, :, 1] > 25)).astype(np.uint8) * 255,
        "bright2": ((hsv[:, :, 2] > 140) & (hsv[:, :, 1] > 20)).astype(np.uint8) * 255,
    }
    all_boxes = {}
    for name, m in masks.items():
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(m, 8)
        boxes = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if 25 <= w <= 170 and 25 <= h <= 170 and area >= 500:
                boxes.append((int(x), int(y), int(w), int(h), int(area)))
        boxes.sort(key=lambda b: -b[4])
        all_boxes[name] = boxes
        vis = img.copy()
        for b in boxes:
            cv2.rectangle(vis, (b[0], b[1]), (b[0] + b[2], b[1] + b[3]), (0, 255, 0), 2)
        cv2.imwrite(str(ROOT / f"seg_{tag}_{name}.png"), vis)
        print(tag, name, len(boxes), boxes[:15])
    # edge contours with RETR_LIST
    edges = cv2.Canny(gray, 50, 130)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    eboxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if 25 <= w <= 170 and 25 <= h <= 170 and w * h >= 800:
            eboxes.append((int(x), int(y), int(w), int(h), int(cv2.contourArea(c))))
    eboxes.sort(key=lambda b: -b[4])
    all_boxes["edges"] = eboxes
    vis = img.copy()
    for b in eboxes:
        cv2.rectangle(vis, (b[0], b[1]), (b[0] + b[2], b[1] + b[3]), (0, 255, 255), 2)
    cv2.imwrite(str(ROOT / f"seg_{tag}_edges.png"), vis)
    print(tag, "edges", len(eboxes), eboxes[:15])
    return all_boxes


@torch.inference_mode()
def score_boxes(img, boxes, prompts, tag):
    model, preprocess, tokenizer = load_clip()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    crops = []
    valid = []
    for b in boxes:
        x, y, w, h = b[:4]
        m = max(6, int(0.15 * max(w, h)))
        x0, y0 = max(0, x - m), max(0, y - m)
        x1, y1 = min(img.shape[1], x + w + m), min(img.shape[0], y + h + m)
        crops.append(Image.fromarray(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)))
        valid.append((x0, y0, x1 - x0, y1 - y0))
    tensors = torch.stack([preprocess(im) for im in crops]).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        feats = model.encode_image(tensors)
        toks = tokenizer(prompts).to(device)
        t = model.encode_text(toks)
    feats = torch.nn.functional.normalize(feats.float(), dim=-1).cpu()
    t = torch.nn.functional.normalize(t.float(), dim=-1).cpu()
    sims = (feats @ t.T).numpy()
    print(f"== {tag} per-icon scores ==")
    for i, (b, v) in enumerate(zip(boxes, valid)):
        best = int(sims[i].argmax())
        print(f"  box={b[:4]} crop={v} best={prompts[best]} score={sims[i, best]:.4f}", "|", " ".join(f"{s:.3f}" for s in sims[i]))
    vis = img.copy()
    for i, v in enumerate(valid):
        x, y, w, h = v
        best = int(sims[i].argmax())
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(vis, f"{sims[i, best]:.3f}", (x + 2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    cv2.imwrite(str(ROOT / f"score_{tag}.png"), vis)


if __name__ == "__main__":
    img = cv2.imread(str(ROOT / "moderate" / "canvas.png"))[116:451]
    boxes = segment_icons(img, "electricity")["bright2"]
    # dedupe nested boxes by center distance
    ded = []
    for b in boxes:
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        if all((cx - (d[0] + d[2] / 2)) ** 2 + (cy - (d[1] + d[3] / 2)) ** 2 > 35 ** 2 for d in ded):
            ded.append(b)
    score_boxes(
        img,
        ded,
        [
            "an item powered by electricity",
            "an electric plug",
            "a battery",
            "a robot",
            "a cartoon character",
            "a broom",
            "a hammer",
            "a suitcase",
        ],
        "electricity",
    )
