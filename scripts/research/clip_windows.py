"""Test CLIP sliding-window ranking on the new illustrated challenges."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from steamgen.models.clip_backbone import load_clip

ROOT = Path("artifacts/collected/canvas")

PROMPTS = {
    "electricity": [
        "an image of an item powered by electricity",
        "an electric appliance",
        "a device that uses electricity",
        "a power plug",
        "a battery",
        "an electronic device",
        "a robot",
    ],
    "sports": [
        "an image of an item related to sports and games",
        "sports equipment",
        "a ball",
        "a character playing a sport",
        "a piece of sports gear",
    ],
}


def windows(w, h, sizes=(80, 112, 144), stride=32):
    out = []
    for s in sizes:
        for y in range(0, max(1, h - s + 1), stride):
            for x in range(0, max(1, w - s + 1), stride):
                out.append((x, y, s, s))
    return out


def nms(boxes, scores, iou_thr=0.25):
    order = np.argsort(-scores)
    keep = []
    for i in order:
        b = boxes[i]
        ok = True
        for j in keep:
            c = boxes[j]
            x1, y1 = max(b[0], c[0]), max(b[1], c[1])
            x2, y2 = min(b[0] + b[2], c[0] + c[2]), min(b[1] + b[3], c[1] + c[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            union = b[2] * b[3] + c[2] * c[3] - inter
            if inter / union > iou_thr:
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


@torch.inference_mode()
def run(image_path: Path, prompts: list[str], name: str, crop=None):
    model, preprocess, tokenizer = load_clip()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    img = cv2.imread(str(image_path))
    if crop:
        x, y, w, h = crop
        img = img[y : y + h, x : x + w]
    h, w = img.shape[:2]
    boxes = windows(w, h)
    crops = [Image.fromarray(cv2.cvtColor(img[y : y + hh, x : x + ww], cv2.COLOR_BGR2RGB)) for x, y, ww, hh in boxes]
    tensors = torch.stack([preprocess(im) for im in crops]).to(device)
    feats = []
    for i in range(0, len(tensors), 256):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            f = model.encode_image(tensors[i : i + 256])
        feats.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
    feats = torch.cat(feats)
    toks = tokenizer(prompts).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        t = model.encode_text(toks)
    t = torch.nn.functional.normalize(t.float(), dim=-1).cpu()
    sims = (feats @ t.T).numpy()
    scores = sims.max(axis=1)
    keep = nms(boxes, scores, 0.3)[:10]
    print(f"== {name}: {len(boxes)} windows ==")
    for i in keep[:8]:
        x, y, ww, hh = boxes[i]
        print(f"  score={scores[i]:.4f} box=({x},{y},{ww},{hh}) prompt={prompts[int(sims[i].argmax())]}")
    vis = img.copy()
    for rank, i in enumerate(keep):
        x, y, ww, hh = boxes[i]
        color = (0, 255, 0) if rank == 0 else (0, 180, 255) if rank < 3 else (128, 128, 128)
        cv2.rectangle(vis, (x, y), (x + ww, y + hh), color, 2)
        cv2.putText(vis, f"{scores[i]:.3f}", (x + 2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    out = ROOT / f"clip_{name}.png"
    cv2.imwrite(str(out), vis)
    print("saved", out)


if __name__ == "__main__":
    body = cv2.imread(str(ROOT / "moderate" / "body.png"))
    cv2.imwrite(str(ROOT / "moderate" / "body2.png"), body)
    run(ROOT / "moderate" / "canvas.png", PROMPTS["electricity"], "electricity", crop=(0, 116, 500, 335))
    # sports illustration from the earlier full-page screenshot
    page = Path("artifacts/collected/probe/diagnostic/page.png")
    if page.exists():
        img = cv2.imread(str(page))
        # widget image area in page coords estimated from the screenshot
        run(page, PROMPTS["sports"], "sports", crop=(108, 145, 500, 335))
