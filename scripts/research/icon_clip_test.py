"""CLIP zero-shot ranking of icon crops for a prompt concept."""

from pathlib import Path

import torch
from PIL import Image

from steamgen.models.clip_backbone import load_clip

SRC = Path("artifacts/live/20261210_191643/00_easy/canvas.png")
OUT = Path("artifacts/analysis/icon_clip.png")

CROP = (20, 260, 980, 920)
BOXES = {
    "cup": (225, 380, 330, 570),
    "drop": (470, 330, 590, 490),
    "popcorn": (720, 430, 850, 620),
    "calc": (395, 635, 520, 815),
    "backpack": (630, 595, 765, 790),
}

PROMPTS = [
    "a photo of sports equipment",
    "a sports trophy",
    "a gym shaker bottle",
    "a protein shaker",
    "a water bottle for sports",
    "a hydration backpack",
    "a hiking backpack",
    "a backpack",
    "a popcorn bucket",
    "a calculator",
    "a water drop",
    "a game controller",
    "a board game",
    "a ball",
    "a fitness item",
]


@torch.inference_mode()
def main():
    model, preprocess, tokenizer = load_clip()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    img = Image.open(SRC).convert("RGB")
    crops = {}
    for name, box in BOXES.items():
        b = (box[0] - CROP[0], box[1] - CROP[1], box[2] - CROP[0], box[3] - CROP[1])
        crops[name] = img.crop((CROP[0] + b[0], CROP[1] + b[1], CROP[0] + b[2], CROP[1] + b[3]))
    tensors = torch.stack([preprocess(c) for c in crops.values()]).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        feats = model.encode_image(tensors)
        toks = tokenizer(PROMPTS).to(device)
        tfeat = model.encode_text(toks)
    feats = torch.nn.functional.normalize(feats.float(), dim=-1)
    tfeat = torch.nn.functional.normalize(tfeat.float(), dim=-1)
    sims = (feats @ tfeat.T).cpu()
    print("prompts:")
    for i, p in enumerate(PROMPTS):
        print(f"  {i:2d} {p}")
    print()
    header = "icon".ljust(10) + "".join(f"{i:>7d}" for i in range(len(PROMPTS))) + "   best"
    print(header)
    for r, name in enumerate(crops):
        row = "".join(f"{sims[r, i].item():7.3f}" for i in range(len(PROMPTS)))
        best = int(sims[r].argmax())
        print(name.ljust(10) + row + f"   {PROMPTS[best]} ({sims[r, best].item():.3f})")
    print()
    # target-concept scores (prompts 0-6, 12-14) vs object identity (7-11)
    target_idx = [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14]
    for r, name in enumerate(crops):
        vals = sims[r, target_idx]
        print(f"{name:10s} target mean={vals.mean():.3f} max={vals.max():.3f}")


if __name__ == "__main__":
    main()
