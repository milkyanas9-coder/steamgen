"""Zero-shot CLIP identification of hCaptcha sticker objects."""

from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image, ImageFilter

CANVAS = Path("artifacts/live/20261210_191643/00_easy/canvas.png")
ORACLE = Path("artifacts/oracle/20261210_193830/before.png")
OUT = Path("artifacts/analysis/stickers")
OUT.mkdir(parents=True, exist_ok=True)

# boxes are (x0, y0, x1, y1) in canvas pixels picked from the 1000x940 captures
CROPS = {
    "easy_popcorn": (CANVAS, (235, 390, 320, 575)),
    "easy_white_jug": (CANVAS, (495, 330, 655, 500)),
    "easy_mug": (CANVAS, (735, 440, 885, 615)),
    "easy_calc": (CANVAS, (395, 675, 515, 840)),
    "easy_backpack": (CANVAS, (640, 585, 775, 765)),
    "oracle_frog": (ORACLE, (240, 345, 335, 470)),
    "oracle_blob": (ORACLE, (135, 460, 300, 660)),
    "oracle_popcorn": (ORACLE, (545, 330, 660, 525)),
}

LABELS = [
    "popcorn bucket",
    "popcorn",
    "water bottle",
    "sports bottle",
    "protein shaker",
    "shaker bottle",
    "milk carton",
    "milk jug",
    "water jug",
    "coffee mug",
    "tea cup",
    "calculator",
    "backpack",
    "hiking backpack",
    "school backpack",
    "trophy",
    "gold cup",
    "medal",
    "game controller",
    "video game controller",
    "dice",
    "playing cards",
    "chess piece",
    "soccer ball",
    "basketball",
    "tennis racket",
    "whistle",
    "stopwatch",
    "frog",
    "mushroom",
    "acorn",
    "wizard",
    "gnome",
    "milk",
    "carton",
    "cup",
    "jar",
    "honey jar",
    "juice box",
    "thermos",
    "tumbler",
    "watering can",
    "flower pot",
    "vase",
    "lantern",
    "rocket",
    "droplet",
    "water drop",
]

TEMPLATES = [
    "a sticker of a {}",
    "a cartoon {}",
    "the object is a {}",
    "a {} sticker on a background",
    "a cute cartoon character shaped like a {}",
]


def main():
    device = torch.device("cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()
    texts = [t.format(lbl) for lbl in LABELS for t in TEMPLATES]
    with torch.inference_mode():
        tok = tokenizer(texts).to(device)
        text_emb = model.encode_text(tok)
        text_emb = torch.nn.functional.normalize(text_emb.float(), dim=-1)
        # average per label
        per_label = text_emb.view(len(LABELS), len(TEMPLATES), -1).mean(dim=1)
        per_label = torch.nn.functional.normalize(per_label, dim=-1)

        for name, (src, box) in CROPS.items():
            img = Image.open(src).convert("RGB").crop(box)
            # enlarge a bit and add white margin so CLIP sees a sticker-like cutout
            img = img.resize((224, 224), Image.LANCZOS)
            img.save(OUT / f"{name}.png")
            x = preprocess(img).unsqueeze(0).to(device)
            emb = model.encode_image(x)
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)
            sims = (emb @ per_label.T)[0]
            top = torch.topk(sims, 5)
            print(f"\n== {name} ==")
            for score, idx in zip(top.values.tolist(), top.indices.tolist()):
                print(f"   {LABELS[idx]:24s} {score:.3f}")


if __name__ == "__main__":
    main()
