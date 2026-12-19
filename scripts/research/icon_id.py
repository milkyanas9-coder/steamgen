"""Identify sticker crops with CLIP zero-shot and prompt similarity."""

from __future__ import annotations

from pathlib import Path

import open_clip
import torch
from PIL import Image

DEV = Path("artifacts/icons_agent/dev")
OUT = Path("artifacts/analysis/icon_id")
OUT.mkdir(parents=True, exist_ok=True)

CROPS = [
    "00_popcorn_yellow",
    "00_drop",
    "00_bucket_tan",
    "00_calc",
    "00_backpack",
    "05_bottle_yellow",
    "05_bucket",
    "05_carton_pink",
    "05_clock_yellow",
    "08_bottle",
    "08_hanger",
    "09_carton",
    "10_battery",
    "10_bucket",
    "10_cap",
    "10_suitcase",
    "11_jumprope",
    "11_clock",
    "11_backpack",
    "12_bottle",
    "12_clock",
    "12_drop",
    "13_backpack",
    "15_calc",
    "15_carton",
    "15_drop",
    "15_hanger_faint",
]

LABELS = [
    # observed kawaii sticker set
    "popcorn bucket",
    "bucket of popcorn",
    "protein shaker bottle",
    "shaker cup",
    "sports bottle",
    "water bottle",
    "thermos",
    "watermelon slice",
    "slice of watermelon",
    "flask",
    "flower pot",
    "planter",
    "wooden bucket",
    "coffee mug",
    "cup",
    "calculator",
    "hiking backpack",
    "backpack",
    "school bag",
    "duffel bag",
    "frog",
    "frog with wizard hat",
    "wizard frog",
    "acorn",
    "mushroom",
    "milk carton",
    "juice box",
    "battery",
    "baseball cap",
    "hat",
    "spoon",
    "suitcase",
    "clothes hanger",
    "hanger",
    "stopwatch",
    "alarm clock",
    "clock",
    "tennis racket",
    "badminton racket",
    "jump rope",
    "trophy",
    "gold cup",
    "medal",
    "game controller",
    "video game controller",
    "dice",
    "chess piece",
    "playing card",
    "soccer ball",
    "basketball",
    "whistle",
    "puzzle piece",
    "sparkler",
    "firework",
    "lightning bolt",
    "plug",
    "power socket",
]

PROMPTS = [
    "Select the item related to sports and games",
    "Select the item related to electricity",
    "Please click on the TWO lines that are shorter",
    "Click on all cells where two lines overlap",
]

TEMPLATES = [
    "a sticker of a {}",
    "a cute cartoon character shaped like a {}",
    "a cartoon {} on a transparent background",
    "a {} emoji",
]


def main():
    device = torch.device("cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()
    with torch.inference_mode():
        text_tokens = tokenizer([t.format(lab) for lab in LABELS for t in TEMPLATES]).to(device)
        text = model.encode_text(text_tokens)
        text = torch.nn.functional.normalize(text.float(), dim=-1)
        per_label = text.view(len(LABELS), len(TEMPLATES), -1).mean(dim=1)
        per_label = torch.nn.functional.normalize(per_label, dim=-1)

        prompt_texts = []
        for p in PROMPTS:
            prompt_texts += [p, p + ".", "hCaptcha prompt: " + p]
        pt = model.encode_text(tokenizer(prompt_texts).to(device))
        pt = torch.nn.functional.normalize(pt.float(), dim=-1)
        prompt_emb = torch.nn.functional.normalize(
            pt.view(len(PROMPTS), 3, -1).mean(dim=1), dim=-1
        )

        rows = []
        for name in CROPS:
            path = DEV / f"{name}.png"
            if not path.exists():
                continue
            img = Image.open(path).convert("RGB")
            img.save(OUT / f"{name}.png")
            x = preprocess(img).unsqueeze(0)
            emb = model.encode_image(x)
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)
            sims = (emb @ per_label.T)[0]
            top = torch.topk(sims, 4)
            labels = [(LABELS[i], float(s)) for s, i in zip(top.values, top.indices)]
            psims = (emb @ prompt_emb.T)[0].tolist()
            rows.append((name, labels, psims))
            print(f"\n== {name} ==")
            print("   " + " | ".join(f"{lab} {s:.3f}" for lab, s in labels))
            print("   prompts: " + " | ".join(f"{p[:24]}={s:.3f}" for p, s in zip(PROMPTS, psims)))

        print("\n== best crop per prompt ==")
        for i, p in enumerate(PROMPTS):
            best = sorted(rows, key=lambda r: -r[2][i])[:5]
            print(f"\n{p}")
            for name, _, psims in best:
                print(f"   {name:22s} {psims[i]:.3f}")


if __name__ == "__main__":
    main()
