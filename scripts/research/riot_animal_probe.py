"""Offline prototype: segment Riot's animal stickers and classify them with CLIP.

Usage: python scripts/research/riot_animal_probe.py <canvas.png> [...]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import steamgen.solvers.icons as icons  # noqa: E402

ANIMALS = {
    "cat": ["a cartoon cat", "a cute kitten sticker", "a cat sitting"],
    "dog": ["a cartoon dog", "a puppy sticker", "a dog standing"],
    "pig": ["a cartoon pig", "a pink pig sticker"],
    "zebra": ["a cartoon zebra", "a zebra with black and white stripes"],
    "giraffe": ["a cartoon giraffe", "a yellow giraffe with long neck"],
    "chicken": ["a cartoon chicken", "a cartoon rooster with red comb", "a hen with feathers"],
    "duck": ["a cartoon duck", "a duck with green head"],
    "cow": ["a cartoon cow"],
    "horse": ["a cartoon horse"],
    "sheep": ["a cartoon sheep"],
    "elephant": ["a cartoon elephant"],
    "lion": ["a cartoon lion"],
    "tiger": ["a cartoon tiger"],
    "monkey": ["a cartoon monkey"],
    "rabbit": ["a cartoon rabbit", "a bunny"],
    "bear": ["a cartoon bear"],
    "frog": ["a cartoon frog"],
    "mouse": ["a cartoon mouse"],
    "fox": ["a cartoon fox"],
    "owl": ["a cartoon owl"],
    "penguin": ["a cartoon penguin"],
    "snake": ["a cartoon snake"],
    "fish": ["a cartoon fish"],
    "turtle": ["a cartoon turtle"],
    "goat": ["a cartoon goat"],
    "donkey": ["a cartoon donkey"],
    "raccoon": ["a cartoon raccoon"],
    "squirrel": ["a cartoon squirrel"],
    "panda": ["a cartoon panda"],
    "wolf": ["a cartoon wolf"],
}


def main() -> int:
    names = list(ANIMALS)
    texts = [t for n in names for t in ANIMALS[n]]
    model, preprocess, tokenizer, device = icons._get_clip()
    with torch.inference_mode():
        tf = model.encode_text(tokenizer(texts).to(device))
        tf = torch.nn.functional.normalize(tf.float(), dim=-1)
    owner = [i for i, n in enumerate(names) for _ in ANIMALS[n]]
    emb = torch.stack(
        [
            torch.nn.functional.normalize(
                tf[[k for k, o in enumerate(owner) if o == i]].mean(0), dim=-1
            )
            for i in range(len(names))
        ]
    )
    out = ROOT / "artifacts" / "runs" / "riot_research"
    out.mkdir(parents=True, exist_ok=True)

    for arg in sys.argv[1:]:
        img = cv2.imread(arg)
        crop = img[icons.ROI_TOP : icons.ROI_BOTTOM, icons.ROI_LEFT : icons.ROI_RIGHT]
        t0 = time.time()
        props = icons._sam_proposals(crop)
        print(arg, "shape", img.shape, "props", len(props), f"{time.time() - t0:.1f}s")
        patches, keep = [], []
        for p in props:
            if p["area"] < 4000:
                continue
            patch = icons._mask_patch(crop, p)
            if patch is None:
                continue
            patches.append(patch)
            keep.append(p)
        if not patches:
            continue
        from PIL import Image

        batch = torch.stack(
            [
                preprocess(Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)))
                for p in patches
            ]
        ).to(device)
        with torch.inference_mode():
            imf = torch.nn.functional.normalize(model.encode_image(batch).float(), dim=-1)
            logits = (100.0 * imf @ emb.T).softmax(-1).cpu().numpy()
        ann = img.copy()
        for p, row in zip(keep, logits):
            top = np.argsort(-row)[:3]
            x, y, bw, bh = p["bbox"]
            pt = icons._click_point(p)
            print(
                f"  bbox=({x + icons.ROI_LEFT},{y + icons.ROI_TOP},{bw},{bh}) "
                f"area={p['area']} fill={p['fill']:.2f} click=({pt[0]:.0f},{pt[1]:.0f}) -> "
                + ", ".join(f"{names[j]}={row[j]:.2f}" for j in top)
            )
            cv2.rectangle(
                ann,
                (x + icons.ROI_LEFT, y + icons.ROI_TOP),
                (x + bw + icons.ROI_LEFT, y + bh + icons.ROI_TOP),
                (0, 255, 0),
                2,
            )
            cv2.circle(ann, (int(pt[0]), int(pt[1])), 5, (0, 0, 255), -1)
        dest = out / (Path(arg).parent.name + "_" + Path(arg).stem + "_ann.png")
        cv2.imwrite(str(dest), ann)
    return 0


if __name__ == "__main__":
    sys.exit(main())
