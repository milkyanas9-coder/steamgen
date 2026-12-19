"""Contact sheet of task images from live collection sessions."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

LIVE = sorted(Path("artifacts/live").iterdir())[-1]
OUT = Path("artifacts/analysis/task_sheet.png")
MAXW = 640


def task_crop(img: Image.Image) -> Image.Image:
    # task image is drawn at logical (10,130)-(490,460) on 500x470 => x2
    return img.crop((20, 260, 980, 920))


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(LIVE.iterdir()):
        meta_p = p / "meta.json"
        canvas = p / "canvas.png"
        if not meta_p.exists() or not canvas.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf8"))
        prompt = meta.get("prompt") or meta.get("prompt_dom") or ""
        if isinstance(prompt, dict):
            prompt = prompt.get("en", "")
        img = Image.open(canvas).convert("RGB")
        if img.width >= 900:
            img = task_crop(img)
        else:
            continue
        scale = MAXW / img.width
        img = img.resize((MAXW, int(img.height * scale)), Image.LANCZOS)
        items.append((p.name, prompt, img))
    if not items:
        print("nothing")
        return
    cols = 2
    rows = (len(items) + cols - 1) // cols
    pad = 10
    label_h = 44
    cw = MAXW
    ch = max(i.height for _, _, i in items) + label_h
    sheet = Image.new("RGB", (cols * cw + pad * (cols + 1), rows * ch + pad * (rows + 1)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for idx, (name, prompt, img) in enumerate(items):
        r, c = divmod(idx, cols)
        x = pad + c * (cw + pad)
        y = pad + r * (ch + pad)
        draw.text((x + 2, y + 2), f"{name} | {prompt[:70]}", fill=(255, 220, 120))
        sheet.paste(img, (x, y + label_h - 12))
    sheet.save(OUT)
    print("saved", OUT, sheet.size, "items", len(items))


if __name__ == "__main__":
    main()
