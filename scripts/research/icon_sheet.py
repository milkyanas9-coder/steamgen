"""Crop icons from a captured task canvas into a labeled contact sheet."""

from pathlib import Path

from PIL import Image, ImageDraw

SRC = Path("artifacts/live/20261210_191643/00_easy/canvas.png")
OUT = Path("artifacts/analysis/icon_sheet.png")

# task image drawn at logical (10,130)-(490,460) on a 500x470 canvas -> x2 pixels
CROP = (20, 260, 980, 920)
# approximate icon boxes in full-res canvas coordinates
BOXES = {
    "cup": (225, 380, 330, 570),
    "drop": (470, 330, 590, 490),
    "popcorn": (720, 430, 850, 620),
    "calc": (395, 635, 520, 815),
    "backpack": (630, 595, 765, 790),
}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(SRC).convert("RGB")
    task = img.crop(CROP)
    task.save(OUT.parent / "task_sports.png")
    tiles = []
    for name, box in BOXES.items():
        # box coordinates are relative to the canvas; convert to task crop coords
        b = (box[0] - CROP[0], box[1] - CROP[1], box[2] - CROP[0], box[3] - CROP[1])
        crop = task.crop(b)
        scale = 3
        crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
        tiles.append((name, crop))
    pad = 12
    label_h = 26
    W = sum(t.width for _, t in tiles) + pad * (len(tiles) + 1)
    H = max(t.height for _, t in tiles) + label_h + pad * 2
    sheet = Image.new("RGB", (W, H), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    x = pad
    for name, t in tiles:
        sheet.paste(t, (x, pad + label_h))
        draw.text((x + 2, pad + 4), name, fill=(255, 220, 120))
        x += t.width + pad
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print("saved", OUT, sheet.size)


if __name__ == "__main__":
    main()
