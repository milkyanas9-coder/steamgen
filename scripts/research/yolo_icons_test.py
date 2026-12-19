"""Test YOLO-World detection on cartoon icon scenes."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLOWorld

from steamgen.paths import weight_path

TASK = Path("artifacts/analysis/task_sports.png")
OUT = Path("artifacts/analysis/yolo_icons")
CLASS_SETS = {
    "trophy": ["trophy", "gold cup", "medal"],
    "cartoon": ["cartoon character", "sticker", "illustration"],
    "objects": ["backpack", "water bottle", "popcorn", "calculator", "trophy"],
    "sports": ["sports equipment", "trophy", "ball", "medal", "water bottle"],
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    img = Image.open(TASK).convert("RGB")
    model = YOLOWorld(str(weight_path("yolov8s-worldv2.pt")))
    for name, classes in CLASS_SETS.items():
        model.set_classes(classes)
        results = model.predict(np.asarray(img), conf=0.03, iou=0.5, imgsz=960, verbose=False)
        vis = img.copy()
        dr = ImageDraw.Draw(vis)
        print(f"== {name}: {classes} ==")
        if results and results[0].boxes is not None:
            r = results[0]
            for b in r.boxes:
                xyxy = tuple(float(v) for v in b.xyxy[0].tolist())
                conf = float(b.conf[0])
                cls = int(b.cls[0])
                label = r.names.get(cls, str(cls))
                print(f"   {label:20s} conf={conf:.3f} box={tuple(round(v) for v in xyxy)}")
                dr.rectangle(xyxy, outline=(0, 255, 0), width=3)
                dr.text((xyxy[0] + 3, xyxy[1] + 3), f"{label} {conf:.2f}", fill=(0, 255, 0))
        vis.save(OUT / f"{name}.png")
    print("saved", OUT)


if __name__ == "__main__":
    main()
