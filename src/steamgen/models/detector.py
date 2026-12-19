"""Zero-shot object detection for hCaptcha area-select challenges."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from steamgen.paths import weight_path
from steamgen.prompts import canonical_label, parse_target

_DEFAULT_WEIGHTS = str(weight_path("yolov8s-worldv2.pt"))

MODIFIERS = {
    "largest",
    "smallest",
    "biggest",
    "tallest",
    "shortest",
    "leftmost",
    "rightmost",
    "top",
    "bottom",
    "center",
    "middle",
    "front",
    "back",
}

SYNONYMS = {
    "bus": ["bus", "motorbus"],
    "motorcycle": ["motorcycle", "motorbike"],
    "bicycle": ["bicycle", "bike"],
    "airplane": ["airplane", "aeroplane", "plane"],
    "seaplane": ["seaplane", "sea plane", "float plane"],
    "tv monitor": ["tv", "television", "monitor"],
    "animal": ["animal"],
    "animal statue": ["statue", "animal statue"],
    "electric scooter": ["electric scooter", "scooter"],
    "kitchen knife": ["knife", "kitchen knife"],
}


def detection_classes(prompt: str) -> tuple[list[str], str]:
    target = parse_target(prompt)
    words = [w for w in target.split() if w not in MODIFIERS]
    base = canonical_label(" ".join(words)) or target
    classes = list(SYNONYMS.get(base, [base]))
    if "statue" in target and "animal statue" not in classes:
        classes.append("statue")
    return classes, base


@dataclass
class Detection:
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class ObjectDetector:
    """Lazy YOLO-World wrapper. Downloads weights on first use."""

    def __init__(self, weights: str | None = None, device: str | None = None, conf: float = 0.08):
        from ultralytics import YOLOWorld

        self.model = YOLOWorld(weights or _DEFAULT_WEIGHTS)
        if device:
            self.model.to(device)
        self.conf = conf

    def detect(self, image: Image.Image, prompt: str, imgsz: int = 960) -> list[Detection]:
        classes, _ = detection_classes(prompt)
        self.model.set_classes(classes)
        arr = np.asarray(image.convert("RGB"))
        results = self.model.predict(arr, conf=self.conf, iou=0.5, imgsz=imgsz, verbose=False)
        out: list[Detection] = []
        if not results:
            return out
        r = results[0]
        names = r.names
        if r.boxes is None:
            return out
        for b in r.boxes:
            xyxy = tuple(float(v) for v in b.xyxy[0].tolist())
            cls = int(b.cls[0]) if b.cls is not None else 0
            out.append(Detection(str(names.get(cls, classes[0])), float(b.conf[0]) if b.conf is not None else 0.0, xyxy))
        return out

    def click_points(self, image: Image.Image, prompt: str) -> list[tuple[int, int]]:
        dets = self.detect(image, prompt)
        if not dets:
            return []
        p = prompt.lower()
        if "largest" in p or "biggest" in p:
            dets = [max(dets, key=lambda d: d.area)]
        elif "smallest" in p:
            dets = [min(dets, key=lambda d: d.area)]
        elif "leftmost" in p:
            dets = [min(dets, key=lambda d: d.center[0])]
        elif "rightmost" in p:
            dets = [max(dets, key=lambda d: d.center[0])]
        points = []
        for d in dets:
            x, y = d.center
            points.append((int(round(x)), int(round(y))))
        return points


def draw_detections(image: Image.Image, dets: list[Detection]) -> Image.Image:
    from PIL import ImageDraw

    im = image.convert("RGB").copy()
    dr = ImageDraw.Draw(im)
    for d in dets:
        dr.rectangle(d.xyxy, outline=(0, 255, 0), width=3)
        dr.text((d.xyxy[0] + 3, d.xyxy[1] + 3), f"{d.label} {d.confidence:.2f}", fill=(0, 255, 0))
    return im
