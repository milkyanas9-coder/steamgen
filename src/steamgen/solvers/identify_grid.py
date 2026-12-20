"""Solver for hCaptcha's "Identify everything ... in the example image" grid.

Layout is a 3x3 grid of ``.task`` tiles plus one header reference (example)
image.  The prompt asks which tiles show something that also appears in the
example image.  Riot's live boards overlay the tiles with high-frequency
concentric patterns (an adversarial texture that reliably fools CLIP and raw
image classifiers: a bird can read as a vase / cat / dog on the unblurred
tile).

Preprocessing removes that texture before object detection:

1. Build a small bank of blurred copies of each image (raw + Gaussian and
   median kernels at several scales).  Ring patterns disappear while object
   layout/shape survives.
2. Run a COCO object detector (YOLO11x) on every variant and keep the maximum
   confidence per class across variants.
3. Objects present in the example image are classes whose maximum confidence
   reaches ``REF_THRESHOLD``.
4. A tile is selected when its evidence for any reference class reaches
   ``TILE_THRESHOLD``.  Everything else is left unselected; no targets is a
   fail-closed result handled by the runner.

The detector is injectable so offline tests do not need torch/ultralytics or
the ~110 MB weights file (``artifacts/models/yolo11x.pt``, git-ignored).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS = ROOT / "artifacts" / "models" / "yolo11x.pt"
DEFAULT_IMGSZ = 224
DEFAULT_DETECT_CONF = 0.05
REF_THRESHOLD = 0.45
TILE_THRESHOLD = 0.45
GAUSSIAN_KERNELS = (5, 9, 15, 21, 25)
MEDIAN_KERNELS = (5, 11, 15)

__all__ = [
    "DEFAULT_WEIGHTS",
    "DEFAULT_DETECT_CONF",
    "DEFAULT_IMGSZ",
    "GAUSSIAN_KERNELS",
    "MEDIAN_KERNELS",
    "REF_THRESHOLD",
    "TILE_THRESHOLD",
    "YoloDetector",
    "aggregate_evidence",
    "analyze_identify_grid",
    "preprocess_variants",
    "select_targets",
]


def preprocess_variants(image_bgr: np.ndarray) -> list[np.ndarray]:
    """Return the raw image plus blurred copies that suppress ring textures."""
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        raise ValueError("preprocess_variants: empty image")
    variants = [image_bgr]
    for kernel in GAUSSIAN_KERNELS:
        variants.append(cv2.GaussianBlur(image_bgr, (kernel, kernel), 0))
    for kernel in MEDIAN_KERNELS:
        variants.append(cv2.medianBlur(image_bgr, kernel))
    return variants


def aggregate_evidence(
    detections: Iterable[dict[str, float]],
) -> dict[str, float]:
    """Maximum confidence per class over a list of per-variant detections."""
    best: dict[str, float] = {}
    for detections_for_variant in detections:
        for label, score in (detections_for_variant or {}).items():
            try:
                value = float(score)
            except (TypeError, ValueError):
                continue
            if value > best.get(str(label), 0.0):
                best[str(label)] = value
    return best


def select_targets(
    reference_evidence: dict[str, float],
    tile_evidences: Iterable[dict[str, float]],
    *,
    ref_threshold: float = REF_THRESHOLD,
    tile_threshold: float = TILE_THRESHOLD,
) -> tuple[list[int], dict[str, Any]]:
    """Pick tiles containing a class detected in the example image."""
    ref = {
        str(label): float(score)
        for label, score in (reference_evidence or {}).items()
        if float(score) >= ref_threshold
    }
    ref_order = sorted(ref.items(), key=lambda kv: (-kv[1], kv[0]))
    ref_classes = [label for label, _score in ref_order]

    selected: list[int] = []
    tile_detail: list[dict[str, Any]] = []
    for index, evidence in enumerate(tile_evidences):
        matches = {
            label: round(float(evidence[label]), 4)
            for label in ref_classes
            if float((evidence or {}).get(label, 0.0)) >= tile_threshold
        }
        best_label = ""
        best_score = 0.0
        for label, score in (evidence or {}).items():
            if float(score) > best_score:
                best_label, best_score = str(label), float(score)
        if matches:
            selected.append(index)
        tile_detail.append(
            {
                "index": index,
                "matches": matches,
                "best": {"label": best_label, "score": round(best_score, 4)},
                "evidence": [
                    {"label": str(label), "score": round(float(score), 4)}
                    for label, score in sorted(
                        (evidence or {}).items(),
                        key=lambda kv: (-float(kv[1]), str(kv[0])),
                    )[:5]
                ],
            }
        )

    detail = {
        "selected": selected,
        "reference_classes": [
            {"label": label, "score": round(score, 4)}
            for label, score in ref_order
        ],
        "tiles": tile_detail,
        "thresholds": {
            "reference": ref_threshold,
            "tile": tile_threshold,
        },
    }
    return selected, detail


class YoloDetector:
    """COCO detector over denoising variants of one image."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        *,
        imgsz: int = DEFAULT_IMGSZ,
        conf: float = DEFAULT_DETECT_CONF,
        device: str = "cpu",
    ) -> None:
        from ultralytics import YOLO  # noqa: PLC0415 - optional heavy dep

        path = Path(weights)
        if path.is_file():
            self._model = YOLO(str(path))
        else:
            # Let ultralytics fetch the public COCO checkpoint if the cached
            # copy is missing; callers on a fresh checkout should place it in
            # artifacts/models/ (git-ignored) to avoid a network download.
            self._model = YOLO(path.name)
        self._imgsz = int(imgsz)
        self._conf = float(conf)
        self._device = str(device)

    def detect(self, image_bgr: np.ndarray) -> dict[str, float]:
        variants = preprocess_variants(image_bgr)
        results = self._model.predict(
            variants,
            imgsz=self._imgsz,
            conf=self._conf,
            device=self._device,
            verbose=False,
        )
        per_variant: list[dict[str, float]] = []
        for result in results or ():
            current: dict[str, float] = {}
            names = getattr(result, "names", {}) or {}
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                per_variant.append(current)
                continue
            for box in boxes:
                try:
                    cls_id = int(box.cls[0])
                    score = float(box.conf[0])
                except (IndexError, TypeError, ValueError):
                    continue
                label = str(names.get(cls_id, cls_id))
                if score > current.get(label, 0.0):
                    current[label] = score
            per_variant.append(current)
        return aggregate_evidence(per_variant)


def analyze_identify_grid(
    reference_bgr: np.ndarray,
    tiles_bgr: list[np.ndarray],
    *,
    detector: Callable[[np.ndarray], dict[str, float]] | None = None,
    ref_threshold: float = REF_THRESHOLD,
    tile_threshold: float = TILE_THRESHOLD,
) -> dict[str, Any]:
    """Detect objects in the example image and matching objects in tiles.

    Returns ``{"selected": [...], "reference_classes": [...], "tiles": [...],
    "thresholds": {...}}``; ``selected`` holds 0-based tile indices in
    ascending order.
    """
    if reference_bgr is None or getattr(reference_bgr, "size", 0) == 0:
        raise ValueError("analyze_identify_grid: reference image is missing")
    if not tiles_bgr:
        raise ValueError("analyze_identify_grid: no tile images")

    if detector is None:
        yolo = YoloDetector()
        detect = yolo.detect
    else:
        detect = detector

    reference_evidence = aggregate_evidence([detect(reference_bgr)])
    tile_evidences = [aggregate_evidence([detect(tile)]) for tile in tiles_bgr]
    selected, detail = select_targets(
        reference_evidence,
        tile_evidences,
        ref_threshold=ref_threshold,
        tile_threshold=tile_threshold,
    )
    return detail
