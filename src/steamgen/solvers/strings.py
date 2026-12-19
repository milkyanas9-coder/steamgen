"""Zero-shot CLIP classifier for the "instruments that have strings" grid.

hCaptcha's 3x3 instrument grid shows nine photos and asks for the instruments
that have strings.  Rather than train a classifier for nine arbitrary tiles we
score each tile against CLIP text ensembles for every instrument family and
sum the probability mass of the string instruments.

Observed confusers on real boards:

* accordion -- bellows look like strings/keys,
* xylophone -- rows of bars look like strings,
* drums/cymbals -- metallic rims create string-like highlights.

``ClipStrings.scores`` subtracts those confusers before selection.  Selection
policy targets the usual three-of-nine board: add a fourth/fifth only with
strong evidence, drop to two only when the third tile has no evidence.
"""

from __future__ import annotations

import cv2
import numpy as np

CLASSES: dict[str, list[str]] = {
    "piano": [
        "a photo of a piano",
        "a photo of a grand piano",
        "a photo of an upright piano",
        "a photo of a grand piano with its lid open",
        "a photo of a piano with sheet music",
        "a photo of piano keys",
    ],
    "violin": [
        "a photo of a violin",
        "a photo of a violin with a bow",
        "a photo of a violin lying on sheet music",
        "a photo of a person playing the violin",
    ],
    "guitar": [
        "a photo of a guitar",
        "a photo of an acoustic guitar",
        "a photo of an electric guitar",
        "a photo of a person playing guitar",
    ],
    "cello": [
        "a photo of a cello",
        "a photo of a cello with a bow",
        "a photo of a double bass",
    ],
    "harp": ["a photo of a harp", "a photo of a person playing the harp"],
    "banjo": ["a photo of a banjo"],
    "mandolin": ["a photo of a mandolin"],
    "ukulele": ["a photo of a ukulele"],
    "drum kit": [
        "a photo of a drum kit",
        "a photo of drums",
        "a photo of a snare drum",
        "a photo of a person playing drums",
    ],
    "cymbal": [
        "a photo of a cymbal",
        "a photo of a brass cymbal",
        "a photo of a drum cymbal",
    ],
    "accordion": [
        "a photo of an accordion",
        "a photo of an accordion with bellows",
        "a photo of an accordion on the ground",
        "a photo of an accordion on the grass",
        "a photo of a squeezebox",
        "a photo of an accordion player",
    ],
    "trumpet": ["a photo of a trumpet", "a photo of a person playing the trumpet"],
    "saxophone": ["a photo of a saxophone"],
    "flute": ["a photo of a flute"],
    "clarinet": ["a photo of a clarinet"],
    "xylophone": ["a photo of a xylophone"],
    "synthesizer": ["a photo of a synthesizer", "a photo of an electronic keyboard"],
    "harmonica": ["a photo of a harmonica"],
}

STRINGS = {
    "piano",
    "violin",
    "guitar",
    "cello",
    "harp",
    "banjo",
    "mandolin",
    "ukulele",
}

__all__ = ["CLASSES", "STRINGS", "ClipStrings"]


class ClipStrings:
    """CLIP zero-shot scorer for instrument tiles."""

    def __init__(self) -> None:
        # Share the CLIP singleton loaded by the icon/point solvers so a live
        # run keeps exactly one model in VRAM and warmup is paid once.
        import torch

        from steamgen.solvers.icons import _get_clip

        self.model, self.preprocess, self.tokenizer, self.device = _get_clip()
        self.device = torch.device(self.device)
        templates, owner = [], []
        for cls, texts in CLASSES.items():
            templates.extend(texts)
            owner.extend([cls] * len(texts))
        with torch.inference_mode():
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=self.device.type == "cuda"
            ):
                tf = self.model.encode_text(
                    self.tokenizer(templates).to(self.device)
                )
            tf = torch.nn.functional.normalize(tf.float(), dim=-1)
        self.class_names = list(CLASSES)
        embs = []
        for cls in self.class_names:
            idx = [i for i, o in enumerate(owner) if o == cls]
            embs.append(torch.nn.functional.normalize(tf[idx].mean(0), dim=-1))
        self.class_emb = torch.stack(embs)

    def probabilities(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        """Return ``(n_tiles, n_classes)`` class probabilities."""
        import torch
        from PIL import Image

        batch = torch.stack(
            [
                self.preprocess(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
                for im in images_bgr
            ]
        ).to(self.device)
        with torch.inference_mode():
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=self.device.type == "cuda"
            ):
                imf = torch.nn.functional.normalize(
                    self.model.encode_image(batch).float(), dim=-1
                )
        return (100.0 * imf @ self.class_emb.T).softmax(-1).cpu().numpy()

    def masses(self, probs: np.ndarray) -> np.ndarray:
        """Total probability of all string instruments per tile."""
        idx = [self.class_names.index(c) for c in STRINGS]
        return probs[:, idx].sum(axis=1)

    def _p(self, probs: np.ndarray, name: str) -> np.ndarray:
        if name not in self.class_names:
            return np.zeros(len(probs), dtype=np.float32)
        return probs[:, self.class_names.index(name)]

    def scores(self, probs: np.ndarray) -> np.ndarray:
        """String evidence minus the confusers seen in real boards."""
        mass = self.masses(probs)
        acc = self._p(probs, "accordion")
        xyl = self._p(probs, "xylophone")
        perc = self._p(probs, "drum kit") + self._p(probs, "cymbal")
        return mass - 1.5 * acc - 1.0 * xyl - 0.8 * perc

    def select(self, scores: np.ndarray) -> list[int]:
        order = np.argsort(-scores)
        vals = scores[order]

        # hCaptcha 3x3 boards almost always carry three targets.  Only add a
        # fourth/fifth when it is a strong string match, and only drop to two
        # when the third tile has no string evidence at all.
        if len(vals) >= 5 and vals[4] >= 0.35:
            n = 5
        elif len(vals) >= 4 and vals[3] >= 0.35:
            n = 4
        elif len(vals) >= 3 and vals[2] >= 0.15:
            n = 3
        elif len(vals) >= 2 and vals[1] >= 0.15:
            n = 2
        else:
            n = 1
        n = max(1, min(n, 5, len(vals)))
        return [int(order[i]) for i in range(n)]

    def describe(self, probs: np.ndarray, i: int) -> str:
        order = np.argsort(-probs[i])[:3]
        return ", ".join(
            f"{self.class_names[j]}={probs[i, j]:.3f}" for j in order
        )
