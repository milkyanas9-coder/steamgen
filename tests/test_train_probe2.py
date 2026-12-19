"""Offline contract tests for the v2 probe trainer helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import steamgen.models.train_probe2 as tp2  # noqa: E402


def test_hard_negative_map_excludes_self() -> None:
    text = np.eye(5, dtype=np.float32)
    text[0] = text[1]  # 0 and 1 are nearest neighbours
    hard = tp2.hard_negative_map(text, k=2)
    assert hard.shape == (5, 2)
    for row, near in enumerate(hard):
        assert row not in near
    assert set(hard[0]) == {1, 2}


def test_build_hard_pairs_ratio() -> None:
    rows = [
        ("cat", 1, "train"),
        ("dog", 1, "train"),
        ("cat", 0, "train"),
        ("dog", 0, "train"),
    ]
    manifest = pd.DataFrame(rows, columns=["label", "positive", "split"])
    label_to_idx = {"cat": 0, "dog": 1}
    text = np.array([[1.0, 0.0], [0.9, 0.1]], dtype=np.float32)
    hard = tp2.hard_negative_map(text, k=1)
    img, txt, y = tp2.build_hard_pairs(
        manifest, label_to_idx, hard, np.random.default_rng(0), max_pairs=None
    )
    assert len(img) == len(txt) == len(y)
    # positives: 2 rows x (1 pos + 1 hard + 1 random); negatives: 2 rows x 2
    assert int(y.sum()) == 2
    assert len(y) == 2 + 4 + 4
    for i, lab, label_y in zip(img, txt, y):
        if label_y == 1:
            assert i < 2
            assert lab == label_to_idx[manifest.loc[i, "label"]]
        else:
            # a negative pair must never be the image's own class
            assert lab != label_to_idx[manifest.loc[i, "label"]] or i >= 2


def test_board_metrics_perfect_scorer(monkeypatch) -> None:
    def perfect(_model, img_batch, txt_batch, _device, bs=8192):
        # the board's positive is always the first tile of each group of 9
        out = np.zeros(len(img_batch), dtype=np.float32)
        out[::9] = 1.0
        return out

    monkeypatch.setattr(tp2, "pair_probs", perfect)

    n_labels = 3
    labels = [f"c{i}" for i in range(n_labels)]
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    paths, lab, pos = [], [], []
    for c in range(n_labels):
        for _ in range(12):
            paths.append(f"p{c}"); lab.append(f"c{c}"); pos.append(1)
        for _ in range(12):
            paths.append(f"n{c}"); lab.append(f"c{c}"); pos.append(0)
    manifest = pd.DataFrame(
        {"path": paths, "label": lab, "positive": pos,
         "source": "synthetic", "sha1": paths, "split": "test"}
    )
    img = np.zeros((len(manifest), 2), dtype=np.float32)
    text = np.eye(n_labels, dtype=np.float32)
    hard = tp2.hard_negative_map(text, k=2)
    out = tp2.board_metrics(
        None, manifest, img, text, label_to_idx, hard,
        split="test", boards=30, device="cpu",
    )
    assert set(out) == {"random", "hard", "mixed"}
    for metrics in out.values():
        assert metrics["boards"] == 30
        assert metrics["top1"] == pytest.approx(1.0)

