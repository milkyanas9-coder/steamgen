"""CLIP backbone loading and embedding extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from steamgen.prompts import template_texts

DEFAULT_MODEL = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"


def best_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_clip(model_name: str = DEFAULT_MODEL, pretrained: str = DEFAULT_PRETRAINED):
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device="cpu"
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    return model, preprocess, tokenizer


class _ImageDataset(Dataset):
    def __init__(self, paths: list[str], preprocess):
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        try:
            with Image.open(self.paths[idx]) as im:
                im = im.convert("RGB")
                return self.preprocess(im)
        except Exception:
            return torch.zeros(3, 224, 224)


@torch.inference_mode()
def embed_dataframe(
    df: pd.DataFrame,
    out_dir: Path,
    model_name: str = DEFAULT_MODEL,
    pretrained: str = DEFAULT_PRETRAINED,
    batch_size: int = 256,
    workers: int = 8,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    import json
    import shutil

    device = best_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(exist_ok=True)
    state_path = out_dir / "progress.json"
    total = len(df)

    # resume from saved parts if compatible
    n_done = 0
    if state_path.exists():
        try:
            st = json.loads(state_path.read_text(encoding="utf8"))
        except Exception:
            st = {}
        compatible = (
            st.get("total") == total
            and st.get("model_name") == model_name
            and st.get("pretrained") == pretrained
            and st.get("batch_size") == batch_size
        )
        if compatible:
            parts = sorted(parts_dir.glob("part_*.npy"))
            for p in parts:
                try:
                    n_done += int(np.load(p, mmap_mode="r").shape[0])
                except Exception:
                    p.unlink(missing_ok=True)
            print(f"resuming from {n_done}/{total} embedded images")
        else:
            shutil.rmtree(parts_dir, ignore_errors=True)
            parts_dir.mkdir(exist_ok=True)
            n_done = 0
    if not state_path.exists():
        for p in parts_dir.glob("part_*.npy"):
            p.unlink()

    model, preprocess, tokenizer = load_clip(model_name, pretrained)
    model.to(device)
    use_amp = device.type == "cuda"

    if n_done < total:
        ds = _ImageDataset(df["path"].tolist()[n_done:], preprocess)
        dl = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=device.type == "cuda",
            persistent_workers=workers > 0,
            prefetch_factor=4 if workers > 0 else None,
        )
        for batch in tqdm(dl, desc="clip embeddings", unit="batch"):
            batch = batch.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                feats = model.encode_image(batch)
            feats = torch.nn.functional.normalize(feats.float(), dim=-1)
            arr = feats.cpu().numpy().astype(np.float16)
            np.save(parts_dir / f"part_{n_done:06d}.npy", arr)
            n_done += int(arr.shape[0])
            state_path.write_text(
                json.dumps(
                    {
                        "n_done": n_done,
                        "total": total,
                        "model_name": model_name,
                        "pretrained": pretrained,
                        "batch_size": batch_size,
                    }
                ),
                encoding="utf8",
            )

    parts = sorted(parts_dir.glob("part_*.npy"))
    arrays = [np.load(p) for p in parts]
    image_emb = np.concatenate(arrays, axis=0) if arrays else np.zeros((0, 512), np.float16)
    if len(image_emb) > total:
        image_emb = image_emb[:total]

    labels = sorted(df["label"].unique().tolist())
    text_vectors = []
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        for label in labels:
            tokens = tokenizer(template_texts(label)).to(device)
            t = model.encode_text(tokens)
            t = torch.nn.functional.normalize(t.float(), dim=-1)
            t = torch.nn.functional.normalize(t.mean(dim=0), dim=-1)
            text_vectors.append(t.cpu().numpy())
    text_emb = np.stack(text_vectors).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "image_emb.npy", image_emb)
    np.save(out_dir / "text_emb.npy", text_emb)
    (out_dir / "labels.txt").write_text("\n".join(labels), encoding="utf8")
    df[["path", "label", "source", "positive", "sha1", "split"]].to_parquet(
        out_dir / "manifest.parquet", index=False
    )
    config = {
        "model_name": model_name,
        "pretrained": pretrained,
        "image_emb_dim": int(image_emb.shape[1]),
        "n_labels": len(labels),
        "n_images": len(df),
    }
    (out_dir / "config.json").write_text(__import__("json").dumps(config, indent=2), encoding="utf8")
    print(f"embedded {len(df)} images -> {out_dir}")
    return image_emb, {label: text_emb[i] for i, label in enumerate(labels)}
