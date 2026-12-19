"""Build a deduplicated, split manifest from the raw hCaptcha datasets."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image
from tqdm import tqdm

from steamgen.prompts import canonical_label

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SOURCE_PRIORITY = {
    "orlov": 0,
    "itsuki": 1,
    "drandule": 2,
    "inefficacy": 3,
    "inefficacy_multiple": 3,
    "sprites": 4,
}


@dataclass
class Row:
    path: str
    label: str
    source: str
    positive: int


def _iter_images(root: Path) -> Iterable[Path]:
    if not root.exists():
        return
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def _add(rows: list[Row], path: Path, label: str, source: str, positive: int = 1) -> None:
    label = canonical_label(label)
    if not label:
        return
    rows.append(Row(str(path), label, source, positive))


def scan_orlov(raw: Path, rows: list[Row]) -> None:
    root = raw / "orlov"
    for p in _iter_images(root):
        rel = p.relative_to(root)
        if len(rel.parts) >= 2 and rel.parts[0] not in {"hcaptcha-dataset-main"}:
            _add(rows, p, rel.parts[0], "orlov")
        elif len(rel.parts) >= 3:
            _add(rows, p, rel.parts[1], "orlov")


def scan_drandule(raw: Path, rows: list[Row]) -> None:
    root = raw / "drandule" / "dataset"
    for p in _iter_images(root):
        rel = p.relative_to(root)
        if len(rel.parts) >= 2:
            _add(rows, p, rel.parts[0], "drandule")


def scan_itsuki(raw: Path, rows: list[Row]) -> None:
    root = raw / "itsuki"
    for p in _iter_images(root):
        rel = p.relative_to(root)
        if len(rel.parts) >= 2:
            parent = rel.parts[-2]
            if parent in {"true", "false"} and len(rel.parts) >= 3:
                _add(rows, p, rel.parts[-3], "itsuki", positive=int(parent == "true"))
            else:
                _add(rows, p, rel.parts[0], "itsuki")


def scan_inefficacy(raw: Path, rows: list[Row]) -> None:
    root = raw / "inefficacy"
    for p in _iter_images(root):
        parts = p.relative_to(root).parts
        if len(parts) >= 2 and parts[-2] in {"true", "false"}:
            _add(rows, p, parts[-3], "inefficacy", positive=int(parts[-2] == "true"))
        elif "binary" in parts:
            # directory directly under <category>/<flag>
            continue


def scan_inefficacy_multiple(raw: Path, rows: list[Row]) -> None:
    root = raw / "inefficacy" / "datasets" / "hcaptcha" / "multiple"
    for p in _iter_images(root):
        rel = p.relative_to(root)
        if len(rel.parts) >= 2:
            _add(rows, p, rel.parts[0], "inefficacy_multiple")


def scan_sprites(raw: Path, rows: list[Row]) -> None:
    root = raw / "sprites"
    mapping: dict[str, str] = {}
    manifest_json = next(iter(root.rglob("manifest.json")), None) if root.exists() else None
    if manifest_json:
        data = json.loads(manifest_json.read_text(encoding="utf8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("file"):
                    mapping[Path(item["file"]).name] = str(item.get("label", ""))
    manual_json = next(iter(root.rglob("manual_labels.json")), None) if root.exists() else None
    if manual_json:
        data = json.loads(manual_json.read_text(encoding="utf8"))
        if isinstance(data, dict):
            for k, v in data.items():
                stem = Path(k).stem
                if isinstance(v, str):
                    mapping.setdefault(stem, v)
    for p in _iter_images(root):
        rel = p.relative_to(root)
        label = mapping.get(p.name) or mapping.get(p.stem)
        if not label:
            label = rel.parts[0] if len(rel.parts) >= 2 else p.stem
        _add(rows, p, label, "sprites")


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_for(sha: str) -> str:
    bucket = int(sha[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def build_manifest(raw: Path, out: Path) -> pd.DataFrame:
    rows: list[Row] = []
    for fn in (
        scan_orlov,
        scan_drandule,
        scan_itsuki,
        scan_inefficacy,
        scan_inefficacy_multiple,
        scan_sprites,
    ):
        fn(raw, rows)
    print(f"raw rows: {len(rows)}")

    records = []
    for r in tqdm(rows, desc="hash/validate"):
        p = Path(r.path)
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            continue
        records.append(
            {
                "path": str(p),
                "label": r.label,
                "source": r.source,
                "positive": r.positive,
                "sha1": sha1_file(p),
                "width": w,
                "height": h,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise SystemExit("no images found")
    df["priority"] = df["source"].map(SOURCE_PRIORITY).fillna(99).astype(int)
    df = df.sort_values(["sha1", "priority"]).drop_duplicates("sha1", keep="first")
    df["split"] = df["sha1"].map(split_for)
    df = df.drop(columns=["priority"]).reset_index(drop=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(df.groupby(["source", "split"]).size())
    print("labels:", df["label"].nunique(), "images:", len(df))
    print("positive balance:", df.groupby("positive").size().to_dict())
    return df


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/manifest.parquet")
    args = ap.parse_args()
    build_manifest(Path(args.raw), Path(args.out))
