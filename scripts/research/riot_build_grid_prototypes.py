"""Build appearance prototypes for the Riot size-comparison grid solver.

The Riot sitekey reuses the same clipart sticker pool across boards.  This
script reads the 2026-12-18/19 ``riot_probe`` captures, labels every tile from
the frame screenshots, and writes one PNG per unique tile image plus a
``manifest.json`` consumed by ``steamgen.solvers.size_grid``.

Ground truth (board -> nine tile labels, row-major) was read from the saved
``frame.png`` screenshots.  Re-run after adding captures; only new unique tile
images are written.

Usage::

    .\\.venv\\Scripts\\python.exe scripts/research/riot_build_grid_prototypes.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

CAPTURES = ROOT / "artifacts" / "runs" / "riot_probe"
OUT = ROOT / "artifacts" / "riot_grid_prototypes"
MANIFEST = OUT / "manifest.json"

# board folder -> (reference object, [nine tile labels in row-major order])
BOARDS: dict[str, tuple[str, list[str]]] = {
    "20261218_233832/attempt01": (
        "basketball",
        ["smartphone", "smartphone", "surfboard", "surfboard", "game controller",
         "game controller", "smartphone", "bird", "game controller"],
    ),
    "20261218_233832/attempt02": (
        "basketball",
        ["surfboard", "smartphone", "smartphone", "bird", "bird",
         "smartphone", "game controller", "game controller", "surfboard"],
    ),
    "20261218_233919/attempt01_c01": (
        "basketball",
        ["surfboard", "surfboard", "game controller", "bird", "game controller",
         "bird", "smartphone", "game controller", "game controller"],
    ),
    "20261218_233919/attempt01_c02": (
        "basketball",
        ["surfboard", "surfboard", "game controller", "bird", "game controller",
         "bird", "smartphone", "game controller", "game controller"],
    ),
    "20261218_233919/attempt02_c01": (
        "basketball",
        ["game controller", "surfboard", "smartphone", "bird", "smartphone",
         "smartphone", "bird", "surfboard", "bird"],
    ),
    "20261218_233919/attempt02_c02": (
        "basketball",
        ["game controller", "surfboard", "smartphone", "bird", "smartphone",
         "smartphone", "bird", "surfboard", "bird"],
    ),
    "20261218_234004/attempt01_c01": (
        "basketball",
        ["bird", "game controller", "surfboard", "game controller", "bird",
         "bird", "surfboard", "bird", "bird"],
    ),
    "20261218_234004/attempt01_c02": (
        "basketball",
        ["bird", "game controller", "surfboard", "game controller", "bird",
         "bird", "surfboard", "bird", "bird"],
    ),
    "20261218_234035/attempt01_c01": (
        "basketball",
        ["surfboard", "game controller", "surfboard", "surfboard", "game controller",
         "smartphone", "smartphone", "bird", "smartphone"],
    ),
    "20261218_234035/attempt03_c01": (
        "basketball",
        ["smartphone", "game controller", "game controller", "surfboard", "game controller",
         "surfboard", "game controller", "game controller", "surfboard"],
    ),
    "20261218_234035/attempt05_c01": (
        "basketball",
        ["smartphone", "game controller", "smartphone", "smartphone", "surfboard",
         "game controller", "bird", "game controller", "surfboard"],
    ),
    "20261218_234149/attempt01_c01": (
        "basketball",
        ["bird", "smartphone", "surfboard", "surfboard", "smartphone",
         "bird", "bird", "game controller", "surfboard"],
    ),
    "20261218_234149/attempt02_c01": (
        "basketball",
        ["smartphone", "surfboard", "smartphone", "smartphone", "bird",
         "bird", "game controller", "surfboard", "smartphone"],
    ),
    "20261218_234149/attempt03_c01": (
        "basketball",
        ["game controller", "game controller", "game controller", "bird", "surfboard",
         "surfboard", "bird", "game controller", "surfboard"],
    ),
}


def _safe(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    seen: dict[str, dict] = {}
    counts: Counter[str] = Counter()
    missing: list[str] = []

    for board, (_ref, labels) in BOARDS.items():
        for i, label in enumerate(labels):
            path = CAPTURES / board / f"src_tile{i + 1:02d}.jpg"
            if not path.is_file():
                missing.append(str(path))
                continue
            data = path.read_bytes()
            sha1 = hashlib.sha1(data).hexdigest()
            if sha1 in seen:
                continue
            img = cv2.imread(str(path))
            if img is None:
                missing.append(str(path))
                continue
            filename = f"{_safe(label)}_{sha1[:10]}.png"
            cv2.imwrite(str(OUT / filename), img)
            seen[sha1] = {
                "file": filename,
                "label": label,
                "source": board,
                "tile": i,
                "sha1": sha1,
                "size_cm": None,  # filled below from the solver table
            }
            counts[label] += 1

    # Fill sizes from the canonical table so the manifest is self-describing.
    try:
        from steamgen.solvers.size_grid import OBJECT_SIZES_CM

        for item in seen.values():
            size = OBJECT_SIZES_CM.get(item["label"])
            if size is not None:
                item["size_cm"] = float(size)
    except Exception:
        pass

    items = sorted(seen.values(), key=lambda it: (it["label"], it["file"]))
    manifest = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": "Riot size-comparison tile appearance prototypes",
        "source_captures": str(CAPTURES),
        "labels": sorted({it["label"] for it in items}),
        "count": len(items),
        "items": items,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    readme = (
        "# Riot size-grid prototypes\n\n"
        "Tile appearance prototypes for `steamgen.solvers.size_grid`.\n\n"
        "Generated by `scripts/research/riot_build_grid_prototypes.py` from the\n"
        "`artifacts/runs/riot_probe` captures. Each PNG is one unique 128x128\n"
        "tile image; `manifest.json` records its label, source board/tile and\n"
        "real-world size.\n\n"
        "Regenerate after adding captures:\n\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\python.exe scripts/research/riot_build_grid_prototypes.py\n"
        "```\n"
    )
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    print(f"wrote {len(items)} unique prototypes -> {OUT}")
    print("per label:", dict(counts))
    if missing:
        print("MISSING:")
        for path in missing:
            print(" ", path)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
