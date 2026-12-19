"""Extract labelled animal stickers from the 2026-12-18/19 Riot captures.

The Riot sitekey reuses the same clipart animal stickers across boards, so a
handful of masked sticker patches act as appearance prototypes for
``steamgen.solvers.animal_scene``.  Each entry below names the captured canvas
and the sticker-centre x/y of every sticker with the species read off the
frame screenshot.

Usage: python scripts/research/riot_build_prototypes.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

import steamgen.solvers.icons as icons  # noqa: E402

CAPTURES = ROOT / "artifacts" / "runs" / "riot_probe"
OUT = ROOT / "artifacts" / "riot_prototypes"

# canvas path -> {(box_x, box_y): species}.  Coordinates are the top-left of
# the SAM bbox in 1000x940 canvas space, matched within 8 px.
LABELS: dict[str, dict[tuple[int, int], str]] = {
    "20261218_234348/attempt02/canvas01.png": {
        (255, 368): "zebra",
        (469, 439): "pig",
        (664, 464): "cat",
        (253, 675): "chicken",
        (595, 660): "giraffe",
    },
    "20261218_234348/attempt05/canvas01.png": {
        (63, 337): "zebra",
        (451, 356): "chicken",
        (661, 524): "giraffe",
        (450, 568): "cat",
        (249, 729): "pig",
    },
    "20261218_234348/attempt06/canvas01.png": {
        (457, 338): "giraffe",
        (651, 307): "pig",
        (88, 618): "zebra",
        (322, 692): "chicken",
        (498, 529): "duck",
        (679, 738): "cat",
    },
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    counters: dict[str, int] = defaultdict(int)
    for rel, labels in LABELS.items():
        path = CAPTURES / rel
        canvas = cv2.imread(str(path))
        assert canvas is not None, path
        crop = canvas[icons.ROI_TOP : icons.ROI_BOTTOM, icons.ROI_LEFT : icons.ROI_RIGHT]
        props = icons._sam_proposals(crop)
        # SAM emits nested proposals for one sticker (whole body and parts that
        # share the bbox top-left); keep only the largest proposal per label.
        best: dict[tuple[int, int], tuple[dict, str]] = {}
        for p in props:
            x, y, bw, bh = p["bbox"]
            gx, gy = x + icons.ROI_LEFT, y + icons.ROI_TOP
            for (lx, ly), species in labels.items():
                if abs(gx - lx) <= 8 and abs(gy - ly) <= 8:
                    prev = best.get((lx, ly))
                    if prev is None or p["area"] > prev[0]["area"]:
                        best[(lx, ly)] = (p, species)
                    break
        for key, (p, match) in sorted(best.items()):
            x, y, bw, bh = p["bbox"]
            gx, gy = x + icons.ROI_LEFT, y + icons.ROI_TOP
            edge, white = icons._sticker_boundary(crop, p)
            if edge < 55 or p["area"] < 4000:
                continue
            patch = icons._mask_patch(crop, p)
            if patch is None:
                continue
            counters[match] += 1
            name = f"{match}_{counters[match]:02d}.png"
            cv2.imwrite(str(OUT / name), patch)
            print(rel, match, (gx, gy, bw, bh), f"edge={edge:.0f} white={white:.2f}", "->", name)
    print("prototypes:", dict(counters))
    return 0


if __name__ == "__main__":
    sys.exit(main())
