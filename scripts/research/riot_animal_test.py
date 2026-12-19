"""Offline check of ``steamgen.solvers.animal_scene`` on the Riot captures.

Full-resolution canvas PNGs come straight from the challenge canvas; the
earlier boards were only saved as frame screenshots, so their 500x470 canvas
region is cropped and doubled to the 1000x940 backing size.

Usage: python scripts/research/riot_animal_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from steamgen.solvers.animal_scene import analyze_animal_scene  # noqa: E402

CAPTURES = ROOT / "artifacts" / "runs" / "riot_probe"
OUT = ROOT / "artifacts" / "runs" / "riot_research"
PROMPT = "Click the animal with paws"

# (capture, kind, expected cat centre box in canvas space)
CASES = [
    ("20261218_234348/attempt02/canvas01.png", "canvas", (664, 464, 799, 608)),
    ("20261218_234348/attempt05/canvas01.png", "canvas", (450, 568, 556, 720)),
    ("20261218_234348/attempt06/canvas01.png", "canvas", (679, 738, 780, 881)),
    ("20261218_234149/attempt04_c01/frame.png", "frame", (480, 640, 650, 820)),
    ("20261218_234035/attempt02_c01/frame.png", "frame", (480, 640, 650, 820)),
    ("20261218_234035/attempt04_c01/frame.png", "frame", (681, 398, 780, 533)),
]


def load_canvas(capture: str, kind: str):
    path = CAPTURES / capture
    if not path.exists():
        return None
    img = cv2.imread(str(path))
    if kind == "frame":
        img = img[10:480, 10:510]
        img = cv2.resize(img, (1000, 940), interpolation=cv2.INTER_CUBIC)
    return img


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ok = 0
    for capture, kind, box in CASES:
        canvas = load_canvas(capture, kind)
        if canvas is None:
            print("missing", capture)
            continue
        tag = capture.split("/")[0] + "_" + capture.split("/")[1] + "_" + (kind if kind == "frame" else "canvas")
        debug = OUT / f"animal_{tag}.png"
        analysis = analyze_animal_scene(canvas, PROMPT, debug_path=debug)
        x0, y0, x1, y1 = box
        pts = analysis["points"]
        hit = bool(pts) and all(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for p in pts)
        ok += int(hit)
        print(f"== {capture} -> {len(analysis['candidates'])} stickers, selected {pts} hit={hit}")
        for c in analysis["candidates"]:
            print(
                f"   bbox={c['bbox']} species={c['species']} ({c['source']} {c['confidence']:.2f}) "
                f"proto={c['proto_species']}:{c['proto_sim']:.2f} text={c['text_species']}:{c['text_probs']}"
            )
    print(f"{ok}/{len(CASES)} boards solved")
    return 0 if ok == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
