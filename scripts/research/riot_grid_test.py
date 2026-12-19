"""Offline validation of ``steamgen.solvers.size_grid`` on the Riot captures.

Reads the 14 size-comparison boards under ``artifacts/runs/riot_probe``,
classifies reference + tiles with the solver, compares against ground truth
read from the saved ``frame.png`` screenshots, prints per-board results and
writes annotated overlays to ``artifacts/runs/riot_research/grid_*.png``.

Usage::

    .\\.venv\\Scripts\\python.exe scripts/research/riot_grid_test.py
    .\\.venv\\Scripts\\python.exe scripts/research/riot_grid_test.py --loo

``--loo`` additionally runs a leave-one-board-group-out check that hides every
prototype image from the tested board's duplicate group.  It is reported as a
generalization diagnostic and does not change the main exit code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from steamgen.solvers import size_grid as sg  # noqa: E402

CAPTURES = ROOT / "artifacts" / "runs" / "riot_probe"
OUT = ROOT / "artifacts" / "runs" / "riot_research"

# board -> (reference object, nine tile labels in grid order, expected tile
# indices for "bigger than the reference object").  Labels and selections were
# read off each saved frame.png / 128px source tile.
GROUND_TRUTH: dict[str, dict] = {
    "20261218_233832/attempt01": {
        "reference": "basketball",
        "tiles": ["smartphone", "smartphone", "surfboard", "surfboard", "game controller",
                  "game controller", "smartphone", "bird", "game controller"],
        "selected": [2, 3],
    },
    "20261218_233832/attempt02": {
        "reference": "basketball",
        "tiles": ["surfboard", "smartphone", "smartphone", "bird", "bird",
                  "smartphone", "game controller", "game controller", "surfboard"],
        "selected": [0, 8],
    },
    "20261218_233919/attempt01_c01": {
        "reference": "basketball",
        "tiles": ["surfboard", "surfboard", "game controller", "bird", "game controller",
                  "bird", "smartphone", "game controller", "game controller"],
        "selected": [0, 1],
    },
    "20261218_233919/attempt01_c02": {
        "reference": "basketball",
        "tiles": ["surfboard", "surfboard", "game controller", "bird", "game controller",
                  "bird", "smartphone", "game controller", "game controller"],
        "selected": [0, 1],
    },
    "20261218_233919/attempt02_c01": {
        "reference": "basketball",
        "tiles": ["game controller", "surfboard", "smartphone", "bird", "smartphone",
                  "smartphone", "bird", "surfboard", "bird"],
        "selected": [1, 7],
    },
    "20261218_233919/attempt02_c02": {
        "reference": "basketball",
        "tiles": ["game controller", "surfboard", "smartphone", "bird", "smartphone",
                  "smartphone", "bird", "surfboard", "bird"],
        "selected": [1, 7],
    },
    "20261218_234004/attempt01_c01": {
        "reference": "basketball",
        "tiles": ["bird", "game controller", "surfboard", "game controller", "bird",
                  "bird", "surfboard", "bird", "bird"],
        "selected": [2, 6],
    },
    "20261218_234004/attempt01_c02": {
        "reference": "basketball",
        "tiles": ["bird", "game controller", "surfboard", "game controller", "bird",
                  "bird", "surfboard", "bird", "bird"],
        "selected": [2, 6],
    },
    "20261218_234035/attempt01_c01": {
        "reference": "basketball",
        "tiles": ["surfboard", "game controller", "surfboard", "surfboard", "game controller",
                  "smartphone", "smartphone", "bird", "smartphone"],
        "selected": [0, 2, 3],
    },
    "20261218_234035/attempt03_c01": {
        "reference": "basketball",
        "tiles": ["smartphone", "game controller", "game controller", "surfboard", "game controller",
                  "surfboard", "game controller", "game controller", "surfboard"],
        "selected": [3, 5, 8],
    },
    "20261218_234035/attempt05_c01": {
        "reference": "basketball",
        "tiles": ["smartphone", "game controller", "smartphone", "smartphone", "surfboard",
                  "game controller", "bird", "game controller", "surfboard"],
        "selected": [4, 8],
    },
    "20261218_234149/attempt01_c01": {
        "reference": "basketball",
        "tiles": ["bird", "smartphone", "surfboard", "surfboard", "smartphone",
                  "bird", "bird", "game controller", "surfboard"],
        "selected": [2, 3, 8],
    },
    "20261218_234149/attempt02_c01": {
        "reference": "basketball",
        "tiles": ["smartphone", "surfboard", "smartphone", "smartphone", "bird",
                  "bird", "game controller", "surfboard", "smartphone"],
        "selected": [1, 7],
    },
    "20261218_234149/attempt03_c01": {
        "reference": "basketball",
        "tiles": ["game controller", "game controller", "game controller", "bird", "surfboard",
                  "surfboard", "bird", "game controller", "surfboard"],
        "selected": [4, 5, 8],
    },
}


def _tag(board: str) -> str:
    return board.replace("/", "_")


def load_prompt(board: str) -> str:
    path = CAPTURES / board / "dom.json"
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            first = (data.get("text") or "").splitlines()
            if first and first[0].strip():
                return first[0].strip()
        except Exception:
            pass
    return "Click all items bigger than the reference object"


def load_reference(board: str):
    folder = CAPTURES / board
    for name in ("src_reference.jpg", "src_reference.png", "reference.png"):
        path = folder / name
        if path.is_file():
            img = cv2.imread(str(path))
            if img is not None:
                return img
    # Last-resort fallback: crop the 90x90 reference box from the 400x600 frame.
    frame = cv2.imread(str(folder / "frame.png"))
    if frame is not None:
        return frame[20:110, 290:380].copy()
    return None


def load_tiles(board: str) -> list:
    tiles = []
    for i in range(9):
        path = CAPTURES / board / f"src_tile{i + 1:02d}.jpg"
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        tiles.append(img)
    return tiles


def _board_group_hashes(board: str) -> str:
    h = hashlib.sha1()
    for i in range(9):
        p = CAPTURES / board / f"src_tile{i + 1:02d}.jpg"
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def run_loo(board_results: dict[str, dict]) -> tuple[int, int]:
    """Leave-one-board-group-out diagnostic using the file prototype bank."""
    proto = sg._load_prototypes()
    if not proto or proto.get("emb") is None:
        print("LOO: prototypes unavailable")
        return 0, 0
    groups: dict[str, set[str]] = {}
    for board in GROUND_TRUTH:
        groups.setdefault(_board_group_hashes(board), set()).add(board)

    ok = total = 0
    for board, gt in GROUND_TRUTH.items():
        hold = groups[_board_group_hashes(board)]
        keep = [i for i, src in enumerate(proto["sources"]) if src not in hold]
        sub = {
            "emb": proto["emb"][keep],
            "labels": tuple(proto["labels"][i] for i in keep),
        }
        tiles = load_tiles(board)
        tile_sizes = []
        tile_labels = []
        for tile in tiles:
            info = sg._classify_tile(tile, sub)
            tile_labels.append(info["object"])
            tile_sizes.append(info["size_cm"])
        ref = board_results[board]["reference"]
        pred = sg._select_indices(ref.get("size_cm"), tile_sizes, "bigger")
        good = pred == gt["selected"] and tile_labels == gt["tiles"]
        ok += int(good)
        total += 1
        print(
            f"LOO {board}: labels={'OK' if tile_labels == gt['tiles'] else 'DIFF'} "
            f"sel={pred} exp={gt['selected']} {'PASS' if good else 'FAIL'}"
        )
    return ok, total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loo", action="store_true", help="run leave-one-board-out diagnostic")
    parser.add_argument("--no-debug", action="store_true", help="skip overlay PNGs")
    args = parser.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    boards_ok = 0
    labels_ok = 0
    total = len(GROUND_TRUTH)
    results: dict[str, dict] = {}

    for board, gt in GROUND_TRUTH.items():
        prompt = load_prompt(board)
        ref_img = load_reference(board)
        tiles = load_tiles(board)
        if ref_img is None:
            print(f"MISSING reference for {board}")
            continue
        debug_path = None if args.no_debug else OUT / f"grid_{_tag(board)}.png"
        analysis = sg.analyze_size_grid(ref_img, tiles, prompt, debug_path=debug_path)
        results[board] = analysis

        ref = analysis["reference"]
        pred_selected = analysis["selected"]
        pred_labels = [t["object"] for t in analysis["tiles"]]
        sel_ok = pred_selected == gt["selected"]
        lab_ok = pred_labels == gt["tiles"]
        boards_ok += int(sel_ok)
        labels_ok += int(lab_ok)

        print(f"\n== {board}")
        print(f"   prompt: {prompt!r} -> direction={analysis['direction']!r}")
        print(
            f"   reference: {ref.get('object')!r} size={ref.get('size_cm')}cm "
            f"source={ref.get('source')} conf={ref.get('confidence')} "
            f"sim={ref.get('similarity')} margin={ref.get('margin')}"
        )
        print(
            "   tiles: "
            + " ".join(
                f"{i}:{t['object'] or '?'}({t['size_cm'] if t['size_cm'] is not None else '?'},"
                f"{t['source'][:4]},{t['confidence']:.2f})"
                for i, t in enumerate(analysis["tiles"])
            )
        )
        print(f"   selected: {pred_selected}  expected: {gt['selected']}  {'OK' if sel_ok else 'MISMATCH'}")
        if not lab_ok:
            diffs = [
                f"{i}:{p!r}!={e!r}"
                for i, (p, e) in enumerate(zip(pred_labels, gt["tiles"]))
                if p != e
            ]
            print(f"   label mismatches: {', '.join(diffs)}")

    print(f"\nSelection accuracy: {boards_ok}/{total} boards")
    print(f"Tile-label accuracy: {labels_ok}/{total} boards")
    if args.loo:
        print("\n--- leave-one-board-group-out diagnostic ---")
        loo_ok, loo_total = run_loo(results)
        print(f"LOO accuracy: {loo_ok}/{loo_total} boards")

    return 0 if boards_ok == total and labels_ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
