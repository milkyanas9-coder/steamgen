"""Replay the offline solvers over a live capture set.

``capture_families.py`` dumps one folder per served challenge.  This script
runs the matching solver on each saved board and writes a pass/fail table, so
solver changes can be measured against real Steam boards without touching the
live page.

Usage
-----
    python scripts/research/validate_captures.py \
        --root artifacts/runs/steam_client_probe/family_captures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

import steamgen.steam.join_flow as jf  # noqa: E402


def read_prompt(folder: Path) -> str:
    p = folder / "prompt.txt"
    return p.read_text(encoding="utf8").strip() if p.exists() else ""


def read_board(folder: Path):
    for name in ("canvas.png", "board.png"):
        p = folder / name
        if p.exists():
            img = cv2.imread(str(p))
            if img is not None:
                return img, name
    return None, ""


def run_jigsaw(folder: Path) -> dict:
    from steamgen.solvers.puzzle_drag import solve_jigsaw

    img, src = read_board(folder)
    if img is None:
        return {"ok": False, "reason": "no_board"}
    plan = solve_jigsaw(img)
    if plan is None:
        return {"ok": False, "reason": "no_plan", "src": src}
    return {
        "ok": bool(plan.ok),
        "src": src,
        "confidence": round(float(plan.confidence), 3),
        "pieces": len(plan.pieces),
        "best": int(plan.best_index),
        "scores": [round(float(p.score), 2) for p in plan.pieces],
        "gap": [round(float(v), 1) for v in plan.gap_center],
        "box": list(map(int, plan.gap_box)),
    }


def run_point(folder: Path) -> dict:
    from steamgen.solvers.point import analyze_point_board

    img, src = read_board(folder)
    if img is None:
        return {"ok": False, "reason": "no_board"}
    prompt = read_prompt(folder)
    roi = (20, 145, 480, 320) if img.shape[1] >= 500 else None
    res = analyze_point_board(
        img, prompt, roi, debug_path=folder / "point_vis.png"
    )
    picks = res.get("picks", [])
    return {
        "ok": bool(picks),
        "src": src,
        "picks": len(picks),
        "points": [[round(float(v), 1) for v in p["frame_point"]] for p in picks],
        "detail": [
            {k: p.get(k) for k in ("proto_kind", "proto_sim", "mass", "top", "top_p")}
            for p in picks
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(jf.OUT / "family_captures"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    root = Path(args.root)
    folders = sorted(p for p in root.rglob("[0-9][0-9]_*") if p.is_dir())
    if not folders:
        print("no capture folders under", root)
        return 2

    rows = []
    for folder in folders:
        prompt = read_prompt(folder)
        family = folder.name.split("_", 1)[1]
        if family.startswith("jigsaw") or family == "picture-drag":
            res = run_jigsaw(folder)
        elif family.startswith("point"):
            res = run_point(folder)
        else:
            res = {"ok": None, "reason": "no_solver"}
        res.update({"folder": folder.name, "family": family, "prompt": prompt})
        rows.append(res)
        mark = {True: "PASS", False: "FAIL", None: "skip"}[res.get("ok")]
        print(
            f"{mark:4} {folder.name:24} {res.get('reason', '')} "
            f"conf={res.get('confidence', '')} picks={res.get('picks', '')}"
        )

    summary = {
        "folders": len(rows),
        "pass": sum(1 for r in rows if r.get("ok") is True),
        "fail": sum(1 for r in rows if r.get("ok") is False),
        "skip": sum(1 for r in rows if r.get("ok") is None),
        "rows": rows,
    }
    out = Path(args.out) if args.out else root / "validation.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps({k: summary[k] for k in ("folders", "pass", "fail", "skip")}))
    print("wrote", out)
    return 0 if summary["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
