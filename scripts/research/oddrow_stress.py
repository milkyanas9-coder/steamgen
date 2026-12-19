"""Stress harness for the odd-row solver, meant to run on a GitHub runner.

Builds synthetic 4x4 odd-row boards that mimic the Riot hCaptcha puzzle
(pastel voxel objects with dark outlines over plaid / contour backgrounds on a
perspective grid), runs ``steamgen.solvers.odd_row.analyze_odd_row`` on each
board, and reports accuracy and decision margins.  Also includes "hard" cases
where the odd object is a one-block edit of the majority shape, and negative
boards with no odd row (the solver is expected to fail closed).

Usage (from the repo root, package installed)::

    python scripts/research/oddrow_stress.py --cases 10 --negatives 2 \
        --seed 20261219 --out artifacts/heavy/oddrow_stress

Writes ``stress_report.json`` and overlay PNGs for failures / a few samples.
Pure CPU, deterministic given ``--seed``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.solvers.odd_row import analyze_odd_row  # noqa: E402

PROMPT = "Click the object that is different from its row"

SHAPES: dict[str, list[str]] = {
    "T": ["XXX", ".X.", ".X."],
    "F": ["XXX", "X..", "XX."],
    "L": ["X..", "X..", "XXX"],
    "U": ["X.X", "X.X", "XXX"],
    "P": ["XX.", "XX.", "X.."],
    "Z": ["XX.", ".X.", ".XX"],
    "plus": [".X.", "XXX", ".X."],
    "H": ["X.X", "XXX", "X.X"],
    "stairs": ["..X", ".X.", "X.."],
}

PALETTE = [
    (82, 108, 225),   # red/pink (BGR)
    (225, 170, 95),   # blue
    (95, 200, 120),   # green
    (60, 190, 235),   # yellow/beige
    (210, 115, 205),  # purple/pink
    (215, 215, 215),  # light grey/beige
    (150, 120, 210),  # violet
    (120, 190, 190),  # teal
]


# ---------------------------------------------------------------------------
# Synthetic board generation
# ---------------------------------------------------------------------------


def _shape_cells(rows: list[str]) -> list[tuple[int, int]]:
    cells = []
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in "Xx#":
                cells.append((x, y))
    return cells


def _hard_variant(rows: list[str], rng: np.random.Generator) -> list[tuple[int, int]]:
    """Return a one-block edit of the shape (one block removed, one added)."""
    cells = _shape_cells(rows)
    occupied = set(cells)
    candidates = [(x, y) for x in range(4) for y in range(4) if (x, y) not in occupied]
    rng.shuffle(candidates)
    order = list(cells)
    rng.shuffle(order)
    return [(x, y) for (x, y) in order[:-1]] + [candidates[0]]


def _draw_object_on_patch(
    cells: list[tuple[int, int]], color: tuple[int, int, int], unit: int, angle: float
) -> tuple[np.ndarray, np.ndarray]:
    max_x = max(x for x, _ in cells) + 1
    max_y = max(y for _, y in cells) + 1
    size = 4 * unit + 32
    patch = np.zeros((size, size, 3), np.float32)
    alpha = np.zeros((size, size), np.float32)

    off_x = (size - max_x * unit) // 2
    off_y = (size - max_y * unit) // 2
    pad = max(2, unit // 6)
    outline = (28, 26, 34)

    def rect_mask(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int, value: float) -> None:
        x0 = max(0, min(size, x0)); x1 = max(0, min(size, x1))
        y0 = max(0, min(size, y0)); y1 = max(0, min(size, y1))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = value

    # Soft drop shadow offset down-right.
    shadow = np.zeros((size, size), np.float32)
    for bx, by in cells:
        x0 = off_x + bx * unit + unit // 8
        y0 = off_y + by * unit + unit // 5
        rect_mask(shadow, x0, y0, x0 + unit + pad, y0 + unit + pad, 1.0)
    shadow = cv2.GaussianBlur(shadow, (0, 0), max(1.0, unit / 9.0))
    patch[:] = patch * (1 - shadow[..., None] * 0.38) + np.array([20, 18, 24], np.float32) * (
        shadow[..., None] * 0.38
    )
    alpha = np.maximum(alpha, shadow * 0.45)

    for bx, by in cells:
        x0 = off_x + bx * unit
        y0 = off_y + by * unit
        # Outline pass then fill, slightly inset per block to suggest cubes.
        om = np.zeros((size, size), np.float32)
        rect_mask(om, x0 - pad, y0 - pad, x0 + unit + pad, y0 + unit + pad, 1.0)
        patch[:] = patch * (1 - om[..., None]) + np.array(outline, np.float32) * om[..., None]
        alpha = np.maximum(alpha, om)

        fill = np.clip(np.array(color, np.float32) + np.array([12, 10, 8], np.float32), 0, 255)
        fm = np.zeros((size, size), np.float32)
        rect_mask(fm, x0, y0, x0 + unit, y0 + unit, 1.0)
        patch[:] = patch * (1 - fm[..., None]) + fill * fm[..., None]
        alpha = np.maximum(alpha, fm)

        # Bright top-left highlight and dark bottom-right edge for voxel depth.
        hi = np.zeros((size, size), np.float32)
        rect_mask(hi, x0 + pad, y0 + pad, x0 + unit - pad, y0 + max(pad + 2, unit // 3), 1.0)
        patch[:] = patch * (1 - hi[..., None] * 0.45) + np.array([255, 255, 255], np.float32) * (
            hi[..., None] * 0.45
        )
        lo = np.zeros((size, size), np.float32)
        rect_mask(lo, x0 + pad, y0 + unit - max(pad + 2, unit // 4), x0 + unit - pad, y0 + unit - pad, 1.0)
        patch[:] = patch * (1 - lo[..., None] * 0.35) + np.array([40, 40, 50], np.float32) * (
            lo[..., None] * 0.35
        )

    if abs(angle) > 0.05:
        mat = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle, 1.0)
        patch = cv2.warpAffine(patch, mat, (size, size), flags=cv2.INTER_LINEAR)
        alpha = cv2.warpAffine(alpha, mat, (size, size), flags=cv2.INTER_LINEAR)
    return np.clip(patch, 0, 255).astype(np.uint8), np.clip(alpha * 255, 0, 255).astype(np.uint8)


def _paste(canvas: np.ndarray, patch: np.ndarray, alpha: np.ndarray, cx: float, cy: float) -> None:
    ph, pw = patch.shape[:2]
    x0 = int(round(cx - pw / 2.0))
    y0 = int(round(cy - ph / 2.0))
    h, w = canvas.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = min(pw, w - x0), min(ph, h - y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    dst = canvas[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1].astype(np.float32)
    src = patch[sy0:sy1, sx0:sx1].astype(np.float32)
    a = (alpha[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0)[..., None]
    canvas[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] = np.clip(dst * (1 - a) + src * a, 0, 255).astype(np.uint8)


def _lattice(corners: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = corners
    pts = np.zeros((5, 5, 2), np.float32)
    for j in range(5):
        u = j / 4.0
        left = tl * (1 - u) + bl * u
        right = tr * (1 - u) + br * u
        for i in range(5):
            v = i / 4.0
            pts[j, i] = left * (1 - v) + right * v
    return pts


def _draw_background(
    canvas: np.ndarray,
    quad: np.ndarray,
    style: str,
    rng: np.random.Generator,
    card_top: int | None,
) -> None:
    h, w = canvas.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if card_top is not None:
        mask[card_top:, :] = 255
        region = canvas[card_top:]
        y_offset = card_top
    else:
        mask[:, :] = 255
        region = canvas
        y_offset = 0
    rh, rw = region.shape[:2]

    if style == "flat":
        base = np.array(rng.integers(135, 215, 3), np.float32)
        region[:] = np.clip(base + rng.normal(0, 3, (rh, rw, 3)), 0, 255).astype(np.uint8)
        return

    # Low-frequency pastel color field.
    gh, gw = max(2, rh // 24), max(2, rw // 24)
    noise = rng.normal(0, 1, (gh, gw, 3)).astype(np.float32)
    field = cv2.resize(noise, (rw, rh), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), 12)
    base = np.array(rng.integers(140, 205, 3), np.float32)
    region[:] = np.clip(base + field * 28.0, 40, 248).astype(np.uint8)
    mean_bg = region.reshape(-1, 3).mean(axis=0)

    overlay = region.copy()
    if style == "plaid":
        line_tint = np.clip(mean_bg * 0.72, 30, 200)
        step = int(rng.integers(20, 34))
        phase = int(rng.integers(0, step))
        yy = np.arange(rh, dtype=np.float32)
        for x0 in range(-step, rw + step, step):
            xs = x0 + phase + 5.0 * np.sin(yy / rng.uniform(40.0, 90.0) + rng.uniform(0, 6))
            pts = np.stack([xs, yy], axis=1).astype(np.int32)
            cv2.polylines(overlay, [pts], False, tuple(int(c) for c in line_tint), 1, cv2.LINE_AA)
        xx = np.arange(rw, dtype=np.float32)
        for y0 in range(-step, rh + step, step):
            ys = y0 + phase + 4.0 * np.sin(xx / rng.uniform(50.0, 110.0) + rng.uniform(0, 6))
            pts = np.stack([xx, ys], axis=1).astype(np.int32)
            cv2.polylines(overlay, [pts], False, tuple(int(c) for c in line_tint), 1, cv2.LINE_AA)
    elif style == "contour":
        line_tint = np.clip(mean_bg * 0.70, 25, 190)
        centers = [(int(rng.integers(0, rw)), int(rng.integers(0, rh))) for _ in range(3)]
        spacing = int(rng.integers(11, 18))
        max_r = int(np.hypot(rw, rh)) + spacing
        for cx, cy in centers:
            for rad in range(spacing, max_r, spacing):
                cv2.circle(overlay, (cx, cy), rad, tuple(int(c) for c in line_tint), 1, cv2.LINE_AA)
    elif style == "waves":
        line_tint = np.clip(mean_bg * 0.74, 30, 195)
        xx = np.arange(rw, dtype=np.float32)
        amp = rng.uniform(6.0, 16.0)
        wavelength = rng.uniform(35.0, 80.0)
        for y0 in range(int(rng.integers(5, 18)), rh, int(rng.integers(12, 22))):
            ys = y0 + amp * np.sin(xx / wavelength + y0 * 0.05)
            pts = np.stack([xx, ys], axis=1).astype(np.int32)
            cv2.polylines(overlay, [pts], False, tuple(int(c) for c in line_tint), 1, cv2.LINE_AA)
    region[:] = cv2.addWeighted(region, 0.55, overlay, 0.45, 0)

    # Restore card/background outside the board quad only for grid area? The
    # pattern is allowed everywhere on the card, like real boards.
    canvas[y_offset:y_offset + rh] = region


def make_board(
    seed: int,
    *,
    negative: bool = False,
    hard: bool = False,
    forced_row: int | None = None,
    forced_col: int | None = None,
    forced_style: str | None = None,
    forced_layout: str | None = None,
    forced_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    if forced_size is not None:
        w, h = forced_size
    else:
        w, h = [(1000, 940), (1024, 940), (960, 900)][int(rng.integers(0, 3))]
    layout = forced_layout or str(rng.choice(["card", "full"]))
    style = forced_style or str(rng.choice(["plaid", "contour", "waves", "flat"]))

    if layout == "card":
        canvas = np.full((h, w, 3), 22, np.uint8)
        card_top = int(h * rng.uniform(0.27, 0.33))
        card_tint = np.array(rng.integers(225, 250, 3), np.float32)
        canvas[card_top:, :] = card_tint.astype(np.uint8)
        top_y = card_top + h * rng.uniform(0.08, 0.12)
        bot_y = h * rng.uniform(0.84, 0.90)
        corners = np.array(
            [
                [w * rng.uniform(0.23, 0.27), top_y + rng.uniform(-8, 8)],
                [w * rng.uniform(0.73, 0.77), top_y + rng.uniform(-8, 8)],
                [w * rng.uniform(0.79, 0.84), bot_y + rng.uniform(-8, 8)],
                [w * rng.uniform(0.16, 0.21), bot_y + rng.uniform(-8, 8)],
            ],
            np.float32,
        )
    else:
        card_top = None
        canvas = np.full((h, w, 3), 235, np.uint8)
        j = lambda amt=10: float(rng.uniform(-amt, amt))  # noqa: E731
        corners = np.array(
            [
                [w * 0.10 + j(), h * 0.10 + j()],
                [w * 0.90 + j(), h * 0.10 + j()],
                [w * 0.90 + j(), h * 0.90 + j()],
                [w * 0.10 + j(), h * 0.90 + j()],
            ],
            np.float32,
        )

    _draw_background(canvas, corners, style, rng, card_top)
    pts = _lattice(corners)

    # Grid lines.
    grid_color = (48, 46, 52)
    thickness = 2 if w >= 980 else 2
    for j in range(5):
        cv2.line(canvas, tuple(np.round(pts[j, 0]).astype(int)), tuple(np.round(pts[j, 4]).astype(int)), grid_color, thickness, cv2.LINE_AA)
    for i in range(5):
        cv2.line(canvas, tuple(np.round(pts[0, i]).astype(int)), tuple(np.round(pts[4, i]).astype(int)), grid_color, thickness, cv2.LINE_AA)

    shape_names = list(SHAPES)
    rng.shuffle(shape_names)
    row_shapes = shape_names[:4]
    odd_row = int(forced_row if forced_row is not None else rng.integers(0, 4))
    odd_col = int(forced_col if forced_col is not None else rng.integers(0, 4))
    if negative:
        odd_row = odd_col = -1

    board_meta = {
        "size": [w, h],
        "layout": layout,
        "style": style,
        "negative": negative,
        "hard": hard,
        "odd_row": None if negative else odd_row + 1,
        "odd_col": None if negative else odd_col + 1,
        "row_shapes": row_shapes,
    }

    # Draw cells row by row.
    for r in range(4):
        row_cells = [(r, c) for c in range(4)]
        majority_shape = row_shapes[r]
        majority_color = PALETTE[(r + int(rng.integers(0, 2))) % len(PALETTE)]
        majority_cells = _shape_cells(SHAPES[majority_shape])

        for c in range(4):
            center = pts[r:r + 2, c:c + 2].reshape(-1, 2).mean(axis=0)
            cell_w = float(np.linalg.norm(pts[r, c + 1] - pts[r, c]))
            cell_h = float(np.linalg.norm(pts[r + 1, c] - pts[r, c]))
            unit = max(10, int(round(min(cell_w, cell_h) * 0.105)))
            angle = float(rng.uniform(-4.0, 4.0))

            if not negative and (r, c) == (odd_row, odd_col):
                if hard:
                    cells = _hard_variant(SHAPES[majority_shape], rng)
                    color = majority_color
                    # Small color jitter only, so shape is the main cue.
                    color = tuple(int(np.clip(v + rng.integers(-18, 19), 30, 245)) for v in color)
                else:
                    odd_name = shape_names[(shape_names.index(majority_shape) + int(rng.integers(1, len(shape_names)))) % len(shape_names)]
                    cells = _shape_cells(SHAPES[odd_name])
                    color = PALETTE[int(rng.integers(0, len(PALETTE)))]
            else:
                cells = majority_cells
                color = majority_color

            patch, alpha = _draw_object_on_patch(cells, color, unit, angle)
            _paste(canvas, patch, alpha, float(center[0]), float(center[1]))

    # Mild sensor-like degradation for some boards.
    if rng.random() < 0.5:
        canvas = cv2.GaussianBlur(canvas, (0, 0), 0.5)
    if rng.random() < 0.4:
        noise = rng.normal(0, 3.0, canvas.shape).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            canvas = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    return canvas, board_meta


# ---------------------------------------------------------------------------
# Case runner
# ---------------------------------------------------------------------------


def _nearest_cell_from_point(point: tuple[float, float], meta: dict) -> tuple[int, int] | None:
    # Only used for diagnostics when detail.selected is absent.
    return None


def run_case(name: str, canvas: np.ndarray, meta: dict, out_dir: Path, save_overlay: bool) -> dict:
    debug_path = out_dir / f"{name}_overlay.png" if save_overlay else None
    t0 = time.time()
    result = analyze_odd_row(canvas, PROMPT, debug_path=str(debug_path) if debug_path else None)
    elapsed = time.time() - t0
    scores = result.get("scores") or {}
    detail = result.get("detail") or {}
    selected = detail.get("selected")
    ambiguous = bool(result.get("ambiguous"))
    points = result.get("points") or []

    record: dict = {
        "name": name,
        "meta": meta,
        "ambiguous": ambiguous,
        "reason": result.get("reason"),
        "selected": selected,
        "points": points,
        "elapsed_s": round(elapsed, 2),
        "scores": {
            key: scores.get(key)
            for key in ("global_gap", "oddity_margin", "top_oddity", "top_global_uniq")
        },
        "detail_selected": detail.get("selected"),
    }
    if meta.get("negative"):
        record["outcome"] = "correct_fail_closed" if ambiguous else "false_positive"
        record["correct"] = ambiguous
    else:
        expected = [meta["odd_row"], meta["odd_col"]]
        record["expected"] = expected
        record["correct"] = (not ambiguous) and selected == expected and len(points) == 1
        record["outcome"] = "correct" if record["correct"] else ("fail_closed" if ambiguous else "wrong_cell")
    return record


def check_captured_boards(out_dir: Path) -> list[dict]:
    fixture_dir = ROOT / "tests" / "fixtures" / "odd_row"
    candidates = {
        "b1": fixture_dir / "b1_canvas.png",
        "b2": fixture_dir / "b2_canvas.png",
    }
    fallback = {
        "b1": ROOT / "artifacts" / "runs" / "riot_solve" / "20261219_123740" / "canvas.png",
        "b2": ROOT / "artifacts" / "runs" / "riot_solve" / "20261219_132206" / "canvas.png",
    }
    records = []
    for name, path in candidates.items():
        if not path.is_file():
            path = fallback[name]
        if not path.is_file():
            records.append({"name": f"captured_{name}", "skipped": True, "reason": "capture missing"})
            continue
        image = cv2.imread(str(path))
        if image is None:
            records.append({"name": f"captured_{name}", "skipped": True, "reason": "capture unreadable"})
            continue
        t0 = time.time()
        result = analyze_odd_row(
            image, PROMPT, debug_path=str(out_dir / f"captured_{name}_overlay.png")
        )
        elapsed = time.time() - t0
        scores = result.get("scores") or {}
        detail = result.get("detail") or {}
        selected = detail.get("selected")
        record = {
            "name": f"captured_{name}",
            "ambiguous": bool(result.get("ambiguous")),
            "reason": result.get("reason"),
            "selected": selected,
            "expected": [1, 2],
            "points": result.get("points") or [],
            "elapsed_s": round(elapsed, 2),
            "scores": {
                key: scores.get(key)
                for key in ("global_gap", "oddity_margin", "top_oddity", "top_global_uniq")
            },
            "correct": (not result.get("ambiguous")) and selected == [1, 2],
            "outcome": "correct"
            if ((not result.get("ambiguous")) and selected == [1, 2])
            else ("fail_closed" if result.get("ambiguous") else "wrong_cell"),
        }
        records.append(record)
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=int, default=10, help="number of odd-row synthetic boards")
    ap.add_argument("--negatives", type=int, default=2, help="number of no-odd-row boards")
    ap.add_argument("--hard", type=int, default=0, help="how many of --cases are one-block hard variants (<= cases)")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--out", default="artifacts/heavy/oddrow_stress")
    ap.add_argument("--skip-captures", action="store_true")
    ap.add_argument("--overlays", type=int, default=3, help="save overlays for the first N normal cases")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    if not args.skip_captures:
        for record in check_captured_boards(out_dir):
            records.append(record)
            if record.get("skipped"):
                print(f"[captured] SKIP {record.get('reason')}")
            else:
                print(
                    f"[captured] {record['name']}: outcome={record['outcome']} "
                    f"selected={record['selected']} scores={record['scores']} "
                    f"t={record['elapsed_s']}s"
                )

    hard_count = max(0, min(args.hard, args.cases))
    for idx in range(args.cases):
        hard = idx < hard_count
        name = f"case_{idx:02d}{'_hard' if hard else ''}"
        canvas, meta = make_board(args.seed + idx * 7919, hard=hard)
        record = run_case(name, canvas, meta, out_dir, save_overlay=(idx < args.overlays))
        records.append(record)
        print(
            f"[{name}] expected=({meta['odd_row']},{meta['odd_col']}) "
            f"outcome={record['outcome']} selected={record['selected']} "
            f"margins={record['scores']} t={record['elapsed_s']}s"
        )

    for idx in range(args.negatives):
        name = f"negative_{idx:02d}"
        canvas, meta = make_board(args.seed + 500_000 + idx * 7907, negative=True, hard=False)
        record = run_case(name, canvas, meta, out_dir, save_overlay=True)
        records.append(record)
        print(
            f"[{name}] outcome={record['outcome']} selected={record['selected']} "
            f"margins={record['scores']} t={record['elapsed_s']}s"
        )

    real = [r for r in records if "skipped" not in r and "meta" in r]
    accuracy = float(np.mean([r["correct"] for r in real])) if real else float("nan")
    wrong = [r["name"] for r in real if not r["correct"]]
    report = {
        "seed": args.seed,
        "prompt": PROMPT,
        "cases_requested": args.cases,
        "hard_requested": hard_count,
        "negatives_requested": args.negatives,
        "total_records": len(records),
        "accuracy": accuracy,
        "wrong_or_unexpected": wrong,
        "records": records,
    }
    (out_dir / "stress_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(f"SUMMARY accuracy={accuracy:.3f} unexpected={wrong}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
