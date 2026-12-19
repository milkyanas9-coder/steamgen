"""Enumerate the challenge families the live Steam join widget serves.

Capture-only harness: each iteration reloads the join page, fills the form,
clicks the hCaptcha checkbox, waits for the challenge widget, and dumps the
board (screenshot + canvas when present + DOM state).  Nothing is solved,
clicked through, or submitted, and the foreground window is never activated.

Usage
-----
    python scripts/live/capture_families.py --attempts 8
    python scripts/live/capture_families.py --attempts 3 --no-reload

Output: ``artifacts/runs/steam_client_probe/family_captures/<stamp>/``
with one ``NN_<family>/`` folder per attempt, plus ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import requests  # noqa: E402

from steamgen.cdp import CDP  # noqa: E402
import steamgen.steam.join_flow as jf  # noqa: E402

OUT = jf.OUT / "family_captures"
CAPTURE_EMAIL = "capture@example.com"


def family_of(prompt: str, info: dict) -> str:
    return jf.classify_family(prompt, info)


def wait_challenge(bs: CDP, sid: str, timeout: float = 25.0):
    """Wait for either a challenge widget or a passive token."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(0.5)
        tok, gid = jf.read_token(bs, sid)
        if len(tok) > 100:
            return None, tok, gid
        box, _ = jf.challenge_box(bs, sid)
        if box:
            return box, "", ""
    return None, "", ""


def capture_one(bs: CDP, sid: str, dest: Path) -> dict:
    box, tok, gid = wait_challenge(bs, sid)
    record: dict = {"ts": time.time(), "box": box}
    if tok:
        record["passive_token_len"] = len(tok)
        record["family"] = "passive"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "passive_token.txt").write_text(tok, encoding="utf8")
        return record
    if not box:
        record["family"] = "none"
        return record

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "box.json").write_text(json.dumps(box, indent=2), encoding="utf8")
    shot = jf.shot_box(bs, sid, box, dest / "board.png")
    if shot is not None:
        record["board_shape"] = list(shot.shape)

    matched = jf.attach_challenge2(bs, box)
    if not matched:
        record["family"] = "no_target"
        record["frames"] = jf.frames(bs, sid)
        return record
    csid, info, _tid = matched
    prompt = ((info.get("text") or "").split("\n") or [""])[0].strip()
    prompt_all = (info.get("text") or "").strip()
    record.update(
        {
            "prompt": prompt,
            "prompt_all": prompt_all,
            "family": family_of(prompt_all, info),
            "gid": gid,
        }
    )
    (dest / "prompt.txt").write_text(prompt_all, encoding="utf8")
    (dest / "dom.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8"
    )

    rect = jf.canvas_rect(info)
    if rect:
        page = {
            "x": box["x"] + rect["x"],
            "y": box["y"] + rect["y"],
            "w": rect["w"],
            "h": rect["h"],
        }
        record["canvas"] = page
        if jf.capture_canvas(bs, sid, csid, page, dest / "canvas.png") is None:
            record["canvas_capture"] = "failed"

    try:
        tok, gid = jf.read_token(bs, sid)
        if len(tok) > 100:
            (dest / "token.txt").write_text(tok, encoding="utf8")
            record["token_len"] = len(tok)
    except Exception as exc:  # noqa: BLE001
        record["token_error"] = repr(exc)
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", type=int, default=6)
    ap.add_argument("--email", default=CAPTURE_EMAIL)
    ap.add_argument(
        "--no-reload", action="store_true",
        help="reuse the already loaded join page for the first attempt",
    )
    args = ap.parse_args(argv)

    if not jf.ensure_window_visible():
        print("signup window not found", flush=True)
        return 2
    time.sleep(0.4)
    version = requests.get(f"{jf.BROWSER}/json/version", timeout=10).json()
    bs = CDP(version["webSocketDebuggerUrl"])
    sid = jf.attach_join(bs)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = OUT / stamp
    root.mkdir(parents=True, exist_ok=True)
    summary: list[dict] = []

    for i in range(1, args.attempts + 1):
        try:
            if i > 1 or not args.no_reload:
                box = jf.reload_and_fill(bs, sid, args.email)
                tok, _gid = jf.read_token(bs, sid)
                if len(tok) <= 100 and box:
                    jf.click(bs, sid, box["x"] + 31, box["y"] + 38)
            rec = capture_one(bs, sid, root / f"{i:02d}_pending")
            fam = rec.get("family") or "none"
            final = root / f"{i:02d}_{fam}"
            pending = root / f"{i:02d}_pending"
            if pending.exists():
                pending.rename(final)
            rec["dir"] = str(final)
            summary.append(rec)
            print(
                f"[{time.strftime('%H:%M:%S')}] {i}/{args.attempts} "
                f"family={fam} prompt={rec.get('prompt', '')[:70]!r}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            summary.append({"family": "error", "error": repr(exc)})
            print(f"[{time.strftime('%H:%M:%S')}] {i} error: {exc!r}", flush=True)
        time.sleep(0.6)

    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8"
    )
    counts: dict[str, int] = {}
    for rec in summary:
        counts[rec.get("family", "none")] = counts.get(rec.get("family", "none"), 0) + 1
    print("families:", json.dumps(counts, sort_keys=True), flush=True)
    print("captures:", root, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
