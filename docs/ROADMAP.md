# Roadmap

Ordered by impact on “can I run this unattended and trust the result?”.

## P0 — close the hard gap

### 1. Automate the drag puzzle live

Three families need this: the canvas match-3 board (solver exists), the
hexagon jigsaw the Steam client actually serves (solver + live wiring exist),
and the picture-piece `image_drag_drop` board (solver exists, not observed).

Done:

- trusted input primitive - `steamgen.cdp.CDP.drag()` sends
  `mousePressed -> mouseMoved(buttons=1) -> mouseReleased` with a curved,
  jittered path;
- hexagon jigsaw - `steamgen.solvers.puzzle_drag.solve_jigsaw()` finds the hole
  and both tray pieces on the painted canvas and picks the piece whose rim
  continues the picture; verified on a real capture (23.5 vs 34.4) and pinned
  by `tests/test_puzzle_drag.py` at 1x and 2x. The hole floor is 0.70 because
  a clipped outline can score 0.80, and the vertex cap is 16 so star/flower
  shaped holes (which keep every lobe) are still accepted;
- live capture path - `join_flow.run_jigsaw_challenge()` screenshots the
  challenge canvas, solves, and reports the plan; the drag is gated behind
  `--allow-drag` (default off);
- **live jigsaw solve** - `scripts/live/jigsaw_watch.py` rerolls until a jigsaw
  board appears, drags the chosen piece with trusted input, then presses the
  challenge's own **Verify** button (the board does not auto-submit and the
  button switches from Skip to Verify once the drop registers). A plan below
  `MIN_CONFIDENCE` is rerolled, not guessed. Solved live on 2026-12-12: token
  length 2,648 (watcher) and 2,627 (library path), Steam form left unsubmitted;
- picture-piece solver - `steamgen.solvers.picture_drag.solve_piece_drag()`
  (hole from rim continuity, interior flatness, boundary discontinuity);
- read-only capture - unsupported boards still dump the challenge DOM plus
  image/canvas crops to `artifacts/runs/steam_client_probe/unsupported_debug/`;
- **real submission** - `scripts/live/steam_join.py --allow-drag --submit`
  solved a live electricity board and clicked `#createAccountButton` once:
  `join/ajaxverifyemail` returned HTTP 200 `{"success":1}`, and the page moved
  to "Verify Your Email". Foreground app unchanged. 2026-12-12 03:06; no
  fixed cooldown is enforced.

Remaining:

- match-3 canvas board: same live loop (drag + Verify) on a board from that
  family;
- picture-piece `image_drag_drop`: not served by Steam yet; solver is ready.

**Done when:** a captured drag board is solved live and produces a token.
*Jigsaw: met.*

### 2. Validate the instrument grid live

Capture a clean “instruments that have strings” board, log per-tile scores and
selection, and perform one operator-approved submission.

**Done when:** one accepted token from this family, plus a saved overlay.

## P1 — make success measurable

### 3. Per-family success ledger

`artifacts/runs/*/summary.json` already records attempts. Add a small reducer
that aggregates by family and token outcome into
`artifacts/reports/success_by_family.json`, including:

- attempts, tokens issued, accepted submissions;
- challenge type and page count;
- failure reason taxonomy (`no_token`, `unsupported`, `101`, `stale`).

**Done when:** `python -m steamgen report` prints a table from existing runs.

### 4. Token freshness and submission guard tests

Unit-test `submit_live`-style logic: refuse stale tokens, mismatched gids,
unexpected form state. Keep the guard independent of CDP.

## P2 — robustness

### 5. Challenge-family detection from the DOM payload

Today the live flow infers the family from the iframe size (≥470 px → point
board) and prompt keywords. Prefer the `request_type`, `shape_type`, and
`tasklist` from the challenge payload when available, with size as fallback.

### 6. More electricity decoys

Add prototypes/vetoes for: manual can opener, hand saw, scissors, candle,
broom, ladder, paper bag. Each should be a masked prototype plus a test.

### 7. Canvas-size robustness

Most solvers assume 1000×940 and a fixed ROI. Add detection/validation for
different devtool sizes and reject with a clear log instead of clicking blind.

### 8. SAM proposal recall

Instrument the icon/line solvers to dump “no usable mask” cases and add
classical fallbacks where SAM is weakest (heavy occlusion, pastel art).

## P3 — developer experience

### 9. Git + CI

- `git init`, initial commit, tag `v0.1.0`.
- CI: Linux CPU job for `test_prompts`, `test_manifest`, `test_dispatch`,
  `test_countgrid`, plus a Windows GPU job for the full suite (manual).
- Pre-commit: ruff/format + `compileall`.

### 10. Packaging and docs

- `python -m steamgen` already works; add `steamgen-demo` console script.
- Generate API docs (mkdocstrings) from docstrings.
- Add a short GIF/diagram of the coordinate mapping.

### 11. Secret hygiene

`account_credentials.json` contains a real password. Move secrets to
`~/.steamgen/credentials.json` (outside the repo) or an env var, and keep a
redacted example in `artifacts/`.

## Explicit non-goals

- Supporting non-Steam sites.
- Bypassing rate limits or hCaptcha’s behavioural scoring by artificial
  means; the project measures robustness, it does not try to defeat anti-bot
  telemetry.
- Training a new backbone. CLIP + prototypes is the chosen trade-off; a new
  backbone only if the recall gap on new sticker art proves large.
