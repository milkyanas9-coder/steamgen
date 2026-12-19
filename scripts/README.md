# Scripts

Runnable entry points, grouped by purpose. All paths are relative to the repo
root; run them from the root with the venv Python.

```powershell
.venv\Scripts\python.exe scripts\<group>\<script>.py --help
```

## `live/`

| Script | Purpose |
|---|---|
| `steam_join.py` | **live Steam client**: solve one challenge, optionally submit |
| `jigsaw_watch.py` | reroll until a hexagon/star jigsaw appears; with `--allow-drag` drags the chosen piece, presses the challenge's Verify button and reports the token (never submits the Steam form); rerolls an inconclusive plan instead of guessing |
| `jigsaw_probe.py` | step-by-step drag diagnostic: captures the canvas after pick, move, wheel, and place, then returns the piece (does not press Verify) |
| `new_duck_alias.py` | create fresh `@duck.com` aliases (`DDG_EMAIL_TOKEN`) and record them in `artifacts/emails/duck_aliases.json` |
| `solve_point.py` | offline solve of a saved point-board screenshot |
| `solve_live.py` | public hCaptcha demo runner (Playwright, family dispatch) |
| `live_probe.py` | demo probe with per-family pass rates, browser/profile options |
| `steam_signup.py` | older web join driver (UC Chrome); kept for reference |

## `collect/`

| Script | Purpose |
|---|---|
| `collect_live.py` | capture live challenge instances with setup data + hi-res canvas |
| `collect_tasks.py` | download task images/configs captured by `probe_hooks` |
| `capture_canvas.py` / `capture_canvas_hires.py` | save the live canvas |
| `probe_hooks.py` | inspect the init-script telemetry hook |
| `probe_network.py` | log challenge network traffic |
| `probe_browser.py` | browser capability/signal probe |
| `explore_keys.py` | enumerate demo sitekeys |

## `research/`

One-off analysis and visualisation helpers:

- `analyze_canvas.py`, `analyze_overlap.py`, `analyze_strokes.py`
- `check_drag.py`, `stroke_texture.py`
- `clip_stickers_test.py`, `clip_windows.py`, `icon_clip_test.py`,
  `icon_id.py`, `icon_sheet.py`, `segment_icons.py`
- `detect_proto.py` (rebuilds icon prototypes)
- `picture_drag_solve.py` (solve a saved board/piece pair, write an overlay)
- `jigsaw_solve.py` (solve a saved hexagon-jigsaw canvas, mark hole/pieces/
  drag, optional `--fill` preview)
- `oracle_gold_test.py`, `task_sheet.py`, `yolo_icons_test.py`
- `diag_task.ps1` (environment diagnostics)

These are not part of the live path; they assume captures under
`artifacts/`.

## `train/`

| Script | Purpose |
|---|---|
| `extract_embeddings.py` | CLIP-embed the manifest |
| `train_probe.py` | train the multi-class and pair probes |
| `run_pipeline.ps1` | run both in order, logging to `artifacts/logs/` |

## Conventions for new scripts

- Keep them thin: import from `steamgen`, no solver logic in `scripts/`.
- Use `steamgen.paths.ROOT` instead of hardcoded absolute paths.
- Add a module docstring with one usage example.
