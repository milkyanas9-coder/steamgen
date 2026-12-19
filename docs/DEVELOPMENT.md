# Development guide

## Environment

- Python **3.12+**
- PyTorch (CUDA build recommended), OpenCLIP, Ultralytics, OpenCV,
  Playwright, pytest
- Windows is the primary platform (the live flow uses Win32 window APIs)

```powershell
# Create/refresh the venv and install the package editable.
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e .
.venv\Scripts\playwright.exe install chromium

# Optional browser stack for the demo runner.
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

`pyproject.toml` owns dependencies; `requirements.txt` only adds the optional
undetected-Chrome/Edge stack.

## Common commands

```powershell
# All tests
.venv\Scripts\python.exe -m pytest -q

# Fast tests (no SAM/CLIP/CUDA)
.venv\Scripts\python.exe -m pytest -q tests\test_prompts.py tests\test_manifest.py tests\test_dispatch.py

# CLI
.venv\Scripts\python.exe -m steamgen --help
.venv\Scripts\python.exe -m steamgen targets
.venv\Scripts\python.exe -m steamgen point --board <png> --prompt "<prompt>"

# Live
.venv\Scripts\python.exe scripts\live\solve_live.py --key easy --attempts 1
.venv\Scripts\python.exe scripts\live\steam_join.py
```

Or use the wrapper:

```powershell
.\tasks.ps1 test
.\tasks.ps1 test-fast
.\tasks.ps1 point -Board artifacts\runs\steam_client_probe\live_520.png -Prompt "Select the item that uses electricity to work"
.\tasks.ps1 targets
```

## Project conventions

### Imports and paths

- Import from the package: `from steamgen.solvers.point import ...`.
- Never hardcode `C:\Users\...`. Use `steamgen.paths`:

```python
from steamgen.paths import ROOT, ARTIFACTS_DIR, weight_path
sam = weight_path("sam_b.pt")
out = ARTIFACTS_DIR / "runs" / "my_run"
```

- Historical scripts under `artifacts/runs/steam_client_probe/` are evidence.
  Do not extend them; add code to `src/steamgen/` and a thin entry point under
  `scripts/live/`.

### Coordinates

- Solvers take a **1000Ã—940 BGR canvas** and return absolute canvas points.
- Task ROI is `canvas[270:910, 20:980]`.
- Point boards are a 520Ã—570 frame; `solvers/point.py` maps frame â†” canvas.
- When clicking, add the challenge iframe's page-space `x,y`.
- Keep the mapping explicit in debug overlays; do not eyeball offsets.

### Solver style

- Pure functions with small dataclasses; lazy model singletons.
- Keep the model-free selection logic separate from scoring so tests can run
  without SAM/CLIP (see `_select_electricity`).
- Log enough to diagnose: prompt, thresholds, per-proposal scores, selection.
- Return an empty list rather than guessing when confidence is genuinely low,
  **except** where hCaptcha requires at least one shape (`min_shapes=1`).

### Tests

- Put offline regressions on captured scenes in `tests/`.
- Mark model-dependent tests with the existing `requires_models` skip when
  `sam_b.pt`, CUDA, or CLIP is unavailable.
- A new challenge family needs: a captured scene, a solver test, and a
  dispatch test mapping the prompt to the family.

## Adding a challenge family

1. **Capture** a representative scene into `artifacts/live/<run>/`.
2. **Add a solver** in `src/steamgen/solvers/<family>.py` with a
   `solve_<family>(canvas_bgr, ...) -> list[tuple[float, float]]` entry point.
3. **Route it** in `src/steamgen/agent/dispatch.py` (prompt match + flow).
4. **Test it** in `tests/test_<family>.py` using the captured scene.
5. **Live-test** on the public demo first, then the Steam client.
6. **Document it** in `docs/CHALLENGE_TYPES.md` and update the README results.

## Debugging

| Tool | Use |
|---|---|
| `artifacts/runs/<run>/solve/...` | captured canvases/tiles from a live attempt |
| `solvers/*` `analyze_*` helpers | intermediate boxes/scores for overlays |
| `--debug` on the point CLI | writes a green/red overlay PNG |
| `python -m steamgen targets` | confirm the CDP endpoint and iframe targets |
| `auto_solver.log` | timestamped live phases and failures |
| `auto_status.json` | last phase/status for an interrupted run |

For live CDP debugging, attach a shell and evaluate small expressions:

```python
from steamgen.cdp import connect, find_target
t = find_target("#frame=challenge")
c = connect(t)
print(c.eval("document.body.innerText.slice(0,300)"))
c.close()
```

## Environment variables

| variable | effect |
|---|---|
| `STEAMGEN_ROOT` | override the detected checkout root |
| `STEAMGEN_ALLOW_CPU_SAM=1` | allow slow CPU SAM in tests/probes |

## Versioning

- Package version: `pyproject.toml` / `src/steamgen/__init__.py` (`0.1.0`).
- Record user-visible changes in `CHANGELOG.md`.
- There is no git repository yet. If you initialize one, the provided
  `.gitignore` already excludes the large/regenerable trees.

## Pre-commit checklist

```powershell
.venv\Scripts\python.exe -m compileall -q src scripts tests
.venv\Scripts\python.exe -m pytest -q
```

Both should be clean before a live run.
