# steamgen

A from-scratch computer-vision system for hCaptcha area-select challenges:
its own dataset, trained probes, CLIP zero-shot + prototype matching, SAM
segmentation, per-family solvers, and a CDP-driven live agent that has
completed Steam's real signup flow end to end.

No third-party captcha-solving service or model is used at inference time.

> **Scope.** The project was built as a research exercise on challenge
> robustness. hCaptcha's terms prohibit automating their service without
> permission; only point this at sites you own or have written authorization
> to test. The Steam account created during development is a test account.

---

## What is in here

| Area | What it does |
|---|---|
| **Dataset + probe** | 165,668 labelled tiles, 103 classes; frozen CLIP ViT-B/32 embeddings; multi-class probe, prompt-conditioned pair probe, calibrated ensemble. Test top-1 **97.86 %**, pair AUC **0.9998**. |
| **Solvers** | Electricity point boards, instrument grids, count grids, two-shortest-lines, overlap lattice, drag-the-tile. |
| **Live agent** | Playwright demo runner and a synchronous CDP client for Steam's out-of-process hCaptcha iframes. |
| **Steam flow** | Opens one challenge, solves it, refreshes the token, submits the join form, verifies email, creates the account. |

Verified result (2026-12-11): `join/ajaxverifyemail → {"success":1}`,
email verified, `join/completesignup → {"bSuccess":true}`, account created.
See `docs/OPERATIONS.md` for the runbook and `docs/CHALLENGE_TYPES.md` for
per-family status.

---

## Quick start

```powershell
# Python 3.12. Install the package (editable) into the local venv.
uv pip install --python .venv\Scripts\python.exe -e .

# Offline regression suite (no network; GPU recommended for SAM scenes).
.venv\Scripts\python.exe -m pytest -q

# CLI overview.
.venv\Scripts\python.exe -m steamgen --help

# Solve a saved electricity point board.
.venv\Scripts\python.exe -m steamgen point `
    --board artifacts\runs\steam_client_probe\live_520.png `
    --prompt "Select the item that uses electricity to work"

# List Chrome DevTools targets on the Steam client endpoint.
.venv\Scripts\python.exe -m steamgen targets

# Live Steam client: solve one challenge, do not submit.
.venv\Scripts\python.exe scripts\live\steam_join.py
```

SAM (`sam_b.pt`) and YOLO-World (`yolov8s-worldv2.pt`) are loaded from
`weights/`; CLIP (`ViT-B-32.pt`) lives in `weights/clip/`.

### Heavy jobs on GitHub Actions

CI (`.github/workflows/ci.yml`) runs the test suite on pushes and pull
requests.  Heavy CPU work — odd-row stress harnesses, captured-board
regressions and probe training — is dispatched manually to GitHub-hosted
runners via `.github/workflows/heavy.yml`, keeping the local PC free.  See
`docs/CI.md` for triggers, inputs and artifacts (`public` repo
`milkyanas9-coder/steamgen`; no secrets or private data are committed):

```powershell
gh workflow run heavy.yml -f task=oddrow-stress -f cases=12 -f hard=4
gh workflow run heavy.yml -f task=train-probe-v2 -f epochs=50 -f pair_epochs=14
gh run list --workflow heavy.yml --limit 5
```

---

## Repository layout

```
steamgen/
├─ src/steamgen/
│  ├─ paths.py            # ROOT / WEIGHTS / ARTIFACTS anchors + weight resolver
│  ├─ cdp.py              # synchronous CDP client (Steam client, port 8080)
│  ├─ cli.py              # `python -m steamgen` entry point
│  ├─ prompts.py          # prompt canonicalization / label parsing
│  ├─ agent/              # Playwright session, hooks, humanized input, dispatch
│  ├─ data/               # raw dataset -> manifest
│  ├─ models/             # CLIP backbone, detectors, scorer, probe training
│  ├─ solvers/            # icons, point, strings, countgrid, lines, overlap, drag
│  └─ steam/              # live Steam join flow (hCaptcha -> token -> account)
├─ scripts/
│  ├─ collect/            # capture live tasks / hooks / canvases
│  ├─ research/           # one-off analysis and visualisations
│  ├─ train/              # embeddings + probe training + pipeline
│  └─ live/               # demo runner and Steam entry points
├─ tests/                 # 60 offline regression tests
├─ weights/               # sam_b.pt, FastSAM-s.pt, yolov8s-worldv2.pt, clip/
├─ artifacts/             # captures, embeddings, models, prototypes, runs
├─ data/                  # raw + processed datasets (not committed)
├─ docs/                  # architecture, challenge types, operations, models, roadmap
└─ tasks.ps1              # common dev commands
```

`artifacts/runs/steam_client_probe/` is the historical live-run folder. It is
kept as evidence; its three core modules (`cdp.py`, `point_solver.py`,
`auto_solver.py`) are now **thin compatibility shims** that re-export the
package (`steamgen.cdp`, `steamgen.solvers.point`,
`steamgen.steam.join_flow`). New code should import the package.

---

## How a solve works

1. **Capture** — a challenge screenshot (live) or a saved canvas (offline).
2. **Segment** — SAM automatic masks propose sticker/object regions.
3. **Identify** — CLIP text ensembles, image prototypes, and/or the trained
   probe score each proposal for the prompt.
4. **Select** — family-specific logic picks one point, a set of points, or a
   drag target; decoys (hangers, manual toothbrushes) are vetoed.
5. **Map** — canvas coordinates become page coordinates using the iframe
   offset and the canvas→frame scale.
6. **Act** — CDP mouse events or Playwright clicks; Next / Verify; poll
   `h-captcha-response` for a token.
7. **Submit** — refresh the token/gid immediately before the site POST; the
   token is single-use and short-lived.

Details: `docs/ARCHITECTURE.md`.

---

## Documented results

### Dataset / probe (held-out)

| signal | metric |
|---|---|
| multiclass probe, test top-1 | 0.9786 |
| pair probe, balanced AUC | 0.9998 |
| pair probe P / R / F1 @ 0.39 | 0.996 / 0.996 / 0.996 |
| zero-shot CLIP, val top-1 | 0.8715 |

The top-1 is dominated by frequent classes; rare classes are weak. The pair
probe is the reliable general component. See `artifacts/models/metrics.json`.

### Live

- **Steam signup (client CEF path)**: 1 submission → `success:1` → email
  verified → account created. Account `samanzasamanzo`
  (SteamID64 `76561198591119220`). Credentials:
  `artifacts/runs/steam_client_probe/account_credentials.json`.
  Proof: `account_created.png`.
- **Electricity point boards**: 4/4 saved boards after the decoy fix; both the
  singular and "every/all" forms are handled.
- **Instrument grid**: classifier built and self-tested; not yet validated on
  an accepted live submission.
- **Jigsaw drag**: automated (capture -> drag -> press Verify) and solved
  live with 2,627-2,648-char tokens; the watcher now rerolls an
  inconclusive board instead of guessing.
- **Join-form submit**: `steam_join.py --allow-drag --submit` returned HTTP
  200 `{"success":1}` on 2026-12-12 (electricity token, form advanced to
  "Verify Your Email"); foreground app untouched.
- **DuckDuckGo aliases**: with `DDG_EMAIL_TOKEN` set, every `steam_join` run
  uses a fresh `@duck.com` address, logged in
  `artifacts/emails/duck_aliases.json`; `--email` / `--no-duck` pin the old
  address.
- **Public demo (Playwright)**: verified passes on electricity icons and
  two-shortest-lines in earlier runs; per-run data in `artifacts/runs/*/`.

Honest success-rate framing: one successful end-to-end signup proves the path
works, not that it is reliable. Task mix dominates the real rate. See
`docs/ROADMAP.md`.

---

## Development

```powershell
# Run the fast, model-free tests.
.venv\Scripts\python.exe -m pytest -q tests\test_prompts.py tests\test_manifest.py tests\test_dispatch.py

# Rebuild embeddings + probe after changing the manifest.
.venv\Scripts\python.exe scripts\train\extract_embeddings.py
.venv\Scripts\python.exe scripts\train\train_probe.py

# Or the whole pipeline.
.\scripts\train\run_pipeline.ps1
```

Conventions, adding a solver, and debugging live challenges are covered in
`docs/DEVELOPMENT.md`.

---

## Documentation index

| Doc | Contents |
|---|---|
| `docs/ARCHITECTURE.md` | Module map, data flow, coordinates, HUD/layout invariants |
| `docs/CHALLENGE_TYPES.md` | Every challenge family, prompts, solver, status |
| `docs/MODELS.md` | Dataset, embeddings, probes, prototypes, CLIP/SAM usage |
| `docs/OPERATIONS.md` | Live Steam runbook, safety rules, token/email handling |
| `docs/DEVELOPMENT.md` | Setup, tests, adding solvers, debugging, conventions |
| `docs/ROADMAP.md` | Known gaps and the next work items |
| `scripts/README.md` | What each script is for |
| `artifacts/README.md` | What each artifact directory contains |
| `CHANGELOG.md` | Version history and the 2026-12-11 reorg |

---

## Limitations

- hCaptcha also scores browser/behavioural signals; a visually correct answer
  can still be rejected. The token is the only definitive success signal.
- Fixed ROI/lattice assumes the standard 1000×940 canvas; overlap supports
  translation refinement only, not rotation/pitch.
- SAM proposals can miss unusual art; classical fallbacks are best-effort.
- The trained probe's rare classes are much weaker than the aggregate top-1.
- Drag puzzles: jigsaw is automated; picture-piece boards are not served
  by Steam yet.
- Live submissions are operator-approved; back off if Steam throttles.
