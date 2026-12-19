# Artifacts

Generated data, captures, and model files. Most of this directory is
regenerable or run-specific; only the prototypes and `models/probe.pt` are
required to solve offline.

## Directories

| Path | Contents | Keep? |
|---|---|---|
| `models/probe.pt`, `models/metrics.json` | trained probe + held-out report | **required** |
| `icon_prototypes/` | masked CLIP prototype PNGs (irons, robots, batteries, vacuums, lamps, hangers) | **required** |
| `embeddings/clip_vitb32/` | cached CLIP embeddings for the training manifest | regenerable (large) |
| `runs/` | per-attempt live outputs (`summary.json`, `results.json`, canvases, tiles) | evidence |
| `runs/steam_client_probe/` | **the end-to-end Steam run**: scripts, logs, token, submit result, credentials, `account_created.png` | **evidence — do not delete** |
| `ultralytics/legacy_runs/` | old top-level Ultralytics segment predictions | disposable |
| `live/` | raw live challenge captures used by tests | evidence |
| `collected/` | canvas/hook captures for the dataset pipeline | regenerable |
| `profiles/` | browser profiles (cookies/history) | local only, not backed up |
| `analysis/` | one-off analysis plots/tables | disposable |
| `solvers/` | generic solver debug outputs | disposable |
| `icons_agent/`, `icons_agent2/`, `icons_fix/` | icon-solver visual debugging | disposable |
| `lines_agent/`, `overlap_agent/`, `drag_agent/` | per-solver debugging | disposable |
| `warmups/` | CLIP warmup scenes | disposable |
| `oracle/` | oracle/gold-selection experiments | disposable |
| `steam_signup/` | early Steam signup artifacts (web path) | evidence |
| `logs/` | pipeline logs | disposable |

## The canonical live evidence

`artifacts/runs/steam_client_probe/` contains:

| File | Meaning |
|---|---|
| `account_credentials.json` | account name, password, email, SteamID64 |
| `account_result.json` | sanitized `bSuccess` / `eresult` / page state |
| `account_created.png` | “New Account Created Successfully” dialog |
| `last_token.json` | final live token, gid, prompt, page count |
| `submit_result.json` | `ajaxverifyemail` click + response |
| `auto_solver.log` | timestamped live history |
| `auto_status.json` | last phase/status |
| `point_p1_vis.png`, `point_p2_vis.png` | overlays of the live picks |
| `*.py` | the historical probe scripts (shims for the promoted modules) |

## Cleaning

Safe to delete: `analysis/`, `solvers/`, `*_agent*/`, `warmups/`, `oracle/`,
`logs/`, `ultralytics/`, and `embeddings/` if you will re-embed.

Do **not** delete: `models/`, `icon_prototypes/`, `runs/steam_client_probe/`,
or `live/` (tests reference specific captures).
