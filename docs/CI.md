# GitHub Actions runner for heavy jobs

The local PC is reserved for light editing.  CPU-heavy work (solver
regressions on captured boards, synthetic stress harnesses, probe training)
runs on GitHub-hosted `ubuntu-latest` runners in the repository
`milkyanas9-coder/steamgen`.

> **Visibility note.** The repository is public.  GitHub-hosted Actions on
> this account's private repositories are blocked by a billing/payment
> warning (`The job was not started because recent account payments have
> failed or your spending limit needs to be increased`), while public
> repositories run normally.  Before the first push the tracked tree was
> scanned for credentials/keys, and `.gitignore` excludes `.venv/`,
> `data/`, `weights/`, `artifacts/runs/`, `.env*`,
> `email_generation/.dev.vars`, `node_modules` and model checkpoints.  Do not
> commit private captures, account data or secrets; if the repo ever needs to
> go private again, move the heavy workflows to a public repository or fix the
> account billing first.

## What runs where

| Workflow | Trigger | What it does |
|---|---|---|
| `.github/workflows/ci.yml` | push to `main`, pull requests, manual | Installs CPU PyTorch + the package, runs `pytest -q` with the captured odd-row boards enabled (`STEAMGEN_RUN_ODD_ROW=1`). |
| `.github/workflows/heavy.yml` | manual (`workflow_dispatch`) | Runs one selected heavy task and uploads its outputs as a workflow artifact (14-day retention). |

Heavy tasks in `heavy.yml`:

- `oddrow-stress` — builds synthetic odd-row boards (plaid / contour / wave /
  flat backdrops, card and full layouts, varied canvas sizes, hard one-block
  variants and no-odd-row negatives), runs
  `scripts/research/oddrow_stress.py`, and checks the captured B1/B2 boards.
  Inputs: `cases`, `hard`, `negatives`, `seed`.
- `oddrow-boards` — runs `tests/test_odd_row.py` with
  `STEAMGEN_RUN_ODD_ROW=1` only.
- `train-probe` — downloads the `data-v1` release asset
  `clip-vitb32-embeddings.zip`, extracts it to
  `artifacts/embeddings/clip_vitb32`, and runs `scripts/train/train_probe.py`.
  Input: `seed`.
- `train-probe-v2` — same data download, runs
  `scripts/train/train_probe2.py` (hard-negative pair training + ensembled
  multiclass head). Inputs: `seed`, `epochs`, `pair_epochs`. Promotion is not
  automatic: download the artifact, inspect metrics, and promote manually.
- `pytest` — full test suite on the runner.
- `custom` — arbitrary shell command in the repository root. Input:
  `custom_command`.

The training data snapshot is stored as a GitHub Release asset, not in git:
release tag `data-v1`, asset `clip-vitb32-embeddings.zip` (`manifest.parquet`,
`image_emb.npy`, `text_emb.npy`, `labels.txt`, `config.json`).  If the
embeddings are rebuilt, upload a new release asset and update the
`gh release download` step.

## Triggering a run

From the GitHub web UI: **Actions → Heavy jobs (manual) → Run workflow**,
choose the task and inputs.

With the GitHub CLI (`gh auth login` once on the PC):

```powershell
gh workflow run heavy.yml -f task=oddrow-stress -f cases=12 -f hard=4 -f negatives=2
gh workflow run heavy.yml -f task=oddrow-boards
gh workflow run heavy.yml -f task=train-probe-v2 -f seed=17 -f epochs=50 -f pair_epochs=14
gh run list --workflow heavy.yml --limit 5
gh run watch <run-id>
gh run download <run-id> -n heavy-<task>-<run-id> -D artifacts\runner_out
```

With the REST API:

```powershell
$headers = @{ Authorization = "Bearer $env:GH_TOKEN"; Accept = "application/vnd.github+json" }
Invoke-RestMethod -Method Post `
  -Uri "https://api.github.com/repos/milkyanas9-coder/steamgen/actions/workflows/heavy.yml/dispatches" `
  -Headers $headers -ContentType "application/json" `
  -Body '{"ref":"main","inputs":{"task":"oddrow-stress","cases":"12"}}'
```

Run logs and artifacts are on the run page, or `gh run view <run-id> --log`.

## Runner limits and security notes

- GitHub-hosted `ubuntu-latest` is CPU-only (no GPU).  `heavy.yml` installs
  the CPU PyTorch wheel so jobs do not download CUDA libraries.
- Public repositories use GitHub-hosted standard runners without a minutes
  quota.  Typical test runs are a few minutes; training is tens of minutes.
  (Private repositories on this account currently fail to start because of
  the billing warning; see the visibility note above.)
- `GITHUB_TOKEN` in both workflows is scoped to `contents: read`; training
  jobs use it only to read the `data-v1` release asset.
- Never commit `.venv/`, `data/`, `weights/`, `artifacts/runs/`, `.env*`,
  `email_generation/.dev.vars`, cookies or credentials.  `.gitignore` covers
  these.  Live account flows (Riot/Steam) are not run in CI; the workflows
  never receive `RIOT_USER`/`RIOT_PASS`.
- Model outputs downloaded from runner artifacts are not auto-promoted; copy
  a vetted `probe.pt` to `artifacts/models/` manually.
