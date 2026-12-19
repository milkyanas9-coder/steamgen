# Models and data

Three learned components, two of which are used at solve time. Everything is
local; no inference calls leave the machine.

---

## 1. Dataset and manifest

- **165,668 images**, **103 semantic labels**, collected from public
  hCaptcha-related datasets (drandule, Inefficacy, Itsuki, orlov, sprite).
- `steamgen.data.manifest` scans `data/raw/`, deduplicates, balances classes,
  and writes `data/processed/manifest.parquet` with a reproducible split.

```powershell
.venv\Scripts\python.exe -c "from steamgen.data.manifest import build_manifest; build_manifest()"
```

Raw data is intentionally not committed (`.gitignore`). Rebuild it from the
public datasets if the checkout is fresh.

---

## 2. CLIP embeddings and probes

### Backbone

- OpenCLIP **ViT-B/32** (`laion2b_s34b_b79k`).
- Local checkpoint: `weights/clip/ViT-B-32.pt` (337 MB).
- `steamgen.models.clip_backbone` loads it once and caches embeddings to
  `artifacts/embeddings/clip_vitb32/`.

### Probes (`artifacts/models/probe.pt`, 5.8 MB)

| head | purpose |
|---|---|
| multi-class logistic | 103-class tile classification |
| prompt-conditioned pair | â€œis tile A more X than tile B?â€ â€” the general workhorse |
| zero-shot CLIP baseline | text similarity without training |
| calibrated ensemble | binary â€œcontains Xâ€ decision |

### Measured (held-out)

| signal | value |
|---|---|
| multiclass val top-1 | 0.9774 |
| multiclass test top-1 | 0.9786 |
| zero-shot val top-1 | 0.8715 |
| zero-shot inefficacy AUC | 0.9810 |
| pair val balanced AUC | **0.9998** |
| pair P / R / F1 @ 0.39 | 0.9960 / 0.9963 / 0.9962 |
| pair inefficacy AUC | 0.9975 |
| pair inefficacy F1 | 0.9841 |

Full per-class report: `artifacts/models/metrics.json`.

**Caveat.** The headline top-1 is dominated by frequent classes; several rare
classes score 0.0. The pair probe is the component the live ensemble relies
on. On the kawaii sticker boards the 103-class head does not match the art
style well, so electricity/instrument paths deliberately use CLIP zero-shot
and prototypes instead.

### Retraining

```powershell
# Embeddings (GPU; ~minutes depending on cache)
.venv\Scripts\python.exe scripts\train\extract_embeddings.py `
    --manifest data\processed\manifest.parquet `
    --out artifacts\embeddings\clip_vitb32

# Probe heads
.venv\Scripts\python.exe scripts\train\train_probe.py `
    --emb artifacts\embeddings\clip_vitb32 `
    --out artifacts\models

# Or both:
.\scripts\train\run_pipeline.ps1
```

---

## 3. Image prototypes

`artifacts/icon_prototypes/` holds masked CLIP patches of real stickers:

| kind | files |
|---|---|
| iron | `iron_j7p0/1.png`, `iron_j8p0a/b/c.png` |
| robot | `robot_a1p0/1.png`, `robot_a2p0/1.png`, `robot_a3p0.png` |
| battery | `battery_00easy.png`, `battery_09mod.png`, `battery_13mod.png`, `battery_d10.png` |
| vacuum | `vacuum_a1p0.png`, `vacuum_a3p1.png` |
| lamp | `lamp_client.png`, `lamp_live.png` |
| hanger (decoy) | `hanger_client.png`, `hanger_live.png` |

They were extracted from SAM full-sticker masks on reference captures. Text
labels alone are too weak (cosines cluster at 0.20â€“0.33); prototype cosine is
the primary electricity signal.

`icons.py` also has `ELECTRICITY_PROTOTYPES` metadata mapping each file to its
source capture, which makes regeneration and provenance auditable.

---

## 4. SAM and YOLO-World

| model | file | use |
|---|---|---|
| SAM | `weights/sam_b.pt` (358 MB) | class-agnostic mask proposals for icons/lines |
| FastSAM | `weights/FastSAM-s.pt` | fast proposal fallback/experiments |
| YOLO-World | `weights/yolov8s-worldv2.pt` | zero-shot detector fallback (`models/detector.py`) |

`steamgen.paths.weight_path()` resolves these from `weights/` and falls back
to the repo root for older checkouts. SAM runs on CUDA; CPU SAM is disabled
unless `STEAMGEN_ALLOW_CPU_SAM=1` because a pass takes minutes.

---

## 5. Where each model is used

| path | models |
|---|---|
| electricity point (`solvers/point.py`) | SAM proposals + prototypes + CLIP electric mass |
| icon areas (`solvers/icons.py`) | SAM + CLIP ensembles + optional probe |
| instrument grid (`solvers/strings.py`) | CLIP text ensembles |
| count grid (`solvers/countgrid.py`) | CLIP legend/tile matching |
| short lines (`solvers/lines.py`) | SAM + skeleton geometry |
| overlap (`solvers/overlap_grid.py`) | pure HSV geometry |
| drag (`solvers/drag.py`) | OpenCV geometry + optional CPU CLIP |

---

## 6. Rebuilding prototypes

`icons.py` rebuilds prototype patches with `scripts/research/detect_proto.py`
from saved capture folders. The prototype registry is
`ELECTRICITY_PROTOTYPES` in `src/steamgen/solvers/icons.py`. Add a `(kind,
filename, source)` entry after capturing a new sticker variant, then re-run the
builder and the electricity regression tests.
