"""Probe v2: hard-negative pair training, seed-ensembled multiclass head.

The v1 probe trains the pair head with uniformly random negative labels, which
makes its AUC look near-perfect while the real boards are full of *similar*
classes (cat/dog, crow/raven, "food"/"something you can eat").  v2 mines
negatives from the nearest labels in CLIP text space and evaluates on a
9-tile board-ranking protocol that mirrors how the live solvers use the probe.

Nothing is promoted automatically: ``--promote`` only copies ``probe_v2.pt``
over ``probe.pt`` when the board-ranking metrics improve without hurting the
multiclass top-1.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from steamgen.models.train_probe import (
    MultiClassProbe,
    PairProbe,
    build_pairs,
    eval_pair_probe,
    pair_logits,
)

HARD_K = 10


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def hard_negative_map(text_emb: np.ndarray, k: int = HARD_K) -> np.ndarray:
    """Per label, the k nearest other labels in text-embedding space."""
    sim = l2norm(text_emb) @ l2norm(text_emb).T
    np.fill_diagonal(sim, -np.inf)
    order = np.argsort(-sim, axis=1)
    return order[:, :k]


def build_hard_pairs(
    manifest: pd.DataFrame,
    label_to_idx: dict[str, int],
    hard_map: np.ndarray,
    rng: np.random.Generator,
    *,
    hard_per_row: int = 2,
    random_per_row: int = 1,
    max_pairs: int | None = 600_000,
):
    label_arr = manifest["label"].map(label_to_idx).to_numpy()
    positive = manifest["positive"].to_numpy()
    n_labels = len(label_to_idx)
    img_idx, txt_idx, y = [], [], []
    for i, (lab, pos) in enumerate(zip(label_arr, positive)):
        lab = int(lab)
        if pos:
            img_idx.append(i)
            txt_idx.append(lab)
            y.append(1)
        # negatives: nearest classes are the ones that actually confuse the
        # probe; keep one random class so easy separations are still learned.
        for j in hard_map[lab][:hard_per_row]:
            img_idx.append(i)
            txt_idx.append(int(j))
            y.append(0)
        for _ in range(random_per_row):
            j = int(rng.integers(0, n_labels))
            if j == lab:
                j = (j + 1) % n_labels
            img_idx.append(i)
            txt_idx.append(j)
            y.append(0)
    arrs = [
        np.asarray(img_idx),
        np.asarray(txt_idx),
        np.asarray(y, dtype=np.float32),
    ]
    if max_pairs and len(arrs[2]) > max_pairs:
        keep = rng.choice(len(arrs[2]), size=max_pairs, replace=False)
        arrs = [a[keep] for a in arrs]
    return arrs


@torch.no_grad()
def pair_probs(model: PairProbe, img: np.ndarray, txt: np.ndarray, device, bs=8192):
    return 1 / (1 + np.exp(-pair_logits(model, img, txt, device, bs)))


@torch.no_grad()
def board_metrics(
    model: PairProbe,
    manifest: pd.DataFrame,
    img_emb: np.ndarray,
    text_emb: np.ndarray,
    label_to_idx: dict[str, int],
    hard_map: np.ndarray,
    *,
    split: str = "test",
    boards: int = 1500,
    seed: int = 23,
    device=None,
) -> dict:
    """Rank 1 positive among 8 negatives, the way the live solvers see a board."""
    rng = np.random.default_rng(seed)
    sel = (manifest["split"] == split).to_numpy()
    idx = np.where(sel)[0]
    lab = manifest["label"].map(label_to_idx).to_numpy()
    pos_idx = idx[manifest["positive"].to_numpy()[idx] == 1]
    out = {}
    for mode in ("random", "hard", "mixed"):
        picks: list[int] = []
        targets: list[int] = []
        for _ in range(boards):
            i = int(rng.choice(pos_idx))
            target = int(lab[i])
            negs: list[int] = []
            want_random = 8 if mode == "random" else (4 if mode == "mixed" else 0)
            want_hard = 8 if mode == "hard" else (4 if mode == "mixed" else 0)
            while len(negs) < want_random:
                j = int(rng.choice(idx))
                if int(lab[j]) != target:
                    negs.append(j)
            hard_classes = [int(c) for c in hard_map[target] if int(c) != target]
            while len(negs) < want_random + want_hard:
                c = int(rng.choice(hard_classes))
                pool = idx[lab[idx] == c]
                if len(pool):
                    negs.append(int(rng.choice(pool)))
            tiles = [i] + negs[:8]
            picks.extend(tiles)
            targets.extend([target] * len(tiles))
        if not picks:
            continue
        used = len(picks) // 9
        img = img_emb[np.asarray(picks)].astype(np.float32)
        txt = text_emb[np.asarray(targets)].astype(np.float32)
        prob = pair_probs(model, img, txt, device).reshape(used, 9)
        rank = (-prob).argsort(axis=1)
        hits = int((rank[:, 0] == 0).sum())
        margins = (prob[:, 0] - np.delete(prob, 0, axis=1).max(axis=1)).tolist()
        out[mode] = {
            "boards": used,
            "top1": hits / used,
            "margin_mean": float(np.mean(margins)),
            "margin_p10": float(np.percentile(margins, 10)),
        }
    return out


def train_multiclass(
    Xtr, ytr, Xval, yval, n_labels, device, *, seeds=(17, 23, 31), epochs=50
) -> tuple[MultiClassProbe, dict]:
    counts = torch.bincount(ytr, minlength=n_labels).float()
    w = counts.clamp(min=1).rsqrt()
    w = (w / w.mean()).to(device)
    states = []
    seed_metrics = []
    for seed in seeds:
        torch.manual_seed(seed)
        mc = MultiClassProbe(Xtr.shape[1], n_labels).to(device)
        opt = torch.optim.AdamW(mc.parameters(), lr=2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_state, best_acc = None, -1.0
        bs = 4096
        for ep in range(epochs):
            mc.train()
            perm = torch.randperm(len(Xtr), device=device)
            for i in range(0, len(Xtr), bs):
                idx = perm[i : i + bs]
                logits = mc(Xtr[idx])
                loss = F.cross_entropy(
                    logits, ytr[idx], weight=w, label_smoothing=0.05
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mc.parameters(), 5.0)
                opt.step()
            sched.step()
            mc.eval()
            with torch.no_grad():
                acc = float((mc(Xval).argmax(-1) == yval).float().mean())
            if acc > best_acc:
                best_acc, best_state = acc, {
                    k: v.detach().clone() for k, v in mc.state_dict().items()
                }
        mc.load_state_dict(best_state)
        states.append(best_state)
        seed_metrics.append(best_acc)
        print(f"  mc seed {seed}: val_top1={best_acc:.4f}")
    avg = {
        k: torch.stack([s[k].float() for s in states]).mean(0).to(device)
        for k in states[0]
    }
    mc = MultiClassProbe(Xtr.shape[1], n_labels).to(device)
    mc.load_state_dict(avg)
    mc.eval()
    return mc, {"seed_val_top1": seed_metrics}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="artifacts/embeddings/clip_vitb32")
    ap.add_argument("--out", default="artifacts/models")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--pair-epochs", type=int, default=14)
    ap.add_argument("--max-pairs", type=int, default=600_000)
    ap.add_argument("--boards", type=int, default=1200)
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_dir = Path(args.emb)
    out_dir = Path(args.out)

    manifest = pd.read_parquet(emb_dir / "manifest.parquet")
    img_emb = l2norm(np.load(emb_dir / "image_emb.npy").astype(np.float32))
    text_emb = l2norm(np.load(emb_dir / "text_emb.npy").astype(np.float32))
    labels = (emb_dir / "labels.txt").read_text(encoding="utf8").splitlines()
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    hard_map = hard_negative_map(text_emb)

    train = (manifest["split"] == "train").to_numpy()
    val = (manifest["split"] == "val").to_numpy()
    test = (manifest["split"] == "test").to_numpy()
    positive = (manifest["positive"] == 1).to_numpy()
    train_pos, val_pos, test_pos = train & positive, val & positive, test & positive

    Xtr = torch.from_numpy(img_emb[train_pos]).to(device)
    ytr = torch.from_numpy(
        manifest.loc[train_pos, "label"].map(label_to_idx).to_numpy()
    ).long().to(device)
    Xval = torch.from_numpy(img_emb[val_pos]).to(device)
    yval = torch.from_numpy(
        manifest.loc[val_pos, "label"].map(label_to_idx).to_numpy()
    ).long().to(device)

    print(f"train positives={len(Xtr)} val positives={len(Xval)}")
    mc, mc_seed_metrics = train_multiclass(
        Xtr, ytr, Xval, yval, len(labels), device, epochs=args.epochs
    )
    with torch.no_grad():
        val_pred = mc(Xval).argmax(-1).cpu().numpy()
        test_pred = mc(torch.from_numpy(img_emb[test_pos]).to(device)).argmax(-1).cpu().numpy()
    val_y = yval.cpu().numpy()
    test_y = manifest.loc[test_pos, "label"].map(label_to_idx).to_numpy()
    mc_metrics = {
        "val_top1": float((val_pred == val_y).mean()),
        "test_top1": float((test_pred == test_y).mean()),
        **mc_seed_metrics,
    }
    per_class = {}
    for lab, idx in label_to_idx.items():
        m = test_y == idx
        if m.sum():
            per_class[lab] = float((test_pred[m] == idx).mean())
    mc_metrics["test_per_class"] = dict(
        sorted(per_class.items(), key=lambda kv: kv[1])
    )

    # ---------- pair probe with hard negatives ----------
    tr_manifest = manifest.loc[train].reset_index(drop=True)
    p_img, p_txt, p_y = build_hard_pairs(
        tr_manifest, label_to_idx, hard_map, rng, max_pairs=args.max_pairs
    )
    print(
        f"hard pair train: {len(p_y)} pairs pos={int(p_y.sum())} "
        f"({p_y.mean():.2%})"
    )
    Ximg = torch.from_numpy(img_emb[train]).to(device)
    Xtxt = torch.from_numpy(text_emb).to(device)
    pair = PairProbe(img_emb.shape[1]).to(device)
    opt = torch.optim.AdamW(pair.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.pair_epochs)
    bs = 4096
    for ep in range(args.pair_epochs):
        pair.train()
        perm = torch.randperm(len(p_y), device=device)
        total = 0.0
        for i in range(0, len(p_y), bs):
            idx = perm[i : i + bs].cpu().numpy()
            a = Ximg[torch.from_numpy(p_img[idx]).to(device)]
            b = Xtxt[torch.from_numpy(p_txt[idx]).to(device)]
            y = torch.from_numpy(p_y[idx]).to(device)
            loss = F.binary_cross_entropy_with_logits(pair(a, b), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        sched.step()
        print(f"  pair epoch {ep:02d} loss={total / len(p_y):.4f}")

    val_manifest = manifest.loc[val].reset_index(drop=True)
    v_img, v_txt, v_y = build_pairs(
        val_manifest, label_to_idx, rng, negatives_per_positive=1, max_pairs=100_000
    )
    pm = eval_pair_probe(
        pair,
        img_emb[val][v_img].astype(np.float32),
        text_emb[v_txt],
        v_y,
        device,
    )
    pair_metrics = {"val_balanced": {k: v for k, v in pm.items() if k != "prob"}}
    print("pair val balanced:", pair_metrics["val_balanced"])

    # hard-negative validation pairs: positives only against nearest classes
    h_img, h_txt, h_y = [], [], []
    val_positions = np.where(val_pos)[0]
    for i in val_positions:
        lab = int(label_to_idx[manifest.loc[i, "label"]])
        h_img.append(int(i)); h_txt.append(lab); h_y.append(1)
        for c in hard_map[lab][:2]:
            h_img.append(int(i)); h_txt.append(int(c)); h_y.append(0)
    hm = eval_pair_probe(
        pair,
        img_emb[np.asarray(h_img)].astype(np.float32),
        text_emb[np.asarray(h_txt)],
        np.asarray(h_y, dtype=np.float32),
        device,
    )
    pair_metrics["val_hard"] = {k: v for k, v in hm.items() if k != "prob"}
    print("pair val hard:", pair_metrics["val_hard"])

    boards = board_metrics(
        pair, manifest, img_emb, text_emb, label_to_idx, hard_map,
        split="test", boards=args.boards, device=device,
    )
    print("board v2:", json.dumps(boards))

    # ---------- ensemble calibration on hard validation pairs ----------
    with torch.no_grad():
        val_logits = mc(torch.from_numpy(img_emb[val]).to(device)).float().cpu().numpy()
    v_img_b = img_emb[val][v_img].astype(np.float32)
    v_txt_b = text_emb[v_txt]
    v_pair_logit = pair_logits(pair, v_img_b, v_txt_b, device)
    v_mc_logit = val_logits[v_img, v_txt]
    v_zs = (v_img_b * v_txt_b).sum(-1)
    X_cal = np.stack([v_pair_logit, v_mc_logit, v_zs], axis=1)
    cal = LogisticRegression(max_iter=2000).fit(X_cal, v_y)
    cal_zs = LogisticRegression(max_iter=2000).fit(
        np.stack([v_pair_logit, v_zs], axis=1), v_y
    )
    ensemble = {
        "coef": cal.coef_[0].tolist(),
        "intercept": float(cal.intercept_[0]),
        "zs_coef": cal_zs.coef_[0].tolist(),
        "zs_intercept": float(cal_zs.intercept_[0]),
    }

    ckpt = {
        "labels": labels,
        "multiclass": mc.state_dict(),
        "pair": pair.state_dict(),
        "text_emb": text_emb,
        "threshold_pair": float(pair_metrics["val_balanced"]["threshold"]),
        "threshold_zs": float(pair_metrics["val_balanced"]["threshold"]),
        "ensemble": ensemble,
        "config": {
            "clip_model": "ViT-B-32",
            "clip_pretrained": "laion2b_s34b_b79k",
            "image_dim": int(img_emb.shape[1]),
            "probe_version": 2,
            "hard_k": HARD_K,
        },
    }
    metrics = {
        "multiclass": mc_metrics,
        "pair": pair_metrics,
        "board": boards,
        "ensemble": ensemble,
        "train": {
            "pairs": int(len(p_y)),
            "hard_k": HARD_K,
            "epochs_mc": args.epochs,
            "epochs_pair": args.pair_epochs,
            "seed": args.seed,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_dir / "probe_v2.pt")
    (out_dir / "metrics_v2.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf8"
    )

    # ---------- compare against the current probe.pt ----------
    baseline = None
    cur = out_dir / "probe.pt"
    if cur.exists():
        try:
            old = torch.load(cur, map_location="cpu", weights_only=False)
            old_pair = PairProbe(img_emb.shape[1]).to(device)
            old_pair.load_state_dict(old["pair"])
            old_pair.eval()
            base_boards = board_metrics(
                old_pair, manifest, img_emb, text_emb, label_to_idx, hard_map,
                split="test", boards=args.boards, device=device,
            )
            base_mc = MultiClassProbe(img_emb.shape[1], len(labels)).to(device)
            base_mc.load_state_dict(old["multiclass"])
            base_mc.eval()
            with torch.no_grad():
                bp = base_mc(torch.from_numpy(img_emb[test_pos]).to(device)).argmax(-1).cpu().numpy()
            baseline = {
                "test_top1": float((bp == test_y).mean()),
                "board": base_boards,
            }
            print("baseline:", json.dumps(baseline))
        except Exception as exc:  # noqa: BLE001
            print("baseline eval failed:", repr(exc))
    metrics["baseline"] = baseline
    (out_dir / "metrics_v2.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf8"
    )

    improved = False
    if baseline:
        mc_ok = mc_metrics["test_top1"] >= baseline["test_top1"] - 0.002
        hard_ok = boards["hard"]["top1"] >= baseline["board"]["hard"]["top1"] + 0.003
        improved = bool(mc_ok and hard_ok)
        print(
            f"compare: mc_ok={mc_ok} hard_board={boards['hard']['top1']:.4f} "
            f"vs {baseline['board']['hard']['top1']:.4f} -> improve={improved}"
        )

    if args.promote and improved:
        if not (out_dir / "probe_v1.pt").exists():
            shutil.copy2(cur, out_dir / "probe_v1.pt")
        if (out_dir / "metrics.json").exists() and not (
            out_dir / "metrics_v1.json"
        ).exists():
            shutil.copy2(out_dir / "metrics.json", out_dir / "metrics_v1.json")
        shutil.copy2(out_dir / "probe_v2.pt", cur)
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf8"
        )
        print("promoted probe_v2.pt -> probe.pt")
    elif args.promote:
        print("not promoting: no clear improvement")

    print(json.dumps({"multiclass": mc_metrics, "board": boards}, indent=2))
    print("wrote", out_dir / "probe_v2.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
