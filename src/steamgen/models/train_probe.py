"""Train and evaluate prompt-conditioned tile relevance probes on CLIP embeddings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DEFAULT_THRESHOLD = 0.5


class MultiClassProbe(torch.nn.Module):
    def __init__(self, dim: int, n_classes: int):
        super().__init__()
        self.fc = torch.nn.Linear(dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class PairProbe(torch.nn.Module):
    """Scores (image, target-text) compatibility from CLIP embeddings."""

    def __init__(self, dim: int, hidden: int = 768):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(dim * 3 + 1),
            torch.nn.Linear(dim * 3 + 1, hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden, 256),
            torch.nn.GELU(),
            torch.nn.Linear(256, 1),
        )

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        cos = (img * txt).sum(-1, keepdim=True)
        x = torch.cat([img, txt, img * txt, cos], dim=-1)
        return self.net(x).squeeze(-1)


def pair_features(img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
    cos = (img * txt).sum(-1, keepdim=True)
    return torch.cat([img, txt, img * txt, cos], dim=-1)


@torch.no_grad()
@torch.no_grad()
def pair_logits(model: PairProbe, img: np.ndarray, txt: np.ndarray, device, bs=8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(img), bs):
        a = torch.from_numpy(img[i : i + bs]).to(device)
        b = torch.from_numpy(txt[i : i + bs]).to(device)
        out.append(model(a, b).float().cpu())
    return torch.cat(out).numpy()


def eval_pair_probe(model: PairProbe, img: np.ndarray, txt: np.ndarray, y: np.ndarray, device, bs=8192):
    logits = pair_logits(model, img, txt, device, bs)
    prob = 1 / (1 + np.exp(-logits))
    auc = roc_auc_score(y, prob) if len(np.unique(y)) > 1 else float("nan")
    best = (0.5, 0.0, 0.0, 0.0)
    for th in np.linspace(0.05, 0.95, 91):
        pred = prob >= th
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if f1 > best[3]:
            best = (float(th), float(prec), float(rec), float(f1))
    return {"auc": float(auc), "threshold": best[0], "precision": best[1], "recall": best[2], "f1": best[3], "prob": prob}


def build_pairs(
    manifest: pd.DataFrame,
    label_to_idx: dict[str, int],
    rng: np.random.Generator,
    negatives_per_positive: int = 2,
    max_pairs: int | None = None,
):
    labels = list(label_to_idx)
    label_arr = manifest["label"].map(label_to_idx).to_numpy()
    positive = manifest["positive"].to_numpy()
    img_idx, txt_idx, y = [], [], []
    for i, (lab, pos) in enumerate(zip(label_arr, positive)):
        if pos:
            img_idx.append(i)
            txt_idx.append(int(lab))
            y.append(1)
            for _ in range(negatives_per_positive):
                j = int(rng.integers(0, len(labels)))
                if j == lab:
                    j = (j + 1) % len(labels)
                img_idx.append(i)
                txt_idx.append(j)
                y.append(0)
        else:
            img_idx.append(i)
            txt_idx.append(int(lab))
            y.append(0)
            j = int(rng.integers(0, len(labels)))
            if j == lab:
                j = (j + 1) % len(labels)
            img_idx.append(i)
            txt_idx.append(j)
            y.append(0)
    arrays = [np.asarray(img_idx), np.asarray(txt_idx), np.asarray(y, dtype=np.float32)]
    if max_pairs and len(arrays[2]) > max_pairs:
        keep = rng.choice(len(arrays[2]), size=max_pairs, replace=False)
        arrays = [a[keep] for a in arrays]
    return arrays


def main(
    emb_dir: Path = Path("artifacts/embeddings/clip_vitb32"),
    out_dir: Path = Path("artifacts/models"),
    seed: int = 17,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_parquet(emb_dir / "manifest.parquet")
    img_emb = np.load(emb_dir / "image_emb.npy").astype(np.float32)
    text_emb = np.load(emb_dir / "text_emb.npy").astype(np.float32)
    labels = (emb_dir / "labels.txt").read_text(encoding="utf8").splitlines()
    assert len(manifest) == len(img_emb), (len(manifest), len(img_emb))
    label_to_idx = {lab: i for i, lab in enumerate(labels)}

    train = (manifest["split"] == "train").to_numpy()
    val = (manifest["split"] == "val").to_numpy()
    test = (manifest["split"] == "test").to_numpy()
    positive = (manifest["positive"] == 1).to_numpy()
    train_pos = train & positive
    val_pos = val & positive
    test_pos = test & positive

    # ---------- multiclass linear probe (positives only) ----------
    Xtr = torch.from_numpy(img_emb[train_pos]).to(device)
    ytr = torch.from_numpy(manifest.loc[train_pos, "label"].map(label_to_idx).to_numpy()).long().to(device)
    counts = torch.bincount(ytr, minlength=len(labels)).float()
    class_w = (counts.clamp(min=1).rsqrt())
    class_w = (class_w / class_w.mean()).to(device)

    mc = MultiClassProbe(img_emb.shape[1], len(labels)).to(device)
    opt = torch.optim.AdamW(mc.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 40
    bs = 4096
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_state, best_acc = None, -1.0
    for ep in range(epochs):
        mc.train()
        perm = torch.randperm(len(Xtr), device=device)
        total = 0.0
        for i in range(0, len(Xtr), bs):
            idx = perm[i : i + bs]
            logits = mc(Xtr[idx])
            loss = F.cross_entropy(logits, ytr[idx], weight=class_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        sched.step()
        mc.eval()
        with torch.no_grad():
            pred = mc(torch.from_numpy(img_emb[val_pos]).to(device)).argmax(-1).cpu().numpy()
            acc = float((pred == manifest.loc[val_pos, "label"].map(label_to_idx).to_numpy()).mean())
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().clone() for k, v in mc.state_dict().items()}
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"mc epoch {ep:02d} loss={total / len(Xtr):.4f} val_top1={acc:.4f}")

    mc.load_state_dict(best_state)
    mc.eval()
    with torch.no_grad():
        val_logits_pos = mc(torch.from_numpy(img_emb[val_pos]).to(device)).float().cpu().numpy()
        test_logits_pos = mc(torch.from_numpy(img_emb[test_pos]).to(device)).float().cpu().numpy()
        # all-row logits used only for calibration features (negative tiles included)
        val_logits = mc(torch.from_numpy(img_emb[val]).to(device)).float().cpu().numpy()
    val_pred = val_logits_pos.argmax(-1)
    test_pred = test_logits_pos.argmax(-1)
    val_y = manifest.loc[val_pos, "label"].map(label_to_idx).to_numpy()
    test_y = manifest.loc[test_pos, "label"].map(label_to_idx).to_numpy()
    mc_metrics = {
        "val_top1": float((val_pred == val_y).mean()),
        "test_top1": float((test_pred == test_y).mean()),
    }
    per_class = {}
    for lab, idx in label_to_idx.items():
        m = test_y == idx
        if m.sum():
            per_class[lab] = float((test_pred[m] == idx).mean())
    mc_metrics["test_per_class"] = dict(sorted(per_class.items(), key=lambda kv: kv[1]))

    # ---------- zero-shot baseline ----------
    def zs_scores(mask):
        mask = mask & positive
        img = img_emb[mask]
        sims = img @ text_emb.T
        y = manifest.loc[mask, "label"].map(label_to_idx).to_numpy()
        return sims, y

    sims_val, val_y2 = zs_scores(val)
    zs_top1 = float((sims_val.argmax(1) == val_y2).mean())
    own_cos_val = sims_val[np.arange(len(val_y2)), val_y2]
    zs_metrics = {"val_top1": zs_top1}

    # binary relevance AUC for Inefficacy true/false validation images
    binary_mask = val & (manifest["source"] == "inefficacy").to_numpy()
    pair_metrics = {}
    if binary_mask.sum() > 10:
        bm = manifest[binary_mask].reset_index(drop=True)
        bimg = img_emb[binary_mask]
        by = bm["positive"].to_numpy().astype(np.float32)
        btxt = text_emb[bm["label"].map(label_to_idx).to_numpy()]
        zs_prob = (bimg * btxt).sum(-1)
        zs_auc = float(roc_auc_score(by, zs_prob))
        zs_metrics["inefficacy_binary_auc"] = zs_auc
        print(f"zero-shot binary AUC: {zs_auc:.4f}")

    # ---------- prompt-conditioned pair probe ----------
    tr_manifest = manifest.loc[train].reset_index(drop=True)
    p_img_idx, p_txt_idx, p_y = build_pairs(tr_manifest, label_to_idx, rng, max_pairs=600_000)
    print(f"pair train: {len(p_y)} pairs pos={int(p_y.sum())}")
    Ximg = torch.from_numpy(img_emb[train]).to(device)
    Xtxt = torch.from_numpy(text_emb).to(device)
    pair = PairProbe(img_emb.shape[1]).to(device)
    opt = torch.optim.AdamW(pair.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = 12
    bs = 4096
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        pair.train()
        perm = torch.randperm(len(p_y), device=device)
        total = 0.0
        for i in range(0, len(p_y), bs):
            idx = perm[i : i + bs].cpu().numpy()
            a = Ximg[torch.from_numpy(p_img_idx[idx]).to(device)]
            b = Xtxt[torch.from_numpy(p_txt_idx[idx]).to(device)]
            y = torch.from_numpy(p_y[idx]).to(device)
            logits = pair(a, b)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        sched.step()
        print(f"pair epoch {ep:02d} loss={total / len(p_y):.4f}")

    pair_metrics = {}
    test_binary_metrics = {}
    # balanced validation pairs
    val_manifest = manifest.loc[val].reset_index(drop=True)
    v_img_idx, v_txt_idx, v_y = build_pairs(val_manifest, label_to_idx, rng, negatives_per_positive=1, max_pairs=100_000)
    pm = eval_pair_probe(
        pair,
        img_emb[val][v_img_idx].astype(np.float32),
        text_emb[v_txt_idx],
        v_y,
        device,
    )
    pair_metrics["val_balanced"] = {k: v for k, v in pm.items() if k != "prob"}
    print("pair val balanced:", pair_metrics["val_balanced"])

    if binary_mask.sum() > 10:
        bm = manifest[binary_mask].reset_index(drop=True)
        bimg = img_emb[binary_mask].astype(np.float32)
        by = bm["positive"].to_numpy().astype(np.float32)
        btxt = text_emb[bm["label"].map(label_to_idx).to_numpy()]
        bpm = eval_pair_probe(pair, bimg, btxt, by, device)
        pair_metrics["inefficacy_binary"] = {k: v for k, v in bpm.items() if k != "prob"}
        print("pair Inefficacy binary:", pair_metrics["inefficacy_binary"])

    # ---------- calibration / ensemble ----------
    # Features on the balanced validation pairs: pair logit, multiclass logit for
    # the candidate target, and zero-shot cosine. Fit a tiny stacker on val.
    v_img = img_emb[val][v_img_idx].astype(np.float32)
    v_txt = text_emb[v_txt_idx]
    v_pair_logit = pair_logits(pair, v_img, v_txt, device)
    v_mc_logit = val_logits[v_img_idx, v_txt_idx]
    v_zs = (v_img * v_txt).sum(-1)
    X_cal = np.stack([v_pair_logit, v_mc_logit, v_zs], axis=1)
    cal = LogisticRegression(max_iter=2000).fit(X_cal, v_y)
    cal_zs = LogisticRegression(max_iter=2000).fit(np.stack([v_pair_logit, v_zs], axis=1), v_y)

    def ensemble_prob(img, txt, cls_idx, use_mc=True):
        pl = pair_logits(pair, img, txt, device)
        zs = (img * txt).sum(-1)
        if use_mc:
            ml = mc(torch.from_numpy(img).to(device)).float().cpu().numpy()[np.arange(len(img)), cls_idx]
            X = np.stack([pl, ml, zs], axis=1)
            return cal.predict_proba(X)[:, 1]
        return cal_zs.predict_proba(np.stack([pl, zs], axis=1))[:, 1]

    ensemble = {"coef": cal.coef_[0].tolist(), "intercept": float(cal.intercept_[0]),
                "zs_coef": cal_zs.coef_[0].tolist(), "zs_intercept": float(cal_zs.intercept_[0])}

    if binary_mask.sum() > 10:
        tm = manifest[binary_mask].reset_index(drop=True)
        t_mask = (tm["split"] == "test").to_numpy()
        if t_mask.sum() > 10:
            tm_test = tm.loc[t_mask].reset_index(drop=True)
            ti = np.where(binary_mask)[0][t_mask]
            timg = img_emb[ti].astype(np.float32)
            ttxt = text_emb[tm_test["label"].map(label_to_idx).to_numpy()]
            ty = tm_test["positive"].to_numpy().astype(np.float32)
            prob = ensemble_prob(timg, ttxt, tm_test["label"].map(label_to_idx).to_numpy())
            auc = float(roc_auc_score(ty, prob))
            pred = prob >= 0.5
            tp = int(((pred == 1) & (ty == 1)).sum()); fp = int(((pred == 1) & (ty == 0)).sum()); fn = int(((pred == 0) & (ty == 1)).sum())
            prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
            test_binary_metrics = {
                "ensemble_auc": auc,
                "precision_at_0.5": prec,
                "recall_at_0.5": rec,
                "f1_at_0.5": 2 * prec * rec / max(1e-9, prec + rec) if (prec + rec) else 0.0,
                "n": int(t_mask.sum()),
            }
            print("test binary ensemble:", test_binary_metrics)

    # ---------- save ----------
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "labels": labels,
            "multiclass": mc.state_dict(),
            "pair": pair.state_dict(),
            "text_emb": text_emb,
            "threshold_pair": float(pair_metrics.get("inefficacy_binary", {}).get("threshold", DEFAULT_THRESHOLD)),
            "threshold_zs": float(pair_metrics.get("inefficacy_binary", {}).get("threshold", DEFAULT_THRESHOLD)),
            "ensemble": ensemble,
            "config": {
                "clip_model": "ViT-B-32",
                "clip_pretrained": "laion2b_s34b_b79k",
                "image_dim": int(img_emb.shape[1]),
            },
        },
        out_dir / "probe.pt",
    )
    metrics = {
        "multiclass": mc_metrics,
        "zero_shot": zs_metrics,
        "pair": pair_metrics,
        "test_binary": test_binary_metrics,
        "ensemble": ensemble,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "multiclass"}, indent=2))
    print("saved", out_dir / "probe.pt")
    return metrics


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="artifacts/embeddings/clip_vitb32")
    ap.add_argument("--out", default="artifacts/models")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    main(Path(args.emb), Path(args.out), args.seed)
