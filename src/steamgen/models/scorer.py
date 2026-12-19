"""Inference: prompt-conditioned scoring of hCaptcha tiles."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from steamgen.models.clip_backbone import load_clip
from steamgen.models.train_probe import MultiClassProbe, PairProbe
from steamgen.paths import ARTIFACTS_DIR
from steamgen.prompts import match_known_label, parse_target, template_texts, text_for_label


@dataclass
class ScoreResult:
    prompt: str
    target: str
    known_label: str | None
    scores: np.ndarray
    selected: np.ndarray
    threshold: float
    detail: dict


class TileScorer:
    def __init__(
        self,
        probe_path: str | Path = ARTIFACTS_DIR / "models" / "probe.pt",
        device: str | None = None,
        threshold: float = 0.5,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(probe_path, map_location="cpu", weights_only=False)
        self.labels: list[str] = ckpt["labels"]
        self.label_to_idx = {lab: i for i, lab in enumerate(self.labels)}
        self.text_emb = torch.from_numpy(np.asarray(ckpt["text_emb"], dtype=np.float32)).to(self.device)
        self.cfg = ckpt["config"]
        self.mc = MultiClassProbe(self.cfg["image_dim"], len(self.labels)).to(self.device)
        self.mc.load_state_dict(ckpt["multiclass"])
        self.mc.eval()
        self.pair = PairProbe(self.cfg["image_dim"]).to(self.device)
        self.pair.load_state_dict(ckpt["pair"])
        self.pair.eval()
        self.ensemble = ckpt.get("ensemble", {})
        self.threshold = float(threshold)

        self.clip, self.preprocess, self.tokenizer = load_clip(
            self.cfg.get("clip_model", "ViT-B-32"),
            self.cfg.get("clip_pretrained", "laion2b_s34b_b79k"),
        )
        self.clip.to(self.device).eval()

    @torch.inference_mode()
    def embed(self, images: list[Image.Image]) -> np.ndarray:
        tensors = [self.preprocess(im.convert("RGB")) for im in images]
        batch = torch.stack(tensors).to(self.device)
        use_amp = self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            feats = self.clip.encode_image(batch)
        feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy()

    @torch.inference_mode()
    def embed_paths(self, paths: list[str | Path]) -> np.ndarray:
        images = []
        for p in paths:
            with Image.open(p) as im:
                images.append(im.convert("RGB").copy())
        return self.embed(images)

    def _text_embedding(self, target: str, known_label: str | None) -> tuple[np.ndarray, int]:
        if known_label is not None:
            idx = self.label_to_idx[known_label]
            return self.text_emb[idx].cpu().numpy(), idx
        # zero-shot text for unseen targets, same averaging as training text
        texts = template_texts(target or "object")
        tokens = self.tokenizer(texts).to(self.device)
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"
        ):
            t = self.clip.encode_text(tokens)
        t = torch.nn.functional.normalize(t.float(), dim=-1).mean(0)
        t = torch.nn.functional.normalize(t, dim=-1)
        return t.cpu().numpy(), -1

    def _pair_logit(self, img: np.ndarray, txt: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            a = torch.from_numpy(img).to(self.device)
            b = torch.from_numpy(np.broadcast_to(txt, img.shape)).to(self.device)
            return self.pair(a, b).float().cpu().numpy()

    def score_images(self, images: list[Image.Image], prompt: str, threshold: float | None = None) -> ScoreResult:
        if not images:
            raise ValueError("no images supplied")
        target = parse_target(prompt)
        known = match_known_label(prompt, tuple(self.labels))
        txt, class_idx = self._text_embedding(target, known)
        img_emb = self.embed(images)

        pair_logit = self._pair_logit(img_emb, txt)
        cos = img_emb @ txt

        if known is not None:
            with torch.inference_mode():
                mc_logits = self.mc(torch.from_numpy(img_emb).to(self.device)).float().cpu().numpy()
            target_logit = mc_logits[:, class_idx]
            if self.ensemble:
                coef = np.asarray(self.ensemble["coef"], dtype=np.float32)
                intercept = float(self.ensemble["intercept"])
                feat = np.stack([pair_logit, target_logit, cos], axis=1)
                logit = feat @ coef + intercept
                scores = 1 / (1 + np.exp(-logit))
            else:
                scores = 1 / (1 + np.exp(-pair_logit))
            top = np.argsort(-mc_logits, axis=1)[:, :3]
            detail = {
                "pair_logit": pair_logit.tolist(),
                "multiclass_top": [
                    [{"label": self.labels[j], "logit": float(mc_logits[i, j])} for j in top[i]] for i in range(len(images))
                ],
            }
        else:
            if self.ensemble and "zs_coef" in self.ensemble:
                coef = np.asarray(self.ensemble["zs_coef"], dtype=np.float32)
                intercept = float(self.ensemble["zs_intercept"])
                feat = np.stack([pair_logit, cos], axis=1)
                logit = feat @ coef + intercept
                scores = 1 / (1 + np.exp(-logit))
            else:
                scores = 1 / (1 + np.exp(-pair_logit))
            detail = {"pair_logit": pair_logit.tolist(), "cosine": cos.tolist()}

        th = self.threshold if threshold is None else threshold
        selected = scores >= th
        # A challenge always has at least one target. Fall back to the best tile
        # only when every score is extremely low; the UI needs a click.
        if not selected.any() and scores.max() >= 0.2:
            selected[int(scores.argmax())] = True
        detail.update({"ensemble": bool(self.ensemble), "known_label": known, "target": target})
        return ScoreResult(
            prompt=prompt,
            target=target,
            known_label=known,
            scores=scores,
            selected=selected,
            threshold=th,
            detail=detail,
        )

    def score_paths(self, paths: list[str | Path], prompt: str, threshold: float | None = None) -> ScoreResult:
        images = []
        for p in paths:
            with Image.open(p) as im:
                images.append(im.convert("RGB").copy())
        return self.score_images(images, prompt, threshold)


def dump_json(obj, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=float), encoding="utf8")
