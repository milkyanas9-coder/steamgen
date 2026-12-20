"""Solver for hCaptcha "kawaii sticker" icon area-select challenges.

The board is a photographic scene with 3-6 semi-transparent cartoon stickers
spread over it, plus faint background doodles.  The prompt names a category
("sports and games", "needs electricity") or, less often, a concrete object.

Pipeline
--------
1. Class-agnostic sticker proposals from Ultralytics SAM automatic mask
   generation on the task ROI (``canvas[270:910, 20:980]``).  The predictor is
   a lazy module singleton and results are cached by canvas hash.
2. Proposal filtering (area, bbox side, bbox fill, border contact) and bbox-IoU
   deduplication.
3. Each mask is cropped from a neutral gray background and embedded with the
   repository CLIP ViT-B-32 backbone.
4. Category label sets are scored against the crop embeddings together with the
   prompt text itself: ``sim(prompt) + 0.5*max(sim(pos)) - 0.25*max(sim(decoy))``.
5. Electricity prompts additionally match every masked crop against image
   prototypes of known electricity stickers (wrench robot, battery, vacuum
   cleaner) stored in ``artifacts/icon_prototypes/``.  The prototypes are masked
   CLIP patches extracted once from SAM's full-sticker masks on the reference
   captures (the text labels are too weak: all cosine similarities are roughly
   0.20-0.33).  Prototype cosine similarity is the primary score.  A small
   edge-sharpness term breaks near-ties so an opaque sticker beats a faded
   background doodle of the same shape.  Electricity prompts always return
   exactly one point because the live challenge uses min=max=1 shape; if no
   prototype assets exist the legacy label path is used.
   Home prompts ("the item or pet you'd usually see at home") use a household
   label set plus the trained multi-class head from ``artifacts/models/probe.pt``
   as an animal filter: large proposals whose top class is a wild animal are
   rejected, then the best household-item or pet label wins.  The label sets
   cover the common iron/kettle/sofa/pet stickers that are missing from the
   public training classes.  Other free-form instructions are scored by the
   trained prompt-conditioned pair probe in ``artifacts/models/probe.pt`` when
   available, with an edge-sharpness term that keeps opaque stickers ahead of the
   faint background doodles.  This generalizes to targets that were never in the
   category label sets.
6. The best proposal is expanded to a containing full-sticker proposal when one
   exists (SAM often segments a lid or a battery body separately), and the click
   point is the mask's maximum distance-transform pixel.
7. If SAM is unavailable or produces nothing significant, fall back to the
   prototype detector and then to 6x4 sliding windows.  For non-electricity
   prompts, if nothing scores, no point is returned (never a random click).

Public API
----------
``solve_icons(canvas_bgr, prompt="") -> list[tuple[float, float]]``
    Absolute canvas coordinates, best first.

``analyze_icons(canvas_bgr, prompt="", debug_path=None) -> dict``
    Per-proposal bboxes/scores and the chosen points.

``annotate_icons(canvas_bgr, analysis) -> np.ndarray``
    Overlay with candidate boxes and chosen click points.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import importlib.util
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from steamgen.paths import ROOT, weight_path

SAM_MODEL = weight_path("sam_b.pt")
PROBE_MODEL = ROOT / "artifacts" / "models" / "probe.pt"

# Masked CLIP patches of known electricity stickers, extracted once from SAM's
# full-sticker masks on the 2026-12-10 live captures.  Prototypes are stored as
# small PNGs instead of page coordinates so matching is appearance based.
# Order is the tie-break order: on boards that contain several electricity
# targets (robot + vacuum) the robot wins an exact self-match tie.
PROTOTYPE_DIR = ROOT / "artifacts" / "icon_prototypes"
ELECTRICITY_PROTOTYPES: tuple[tuple[str, str, str], ...] = (
    ("robot", "robot_a1p0.png", "attempt_01/icons/page0"),
    ("robot", "robot_a1p1.png", "attempt_01/icons/page1"),
    ("robot", "robot_a2p0.png", "attempt_02/icons/page0"),
    ("robot", "robot_a2p1.png", "attempt_02/icons/page1"),
    ("robot", "robot_a3p0.png", "attempt_03/icons/page0"),
    ("battery", "battery_d10.png", "live/20261210_191643/10_discord"),
    ("vacuum", "vacuum_a1p0.png", "attempt_01/icons/page0"),
    ("vacuum", "vacuum_a3p1.png", "attempt_03/icons/page1"),
    # Irons are household appliances that use electricity; they are absent
    # from the public training classes.  Captures from join7/join8 give the
    # matcher a near-exact reference for this recurring Steam sticker.
    ("iron", "iron_j7p0.png", "join7/icons/page0"),
    ("iron", "iron_j7p1.png", "join7/icons/page1"),
    ("iron", "iron_j8p0a.png", "join8/icons/page0"),
    ("iron", "iron_j8p0b.png", "join8/icons/page0"),
    ("iron", "iron_j8p0c.png", "join8/icons/page0"),
    # The two "hanging lamp" captures from the 2026-12-10/11 point boards are
    # actually clothes hangers (a recurring non-electric decoy).  Keeping them
    # as a prototype lets the point solver veto hangers and anything contained
    # in them; the kind is blacklisted from electricity selection.
    ("hanger", "hanger_live.png", "point/live_520"),
    ("hanger", "hanger_client.png", "point/client_challenge"),
    # A live Riot electricity canvas (2026-12-19) served a green game controller
    # among eraser / hanger / manual toothbrush / scissors decoys.  None of the
    # earlier appliance prototypes matched it; this appearance prototype makes
    # the controller a decisive, tracked target.
    ("controller", "controller_r6p0.png", "riot/20261219_r6"),
)

# Task ROI in the 1000x940 canvas backing store.
ROI_LEFT = 20
ROI_TOP = 270
ROI_RIGHT = 980
ROI_BOTTOM = 910
ROI_W = ROI_RIGHT - ROI_LEFT
ROI_H = ROI_BOTTOM - ROI_TOP

# Proposal geometry limits (ROI pixels).
MIN_AREA = 500
MAX_AREA = 80000
MIN_SIDE = 35
MAX_SIDE = 420
MIN_FILL = 0.25
DEDUPE_IOU = 0.85
CONTAINER_IOU = 0.85
CONTAINER_AREA_RATIO = 4.0
CONTAINER_SCORE_DELTA = 0.08
PADDING = 2
BACKGROUND_GRAY = 127

# Scoring / selection.
MAX_POINTS = 4
MIN_SCORE = 0.18
MIN_SCORE_MARGIN = 0.02
SECOND_SCORE_DELTA = 0.10
MIN_CENTER_SEPARATION = 0.55
ELECTRICITY_TIE_EPS = 1e-4
ELECTRICITY_NEAR_TIE = 0.03
ELECTRICITY_SHARPNESS_WEIGHT = 0.004
ELECTRICITY_SHARPNESS_CAP = 30.0
ELECTRICITY_MULTI_DELTA = 0.10
ELECTRICITY_MULTI_MIN = 0.85
# A prototype match at or above this cosine similarity is decisive and wins
# outright.  Below it, the CLIP positive-vs-decoy label margin decides, so
# unseen electricity stickers (e.g. a game controller) are still recognised
# instead of letting a weak "iron" lookalike on an eraser win by default.
ELECTRICITY_DECISIVE_PROTO = 0.86
ELECTRICITY_SEMANTIC_MIN_MARGIN = 0.05
ELECTRICITY_SEMANTIC_MULTI_MARGIN = 0.06
ELECTRICITY_SEMANTIC_MIN_SHARPNESS = 20.0
ELECTRICITY_SEMANTIC_MIN_AREA = 5000
ELECTRICITY_SEMANTIC_TIGHTEN_DELTA = 0.04
# Prototype kinds that may be selected as electricity targets.  Hanger
# prototypes are decoys captured from the point boards and are used only to
# veto them, never to answer a challenge.
ELECTRICITY_TARGET_KINDS = {"robot", "battery", "vacuum", "iron", "controller"}
UNSEEN_SHARPNESS_WEIGHT = 0.5
UNSEEN_SHARPNESS_CAP = 100.0

SPORTS_LABELS = (
    "tennis racket",
    "badminton racket",
    "jump rope",
    "skipping rope",
    "soccer ball",
    "football",
    "basketball",
    "baseball",
    "trophy",
    "medal",
    "game controller",
    "dice",
    "chess piece",
    "whistle",
    "boxing glove",
    "baseball bat",
    "skateboard",
    "sports bottle",
    "protein shaker bottle",
    "shaker cup",
    "water bottle",
)

ELECTRICITY_LABELS = (
    "battery",
    "alkaline battery",
    "electric plug",
    "power plug",
    "power socket",
    "wall socket",
    "lightning bolt",
    "light bulb",
    "power cord",
    "electric kettle",
    "kettle",
    "clothes iron",
    "electric iron",
    "iron",
    "hair dryer",
    "toaster",
    "microwave",
    "refrigerator",
    "washing machine",
    "vacuum cleaner",
    "fan",
    "heater",
    "coffee maker",
    "blender",
    "rice cooker",
    "oven",
    "dishwasher",
    "calculator",
    "computer",
    "laptop",
    "phone",
    "television",
    "game controller",
    "lamp",
    "table lamp",
    "desk lamp",
    "flashlight",
    "radio",
    "camera",
    "remote control",
    "headphones",
    "speaker",
    "computer mouse",
    "keyboard",
    "electric fan",
    "electric razor",
    "electric drill",
    "electronic device",
)

DECOY_LABELS = (
    "popcorn bucket",
    "milk carton",
    "coffee mug",
    "bucket",
    "backpack",
    "alarm clock",
    "clock",
    "clothes hanger",
    "hanger",
    "spoon",
    "suitcase",
    "mushroom",
    "acorn",
    "frog",
    "watermelon slice",
    "flower pot",
    "baseball cap",
    "hot dog",
    "octopus plush",
    "water drop",
    "cat",
    "eraser",
    "pencil eraser",
    "scissors",
    "manual toothbrush",
    "toothbrush",
    "book",
    "notebook",
    "pencil",
    "ruler",
    "stapler",
    "cup",
    "teapot",
    "plant",
    "cactus",
    "flower",
    "umbrella",
    "key",
    "hammer",
    "screwdriver",
    "paintbrush",
)

# "Item or pet you'd usually see at home" prompts.  The public 103-class set
# contains almost no household appliances, so this path is zero-shot CLIP plus
# the trained multi-class head as an animal filter.
HOME_LABELS = (
    "iron",
    "clothes iron",
    "electric iron",
    "kettle",
    "electric kettle",
    "teapot",
    "toaster",
    "microwave",
    "refrigerator",
    "fridge",
    "washing machine",
    "vacuum cleaner",
    "lamp",
    "table lamp",
    "sofa",
    "couch",
    "armchair",
    "chair",
    "table",
    "bed",
    "television",
    "tv",
    "remote control",
    "computer",
    "laptop",
    "telephone",
    "clock",
    "picture frame",
    "vase",
    "flower pot",
    "cup",
    "mug",
    "plate",
    "bowl",
    "spoon",
    "fork",
    "knife",
    "pot",
    "pan",
    "frying pan",
    "broom",
    "bucket",
    "trash can",
    "hair dryer",
    "fan",
    "heater",
    "radiator",
    "air conditioner",
    "blender",
    "coffee maker",
    "rice cooker",
    "oven",
    "stove",
    "sink",
    "towel",
    "soap",
    "toothbrush",
    "mirror",
    "wardrobe",
    "shelf",
    "bookcase",
    "carpet",
    "curtain",
    "pillow",
    "blanket",
    "cat",
    "dog",
    "goldfish",
    "hamster",
    "rabbit",
    "parrot",
    "turtle",
)

# Classes from the public sticker set that denote animals.  A home board is
# usually all wild animals plus one household item, so animal confidence is the
# cleanest way to find the odd one out.
HOME_ANIMAL_CLASSES = (
    "alpaca",
    "animal",
    "animal wearing glasses",
    "axolotl",
    "bat",
    "bird",
    "capybara",
    "cat",
    "chicken",
    "cow",
    "crocodile",
    "crow",
    "dog",
    "dolphin",
    "duck",
    "elephant",
    "fox",
    "giraffe",
    "goat",
    "goose",
    "hedgehog",
    "koala",
    "largest animal",
    "lion",
    "meerkat",
    "mouse",
    "octopus",
    "owl",
    "panda",
    "parrot",
    "penguin",
    "rabbit",
    "raccoon",
    "raven",
    "red panda",
    "rooster",
    "sea lion",
    "shark",
    "turtle",
    "weasel",
    "zebra",
)

# Specific animals that a person may keep at home.  These stay eligible even
# when the multi-class head calls them animals.
HOME_PET_CLASSES = ("cat", "dog", "parrot", "rabbit", "turtle")

# Wild animals are never the "item or pet commonly found at home" target.
# Zero-shot CLIP wild-animal similarity vetoes those stickers even when the
# multi-class head mistakes a big cat for a pet (or a household lamp with a
# cartoon face for an animal).  The comparison is relative to the best
# home/pet label similarity because absolute CLIP scores vary per board.
HOME_WILD_LABELS = (
    "tiger",
    "lion",
    "leopard",
    "cheetah",
    "elephant",
    "giraffe",
    "zebra",
    "hippopotamus",
    "rhinoceros",
    "monkey",
    "gorilla",
    "bear",
    "wolf",
    "fox",
    "deer",
    "kangaroo",
    "panda",
    "koala",
    "penguin",
    "crocodile",
    "alligator",
    "snake",
    "shark",
    "dolphin",
    "whale",
    "octopus",
    "owl",
    "eagle",
    "flamingo",
    "peacock",
    "camel",
    "moose",
    "raccoon",
    "squirrel",
    "wild animal",
)
HOME_WILD_MARGIN = 0.02

HOME_MIN_AREA = 5000
HOME_ANIMAL_MAX_LOGIT = 1.2
HOME_PET_MARGIN = 0.35
HOME_AREA_BONUS = 0.000002
HOME_MIN_BOUNDARY = 55.0
HOME_MIN_WHITE = 0.15
# A decisive match to the recurring Steam clothes-iron sticker.  The trained
# head can read the iron's cartoon face as an animal, so the exact appearance
# prototype is a safer household signal than the animal veto.
HOME_IRON_PROTO = 0.78

TEXT_TEMPLATES = (
    "an image containing {}",
    "a photo of {}",
    "a close-up photo of {}",
    "a cropped photo of {}",
    "a picture of {}",
)

_COUNT_WORDS = {"two": 2, "three": 3, "four": 4, "2": 2, "3": 3, "4": 4}
_ALL_WORDS = re.compile(r"\b(?:all|every)\b", re.IGNORECASE)
_COUNT_RE = re.compile(r"\b(two|three|four|2|3|4)\b", re.IGNORECASE)
_SPORTS_RE = re.compile(r"\b(?:sports?|games?|athletic|fitness|exercise)\b", re.IGNORECASE)
_ELECTRIC_RE = re.compile(r"\b(?:electricity|electric|electrical|power|battery|energy)\b", re.IGNORECASE)
_HOME_RE = re.compile(
    r"\b(?:at|in|inside)\s+(?:a\s+|the\s+)?(?:home|house)\b"
    r"|\b(?:household|home)\b"
    r"|\b(?:kitchen|living room|bedroom|bathroom)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_bgr(canvas: Any) -> np.ndarray:
    if canvas is None or not isinstance(canvas, np.ndarray):
        raise TypeError("canvas_bgr must be a numpy array")
    if canvas.ndim == 2:
        return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    if canvas.shape[2] == 4:
        return cv2.cvtColor(canvas, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(canvas[:, :, :3])


def _canvas_hash(canvas: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(canvas).tobytes()).hexdigest()


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Return ``(x, y, w, h)`` of the mask's tight bounding box."""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return (0, 0, 0, 0)
    x0, y0 = int(xs.min()), int(ys.min())
    return (x0, y0, int(xs.max()) + 1 - x0, int(ys.max()) + 1 - y0)


def proposal_passes(
    area: int,
    bbox: tuple[int, int, int, int],
    fill: float,
    roi_w: int = ROI_W,
    roi_h: int = ROI_H,
) -> bool:
    """Geometry filter for one sticker proposal.

    Rejects too-small/too-large masks, implausible bbox sizes, sparse bboxes
    and masks touching the ROI border (background slabs and clipped objects).
    """
    x, y, bw, bh = (int(v) for v in bbox)
    if not (MIN_AREA <= int(area) <= MAX_AREA):
        return False
    if not (MIN_SIDE <= bw <= MAX_SIDE and MIN_SIDE <= bh <= MAX_SIDE):
        return False
    if float(fill) <= MIN_FILL:
        return False
    if x <= 1 or y <= 1 or x + bw >= roi_w - 1 or y + bh >= roi_h - 1:
        return False
    return True


def mask_passes_filter(mask: np.ndarray) -> bool:
    """Apply :func:`proposal_passes` to a boolean mask."""
    m = np.asarray(mask).astype(bool)
    if m.ndim != 2 or not m.any():
        return False
    h, w = m.shape
    bbox = mask_bbox(m)
    bw, bh = bbox[2], bbox[3]
    area = int(np.count_nonzero(m))
    fill = area / float(max(bw * bh, 1))
    return proposal_passes(area, bbox, fill, w, h)


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = float(ix * iy)
    union = float(aw * ah + bw * bh) - inter
    return inter / union if union > 0 else 0.0


def _containment(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
    ix = max(0, min(inner[0] + inner[2], outer[0] + outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[1] + inner[3], outer[1] + outer[3]) - max(inner[1], outer[1]))
    return (ix * iy) / float(max(inner[2] * inner[3], 1))


def _dedupe(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop duplicate masks; keep the larger (then rounder) proposal."""
    ordered = sorted(proposals, key=lambda p: (-p["area"], -p["fill"]))
    kept: list[dict[str, Any]] = []
    for prop in ordered:
        duplicate = False
        for other in kept:
            if _bbox_iou(prop["bbox"], other["bbox"]) > DEDUPE_IOU:
                if _mask_iou(prop, other) > DEDUPE_IOU:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(prop)
    return kept


def _pack(mask: np.ndarray) -> np.ndarray:
    return np.packbits(mask.astype(np.uint8).ravel())


def _unpack(prop: dict[str, Any]) -> np.ndarray:
    h, w = prop["shape"]
    bits = np.unpackbits(prop["packed"])
    return bits[: h * w].reshape(h, w).astype(bool)


def _mask_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ma = _unpack(a)
    mb = _unpack(b)
    inter = int(np.logical_and(ma, mb).sum())
    union = int(ma.sum() + mb.sum() - inter)
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Prompt parsing
# ---------------------------------------------------------------------------


def _prompt_category(prompt: str) -> str | None:
    p = prompt or ""
    if _SPORTS_RE.search(p):
        return "sports"
    if _ELECTRIC_RE.search(p):
        return "electricity"
    if _HOME_RE.search(p):
        return "home"
    return None


def parse_prompt_count(prompt: str) -> int:
    """Number of icons the prompt asks for (1..4)."""
    p = prompt or ""
    # "every/all/each" requests all qualifying items even for named categories
    # (e.g. "Select every item that uses electricity to work").
    if _ALL_WORDS.search(p):
        return MAX_POINTS
    if _prompt_category(p) is not None:
        return 1
    m = _COUNT_RE.search(p)
    if m:
        return _COUNT_WORDS[m.group(1).lower()]
    return 1


# ---------------------------------------------------------------------------
# SAM proposals
# ---------------------------------------------------------------------------

_SAM_STATE: dict[str, Any] = {"predictor": None, "error": None}
_SAM_LOCK = threading.RLock()
_MASK_CACHE: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
_MASK_CACHE_LOCK = threading.Lock()
_MASK_CACHE_MAX = 6


def sam_available() -> bool:
    """True when the SAM weights and a CUDA device are available."""
    if not SAM_MODEL.exists():
        return False
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def _get_predictor():
    with _SAM_LOCK:
        pred = _SAM_STATE["predictor"]
        if pred is not None:
            return pred
        if _SAM_STATE["error"] is not None:
            raise RuntimeError(_SAM_STATE["error"])
        if not SAM_MODEL.exists():
            _SAM_STATE["error"] = f"SAM weights missing: {SAM_MODEL}"
            raise RuntimeError(_SAM_STATE["error"])
        try:
            import torch
            from ultralytics.models.sam import Predictor

            device: Any = 0 if torch.cuda.is_available() else "cpu"
            pred = Predictor(
                overrides=dict(
                    model=str(SAM_MODEL),
                    device=device,
                    task="segment",
                    mode="predict",
                    conf=0.8,
                    save=False,
                    verbose=False,
                )
            )
            pred.generate = functools.partial(
                pred.generate,
                points_stride=32,
                points_batch_size=32,
                conf_thres=0.8,
                stability_score_thresh=0.85,
                min_mask_region_area=60,
            )
            _SAM_STATE["predictor"] = pred
            return pred
        except Exception as exc:  # pragma: no cover - environment dependent
            _SAM_STATE["error"] = f"SAM init failed: {exc}"
            raise RuntimeError(_SAM_STATE["error"]) from exc


def _sam_proposals(crop: np.ndarray) -> list[dict[str, Any]]:
    """Run SAM automatic masks on the ROI and return filtered proposals."""
    crop = np.ascontiguousarray(crop)
    key = _canvas_hash(crop)
    with _MASK_CACHE_LOCK:
        cached = _MASK_CACHE.get(key)
        if cached is not None:
            _MASK_CACHE.move_to_end(key)
            return cached

    pred = _get_predictor()
    h, w = crop.shape[:2]
    with _SAM_LOCK:
        results = pred(crop.copy())

    r = results[0] if isinstance(results, (list, tuple)) else results
    masks_obj = getattr(r, "masks", None)
    data = None if masks_obj is None else getattr(masks_obj, "data", None)
    if data is None:
        proposals: list[dict[str, Any]] = []
    else:
        masks = data.cpu().numpy()
        raw: list[dict[str, Any]] = []
        for mask in masks:
            m = mask
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            m = m > 0.5
            area = int(m.sum())
            if area <= 0:
                continue
            bbox = mask_bbox(m)
            bw, bh = bbox[2], bbox[3]
            fill = area / float(max(bw * bh, 1))
            if not proposal_passes(area, bbox, fill, w, h):
                continue
            raw.append(
                {
                    "packed": _pack(m),
                    "shape": (h, w),
                    "bbox": bbox,
                    "area": area,
                    "fill": float(fill),
                }
            )
        proposals = _dedupe(raw)

    with _MASK_CACHE_LOCK:
        _MASK_CACHE[key] = proposals
        _MASK_CACHE.move_to_end(key)
        while len(_MASK_CACHE) > _MASK_CACHE_MAX:
            _MASK_CACHE.popitem(last=False)
    return proposals


# ---------------------------------------------------------------------------
# CLIP encoding
# ---------------------------------------------------------------------------

_CLIP_STATE: dict[str, Any] = {
    "model": None,
    "preprocess": None,
    "tokenizer": None,
    "device": None,
    "error": None,
}
_CLIP_LOCK = threading.RLock()
_TEXT_CACHE: dict[tuple[str, ...], Any] = {}
_LABEL_CACHE: dict[tuple[str, ...], Any] = {}
_PROMPT_CACHE: dict[str, Any] = {}


def clip_available() -> bool:
    try:
        import open_clip  # noqa: F401
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def _get_clip():
    with _CLIP_LOCK:
        model = _CLIP_STATE["model"]
        if model is not None:
            return model, _CLIP_STATE["preprocess"], _CLIP_STATE["tokenizer"], _CLIP_STATE["device"]
        if _CLIP_STATE["error"] is not None:
            raise RuntimeError(_CLIP_STATE["error"])
        try:
            import torch

            from steamgen.models.clip_backbone import load_clip

            model, preprocess, tokenizer = load_clip()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device).eval()
            _CLIP_STATE.update(
                model=model,
                preprocess=preprocess,
                tokenizer=tokenizer,
                device=device,
            )
            return model, preprocess, tokenizer, device
        except Exception as exc:  # pragma: no cover - environment dependent
            _CLIP_STATE["error"] = f"CLIP init failed: {exc}"
            raise RuntimeError(_CLIP_STATE["error"]) from exc


def _normalize(t):
    import torch

    return torch.nn.functional.normalize(t.float(), dim=-1)


def _encode_texts(texts: tuple[str, ...]):
    """Normalised CLIP text embeddings for a batch of sentences (cached)."""
    key = tuple(texts)
    with _CLIP_LOCK:
        cached = _TEXT_CACHE.get(key)
    if cached is not None:
        return cached
    import torch

    model, _preprocess, tokenizer, device = _get_clip()
    with torch.inference_mode():
        tokens = tokenizer(list(key)).to(device)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            emb = model.encode_text(tokens)
        emb = _normalize(emb)
    with _CLIP_LOCK:
        _TEXT_CACHE[key] = emb
    return emb


def _label_embeddings(labels: tuple[str, ...]):
    with _CLIP_LOCK:
        cached = _LABEL_CACHE.get(labels)
    if cached is not None:
        return cached
    texts = tuple(tpl.format(label) for label in labels for tpl in TEXT_TEMPLATES)
    emb = _encode_texts(texts)
    emb = emb.view(len(labels), len(TEXT_TEMPLATES), -1).mean(dim=1)
    emb = _normalize(emb)
    with _CLIP_LOCK:
        _LABEL_CACHE[labels] = emb
    return emb


def _prompt_paraphrases(prompt: str, category: str | None) -> tuple[str, ...]:
    base = (prompt or "").strip()
    stem = base.rstrip(" .?!")
    texts = [base or "an icon", stem + "."]
    if category == "sports":
        texts += [
            "an item related to sports and games",
            "sports and games equipment",
            "a photo of sports equipment",
        ]
    elif category == "electricity":
        texts += [
            "an item that needs electricity",
            "an electrical appliance",
            "a device that uses electricity",
        ]
    else:
        texts += [
            "the item described by this instruction",
            "the object requested in the captcha",
        ]
    seen: list[str] = []
    for text in texts:
        if text and text not in seen:
            seen.append(text)
    return tuple(seen)


def _prompt_embedding(prompt: str, category: str | None):
    key = f"{category}|{prompt}"
    with _CLIP_LOCK:
        cached = _PROMPT_CACHE.get(key)
    if cached is not None:
        return cached
    emb = _encode_texts(_prompt_paraphrases(prompt, category))
    emb = _normalize(emb.mean(dim=0, keepdim=True))
    with _CLIP_LOCK:
        _PROMPT_CACHE[key] = emb
    return emb


def _encode_patches(patches: list[np.ndarray]) -> Any:
    import torch
    from PIL import Image

    model, preprocess, _tokenizer, device = _get_clip()
    tensors = torch.stack(
        [preprocess(Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB))) for p in patches]
    ).to(device)
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            feats = model.encode_image(tensors)
        feats = _normalize(feats)
    return feats


# ---------------------------------------------------------------------------
# Trained prompt-conditioned probe (free-form instructions)
# ---------------------------------------------------------------------------

_PAIR_STATE: dict[str, Any] = {
    "loaded": False,
    "error": None,
    "model": None,
    "ensemble": None,
}
_PAIR_LOCK = threading.RLock()


def _get_pair_probe():
    """Load the trained image/text pair probe plus its zero-shot calibration."""
    with _PAIR_LOCK:
        if _PAIR_STATE["loaded"]:
            if _PAIR_STATE["error"] is not None:
                return None
            return _PAIR_STATE["model"], _PAIR_STATE["ensemble"]
        try:
            import torch

            from steamgen.models.train_probe import PairProbe

            ckpt = torch.load(PROBE_MODEL, map_location="cpu", weights_only=False)
            cfg = ckpt.get("config") or {}
            pair = PairProbe(int(cfg.get("image_dim") or 512))
            pair.load_state_dict(ckpt["pair"])
            device = _get_clip()[3]
            pair.to(device).eval()
            ensemble = ckpt.get("ensemble") or None
        except Exception as exc:  # pragma: no cover - optional weights
            _PAIR_STATE.update(loaded=True, error=f"pair probe unavailable: {exc}")
            return None
        _PAIR_STATE.update(loaded=True, error=None, model=pair, ensemble=ensemble)
        return pair, ensemble


def _pair_scores(feats: Any, prompt: str) -> Any | None:
    """Probability that each masked patch matches a free-form instruction."""
    loaded = _get_pair_probe()
    if loaded is None:
        return None
    pair, ensemble = loaded
    from steamgen.prompts import parse_target, template_texts

    target = parse_target(prompt)
    if not target:
        return None
    texts = tuple(template_texts(target))
    txt = _normalize(_encode_texts(texts).mean(dim=0, keepdim=True))
    import torch

    with torch.inference_mode():
        img = feats.float()
        b = txt.expand(img.shape[0], -1)
        logit = pair(img, b).float()
        if ensemble and "zs_coef" in ensemble:
            coef = ensemble["zs_coef"]
            cos = (img * b).sum(dim=-1)
            logit = logit * float(coef[0]) + cos * float(coef[1])
            logit = logit + float(ensemble.get("zs_intercept", 0.0))
        return torch.sigmoid(logit)


# ---------------------------------------------------------------------------
# Multi-class head (animal filter for household prompts)
# ---------------------------------------------------------------------------

_MC_STATE: dict[str, Any] = {
    "loaded": False,
    "error": None,
    "model": None,
    "labels": (),
    "animal_idx": (),
    "pet_idx": (),
}
_MC_LOCK = threading.RLock()


def _get_multiclass():
    """Load the trained 103-class head and its animal/pet index groups."""
    with _MC_LOCK:
        if _MC_STATE["loaded"]:
            if _MC_STATE["error"] is not None:
                return None
            return (
                _MC_STATE["model"],
                _MC_STATE["labels"],
                _MC_STATE["animal_idx"],
                _MC_STATE["pet_idx"],
            )
        try:
            import torch

            from steamgen.models.train_probe import MultiClassProbe

            ckpt = torch.load(PROBE_MODEL, map_location="cpu", weights_only=False)
            labels = tuple(ckpt.get("labels") or ())
            if not labels:
                raise RuntimeError("checkpoint has no labels")
            cfg = ckpt.get("config") or {}
            model = MultiClassProbe(int(cfg.get("image_dim") or 512), len(labels))
            model.load_state_dict(ckpt["multiclass"])
            device = _get_clip()[3]
            model.to(device).eval()
            label_to_idx = {label: i for i, label in enumerate(labels)}
            animal_idx = tuple(
                sorted(
                    {
                        label_to_idx[label]
                        for label in HOME_ANIMAL_CLASSES
                        if label in label_to_idx
                    }
                )
            )
            pet_idx = tuple(
                sorted(
                    {
                        label_to_idx[label]
                        for label in HOME_PET_CLASSES
                        if label in label_to_idx
                    }
                )
            )
        except Exception as exc:  # pragma: no cover - optional weights
            _MC_STATE.update(loaded=True, error=f"multi-class head unavailable: {exc}")
            return None
        _MC_STATE.update(
            loaded=True,
            error=None,
            model=model,
            labels=labels,
            animal_idx=animal_idx,
            pet_idx=pet_idx,
        )
        return model, labels, animal_idx, pet_idx


def _home_iron_similarities(feats: Any) -> Any | None:
    """Best clothes-iron prototype cosine for each patch.

    Household prompts are zero-shot, but the recurring Steam iron sticker has
    exact appearance prototypes.  A decisive prototype match identifies the
    household item even when the multi-class head mistakes it for an animal.
    """
    loaded = _prototype_embeddings()
    if loaded is None:
        return None
    emb, _names, kinds, _origins = loaded
    cols = [i for i, kind in enumerate(kinds) if kind == "iron"]
    if not cols:
        return None
    return (feats @ emb[cols].T).max(dim=1).values


def _home_context_scores(feats: Any) -> dict[str, Any]:
    """Home-label similarity plus animal/pet confidence for each patch.

    The multi-class head is used only to veto wild animals; the actual target
    ranking is zero-shot because household appliances are absent from the
    training classes.
    """
    home_emb = _label_embeddings(HOME_LABELS)
    home_sim = (feats @ home_emb.T).max(dim=1).values
    result: dict[str, Any] = {"home_sim": home_sim}
    loaded = _get_multiclass()
    if loaded is None:
        result.update(animal_logit=None, pet_logit=None, allowed=None)
        return result
    model, _labels, animal_idx, pet_idx = loaded
    import torch

    with torch.inference_mode():
        logits = model(feats.float()).float()
    animal = logits[:, list(animal_idx)].max(dim=1).values if animal_idx else None
    pet = logits[:, list(pet_idx)].max(dim=1).values if pet_idx else None
    if animal is not None:
        allowed = animal < torch.clamp(
            pet + HOME_PET_MARGIN if pet is not None else animal * 0.0 + HOME_ANIMAL_MAX_LOGIT,
            min=HOME_ANIMAL_MAX_LOGIT,
        )
    else:
        allowed = torch.ones(len(home_sim), dtype=torch.bool, device=home_sim.device)
    result.update(animal_logit=animal, pet_logit=pet, allowed=allowed)
    return result


# ---------------------------------------------------------------------------
# Electricity target prototypes
# ---------------------------------------------------------------------------

_PROTO_STATE: dict[str, Any] = {
    "loaded": False,
    "error": None,
    "emb": None,
    "names": (),
    "kinds": (),
    "origins": (),
}
_PROTO_LOCK = threading.RLock()


def _prototype_embeddings():
    """Load and cache the electricity prototype CLIP embeddings.

    Returns ``(embeddings, names, kinds, origins)`` or ``None`` when no
    prototype PNG is available.  The prototype images are masked crops, the
    same kind of patch the proposal scorer produces, so cosine similarities are
    directly comparable.
    """
    with _PROTO_LOCK:
        if _PROTO_STATE["loaded"]:
            if _PROTO_STATE["error"] is not None:
                return None
            return (
                _PROTO_STATE["emb"],
                _PROTO_STATE["names"],
                _PROTO_STATE["kinds"],
                _PROTO_STATE["origins"],
            )

        patches: list[np.ndarray] = []
        names: list[str] = []
        kinds: list[str] = []
        origins: list[str] = []
        for kind, filename, origin in ELECTRICITY_PROTOTYPES:
            path = PROTOTYPE_DIR / filename
            if not path.exists():
                continue
            patch = cv2.imread(str(path))
            if patch is None or patch.size == 0:
                continue
            patches.append(patch)
            names.append(filename)
            kinds.append(kind)
            origins.append(origin)

        if not patches:
            _PROTO_STATE.update(loaded=True, error="no electricity prototypes found")
            return None
        try:
            emb = _encode_patches(patches)
        except Exception as exc:  # pragma: no cover - environment dependent
            _PROTO_STATE.update(loaded=True, error=f"prototype encoding failed: {exc}")
            return None
        _PROTO_STATE.update(
            loaded=True,
            error=None,
            emb=emb,
            names=tuple(names),
            kinds=tuple(kinds),
            origins=tuple(origins),
        )
        return emb, tuple(names), tuple(kinds), tuple(origins)


def _prototype_similarities(feats: Any):
    """Best prototype cosine similarity and prototype index per patch."""
    loaded = _prototype_embeddings()
    if loaded is None:
        return None
    emb, names, kinds, origins = loaded
    sims = feats @ emb.T
    values, indices = sims.max(dim=1)
    return (
        [float(v) for v in values.cpu().tolist()],
        [int(i) for i in indices.cpu().tolist()],
        names,
        kinds,
        origins,
    )


# ---------------------------------------------------------------------------
# Mask crops
# ---------------------------------------------------------------------------


def _mask_patch(crop: np.ndarray, prop: dict[str, Any]) -> np.ndarray | None:
    h, w = crop.shape[:2]
    x, y, bw, bh = prop["bbox"]
    x0, y0 = max(0, x - PADDING), max(0, y - PADDING)
    x1, y1 = min(w, x + bw + PADDING), min(h, y + bh + PADDING)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = crop[y0:y1, x0:x1].copy()
    mask = _unpack(prop)[y0:y1, x0:x1]
    patch[~mask] = BACKGROUND_GRAY
    return patch


def _bbox_patch(crop: np.ndarray, prop: dict[str, Any]) -> np.ndarray | None:
    """Crop the whole proposal box, keeping the scene around the sticker.

    Household prompts rely on object shape (an iron versus an animal), and the
    SAM mask sometimes drops thin handles or legs.  A padded box crop keeps the
    silhouette intact; background texture is handled by the area/animal filter.
    """
    h, w = crop.shape[:2]
    x, y, bw, bh = prop["bbox"]
    pad = max(PADDING, 10)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = crop[y0:y1, x0:x1].copy()
    if patch.size == 0:
        return None
    return patch


def _mask_sharpness(crop: np.ndarray, prop: dict[str, Any]) -> float:
    """Mean edge magnitude inside the mask (opaque sticker vs faded doodle)."""
    mask = _unpack(prop)
    x, y, bw, bh = prop["bbox"]
    sub = mask[y : y + bh, x : x + bw]
    if not sub.any():
        return 0.0
    patch = crop[y : y + bh, x : x + bw]
    if patch.size == 0:
        return 0.0
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    return float(lap[sub].mean())


def _sticker_boundary(crop: np.ndarray, prop: dict[str, Any]) -> tuple[float, float]:
    """Mean edge strength and white-outline fraction along the mask contour.

    Stickers are die-cut with a bright rim, so their silhouette has a much
    stronger gradient than the soft plaid background that SAM sometimes
    segments as a large blob.  This is the main defence against clicking an
    empty patch on household boards.
    """
    mask = _unpack(prop)
    if not mask.any():
        return 0.0, 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    outer = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    inner = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
    ring = outer & ~inner
    if not ring.any():
        return 0.0, 0.0
    b, g, r = cv2.split(crop)
    hi = np.maximum(np.maximum(b, g), r)
    lo = np.minimum(np.minimum(b, g), r)
    white = ((lo > 185) & ((hi - lo) < 28))[ring]
    return float(magnitude[ring].mean()), float(white.mean())


def _click_point(prop: dict[str, Any]) -> tuple[float, float]:
    """Mask centroid (when inside the mask) else max distance-transform pixel."""
    mask = _unpack(prop)
    x, y, bw, bh = prop["bbox"]
    sub = mask[y : y + bh, x : x + bw]
    if not sub.any():
        return (float(x + bw / 2 + ROI_LEFT), float(y + bh / 2 + ROI_TOP))
    ys, xs = np.nonzero(sub)
    cx = int(round(float(xs.mean())))
    cy = int(round(float(ys.mean())))
    if 0 <= cy < sub.shape[0] and 0 <= cx < sub.shape[1] and sub[cy, cx]:
        return (float(x + cx + ROI_LEFT), float(y + cy + ROI_TOP))
    dist = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 5)
    py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return (float(x + px + ROI_LEFT), float(y + py + ROI_TOP))


# ---------------------------------------------------------------------------
# Fallback proposals
# ---------------------------------------------------------------------------


def _rectangle_proposal(
    bbox: tuple[int, int, int, int], roi_shape: tuple[int, int]
) -> dict[str, Any] | None:
    h, w = roi_shape
    x, y, bw, bh = bbox
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + bw), min(h, y + bh)
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        return None
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    area = int((x1 - x0) * (y1 - y0))
    box = (x0, y0, x1 - x0, y1 - y0)
    return {
        "packed": _pack(m),
        "shape": (h, w),
        "bbox": box,
        "area": area,
        "fill": 1.0,
    }


def _detector_proposals(crop: np.ndarray) -> list[dict[str, Any]]:
    """Use ``scripts/detect_proto.py`` as a cheap sticker proposal source."""
    path = ROOT / "scripts" / "research" / "detect_proto.py"
    if not path.exists():
        return []
    try:
        spec = importlib.util.spec_from_file_location("_steamgen_detect_proto", path)
        if spec is None or spec.loader is None:
            return []
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        canvas = np.zeros((ROI_H + ROI_TOP, ROI_W + ROI_LEFT, 3), np.uint8)
        canvas[ROI_TOP : ROI_TOP + ROI_H, ROI_LEFT : ROI_LEFT + ROI_W] = crop
        dets = module.detect(canvas)
    except Exception:
        return []
    h, w = crop.shape[:2]
    out: list[dict[str, Any]] = []
    for det in dets:
        x, y, bw, bh = det["bbox"]
        prop = _rectangle_proposal((x - ROI_LEFT, y - ROI_TOP, bw, bh), (h, w))
        if prop is not None:
            out.append(prop)
    return _dedupe(out)


def _window_proposals(crop: np.ndarray, n_cols: int = 6, n_rows: int = 4) -> list[dict[str, Any]]:
    """Sliding 6x4 window fallback with 50% overlap."""
    h, w = crop.shape[:2]
    win_w = max(MIN_SIDE, int(round(w / (1 + 0.5 * (n_cols - 1)))))
    win_h = max(MIN_SIDE, int(round(h / (1 + 0.5 * (n_rows - 1)))))
    step_x = max(1, win_w // 2)
    step_y = max(1, win_h // 2)
    xs = sorted({min(max(0, i * step_x), max(0, w - win_w)) for i in range(n_cols)})
    ys = sorted({min(max(0, j * step_y), max(0, h - win_h)) for j in range(n_rows)})
    out: list[dict[str, Any]] = []
    for y in ys:
        for x in xs:
            prop = _rectangle_proposal((x, y, win_w, win_h), (h, w))
            if prop is not None:
                out.append(prop)
    return out


# ---------------------------------------------------------------------------
# Scoring and selection
# ---------------------------------------------------------------------------


def _score_proposals(
    proposals: list[dict[str, Any]],
    crop: np.ndarray,
    prompt: str,
    category: str | None,
) -> list[dict[str, Any]]:
    if not proposals:
        return []
    patches: list[np.ndarray] = []
    valid: list[dict[str, Any]] = []
    for prop in proposals:
        patch = _bbox_patch(crop, prop) if category == "home" else _mask_patch(crop, prop)
        if patch is None or patch.size == 0:
            continue
        patches.append(patch)
        valid.append(prop)
    if not valid:
        return []

    feats = _encode_patches(patches)
    prompt_emb = _prompt_embedding(prompt, category)
    prompt_sim = (feats @ prompt_emb.T)[:, 0]
    proto = _prototype_similarities(feats) if category == "electricity" else None
    pair_score = _pair_scores(feats, prompt) if category is None else None
    home_ctx = _home_context_scores(feats) if category == "home" else None
    home_iron = _home_iron_similarities(feats) if category == "home" else None
    wild_sim = (
        (feats @ _label_embeddings(HOME_WILD_LABELS).T).max(dim=1).values
        if category == "home"
        else None
    )

    if category == "sports":
        pos_emb = _label_embeddings(SPORTS_LABELS)
        neg_emb = _label_embeddings(DECOY_LABELS)
    elif category == "electricity":
        pos_emb = _label_embeddings(ELECTRICITY_LABELS)
        neg_emb = _label_embeddings(DECOY_LABELS)
    else:
        pos_emb = None
        neg_emb = None

    if pos_emb is not None:
        positive_sim = (feats @ pos_emb.T).max(dim=1).values
    else:
        positive_sim = prompt_sim * 0.0
    if neg_emb is not None:
        decoy_sim = (feats @ neg_emb.T).max(dim=1).values
    else:
        decoy_sim = prompt_sim * 0.0

    if home_ctx is not None:
        import torch

        home_sim = home_ctx["home_sim"]
        area_bonus = torch.tensor(
            [float(p.get("area", 0)) for p in valid], device=feats.device
        )
        boundary = [_sticker_boundary(crop, p) for p in valid]
        scores = home_sim + HOME_AREA_BONUS * area_bonus
    elif pair_score is not None:
        import torch

        sharp = torch.tensor(
            [min(_mask_sharpness(crop, p), UNSEEN_SHARPNESS_CAP) for p in valid],
            device=feats.device,
        )
        scores = pair_score + UNSEEN_SHARPNESS_WEIGHT * (sharp / UNSEEN_SHARPNESS_CAP)
    else:
        scores = prompt_sim + 0.5 * positive_sim - 0.25 * decoy_sim
    scored: list[dict[str, Any]] = []
    for i, prop in enumerate(valid):
        item = dict(prop)
        item.update(
            score=float(scores[i]),
            prompt_sim=float(prompt_sim[i]),
            positive_sim=float(positive_sim[i]),
            decoy_sim=float(decoy_sim[i]),
        )
        if pair_score is not None:
            item["pair_sim"] = float(pair_score[i])
            item["sharpness"] = float(sharp[i])
        if home_ctx is not None:
            item["home_sim"] = float(home_ctx["home_sim"][i])
            if home_iron is not None:
                item["home_iron_sim"] = float(home_iron[i])
            animal = home_ctx["animal_logit"]
            pet = home_ctx["pet_logit"]
            allowed = home_ctx["allowed"]
            boundary_mag, white_frac = boundary[i]
            item["boundary_mag"] = round(boundary_mag, 2)
            item["white_frac"] = round(white_frac, 4)
            if animal is not None:
                item["animal_logit"] = float(animal[i])
            if pet is not None:
                item["pet_logit"] = float(pet[i])
            sticker_edge = (
                boundary_mag >= HOME_MIN_BOUNDARY
                or (white_frac >= HOME_MIN_WHITE and boundary_mag >= 35.0)
            )
            wild = bool(
                wild_sim is not None
                and float(wild_sim[i])
                >= float(home_ctx["home_sim"][i]) + HOME_WILD_MARGIN
            )
            if wild_sim is not None:
                item["wild_sim"] = float(wild_sim[i])
            item["is_wild"] = wild
            item["home_sticker_ok"] = bool(sticker_edge and not wild)
            item["home_allowed"] = (
                (bool(allowed[i]) if allowed is not None else True)
                and sticker_edge
                and not wild
            )
        if proto is not None:
            proto_vals, proto_idx, proto_names, proto_kinds, proto_origins = proto
            best_idx = proto_idx[i]
            item.update(
                proto_sim=float(proto_vals[i]),
                proto_idx=int(best_idx),
                proto_name=proto_names[best_idx],
                proto_kind=proto_kinds[best_idx],
                proto_origin=proto_origins[best_idx],
                sharpness=_mask_sharpness(crop, prop),
            )
        scored.append(item)
    scored.sort(key=lambda p: -p["score"])
    return scored


def _is_significant(scored: list[dict[str, Any]]) -> bool:
    if not scored:
        return False
    best = scored[0]["score"]
    if best < MIN_SCORE:
        return False
    if len(scored) < 4:
        return True
    scores = np.array([p["score"] for p in scored], dtype=np.float32)
    median = float(np.median(scores))
    return (best - median) >= MIN_SCORE_MARGIN


def _prefer_container(best: dict[str, Any], scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Snap a partial mask (lid/body) to a containing full-sticker proposal."""
    containers: list[dict[str, Any]] = []
    for other in scored:
        if other is best:
            continue
        if other["area"] < best["area"]:
            continue
        if other["area"] / max(best["area"], 1) > CONTAINER_AREA_RATIO:
            continue
        if other["score"] < best["score"] - CONTAINER_SCORE_DELTA:
            continue
        if _containment(best["bbox"], other["bbox"]) >= CONTAINER_IOU:
            containers.append(other)
    if not containers:
        return best
    return max(containers, key=lambda p: p["score"])


def _electricity_rank(prop: dict[str, Any]) -> float:
    sharp = min(float(prop.get("sharpness", 0.0)), ELECTRICITY_SHARPNESS_CAP)
    return float(prop.get("proto_sim", -1.0)) + ELECTRICITY_SHARPNESS_WEIGHT * sharp


def _prefer_container_proto(
    best: dict[str, Any], scored: list[dict[str, Any]]
) -> dict[str, Any]:
    """Like :func:`_prefer_container` but keeps both masks on similar prototypes."""
    containers: list[dict[str, Any]] = []
    for other in scored:
        if other is best:
            continue
        if other["area"] <= best["area"]:
            continue
        if other["area"] / max(best["area"], 1) > CONTAINER_AREA_RATIO:
            continue
        if float(other.get("proto_sim", 0.0)) < float(best.get("proto_sim", 0.0)) - 0.02:
            continue
        if _containment(best["bbox"], other["bbox"]) >= CONTAINER_IOU:
            containers.append(other)
    if not containers:
        return best
    return max(containers, key=lambda p: (p.get("proto_sim", 0.0), p["area"]))


def _electricity_semantic_margin(prop: dict[str, Any]) -> float:
    """CLIP positive-minus-decoy label margin for an electricity candidate."""
    return float(prop.get("positive_sim", 0.0)) - float(prop.get("decoy_sim", 0.0))


def _electricity_semantic_pool(scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Opaque, sticker-sized proposals that are not known clothes hangers."""
    pool: list[dict[str, Any]] = []
    for prop in scored:
        if float(prop.get("sharpness", 0.0)) < ELECTRICITY_SEMANTIC_MIN_SHARPNESS:
            continue
        if int(prop.get("area", 0)) < ELECTRICITY_SEMANTIC_MIN_AREA:
            continue
        if (
            prop.get("proto_kind") == "hanger"
            and float(prop.get("proto_sim", 0.0)) >= 0.80
        ):
            continue
        pool.append(prop)
    return pool


def _select_electricity_semantic(
    scored: list[dict[str, Any]], count: int
) -> list[dict[str, Any]]:
    """Pick unseen electricity stickers by CLIP positive-vs-decoy margin.

    Used only when no trusted prototype match is decisive.  Real electric
    stickers (e.g. a game controller) score clearly above the decoy labels
    while household objects (eraser, scissors, manual toothbrush, hanger) have
    a negative margin; faint background doodles are rejected by sharpness.
    """
    pool = _electricity_semantic_pool(scored)
    if not pool:
        return []
    pool.sort(
        key=lambda p: (
            -_electricity_semantic_margin(p),
            -float(p.get("sharpness", 0.0)),
            -int(p.get("area", 0)),
        )
    )
    best = pool[0]
    best_margin = _electricity_semantic_margin(best)
    floor = (
        ELECTRICITY_SEMANTIC_MULTI_MARGIN
        if count > 1
        else ELECTRICITY_SEMANTIC_MIN_MARGIN
    )
    if best_margin < floor:
        return []
    if count == 1:
        # A union-like proposal covering two stickers can have a decent
        # margin from its electric half.  Prefer a tighter proposal inside it
        # when that proposal has a comparable (or better) margin, so the click
        # lands on the sticker itself rather than the gap between stickers.
        tighter = [
            p
            for p in pool
            if p is not best
            and int(p.get("area", 0)) < int(best.get("area", 0))
            and _containment(p["bbox"], best["bbox"]) >= CONTAINER_IOU
            and _electricity_semantic_margin(p)
            >= best_margin - ELECTRICITY_SEMANTIC_TIGHTEN_DELTA
        ]
        if tighter:
            best = max(
                tighter,
                key=lambda p: (
                    _electricity_semantic_margin(p),
                    float(p.get("sharpness", 0.0)),
                ),
            )
        return [best]

    chosen: list[dict[str, Any]] = []
    for prop in pool:
        if len(chosen) >= count:
            break
        if _electricity_semantic_margin(prop) < floor:
            break
        if any(_too_close(prop, other) for other in chosen):
            continue
        chosen.append(prop)
    return chosen


def _select_electricity(
    scored: list[dict[str, Any]], count: int = 1
) -> list[dict[str, Any]]:
    """Pick electricity targets from prototypes, then CLIP label margin.

    A trusted prototype match at ``proto_sim >= ELECTRICITY_DECISIVE_PROTO``
    is authoritative (iron/robot/battery/vacuum/controller).  When no such
    match exists, the CLIP positive-vs-decoy margin selects unseen electric
    stickers; only if that also has no confident answer does the legacy
    prototype ranking run.  The runner-up sharpness term separates an opaque
    sticker from a faded background doodle of the same shape.

    When the prompt says "every/all", return all distinct qualifying matches
    up to ``count``.
    """
    with_proto = [
        p for p in scored
        if "proto_sim" in p and p.get("proto_kind") in ELECTRICITY_TARGET_KINDS
    ]
    best_sim = max((float(p["proto_sim"]) for p in with_proto), default=-1.0)
    if best_sim < ELECTRICITY_DECISIVE_PROTO:
        semantic = _select_electricity_semantic(scored, count)
        if semantic:
            return semantic[:count]
    if not with_proto:
        return _select(scored, count)[:count]

    if count > 1:
        floor = best_sim - ELECTRICITY_MULTI_DELTA
        floor = max(floor, ELECTRICITY_MULTI_MIN if best_sim >= ELECTRICITY_MULTI_MIN else 0.55)
        candidates = [p for p in with_proto if p["proto_sim"] >= floor]
        candidates.sort(key=lambda p: (-p["proto_sim"], -p["area"]))
        chosen: list[dict[str, Any]] = []
        for prop in candidates:
            snapped = _prefer_container_proto(prop, with_proto)
            if any(_too_close(snapped, other) for other in chosen):
                continue
            chosen.append(snapped)
            if len(chosen) >= count:
                break
        return chosen[:count]

    tied = [p for p in with_proto if p["proto_sim"] >= best_sim - ELECTRICITY_TIE_EPS]
    if len(tied) > 1:
        # Several prototypes match equally well (e.g. robot and vacuum on the
        # same board).  Keep the documented prototype order (robot first).
        best = min(tied, key=lambda p: (p["proto_idx"], -p["area"]))
    else:
        best = tied[0]
        second = max((p["proto_sim"] for p in with_proto if p is not best), default=-1.0)
        if second >= best_sim - ELECTRICITY_NEAR_TIE:
            candidates = [
                p for p in with_proto if p["proto_sim"] >= best_sim - ELECTRICITY_NEAR_TIE
            ]
            best = max(
                candidates,
                key=lambda p: (_electricity_rank(p), -p["proto_idx"], p["area"]),
            )
    best = _prefer_container_proto(best, with_proto)
    return [best]


def _select_home(scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick the household item or pet, vetoing wild animals.

    Only sticker-sized proposals are eligible so tiny background doodles and
    partial masks (a hat, an arm) cannot win on a lucky label match.  If the
    multi-class head is unavailable, every proposal stays eligible.
    """
    if not scored:
        return []
    # The recurring Steam iron sticker has exact appearance prototypes.  Trust
    # a decisive match even when the multi-class head vetoed it as an animal.
    proto_hits = [
        p for p in scored if float(p.get("home_iron_sim", 0.0)) >= HOME_IRON_PROTO
    ]
    if proto_hits:
        best = max(
            proto_hits, key=lambda p: (float(p["home_iron_sim"]), int(p["area"]))
        )
        return [_prefer_container(best, proto_hits)]
    eligible = [
        p
        for p in scored
        if p.get("home_allowed", True) and int(p.get("area", 0)) >= HOME_MIN_AREA
    ]
    if not eligible:
        # The multi-class head sometimes vetoes a household item with a
        # cartoon face/limbs (or a pet) while passing a big-cat sticker as a
        # pet.  The wild-animal label veto plus the sticker-edge check is a
        # safer fallback than tiny background fragments.
        eligible = [
            p
            for p in scored
            if p.get("home_sticker_ok", p.get("home_allowed", True))
            and int(p.get("area", 0)) >= HOME_MIN_AREA
        ]
    if not eligible:
        # Every proposal was vetoed, so the head is unreliable on this board;
        # the sticker-size prior is stronger than a tiny lucky fragment.
        eligible = [p for p in scored if int(p.get("area", 0)) >= HOME_MIN_AREA]
    if not eligible:
        eligible = [p for p in scored if p.get("home_allowed", True)]
    if not eligible:
        eligible = scored
    best = max(eligible, key=lambda p: p["score"])
    best = _prefer_container(best, eligible)
    return [best]


def _center(prop: dict[str, Any]) -> tuple[float, float]:
    x, y, bw, bh = prop["bbox"]
    return (x + bw / 2.0, y + bh / 2.0)


def _too_close(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if _bbox_iou(a["bbox"], b["bbox"]) > 0.25:
        return True
    ax, ay = _center(a)
    bx, by = _center(b)
    sep = MIN_CENTER_SEPARATION * min(max(a["bbox"][2], a["bbox"][3]), max(b["bbox"][2], b["bbox"][3]))
    return float(np.hypot(ax - bx, ay - by)) < sep


def _select(scored: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if not scored:
        return []
    best = _prefer_container(scored[0], scored)
    chosen = [best]
    threshold = max(MIN_SCORE, best["score"] - SECOND_SCORE_DELTA)
    for prop in scored:
        if len(chosen) >= count:
            break
        if prop is best or prop["score"] < threshold:
            continue
        if any(_too_close(prop, other) for other in chosen):
            continue
        chosen.append(prop)
    return chosen[:count]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_ANALYSIS_CACHE: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
_ANALYSIS_CACHE_MAX = 8
_ANALYSIS_LOCK = threading.Lock()


def _public_proposal(prop: dict[str, Any], chosen: bool) -> dict[str, Any]:
    x, y, bw, bh = prop["bbox"]
    out = {
        "bbox": (x + ROI_LEFT, y + ROI_TOP, bw, bh),
        "roi_bbox": (x, y, bw, bh),
        "area": int(prop["area"]),
        "fill": round(float(prop.get("fill", 0.0)), 4),
        "score": round(float(prop.get("score", 0.0)), 4),
        "prompt_sim": round(float(prop.get("prompt_sim", 0.0)), 4),
        "positive_sim": round(float(prop.get("positive_sim", 0.0)), 4),
        "decoy_sim": round(float(prop.get("decoy_sim", 0.0)), 4),
        "chosen": bool(chosen),
    }
    if "pair_sim" in prop:
        out["pair_sim"] = round(float(prop.get("pair_sim", 0.0)), 4)
        out["sharpness"] = round(float(prop.get("sharpness", 0.0)), 2)
    if "home_sim" in prop:
        out["home_sim"] = round(float(prop.get("home_sim", 0.0)), 4)
        if "home_iron_sim" in prop:
            out["home_iron_sim"] = round(float(prop.get("home_iron_sim", 0.0)), 4)
        out["animal_logit"] = round(float(prop.get("animal_logit", 0.0)), 3)
        out["pet_logit"] = round(float(prop.get("pet_logit", 0.0)), 3)
        out["boundary_mag"] = round(float(prop.get("boundary_mag", 0.0)), 1)
        out["white_frac"] = round(float(prop.get("white_frac", 0.0)), 3)
        out["home_allowed"] = bool(prop.get("home_allowed", True))
    if "proto_sim" in prop:
        out["proto_sim"] = round(float(prop.get("proto_sim", 0.0)), 4)
        out["proto_kind"] = prop.get("proto_kind")
        out["proto_name"] = prop.get("proto_name")
        out["proto_origin"] = prop.get("proto_origin")
        out["sharpness"] = round(float(prop.get("sharpness", 0.0)), 2)
    if chosen:
        out["point"] = prop["point"]
    return out


def _run_proposals(
    crop: np.ndarray, prompt: str, category: str | None
) -> tuple[list[dict[str, Any]], str]:
    """Produce scored proposals, trying SAM then the fallbacks in order."""
    factories: list[tuple[str, Any]] = []
    if SAM_MODEL.exists():
        factories.append(("sam", lambda: _sam_proposals(crop)))
    factories.append(("detector", lambda: _detector_proposals(crop)))
    factories.append(("windows", lambda: _window_proposals(crop)))

    for source, factory in factories:
        try:
            props = factory()
        except Exception:
            continue
        if not props:
            continue
        scored = _score_proposals(props, crop, prompt, category)
        if category in ("electricity", "home"):
            # Prototype/context matching is authoritative for electricity and
            # home prompts; generic significance must not send us to a weaker
            # fallback proposal set.
            if scored:
                return scored, source
        elif _is_significant(scored):
            return scored, source
    return [], "none"


def analyze_icons(
    canvas: np.ndarray, prompt: str = "", debug_path: str | Path | None = None
) -> dict[str, Any]:
    """Analyse a sticker-icon canvas; see module docstring for the schema."""
    canvas = _as_bgr(canvas)
    h, w = canvas.shape[:2]
    left, top = min(ROI_LEFT, w), min(ROI_TOP, h)
    right, bottom = min(ROI_RIGHT, w), min(ROI_BOTTOM, h)
    if right - left < MIN_SIDE or bottom - top < MIN_SIDE:
        return {
            "prompt": prompt,
            "roi": (left, top, right, bottom),
            "category": _prompt_category(prompt),
            "count": parse_prompt_count(prompt),
            "source": "none",
            "n_masks": 0,
            "n_candidates": 0,
            "chosen": [],
            "proposals": [],
            "points": [],
        }
    crop = canvas[top:bottom, left:right].copy()

    cache_key = (_canvas_hash(canvas), prompt)
    with _ANALYSIS_LOCK:
        cached = _ANALYSIS_CACHE.get(cache_key)
        if cached is not None:
            _ANALYSIS_CACHE.move_to_end(cache_key)
            # Deep copy so a caller mutating the returned proposals/points
            # cannot corrupt the shared cache for later analyses.
            analysis = copy.deepcopy(cached)
        else:
            analysis = None

    if analysis is None:
        category = _prompt_category(prompt)
        count = parse_prompt_count(prompt)
        scored, source = _run_proposals(crop, prompt, category)
        if category in ("electricity", "home"):
            chosen = (
                _select_electricity(scored, count)
                if category == "electricity"
                else _select_home(scored)
            ) if scored else []
            if not chosen:
                # min_shapes_per_image == 1: never return an empty answer.
                fallback = _rectangle_proposal(
                    (ROI_W // 2 - 40, ROI_H // 2 - 40, 80, 80), crop.shape[:2]
                )
                if fallback is not None:
                    fallback.update(
                        score=0.0,
                        prompt_sim=0.0,
                        positive_sim=0.0,
                        decoy_sim=0.0,
                    )
                    chosen = [fallback]
        else:
            chosen = _select(scored, count) if scored else []
        for prop in chosen:
            prop["chosen"] = True
            prop["point"] = _click_point(prop)
        chosen_set = {id(p) for p in chosen}

        proposals_pub = [
            _public_proposal(p, id(p) in chosen_set) for p in scored
        ]
        analysis = {
            "prompt": prompt,
            "roi": (left, top, right, bottom),
            "category": category,
            "count": count,
            "source": source,
            "n_masks": len(scored),
            "n_candidates": len(scored),
            "n_chosen": len(chosen),
            "proposals": proposals_pub,
            "chosen": [p for p in proposals_pub if p["chosen"]],
            "points": [tuple(p["point"]) for p in proposals_pub if p["chosen"]],
        }
        with _ANALYSIS_LOCK:
            _ANALYSIS_CACHE[cache_key] = analysis
            _ANALYSIS_CACHE.move_to_end(cache_key)
            while len(_ANALYSIS_CACHE) > _ANALYSIS_CACHE_MAX:
                _ANALYSIS_CACHE.popitem(last=False)

    if debug_path is not None:
        overlay = annotate_icons(canvas, analysis)
        path = Path(debug_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), overlay)
    return analysis


def solve_icons(canvas: np.ndarray, prompt: str = "") -> list[tuple[float, float]]:
    """Return up to N absolute click points for the sticker prompt."""
    analysis = analyze_icons(canvas, prompt)
    return [tuple(float(v) for v in point) for point in analysis["points"]]


def annotate_icons(canvas: np.ndarray, analysis: dict[str, Any]) -> np.ndarray:
    """Draw candidate boxes (gray), chosen boxes/points (green)."""
    vis = _as_bgr(canvas).copy()
    for prop in analysis.get("proposals", []):
        x, y, bw, bh = prop["bbox"]
        if prop.get("chosen"):
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 220, 0), 3)
            if "proto_kind" in prop:
                label = f"{prop['proto_kind']} {prop.get('proto_sim', 0.0):.2f}"
            elif "home_sim" in prop:
                label = f"home {prop.get('home_sim', 0.0):.2f}"
            else:
                label = f"{prop.get('score', 0.0):.2f}"
            cv2.putText(
                vis,
                label,
                (x, max(14, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (180, 180, 180), 1)
    for point in analysis.get("points", []):
        px, py = int(round(point[0])), int(round(point[1]))
        cv2.circle(vis, (px, py), 8, (0, 220, 0), 2)
        cv2.circle(vis, (px, py), 2, (0, 0, 255), -1)
        cv2.drawMarker(vis, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    return vis
