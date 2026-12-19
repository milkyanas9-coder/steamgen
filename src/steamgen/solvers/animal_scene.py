"""Solver for Riot's canvas area-select animal scenes.

Riot's hCaptcha serves the classic 500x470 CSS (1000x940 backing) canvas with
a gradient/pattern background and 4-7 opaque cartoon animal stickers scattered
over it.  The prompt asks for one animal by an attribute, e.g. ``Click the
animal with paws`` (the cat).

Pipeline
--------
1. SAM automatic masks on the task ROI (same ROI as the Steam icon boards:
   ``canvas[270:910, 20:980]``).  On these boards the background pattern also
   yields plausible-looking masks, so candidates are filtered by boundary
   contrast: real stickers have a white die-cut outline and edge magnitude
   well above 55, background blobs sit at ~17-27 with no white rim.
2. Nested masks for one sticker are collapsed to the largest proposal.
3. Each sticker is embedded twice with the repository CLIP ViT-B-32 backbone
   (masked patch on gray + padded bounding-box crop) and the two unit vectors
   are averaged.
4. Species identification combines two zero-shot sources:
   - **prototype similarity** against the masked sticker patches captured from
     live Riot boards (``artifacts/riot_prototypes/<species>_NN.png``).  The
     sitekey reuses the same clipart pool across boards, so a known sticker
     scores ~0.85-0.95 against its own species and <=0.79 against others.
     The Siamese cat stickers are the reason this path exists: CLIP text alone
     reads them as rabbit/panda/dog.
   - **CLIP text probabilities** over ~55 animal species when the best
     prototype is not a clear match (new sticker in the pool).
5. The prompt is parsed into a target species set: ``animal with paws`` ->
   the pawed species, ``click the bird`` -> bird species, etc.  Unparseable
   prompts return no click rather than a random one.

Public API
----------
``solve_animal_scene(canvas_bgr, prompt) -> list[tuple[float, float]]``
    Canvas-space click points (1000x940 backing store), best first.

``analyze_animal_scene(canvas_bgr, prompt, debug_path=None) -> dict``
    Candidate boxes, scores, species call, resolved target set.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from steamgen.paths import ROOT

# Same task ROI as the Steam sticker boards: the canvas header occupies the
# top 260 backing pixels and the footer the last 30.
ROI_LEFT = 20
ROI_TOP = 270
ROI_RIGHT = 980
ROI_BOTTOM = 910

PROTOTYPE_DIR = ROOT / "artifacts" / "riot_prototypes"
PROTOTYPE_SUFFIX = ".png"

MIN_AREA = 4000
MIN_SIDE = 45
MIN_EDGE = 55.0
DEDUPE_PAD = 15
PROTO_CONFIDENT = 0.82

# ---------------------------------------------------------------------------
# Species vocabulary
# ---------------------------------------------------------------------------

SPECIES_PROMPTS: dict[str, tuple[str, ...]] = {
    "cat": (
        "a cartoon cat",
        "a cute cartoon cat sticker",
        "a siamese cat with a brown face",
        "a kitten",
    ),
    "dog": ("a cartoon dog", "a cute puppy sticker", "a dog standing"),
    "pig": ("a cartoon pig", "a pink pig sticker", "a pig with a snout"),
    "zebra": ("a cartoon zebra", "a zebra with black and white stripes"),
    "giraffe": ("a cartoon giraffe", "a yellow giraffe with a long neck and spots"),
    "chicken": (
        "a cartoon chicken",
        "a cartoon rooster with a red comb",
        "a hen with feathers",
    ),
    "duck": ("a cartoon duck", "a duck with a green head and yellow beak"),
    "cow": ("a cartoon cow", "a black and white cow"),
    "horse": ("a cartoon horse", "a brown horse"),
    "sheep": ("a cartoon sheep", "a fluffy white sheep"),
    "goat": ("a cartoon goat",),
    "rabbit": ("a cartoon rabbit", "a bunny with long ears"),
    "mouse": ("a cartoon mouse", "a small grey mouse"),
    "hamster": ("a cartoon hamster",),
    "elephant": ("a cartoon elephant", "a grey elephant with a trunk"),
    "lion": ("a cartoon lion", "a lion with a mane"),
    "tiger": ("a cartoon tiger", "an orange tiger with black stripes"),
    "bear": ("a cartoon bear", "a brown bear"),
    "panda": ("a cartoon panda", "a black and white panda"),
    "monkey": ("a cartoon monkey",),
    "fox": ("a cartoon fox", "an orange fox"),
    "wolf": ("a cartoon wolf",),
    "deer": ("a cartoon deer", "a deer with antlers"),
    "frog": ("a cartoon frog", "a green frog"),
    "turtle": ("a cartoon turtle", "a turtle with a shell"),
    "snake": ("a cartoon snake",),
    "fish": ("a cartoon fish",),
    "shark": ("a cartoon shark",),
    "whale": ("a cartoon whale",),
    "dolphin": ("a cartoon dolphin",),
    "owl": ("a cartoon owl",),
    "penguin": ("a cartoon penguin",),
    "parrot": ("a cartoon parrot",),
    "peacock": ("a cartoon peacock",),
    "swan": ("a cartoon swan",),
    "goose": ("a cartoon goose",),
    "turkey": ("a cartoon turkey",),
    "flamingo": ("a cartoon flamingo",),
    "ostrich": ("a cartoon ostrich",),
    "squirrel": ("a cartoon squirrel",),
    "raccoon": ("a cartoon raccoon",),
    "hedgehog": ("a cartoon hedgehog",),
    "koala": ("a cartoon koala",),
    "kangaroo": ("a cartoon kangaroo",),
    "hippo": ("a cartoon hippo",),
    "rhino": ("a cartoon rhino",),
    "crocodile": ("a cartoon crocodile",),
    "butterfly": ("a cartoon butterfly",),
    "bee": ("a cartoon bee",),
    "ladybug": ("a cartoon ladybug",),
    "spider": ("a cartoon spider",),
    "snail": ("a cartoon snail",),
    "crab": ("a cartoon crab",),
    "octopus": ("a cartoon octopus",),
    "bat": ("a cartoon bat",),
}

# Species groups for attribute questions.  Each attribute maps to the species
# that clearly exhibit it; ambiguous species are left out so the solver never
# clicks a coin-flip sticker.
PAWED = (
    "cat", "dog", "bear", "rabbit", "lion", "tiger", "fox", "wolf", "mouse",
    "hamster", "squirrel", "raccoon", "panda", "koala", "hedgehog",
)
HOOVED = (
    "pig", "cow", "horse", "zebra", "giraffe", "sheep", "goat", "deer",
    "elephant", "hippo", "rhino",
)
FEATHERED = (
    "chicken", "duck", "owl", "penguin", "parrot", "peacock", "swan", "goose",
    "turkey", "flamingo", "ostrich",
)
FLYING = ("owl", "parrot", "peacock", "swan", "goose", "butterfly", "bee", "bat")
WATERY = (
    "duck", "fish", "shark", "whale", "dolphin", "penguin", "turtle", "frog",
    "crocodile", "octopus", "crab", "flamingo", "swan",
)
STRIPED = ("zebra", "tiger", "cat", "bee")
SPOTTED = ("giraffe", "ladybug", "crab", "cat")
HORNED = ("cow", "goat", "sheep", "rhino", "giraffe", "deer", "snail")
ANTLERED = ("deer",)
LONG_NECKED = ("giraffe", "ostrich", "swan", "flamingo", "goose")
TRUNKED = ("elephant",)
TUSKED = ("elephant",)
FLIPPERED = ("penguin", "turtle", "dolphin", "whale")
FINNED = ("fish", "shark", "dolphin", "whale")
SHELLED = ("turtle", "snail", "crab", "hedgehog")
WINGED = tuple(dict.fromkeys(FEATHERED + FLYING))
WHISKERED = ("cat", "dog", "mouse", "rabbit", "lion", "tiger", "fox", "squirrel", "hamster")
TAILED = (
    "cat", "dog", "pig", "zebra", "giraffe", "cow", "horse", "sheep", "goat",
    "rabbit", "mouse", "hamster", "elephant", "lion", "tiger", "bear", "panda",
    "monkey", "fox", "wolf", "deer", "turtle", "snake", "fish", "owl", "parrot",
    "peacock", "squirrel", "raccoon", "kangaroo", "hippo", "rhino", "crocodile",
    "butterfly", "bat",
)
MAMMALS = (
    "cat", "dog", "pig", "zebra", "giraffe", "cow", "horse", "sheep", "goat",
    "rabbit", "mouse", "hamster", "elephant", "lion", "tiger", "bear", "panda",
    "monkey", "fox", "wolf", "deer", "squirrel", "raccoon", "hedgehog", "koala",
    "kangaroo", "hippo", "rhino", "bat", "dolphin", "whale",
)
BIRDS = FEATHERED
FARM = ("pig", "cow", "horse", "sheep", "goat", "chicken", "duck", "goose", "turkey")
PETS = ("cat", "dog", "rabbit", "hamster", "parrot", "turtle", "fish")
WILD = (
    "zebra", "giraffe", "elephant", "lion", "tiger", "bear", "panda", "monkey",
    "fox", "wolf", "deer", "kangaroo", "koala", "rhino", "hippo", "crocodile",
    "owl", "peacock", "flamingo", "ostrich", "squirrel", "hedgehog",
)
REPTILES = ("turtle", "snake", "crocodile")
INSECTS = ("butterfly", "bee", "ladybug", "spider", "snail")
BLACK_WHITE = ("zebra", "panda", "penguin", "cow", "skunk")
ORANGE = ("fox", "tiger", "giraffe", "cat", "squirrel", "crab")
PINK = ("pig", "flamingo")

ATTRIBUTE_SPECIES: dict[str, tuple[str, ...]] = {
    "paws": PAWED,
    "claws": PAWED,
    "hooves": HOOVED,
    "feathers": FEATHERED,
    "wings": WINGED,
    "flies": FLYING,
    "water": WATERY,
    "stripes": STRIPED,
    "spots": SPOTTED,
    "horns": HORNED,
    "antlers": ANTLERED,
    "long neck": LONG_NECKED,
    "neck": LONG_NECKED,
    "trunk": TRUNKED,
    "tusks": TUSKED,
    "flippers": FLIPPERED,
    "fins": FINNED,
    "shell": SHELLED,
    "whiskers": WHISKERED,
    "tail": TAILED,
    "mammal": MAMMALS,
    "bird": BIRDS,
    "farm": FARM,
    "pet": PETS,
    "wild": WILD,
    "reptile": REPTILES,
    "insect": INSECTS,
    "black and white": BLACK_WHITE,
    "orange": ORANGE,
    "pink": PINK,
}

# Normalises the attribute phrase found in the prompt to a key above.
_ATTR_SYNONYMS: dict[str, str] = {
    "paw": "paws",
    "paws": "paws",
    "claw": "claws",
    "claws": "claws",
    "hoof": "hooves",
    "hooves": "hooves",
    "feather": "feathers",
    "feathers": "feathers",
    "wing": "wings",
    "wings": "wings",
    "can fly": "flies",
    "fly": "flies",
    "flies": "flies",
    "lives in water": "water",
    "lives in the water": "water",
    "lives in the ocean": "water",
    "swims": "water",
    "striped": "stripes",
    "stripes": "stripes",
    "spotted": "spots",
    "spots": "spots",
    "horn": "horns",
    "horns": "horns",
    "antler": "antlers",
    "antlers": "antlers",
    "long neck": "long neck",
    "a long neck": "long neck",
    "trunk": "trunk",
    "a trunk": "trunk",
    "tusks": "tusks",
    "tusks": "tusks",
    "flippers": "flippers",
    "fins": "fins",
    "shell": "shell",
    "a shell": "shell",
    "whiskers": "whiskers",
    "tail": "tail",
    "a tail": "tail",
    "black and white": "black and white",
    "orange": "orange",
    "pink": "pink",
}

_ANIMAL_WITH_RE = re.compile(
    r"\banimal\s+(?:with|that\s+has|having|which\s+has|that\s+have)\s+(?:a\s+|an\s+|the\s+)?"
    r"([a-z][a-z \-]*?)(?:\s+and\s+|$|[.?!,])",
    re.IGNORECASE,
)
_CLICK_THE_RE = re.compile(r"\b(?:click|select)\s+(?:on\s+)?(?:the\s+|all\s+)?(.+?)(?:\s+sticker)?[.?!]?$", re.IGNORECASE)


def parse_prompt_targets(prompt: str) -> tuple[set[str], str]:
    """Resolve a prompt to the set of acceptable species.

    Returns ``(species_set, label)`` where label is the matched attribute or
    group.  An empty set means the prompt was not understood.
    """
    text = (prompt or "").strip().lower()
    if not text:
        return set(), ""
    m = _ANIMAL_WITH_RE.search(text)
    if m:
        phrase = re.sub(r"\s+", " ", m.group(1)).strip()
        if phrase in _ATTR_SYNONYMS:
            key = _ATTR_SYNONYMS[phrase]
            return set(ATTRIBUTE_SPECIES.get(key, ())), key
    # "Click the animal with paws" where the regex above missed trailing text
    for phrase, key in sorted(_ATTR_SYNONYMS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            if "animal" in text or "creature" in text or key in ATTRIBUTE_SPECIES:
                return set(ATTRIBUTE_SPECIES.get(key, ())), key
    # Direct species / group mentions ("click the bird", "click the farm animal")
    for name in SPECIES_PROMPTS:
        if re.search(rf"\b{name}s?\b", text):
            return {name}, name
    for group, key in (
        ("farm animal", "farm"),
        ("wild animal", "wild"),
        ("pet", "pet"),
        ("mammal", "mammal"),
        ("bird", "bird"),
        ("reptile", "reptile"),
        ("insect", "insect"),
    ):
        if group in text:
            return set(ATTRIBUTE_SPECIES[key]), key
    if "black and white" in text:
        return set(BLACK_WHITE), "black and white"
    return set(), ""


# ---------------------------------------------------------------------------
# Model state
# ---------------------------------------------------------------------------

_LOCK = threading.RLock()
_STATE: dict[str, Any] = {
    "species_emb": None,
    "species_names": None,
    "proto_embs": None,
    "proto_labels": None,
    "proto_files": None,
}


def _get_models():
    import torch

    from steamgen.solvers import icons

    with _LOCK:
        if _STATE["species_emb"] is not None:
            return _STATE
        model, preprocess, tokenizer, device = icons._get_clip()
        names = list(SPECIES_PROMPTS)
        texts: list[str] = []
        owner: list[int] = []
        for i, name in enumerate(names):
            for t in SPECIES_PROMPTS[name]:
                texts.append(t if t.endswith(".") else t + ".")
                owner.append(i)
        with torch.inference_mode():
            tf = torch.nn.functional.normalize(
                model.encode_text(tokenizer(texts).to(device)).float(), dim=-1
            )
        embs = []
        for i in range(len(names)):
            idx = [k for k, o in enumerate(owner) if o == i]
            embs.append(torch.nn.functional.normalize(tf[idx].mean(0), dim=-1))
        _STATE["species_emb"] = torch.stack(embs)
        _STATE["species_names"] = names
        _STATE["model"] = model
        _STATE["preprocess"] = preprocess
        _STATE["device"] = device
        _STATE["proto_embs"], _STATE["proto_labels"], _STATE["proto_files"] = (
            _load_prototypes(icons)
        )
        return _STATE


def _load_prototypes(icons):
    import torch

    if not PROTOTYPE_DIR.is_dir():
        return None, [], []
    files = sorted(PROTOTYPE_DIR.glob(f"*{PROTOTYPE_SUFFIX}"))
    patches, labels, used = [], [], []
    for path in files:
        species = path.stem.rsplit("_", 1)[0].lower()
        if species not in SPECIES_PROMPTS:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        patches.append(img)
        labels.append(species)
        used.append(path.name)
    if not patches:
        return None, [], []
    feats = icons._encode_patches(patches)
    return torch.nn.functional.normalize(feats.float(), dim=-1), labels, used


def _embed_patches(patches: list[np.ndarray], state):
    import torch

    from steamgen.solvers import icons

    feats = icons._encode_patches(patches)
    feats = torch.nn.functional.normalize(feats.float(), dim=-1)
    return feats


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - float(np.max(x)))
    return e / float(e.sum())


# ---------------------------------------------------------------------------
# Sticker proposals
# ---------------------------------------------------------------------------


def _sticker_proposals(crop: np.ndarray) -> list[dict[str, Any]]:
    from steamgen.solvers import icons

    raw = []
    for p in icons._sam_proposals(crop):
        x, y, bw, bh = p["bbox"]
        if p["area"] < MIN_AREA or bw < MIN_SIDE or bh < MIN_SIDE:
            continue
        edge, white = icons._sticker_boundary(crop, p)
        if edge < MIN_EDGE:
            continue
        raw.append({**p, "edge": float(edge), "white": float(white)})
    # Largest first; drop nested/duplicate proposals whose centre falls inside
    # an already accepted (larger) sticker.
    raw.sort(key=lambda p: -p["area"])
    kept: list[dict[str, Any]] = []
    for p in raw:
        x, y, bw, bh = p["bbox"]
        cx, cy = x + bw / 2.0, y + bh / 2.0
        if any(
            q["bbox"][0] - DEDUPE_PAD <= cx <= q["bbox"][0] + q["bbox"][2] + DEDUPE_PAD
            and q["bbox"][1] - DEDUPE_PAD <= cy <= q["bbox"][1] + q["bbox"][3] + DEDUPE_PAD
            for q in kept
        ):
            continue
        kept.append(p)
    return kept


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def analyze_animal_scene(
    canvas_bgr: np.ndarray, prompt: str = "", debug_path: str | Path | None = None
) -> dict[str, Any]:
    from steamgen.solvers import icons

    canvas = np.ascontiguousarray(canvas_bgr)
    crop = canvas[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]
    state = _get_models()
    model, preprocess, device = state["model"], state["preprocess"], state["device"]
    species_names = state["species_names"]
    proto_embs, proto_labels, proto_files = (
        state["proto_embs"],
        state["proto_labels"],
        state["proto_files"],
    )
    targets, target_label = parse_prompt_targets(prompt)

    props = _sticker_proposals(crop)
    result: dict[str, Any] = {
        "prompt": prompt,
        "target_label": target_label,
        "target_species": sorted(targets),
        "candidates": [],
        "points": [],
        "prototype_files": proto_files,
    }
    if not props:
        return result

    mask_patches, bbox_patches, meta = [], [], []
    for p in props:
        mp = icons._mask_patch(crop, p)
        bp = icons._bbox_patch(crop, p)
        if mp is None or bp is None or mp.size == 0 or bp.size == 0:
            continue
        mask_patches.append(mp)
        bbox_patches.append(bp)
        meta.append(p)
    if not meta:
        return result

    emb_m = _embed_patches(mask_patches, state)
    emb_b = _embed_patches(bbox_patches, state)
    emb = torch_normalize((emb_m + emb_b) / 2.0)

    sim_text = (100.0 * emb @ state["species_emb"].T).cpu().numpy()
    if proto_embs is not None:
        sim_proto = (emb @ proto_embs.T).cpu().numpy()
    else:
        sim_proto = None

    ann = canvas.copy() if debug_path else None
    for i, p in enumerate(meta):
        row = sim_text[i]
        order = np.argsort(-row)[:3]
        text_species = species_names[int(order[0])]
        text_scores = {species_names[int(j)]: float(row[j]) for j in order}
        text_probs = _softmax(row)
        text_prob = {sp: float(text_probs[species_names.index(sp)]) for sp in text_scores}
        proto_species, proto_sim = "", 0.0
        proto_ranked: list[tuple[str, float]] = []
        if sim_proto is not None:
            best_by_species: dict[str, float] = {}
            for j, label in enumerate(proto_labels):
                best_by_species[label] = max(best_by_species.get(label, 0.0), float(sim_proto[i, j]))
            proto_ranked = sorted(best_by_species.items(), key=lambda kv: -kv[1])
            proto_species, proto_sim = proto_ranked[0]
        if proto_ranked and proto_sim >= PROTO_CONFIDENT:
            species = proto_species
            source = "prototype"
            confidence = proto_sim
        else:
            species = text_species
            source = "text"
            confidence = text_prob.get(text_species, 0.0)
        matched = species in targets if targets else False
        click = icons._click_point(p)
        x, y, bw, bh = p["bbox"]
        cand = {
            "bbox": [int(x + ROI_LEFT), int(y + ROI_TOP), int(bw), int(bh)],
            "area": int(p["area"]),
            "edge": round(p["edge"], 1),
            "white": round(p["white"], 3),
            "click": [round(click[0], 1), round(click[1], 1)],
            "species": species,
            "source": source,
            "confidence": round(float(confidence), 3),
            "text_species": text_species,
            "text_top": {k: round(v, 3) for k, v in text_scores.items()},
            "text_probs": {k: round(v, 3) for k, v in text_prob.items()},
            "proto_species": proto_species,
            "proto_sim": round(proto_sim, 3),
            "proto_top": [(k, round(v, 3)) for k, v in proto_ranked[:3]],
            "matched": matched,
        }
        result["candidates"].append(cand)
        if ann is not None:
            color = (0, 200, 0) if matched else (0, 0, 220)
            cv2.rectangle(ann, (x + ROI_LEFT, y + ROI_TOP), (x + bw + ROI_LEFT, y + bh + ROI_TOP), color, 2)
            cv2.putText(
                ann,
                f"{species} {confidence:.2f}",
                (x + ROI_LEFT, max(20, y + ROI_TOP - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
            cv2.circle(ann, (int(click[0]), int(click[1])), 6, color, -1)

    if targets:
        chosen = [c for c in result["candidates"] if c["matched"]]
        chosen.sort(key=lambda c: -c["confidence"])
        result["points"] = [tuple(c["click"]) for c in chosen]
    if ann is not None:
        cv2.imwrite(str(debug_path), ann)
    return result


def torch_normalize(t):
    return t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def solve_animal_scene(canvas_bgr: np.ndarray, prompt: str = "") -> list[tuple[float, float]]:
    """Return canvas-space click points for the requested attribute."""
    analysis = analyze_animal_scene(canvas_bgr, prompt)
    return [tuple(p) for p in analysis["points"]]
