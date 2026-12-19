"""Prompt canonicalization and hCaptcha question parsing."""

from __future__ import annotations

import re
from functools import lru_cache

# Folder names (or prompt words) that should share one semantic class.
ALIASES: dict[str, str] = {
    "motorbus": "bus",
    "motorbuses": "bus",
    "busses": "bus",
    "buses": "bus",
    "motorbike": "motorcycle",
    "motorbikes": "motorcycle",
    "motor cycle": "motorcycle",
    "motor cycles": "motorcycle",
    "aeroplane": "airplane",
    "aeroplanes": "airplane",
    "air planes": "airplane",
    "air plane": "airplane",
    "sea plane": "seaplane",
    "sea planes": "seaplane",
    "bike": "bicycle",
    "bikes": "bicycle",
    "pushbike": "bicycle",
    "push bike": "bicycle",
    "electricscooter": "electric scooter",
    "electric scooter": "electric scooter",
    "tvmonitor": "tv monitor",
    "kitchenknife": "kitchen knife",
    "animalstatue": "animal statue",
}

ARTICLES = ("a", "an", "the")
TRAILING_NOISE = re.compile(
    r"\s*(?:in|on)\s+(?:the|this)\s+(?:image|picture|photo|grid|challenge)\s*$",
    re.IGNORECASE,
)

# Templates used for CLIP text embeddings. Keep the hCaptcha-like wording first so
# the same text representation is used for zero-shot scoring and probe training.
TEMPLATES = (
    "an image containing {phrase}",
    "a photo of {phrase}",
    "a close-up photo of {phrase}",
    "a cropped photo of {phrase}",
    "a picture of {phrase}",
)


def _with_article(phrase: str) -> str:
    if phrase[:1].lower() in "aeiou":
        return f"an {phrase}"
    return f"a {phrase}"


def canonical_label(raw: str) -> str:
    """Normalize a dataset folder / prompt target into one lowercase phrase."""
    s = str(raw).strip().lower().replace("_", " ").replace("-", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(?:a|an|the)\s+", "", s)
    s = ALIASES.get(s, s)
    return s


def text_for_label(label: str, template: str | None = None) -> str:
    label = canonical_label(label)
    if template is None:
        template = TEMPLATES[0]
    return template.format(phrase=_with_article(label))


def template_texts(label: str) -> list[str]:
    label = canonical_label(label)
    return [text_for_label(label, t) for t in TEMPLATES]


def parse_target(prompt: str) -> str:
    """Best-effort extraction of the object phrase from an hCaptcha prompt.

    Returns a canonical-ish phrase; if no pattern matches, the cleaned prompt is
    returned so that zero-shot CLIP still gets a meaningful sentence.
    """
    if not prompt:
        return ""
    p = re.sub(r"\s+", " ", prompt.strip())
    p = TRAILING_NOISE.sub("", p)

    patterns = (
        r"containing\s+(?:(?:a|an|the)\s+)?(.+?)\s*[.?!]*$",
        r"with\s+(?:(?:a|an|the)\s+)?(.+?)\s*[.?!]*$",
        r"(?:click|select|choose|find|tap)\s+(?:on\s+)?(?:all\s+)?(?:the\s+)?(?:images?\s+)?(?:of\s+|with\s+)?(?:(?:a|an|the)\s+)?(.+?)\s*[.?!]*$",
        r"related to\s+(.+?)\s*[.?!]*$",
    )
    for pat in patterns:
        m = re.search(pat, p, re.IGNORECASE)
        if m:
            cand = m.group(1).strip()
            cand = re.sub(r"^(?:a|an|the)\s+", "", cand, flags=re.IGNORECASE)
            cand = re.sub(r"\s+(?:below|above|shown|in the image)$", "", cand, flags=re.IGNORECASE)
            if cand:
                return canonical_label(cand)
    return canonical_label(p)


@lru_cache(maxsize=4096)
def match_known_label(prompt: str, known: tuple[str, ...]) -> str | None:
    """Map a prompt to a known training class, tolerating plurals/synonyms."""
    target = parse_target(prompt)
    known_set = set(known)
    if not target:
        return None
    if target in known_set:
        return target
    # whole-word containment, longest labels first (e.g. "animal statue")
    for label in sorted(known_set, key=len, reverse=True):
        if re.search(rf"\b{re.escape(label)}\b", target):
            return label
    # naive singularization
    if target.endswith("es") and target[:-2] in known_set:
        return target[:-2]
    if target.endswith("s") and target[:-1] in known_set:
        return target[:-1]
    return None


def is_negative_prompt(prompt: str) -> bool:
    p = prompt.lower()
    return any(k in p for k in ("not ", "avoid ", "except ", "without "))


if __name__ == "__main__":
    tests = [
        "Please click each image containing a truck.",
        "Please click each image containing an airplane",
        "Select all images with a boat",
        "Click on the animal statue in the image",
        "Select the item related to sports and games",
        "Please click on the motorcycle.",
    ]
    for t in tests:
        print(t, "->", parse_target(t))
