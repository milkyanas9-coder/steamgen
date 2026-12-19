"""Offline solver for hCaptcha's hexagonal jigsaw drag board.

This is the "Drag the matching puzzle piece into the gap to fix the image"
family seen on Steam: a cartoon picture with one hexagonal hole, plus two
hexagonal pieces in a left-hand tray (each with a "+ Move" pill above it).
Exactly one piece was cut from the hole; the other is a decoy.

The board is painted on the challenge canvas (1000x940 backing store, 500x470
CSS px).  There are no DOM images to read, so everything is derived from
pixels:

- the hole is the only closed, high-solidity polygon in the picture region
  whose interior is markedly darker than the ring around it;
- the pieces are the closed square-ish contours in the tray after the two
  "+ Move" pills are painted out;
- the correct piece is chosen by **seam continuity**: the colours just inside
  the piece rim must continue the picture just outside the hole.  Piece and
  hole are normalised by angle, the piece is tried at a range of rotations,
  and the comparison uses the median + mean per-channel difference.

The returned start/target are in the input image's pixel space.  Callers scale
them back to CSS pixels (divide by ``plan.scale`` when the input is 2x).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# Expected reference size: the board is 500x470 CSS px, 2x backing store.
REF_W = 500.0
REF_H = 470.0

# Fraction of the board occupied by the prompt bar (top) and piece tray (left).
PROMPT_H = 0.245
TRAY_W = 0.285

# Angle range, in image coordinates, hidden by the "+ Move" pill above a piece.
PILL_ANGLE = (245, 295)
# Rotation sweep for matching.  Tray pieces are drawn at arbitrary angles (a
# live heart-shaped board needed ~20 degrees, an older hexagon board -35), so
# the sweep has to cover the full circle.  Only the piece *choice* comes from
# these scores; the drag itself is a centroid-to-centroid move, so the angle
# never has to be applied.
ROTATIONS = tuple(range(-180, 180, 5))
# Minimum confidence to act on a plan.
MIN_CONFIDENCE = 0.55
# Per-channel brightness below which a sample is considered outline/black.
DARK_SAMPLE = 55


@dataclass
class JigsawPiece:
    mask: np.ndarray
    center: tuple[float, float]
    box: tuple[int, int, int, int]
    score: float = math.inf
    median: float = math.inf
    mean: float = math.inf
    rotation: float = 0.0
    samples: int = 0


@dataclass
class JigsawPlan:
    gap_center: tuple[float, float]
    gap_box: tuple[int, int, int, int]
    pieces: list[JigsawPiece] = field(default_factory=list)
    best_index: int = -1
    confidence: float = 0.0
    scale: float = 1.0

    @property
    def ok(self) -> bool:
        return self.best_index >= 0 and self.confidence >= MIN_CONFIDENCE

    @property
    def start(self) -> tuple[float, float] | None:
        if not self.ok:
            return None
        return self.pieces[self.best_index].center


def _scale_of(image: np.ndarray) -> float:
    return max(0.5, image.shape[1] / REF_W)


def _odd(k: float, minimum: int = 3) -> int:
    v = max(minimum, int(round(k)))
    return v if v % 2 == 1 else v + 1


def _contours(image: np.ndarray) -> list[np.ndarray]:
    s = _scale_of(image)
    gray = cv2.GaussianBlur(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (_odd(3 * s), _odd(3 * s)), 0
    )
    edges = cv2.Canny(gray, 50, 140)
    edges = cv2.dilate(edges, np.ones((_odd(3 * s), _odd(3 * s)), np.uint8))
    found, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return found


def _area(c: np.ndarray) -> float:
    return float(cv2.contourArea(c))


def _solidity(c: np.ndarray) -> float:
    hull = cv2.contourArea(cv2.convexHull(c))
    return _area(c) / hull if hull > 0 else 0.0


def _pills(
    contours: list[np.ndarray], size: tuple[int, int], s: float
) -> list[tuple[int, int, int, int]]:
    h, w = size
    out = []
    for c in contours:
        a = _area(c)
        x, y, bw, bh = cv2.boundingRect(c)
        if not (700 * s * s <= a <= 2200 * s * s):
            continue
        if not (2.4 <= bw / max(bh, 1) <= 5.0):
            continue
        if not (45 * s <= bw <= 110 * s and 12 * s <= bh <= 34 * s):
            continue
        if x >= TRAY_W * w or y <= PROMPT_H * h:
            continue
        out.append((x, y, bw, bh))
    return out


def _gap(
    image: np.ndarray, contours: list[np.ndarray], s: float
) -> np.ndarray | None:
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    best = None
    best_score = -1.0
    for c in contours:
        a = _area(c)
        x, y, bw, bh = cv2.boundingRect(c)
        if not (2500 * s * s <= a <= 9000 * s * s):
            continue
        if not (50 * s <= bw <= 130 * s and 40 * s <= bh <= 120 * s):
            continue
        if not (0.55 <= bw / max(bh, 1) <= 1.75):
            continue
        if x <= TRAY_W * w or y <= PROMPT_H * h:
            continue
        # A neighbouring character's arm can clip the hole outline, so the
        # convexity floor has to stay well below the clean-board 0.9 mark.
        if _solidity(c) < 0.70:
            continue
        ap = cv2.approxPolyDP(c, 0.025 * cv2.arcLength(c, True), True)
        # Hexagon/rounded holes simplify to 4-9 vertices, but a star/flower
        # shaped piece keeps every lobe, so the cap has to sit higher.  The
        # dark-interior contrast below is the real guard against characters.
        if not (4 <= len(ap) <= 16):
            continue

        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [c], -1, 255, -1)
        mask = cv2.erode(mask, np.ones((_odd(2 * s), _odd(2 * s)), np.uint8))
        if mask.sum() == 0:
            continue
        inside = float(gray[mask > 0].mean())
        ring = cv2.dilate(mask, np.ones((_odd(9 * s), _odd(9 * s)), np.uint8))
        ring = cv2.bitwise_and(ring, cv2.bitwise_not(mask))
        outside = float(gray[ring > 0].mean()) if ring.sum() else inside
        contrast = outside - inside
        if inside > 150 or contrast < 12:
            continue
        score = contrast + 0.01 * a
        if score > best_score:
            best_score = score
            best = c
    return best


def _pieces(
    image: np.ndarray,
    contours: list[np.ndarray],
    pills: list[tuple[int, int, int, int]],
    s: float,
) -> list[JigsawPiece]:
    h, w = image.shape[:2]
    tray = image[int(PROMPT_H * h) :, : int(TRAY_W * w)]
    bg = np.median(tray.reshape(-1, 3), axis=0).astype(np.uint8) if tray.size else np.array([232, 228, 228], np.uint8)

    clean = image.copy()
    for x, y, bw, bh in pills:
        pad = int(round(3 * s))
        cv2.rectangle(
            clean, (x - pad, y - pad), (x + bw + pad, y + bh + pad), bg.tolist(), -1
        )

    gray = cv2.GaussianBlur(
        cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), (_odd(3 * s), _odd(3 * s)), 0
    )
    edges = cv2.Canny(gray, 50, 140)
    edges = cv2.dilate(edges, np.ones((_odd(3 * s), _odd(3 * s)), np.uint8))
    found, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    raw: list[tuple[float, np.ndarray, tuple[int, int, int, int], tuple[float, float]]] = []
    for c in found:
        a = _area(c)
        x, y, bw, bh = cv2.boundingRect(c)
        if not (2000 * s * s <= a <= 9000 * s * s):
            continue
        if not (45 * s <= bw <= 120 * s and 45 * s <= bh <= 120 * s):
            continue
        if not (0.55 <= bw / max(bh, 1) <= 1.8):
            continue
        if x >= TRAY_W * w or y <= PROMPT_H * h:
            continue
        if _solidity(c) < 0.55:
            continue
        # Reject contours that mostly overlap a pill rectangle.
        over = False
        for px, py, pw, ph in pills:
            ix = max(0, min(x + bw, px + pw) - max(x, px))
            iy = max(0, min(y + bh, py + ph) - max(y, py))
            if ix * iy > 0.5 * bw * bh:
                over = True
                break
        if over:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [c], -1, 255, -1)
        m = cv2.moments(mask)
        if m["m00"] <= 0:
            continue
        center = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        raw.append((a, mask, (x, y, bw, bh), center))

    # Nested/duplicate contours: keep the largest per cluster.
    raw.sort(key=lambda r: r[0], reverse=True)
    kept: list[tuple[float, np.ndarray, tuple[int, int, int, int], tuple[float, float]]] = []
    for item in raw:
        if all(
            math.dist(item[3], other[3]) >= 25 * s for other in kept
        ):
            kept.append(item)
    kept.sort(key=lambda r: r[3][1])
    return [
        JigsawPiece(mask=mask, center=center, box=box)
        for _, mask, box, center in kept
    ]


def _polar_profile(
    image: np.ndarray,
    mask: np.ndarray,
    center: tuple[float, float],
    *,
    rmax: float,
    inset: float,
    nang: int = 720,
) -> tuple[np.ndarray, np.ndarray]:
    profile = np.zeros((nang, 3), np.float32)
    radii = np.zeros(nang, np.float32)
    cx, cy = center
    h, w = mask.shape[:2]
    for i in range(nang):
        th = 2 * math.pi * i / nang
        vx, vy = math.cos(th), math.sin(th)
        r = rmax
        while r > 2:
            px = int(round(cx + vx * r))
            py = int(round(cy + vy * r))
            if 0 <= px < w and 0 <= py < h and mask[py, px]:
                break
            r -= 0.5
        radii[i] = r
        sample_r = max(1.0, r + inset)
        profile[i] = cv2.getRectSubPix(
            image, (1, 1), (float(cx + vx * sample_r), float(cy + vy * sample_r))
        )[0, 0]
    return profile, radii


def _match(
    gap_img: np.ndarray,
    gap_mask: np.ndarray,
    gap_center: tuple[float, float],
    piece: JigsawPiece,
    s: float,
) -> tuple[float, float, float, float, int]:
    """Return (score, median, mean, rotation, samples) for one piece."""
    max_r = max(
        math.hypot(*(np.subtract(gap_mask.shape[::-1], gap_center))),
        math.hypot(*(np.subtract(piece.mask.shape[::-1], piece.center))),
    )
    rmax = min(90.0 * s, max_r)
    # Sample the ring just *outside* the hole and the piece just *inside* its
    # rim.  The piece contour follows the drawn outline, so 3px would still be
    # contaminated by it; 5px lands in clean picture on every board tested.
    gap_prof, _ = _polar_profile(
        gap_img, gap_mask, gap_center, rmax=rmax, inset=4.0 * s
    )
    piece_prof, _ = _polar_profile(
        gap_img, piece.mask, piece.center, rmax=rmax, inset=-5.0 * s
    )

    nang = gap_prof.shape[0]
    a0, a1 = PILL_ANGLE
    best: tuple[float, float, float, float, int] | None = None
    for deg in ROTATIONS:
        shift = int(round(deg / 360.0 * nang))
        diffs: list[float] = []
        for i in range(0, nang, 4):
            ang = i * 360.0 / nang
            if a0 <= ang <= a1:
                continue
            j = (i + shift) % nang
            a, b = piece_prof[i], gap_prof[j]
            if max(a) < DARK_SAMPLE or max(b) < DARK_SAMPLE:
                continue
            diffs.append(float(np.abs(a - b).mean()))
        if len(diffs) < 50:
            continue
        med = float(np.median(diffs))
        mean = float(np.mean(diffs))
        score = 0.5 * med + 0.5 * mean
        if best is None or score < best[0]:
            best = (score, med, mean, float(deg), len(diffs))
    if best is None:
        return (math.inf, math.inf, math.inf, 0.0, 0)
    return best


def solve_jigsaw(canvas_bgr: np.ndarray) -> JigsawPlan | None:
    """Find the hole and choose the piece to drag into it.

    ``canvas_bgr`` must be the whole challenge canvas (500x470 CSS or its
    1000x940 backing store).  Returns ``None`` when the layout is not the
    hexagonal jigsaw family.
    """
    if canvas_bgr is None or not isinstance(canvas_bgr, np.ndarray):
        raise TypeError("canvas_bgr must be a numpy array")
    image = canvas_bgr
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected BGR image, got {canvas_bgr.shape}")

    s = _scale_of(image)
    contours = _contours(image)
    gap = _gap(image, contours, s)
    if gap is None:
        return None
    pills = _pills(contours, image.shape[:2], s)
    pieces = _pieces(image, contours, pills, s)
    if not pieces:
        return None

    gap_mask = np.zeros(image.shape[:2], np.uint8)
    cv2.drawContours(gap_mask, [gap], -1, 255, -1)
    gap_mask = cv2.erode(gap_mask, np.ones((_odd(2 * s), _odd(2 * s)), np.uint8))
    m = cv2.moments(gap_mask)
    gap_center = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    gap_box = tuple(int(v) for v in cv2.boundingRect(gap))

    for piece in pieces:
        score, med, mean, rot, n = _match(image, gap_mask, gap_center, piece, s)
        piece.score, piece.median, piece.mean = score, med, mean
        piece.rotation, piece.samples = rot, n

    order = sorted(range(len(pieces)), key=lambda i: pieces[i].score)
    best = order[0]
    if len(order) > 1:
        second = order[1]
        a, b = pieces[best].score, pieces[second].score
        margin = (b - a) / max(b, 1e-6)
        confidence = max(0.0, min(1.0, 3.5 * margin))
        if not math.isfinite(a):
            confidence = 0.0
    else:
        confidence = 0.62 if pieces[best].score < 34 else 0.35

    return JigsawPlan(
        gap_center=(float(gap_center[0]), float(gap_center[1])),
        gap_box=gap_box,
        pieces=pieces,
        best_index=best,
        confidence=float(confidence),
        scale=float(s),
    )
