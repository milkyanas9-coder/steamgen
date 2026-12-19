"""Offline solver for hCaptcha's picture-piece drag board (``image_drag_drop``).

The board is a photograph with a rectangular region removed (or masked), and one
or more draggable pieces from that photograph sit somewhere on the board.  The
task is to drag a piece into the hole it was cut from.

Unlike ``steamgen.solvers.drag`` (the match-3 canvas), this family is solved by
*placement* rather than gameplay: find the hole, then drag the piece onto it.
We do not need the hCaptcha API response for that; the page gives us the board
bitmap and the piece bitmap, and the hole is visible in the board itself.

The solver is pure OpenCV/numpy and has no browser dependency, so it can be
tuned against saved captures and exercised by offline tests.

Scoring a candidate rectangle ``(x, y, w, h)`` combines three cues:

1. **Continuity** — the piece is an exact crop of the photograph.  Its outermost
   pixel ring must therefore look like the board pixels immediately outside the
   hole.  This is the strongest cue and the one that rejects wrong-but-flat
   regions (sky, walls).
2. **Flatness** — hCaptcha's hole is usually a flat mask, so the interior has
   far less gradient energy than real photograph.
3. **Boundary discontinuity** — the hole has a visible rectangular edge, so the
   gradient energy on its rim is higher than in its interior.

All three maps are computed for every position with integral images and
``matchTemplate`` on the four edge strips, so a full 480x330 scan takes a few
milliseconds instead of a Python loop per candidate.

Limitations
-----------
- One piece per call.  Steam's picture boards observed so far carry a single
  entity; several pieces would need a slot-assignment pass.
- The piece is assumed to be an opaque rectangular crop; four-channel images
  are flattened to BGR.
- The hole must be roughly the size of the piece.  Pass ``slot_size`` from the
  challenge's ``entities[].size`` whenever it is available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# A candidate below this blended score is not considered a plausible hole.
MIN_SCORE = 0.52
# The best candidate should beat the runner-up by at least this much.
MIN_MARGIN = 0.02
# Candidate rectangles are deduplicated within this fraction of the slot size.
NMS_FRACTION = 0.55
# Colour distance (per channel, 0-255) at which continuity decays by 1/e.
CONTINUITY_SIGMA = 22.0
# Blend weights for the three cues (sum to 1).
W_CONTINUITY = 0.58
W_FLATNESS = 0.22
W_EDGE = 0.20


@dataclass(frozen=True)
class SlotCandidate:
    """One candidate hole rectangle in board pixels."""

    box: tuple[int, int, int, int]
    score: float
    continuity: float
    flatness: float
    edge: float
    mad: float

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return (x + w / 2.0, y + h / 2.0)


@dataclass
class PieceDragPlan:
    """Where a piece should be dropped, in board-image pixels."""

    target_center: tuple[float, float]
    target_box: tuple[int, int, int, int]
    confidence: float
    board_size: tuple[int, int]
    candidates: list[SlotCandidate] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.confidence >= MIN_SCORE

    @property
    def target_fraction(self) -> tuple[float, float]:
        """Drop point as fractions of the board image (hCaptcha uses 0-100)."""
        w, h = self.board_size
        return (self.target_center[0] / w, self.target_center[1] / h)


def _as_bgr(image: np.ndarray, name: str) -> np.ndarray:
    if image is None or not isinstance(image, np.ndarray):
        raise TypeError(f"{name} must be a numpy array")
    img = image
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"{name} must be HxWx3 or HxW, got {image.shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def _window_mean(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Mean of every ``h x w`` window, indexed by its top-left corner."""
    ii = cv2.integral(img.astype(np.float64))
    sums = ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]
    return sums / float(w * h)


def _edge_mad(board: np.ndarray, piece: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean absolute colour difference between the piece rim and board context.

    Returns ``(mad, count)`` aligned to slot top-left corners.  ``count`` is the
    number of edges that were actually available for each position.
    """
    bh, bw = board.shape[:2]
    ph, pw = piece.shape[:2]
    out_h, out_w = bh - ph + 1, bw - pw + 1
    acc = np.zeros((out_h, out_w), np.float64)
    count = np.zeros((out_h, out_w), np.float64)

    b = board.astype(np.float32)
    p = piece.astype(np.float32)

    top = cv2.matchTemplate(b, p[0:1], cv2.TM_SQDIFF).astype(np.float64)
    bottom = cv2.matchTemplate(b, p[-1:], cv2.TM_SQDIFF).astype(np.float64)
    left = cv2.matchTemplate(b, p[:, 0:1], cv2.TM_SQDIFF).astype(np.float64)
    right = cv2.matchTemplate(b, p[:, -1:], cv2.TM_SQDIFF).astype(np.float64)

    # TM_SQDIFF sums over pixels *and* channels; convert each edge to mean
    # squared error per channel so different edge lengths weigh equally.
    top /= float(max(pw, 1) * 3)
    bottom /= float(max(pw, 1) * 3)
    left /= float(max(ph, 1) * 3)
    right /= float(max(ph, 1) * 3)

    # top[y, x] compares board[y-1, x:x+pw] with piece's first row.
    if out_h > 1:
        acc[1:, :] += top[: out_h - 1, :]
        count[1:, :] += 1
    # bottom[y, x] compares board[y+ph, x:x+pw] with piece's last row.
    if out_h > 1:
        acc[:-1, :] += bottom[ph:, :]
        count[:-1, :] += 1
    # left[y, x] compares board[y:y+ph, x-1] with piece's first column.
    if out_w > 1:
        acc[:, 1:] += left[:, : out_w - 1]
        count[:, 1:] += 1
    # right[y, x] compares board[y:y+ph, x+pw] with piece's last column.
    if out_w > 1:
        acc[:, :-1] += right[:, pw:]
        count[:, :-1] += 1

    safe = np.maximum(count, 1.0)
    # Mean squared error per channel -> per-pixel colour distance.
    mad = np.sqrt(acc / safe)
    return mad, count


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _score_slot(
    board: np.ndarray, piece: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(score, continuity, flatness, edge)`` maps for the piece size."""
    ph, pw = piece.shape[:2]
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    mad, _ = _edge_mad(board, piece)
    continuity = np.exp(-mad / CONTINUITY_SIGMA)

    out_h, out_w = mad.shape

    # Flatness: gradient energy over the slot interior, ignoring a 3 px border so
    # the hole's own rim does not count as "texture".
    inset = 3 if min(ph, pw) > 14 else 0
    wi, hi = pw - 2 * inset, ph - 2 * inset
    if wi >= 4 and hi >= 4:
        inner = _window_mean(grad, wi, hi)
        tex = inner[inset : inset + out_h, inset : inset + out_w]
    else:
        tex = _window_mean(grad, pw, ph)

    med = float(np.median(tex))
    q25, q75 = np.percentile(tex, [25, 75])
    spread = max(float(q75 - q25), 1e-3)
    flatness = _sigmoid(-1.35 * (tex - med) / spread)

    # Boundary discontinuity: mean gradient on the 2 px rim minus the interior.
    rim = 2
    if pw - 2 * rim >= 8 and ph - 2 * rim >= 8:
        outer = _window_mean(grad, pw, ph)
        inner2 = _window_mean(grad, pw - 2 * rim, ph - 2 * rim)
        inner2 = inner2[rim : rim + out_h, rim : rim + out_w]
        n_out = float(pw * ph)
        n_in = float((pw - 2 * rim) * (ph - 2 * rim))
        ring = (outer * n_out - inner2 * n_in) / (n_out - n_in)
        rmed = float(np.median(ring))
        rq25, rq75 = np.percentile(ring, [25, 75])
        rspread = max(float(rq75 - rq25), 1e-3)
        edge = _sigmoid(1.1 * (ring - rmed) / rspread)
    else:
        edge = np.full_like(continuity, 0.5)

    score = (
        W_CONTINUITY * continuity
        + W_FLATNESS * flatness
        + W_EDGE * edge
    )
    return score, continuity, flatness, edge


def _nms(
    score: np.ndarray,
    *,
    slot: tuple[int, int],
    limit: int = 5,
    pool: int = 400,
) -> list[tuple[int, int]]:
    """Return top-left corners of the best non-overlapping candidates."""
    flat = score.ravel()
    take = min(pool, flat.size)
    idx = np.argpartition(flat, -take)[-take:]
    idx = idx[np.argsort(flat[idx])[::-1]]
    pw, ph = slot
    min_dist = NMS_FRACTION * min(pw, ph)
    width = score.shape[1]
    kept: list[tuple[int, int]] = []
    for k in idx:
        y, x = divmod(int(k), width)
        if all(
            math.hypot(x + pw / 2 - kx - pw / 2, y + ph / 2 - ky - ph / 2)
            >= min_dist
            for ky, kx in kept
        ):
            kept.append((y, x))
            if len(kept) >= limit:
                break
    return kept


def _clamp_slot(
    board_size: tuple[int, int], slot: tuple[int, int]
) -> tuple[int, int] | None:
    bw, bh = board_size
    sw, sh = int(round(slot[0])), int(round(slot[1]))
    sw = max(8, min(sw, bw - 2))
    sh = max(8, min(sh, bh - 2))
    if sw >= bw or sh >= bh:
        return None
    return sw, sh


def solve_piece_drag(
    board_bgr: np.ndarray,
    piece_bgr: np.ndarray,
    *,
    slot_size: tuple[float, float] | None = None,
    scale_steps: tuple[float, ...] = (1.0,),
    keep: int = 5,
) -> PieceDragPlan:
    """Locate the hole that ``piece_bgr`` was cut from.

    Parameters
    ----------
    board_bgr:
        The challenge board image (the photograph with the hole).
    piece_bgr:
        The draggable piece image.
    slot_size:
        Expected hole size in board pixels — usually ``tasklist[].entities[].size``
        from the challenge JSON.  When omitted the piece's own pixel size is used,
        which is only correct when the piece bitmap is already in board space.
    scale_steps:
        Multipliers applied to ``slot_size`` when the exact render scale is
        uncertain.  The best-scoring scale wins.
    keep:
        Number of candidate holes to return for diagnostics.

    Returns
    -------
    PieceDragPlan
        ``target_center`` is the drop point in board pixels; ``target_fraction``
        converts it to the 0-1 board fractions hCaptcha uses.
    """
    board = _as_bgr(board_bgr, "board_bgr")
    piece = _as_bgr(piece_bgr, "piece_bgr")
    bh, bw = board.shape[:2]
    if bh < 24 or bw < 24:
        raise ValueError(f"board too small: {bw}x{bh}")
    if piece.shape[0] < 8 or piece.shape[1] < 8:
        raise ValueError(f"piece too small: {piece.shape[1]}x{piece.shape[0]}")

    base = slot_size or (float(piece.shape[1]), float(piece.shape[0]))
    if not all(math.isfinite(v) and v > 0 for v in base):
        raise ValueError(f"invalid slot_size: {slot_size!r}")

    best: (
        tuple[
            float,
            tuple[int, int],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
        | None
    ) = None
    for step in scale_steps:
        slot = _clamp_slot((bw, bh), (base[0] * step, base[1] * step))
        if slot is None:
            continue
        sw, sh = slot
        resized = piece
        if (piece.shape[1], piece.shape[0]) != (sw, sh):
            area = sw * sh
            interp = cv2.INTER_AREA if area < piece.shape[0] * piece.shape[1] else cv2.INTER_LINEAR
            resized = cv2.resize(piece, (sw, sh), interpolation=interp)

        score, continuity, flatness, edge = _score_slot(board, resized)
        mad, _ = _edge_mad(board, resized)
        corners = _nms(score, slot=slot, limit=max(keep, 1))
        if not corners:
            continue
        y, x = corners[0]
        top_score = float(score[y, x])
        if best is None or top_score > best[0]:
            best = (top_score, slot, score, continuity, flatness, edge, mad)

    if best is None:
        return PieceDragPlan(
            target_center=(bw / 2.0, bh / 2.0),
            target_box=(0, 0, 0, 0),
            confidence=0.0,
            board_size=(bw, bh),
        )

    _, slot, score, continuity, flatness, edge, mad = best
    candidates: list[SlotCandidate] = []
    for y, x in _nms(score, slot=slot, limit=keep):
        candidates.append(
            SlotCandidate(
                box=(int(x), int(y), int(slot[0]), int(slot[1])),
                score=float(score[y, x]),
                continuity=float(continuity[y, x]),
                flatness=float(flatness[y, x]),
                edge=float(edge[y, x]),
                mad=float(mad[y, x]),
            )
        )

    top = candidates[0]
    second = candidates[1].score if len(candidates) > 1 else 0.0
    margin = top.score - second
    confidence = top.score * (0.55 + 0.45 * min(1.0, margin / 0.12))
    if margin < MIN_MARGIN:
        confidence *= 0.75

    return PieceDragPlan(
        target_center=top.center,
        target_box=top.box,
        confidence=float(confidence),
        board_size=(bw, bh),
        candidates=candidates,
    )
