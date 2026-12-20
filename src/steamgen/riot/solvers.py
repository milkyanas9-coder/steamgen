"""Lazy bridges from the Riot runner to the hCaptcha solvers.

The solvers pull in torch/CLIP/SAM on import, and the size-grid solver is a
separate, concurrently developed module.  Everything is therefore imported
inside the analysis functions so a missing or broken solver only disables that
family instead of breaking the runner (or its tests).
"""

from __future__ import annotations

import base64
import inspect
from pathlib import Path
from typing import Any, Callable

from steamgen.riot.board import (
    FAMILY_ANIMAL,
    FAMILY_ELECTRICITY,
    FAMILY_IDENTIFY_GRID,
    FAMILY_ODD_ROW,
    FAMILY_SHAPE_DRAG,
    FAMILY_SIZE_GRID,
    FAMILY_TOWERS,
    TASK_COUNT,
    extract_grid_urls,
)

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


class SolverUnavailable(RuntimeError):
    """Raised when a family's solver cannot be imported or produced no board."""


def _accepts(fn: Callable, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _import_size_grid():
    try:
        from steamgen.solvers.size_grid import (  # noqa: PLC0415
            analyze_size_grid,
            solve_size_grid,
        )
    except Exception as exc:  # noqa: BLE001 - any import failure disables the family
        raise SolverUnavailable(f"size_grid solver unavailable: {exc!r}") from exc
    return analyze_size_grid, solve_size_grid


def _import_identify_grid():
    try:
        from steamgen.solvers.identify_grid import (  # noqa: PLC0415
            analyze_identify_grid,
        )
    except Exception as exc:  # noqa: BLE001
        raise SolverUnavailable(f"identify_grid solver unavailable: {exc!r}") from exc
    return analyze_identify_grid


def _import_animal():
    try:
        from steamgen.solvers.animal_scene import (  # noqa: PLC0415
            analyze_animal_scene,
            solve_animal_scene,
        )
    except Exception as exc:  # noqa: BLE001
        raise SolverUnavailable(f"animal_scene solver unavailable: {exc!r}") from exc
    return analyze_animal_scene, solve_animal_scene


def _import_shape_drag():
    try:
        from steamgen.solvers.shape_drag import (  # noqa: PLC0415
            analyze_shape_drag,
        )
    except Exception as exc:  # noqa: BLE001 - any import failure disables the family
        raise SolverUnavailable(f"shape_drag solver unavailable: {exc!r}") from exc
    return analyze_shape_drag


def _import_odd_row():
    try:
        from steamgen.solvers.odd_row import (  # noqa: PLC0415
            analyze_odd_row,
        )
    except Exception as exc:  # noqa: BLE001 - any import failure disables the family
        raise SolverUnavailable(f"odd_row solver unavailable: {exc!r}") from exc
    return analyze_odd_row


def _import_electricity():
    try:
        from steamgen.solvers.icons import (  # noqa: PLC0415
            analyze_icons,
        )
    except Exception as exc:  # noqa: BLE001 - any import failure disables the family
        raise SolverUnavailable(f"electricity solver unavailable: {exc!r}") from exc
    return analyze_icons


def _import_towers():
    try:
        from steamgen.solvers.towers import (  # noqa: PLC0415
            analyze_towers,
        )
    except Exception as exc:  # noqa: BLE001 - any import failure disables the family
        raise SolverUnavailable(f"towers solver unavailable: {exc!r}") from exc
    return analyze_towers


# ---------------------------------------------------------------------------
# Media fetching
# ---------------------------------------------------------------------------


def fetch_bgr(url: str, timeout: float = 15.0):
    """Download (or decode) one image into a BGR numpy array, ``None`` on error."""
    if not url:
        return None
    import cv2  # noqa: PLC0415
    import httpx  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    try:
        if url.startswith("data:"):
            if "," not in url:
                return None
            raw = base64.b64decode(url.split(",", 1)[1])
        else:
            response = httpx.get(
                url,
                timeout=timeout,
                follow_redirects=True,
                headers={"user-agent": USER_AGENT},
            )
            if response.status_code != 200 or not response.content:
                return None
            raw = response.content
    except Exception:  # noqa: BLE001
        return None
    if not raw:
        return None
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def decode_data_uri(data_url: str | None):
    """Decode a ``data:image/...;base64,...`` payload into a BGR array."""
    if not data_url or "," not in data_url:
        return None
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Family analysers
# ---------------------------------------------------------------------------


def analyze_grid_board(board: dict, out_dir: str | Path | None = None) -> dict:
    """Extract the 9 tiles + reference, run the size-grid solver.

    Returns ``{family, selected, detail, urls}`` with 0-based tile indices in
    solver (confidence) order.  Raises :class:`SolverUnavailable` when the
    media or the solver is missing.
    """
    board = board or {}
    prompt = str(board.get("prompt") or "")
    # Resolve the solver first so a missing module fails before any downloads.
    analyze_size_grid, solve_size_grid = _import_size_grid()

    urls = extract_grid_urls(board)
    if not urls["complete"]:
        raise SolverUnavailable(
            "size_grid board: could not extract the reference and 9 tile images"
        )

    reference = fetch_bgr(urls["reference"])
    tiles = [fetch_bgr(url) for url in urls["tiles"]]
    if reference is None or any(tile is None for tile in tiles):
        missing = [i for i, tile in enumerate(tiles) if tile is None]
        raise SolverUnavailable(
            f"size_grid board: image download failed (reference={reference is None}, "
            f"tiles={missing})"
        )

    debug_path = str(Path(out_dir) / "grid_debug.png") if out_dir else None

    detail: Any = {}
    try:
        if debug_path and _accepts(analyze_size_grid, "debug_path"):
            detail = analyze_size_grid(reference, tiles, prompt, debug_path=debug_path)
        else:
            detail = analyze_size_grid(reference, tiles, prompt)
    except Exception as exc:  # noqa: BLE001 - solver crash disables the family
        raise SolverUnavailable(f"size_grid analyze failed: {exc!r}") from exc

    selected = detail.get("selected") if isinstance(detail, dict) else None
    if selected is None:
        try:
            selected = solve_size_grid(reference, tiles, prompt)
        except Exception as exc:  # noqa: BLE001
            raise SolverUnavailable(f"size_grid solve failed: {exc!r}") from exc

    ordered: list[int] = []
    seen: set[int] = set()
    for raw in selected or ():
        try:
            index = int(raw)
        except (TypeError, ValueError):
            continue
        if 0 <= index < TASK_COUNT and index not in seen:
            seen.add(index)
            ordered.append(index)

    return {
        "family": FAMILY_SIZE_GRID,
        "selected": ordered,
        "detail": detail if isinstance(detail, dict) else {"result": detail},
        "urls": {"reference": urls["reference"], "tiles": urls["tiles"]},
    }


def analyze_identify_board(
    board: dict, out_dir: str | Path | None = None
) -> dict:
    """Extract the 9 tiles + example image, run the identify-grid solver.

    Returns ``{family, selected, detail, urls}`` with 0-based tile indices in
    ascending order.  Raises :class:`SolverUnavailable` when the media or the
    solver is missing.
    """
    board = board or {}
    analyze_identify_grid = _import_identify_grid()

    urls = extract_grid_urls(board)
    if not urls["complete"]:
        raise SolverUnavailable(
            "identify_grid board: could not extract the example and 9 tile images"
        )

    reference = fetch_bgr(urls["reference"])
    tiles = [fetch_bgr(url) for url in urls["tiles"]]
    if reference is None or any(tile is None for tile in tiles):
        missing = [i for i, tile in enumerate(tiles) if tile is None]
        raise SolverUnavailable(
            "identify_grid board: image download failed "
            f"(reference={reference is None}, tiles={missing})"
        )

    try:
        detail = analyze_identify_grid(reference, tiles)
    except Exception as exc:  # noqa: BLE001 - solver crash disables the family
        raise SolverUnavailable(f"identify_grid analyze failed: {exc!r}") from exc

    selected = detail.get("selected") if isinstance(detail, dict) else None
    ordered: list[int] = []
    seen: set[int] = set()
    for raw in selected or ():
        try:
            index = int(raw)
        except (TypeError, ValueError):
            continue
        if 0 <= index < TASK_COUNT and index not in seen:
            seen.add(index)
            ordered.append(index)

    return {
        "family": FAMILY_IDENTIFY_GRID,
        "selected": ordered,
        "detail": detail if isinstance(detail, dict) else {"result": detail},
        "urls": {"reference": urls["reference"], "tiles": urls["tiles"]},
    }


def analyze_animal_board(board: dict, out_dir: str | Path | None = None) -> dict:
    """Snapshot the challenge canvas, run the animal-scene solver.

    Returns ``{family, points, detail}`` with canvas-backing (1000x940) points.
    """
    board = board or {}
    prompt = str(board.get("prompt") or "")
    canvas = board.get("canvas") or {}
    analyze_animal_scene, solve_animal_scene = _import_animal()
    image = decode_data_uri(canvas.get("png"))
    if image is None:
        raise SolverUnavailable("animal_scene board: canvas snapshot missing")

    debug_path = str(Path(out_dir) / "animal_debug.png") if out_dir else None

    try:
        if debug_path and _accepts(analyze_animal_scene, "debug_path"):
            detail = analyze_animal_scene(image, prompt, debug_path=debug_path)
        else:
            detail = analyze_animal_scene(image, prompt)
    except Exception as exc:  # noqa: BLE001
        raise SolverUnavailable(f"animal_scene analyze failed: {exc!r}") from exc

    points = detail.get("points") if isinstance(detail, dict) else None
    if points is None:
        try:
            points = solve_animal_scene(image, prompt)
        except Exception as exc:  # noqa: BLE001
            raise SolverUnavailable(f"animal_scene solve failed: {exc!r}") from exc

    normalised: list[list[float]] = []
    for point in points or ():
        try:
            normalised.append([float(point[0]), float(point[1])])
        except (TypeError, IndexError, ValueError):
            continue

    return {
        "family": FAMILY_ANIMAL,
        "points": normalised,
        "detail": detail if isinstance(detail, dict) else {"result": detail},
    }


def analyze_shape_drag_board(board: dict, out_dir: str | Path | None = None) -> dict:
    """Snapshot the challenge canvas, run the shape-drag puzzle solver.

    Returns ``{family, drag: {from, to}, detail}`` with canvas-backing points.
    """
    board = board or {}
    prompt = str(board.get("prompt") or "")
    canvas = board.get("canvas") or {}
    analyze_shape_drag = _import_shape_drag()
    image = decode_data_uri(canvas.get("png"))
    if image is None:
        raise SolverUnavailable("shape_drag board: canvas snapshot missing")

    debug_path = str(Path(out_dir) / "shape_drag_debug.png") if out_dir else None
    try:
        if debug_path and _accepts(analyze_shape_drag, "debug_path"):
            detail = analyze_shape_drag(image, prompt, debug_path=debug_path)
        else:
            detail = analyze_shape_drag(image, prompt)
    except Exception as exc:  # noqa: BLE001
        raise SolverUnavailable(f"shape_drag analyze failed: {exc!r}") from exc

    drag = detail.get("drag") if isinstance(detail, dict) else None
    points: list[list[float]] = []
    if isinstance(drag, dict):
        for key in ("from", "to"):
            point = drag.get(key)
            try:
                points.append([float(point[0]), float(point[1])])
            except (TypeError, IndexError, ValueError, KeyError):
                points = []
                break
    normalised = {"from": points[0], "to": points[1]} if len(points) == 2 else {}
    return {
        "family": FAMILY_SHAPE_DRAG,
        "drag": normalised,
        "detail": detail if isinstance(detail, dict) else {"result": detail},
    }


def analyze_odd_row_board(board: dict, out_dir: str | Path | None = None) -> dict:
    """Snapshot the challenge canvas, run the odd-row puzzle solver.

    Returns ``{family, points, rows, detail}`` with the canvas-backing
    (1000x940) click point on the single odd object, optionally with per-cell
    row metadata.  ``detail`` is the solver's raw result (points, scores, row
    metadata and debug info) so the runner can persist it as an artifact.
    """
    board = board or {}
    prompt = str(board.get("prompt") or "")
    canvas = board.get("canvas") or {}
    analyze_odd_row = _import_odd_row()
    image = decode_data_uri(canvas.get("png"))
    if image is None:
        raise SolverUnavailable("odd_row board: canvas snapshot missing")

    debug_path = str(Path(out_dir) / "odd_row_debug.png") if out_dir else None
    try:
        if debug_path and _accepts(analyze_odd_row, "debug_path"):
            detail = analyze_odd_row(image, prompt, debug_path=debug_path)
        else:
            detail = analyze_odd_row(image, prompt)
    except SolverUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - solver crash disables the family
        raise SolverUnavailable(f"odd_row analyze failed: {exc!r}") from exc

    if not isinstance(detail, dict):
        raise SolverUnavailable("odd_row analyze returned no result")

    normalised: list[list[float]] = []
    for point in detail.get("points") or ():
        try:
            normalised.append([float(point[0]), float(point[1])])
        except (TypeError, IndexError, KeyError, ValueError):
            continue

    rows = detail.get("rows")
    rows = list(rows) if isinstance(rows, (list, tuple)) else []

    return {
        "family": FAMILY_ODD_ROW,
        "points": normalised,
        "rows": rows,
        "detail": dict(detail),
    }


def analyze_electricity_board(
    board: dict, out_dir: str | Path | None = None
) -> dict:
    """Snapshot the challenge canvas, run the sticker-icon electricity solver.

    Returns ``{family, points, detail}`` with canvas-backing (1000x940) points;
    the icon solver always yields at least one point via its fallback.
    """
    board = board or {}
    prompt = str(board.get("prompt") or "")
    canvas = board.get("canvas") or {}
    analyze_icons = _import_electricity()
    image = decode_data_uri(canvas.get("png"))
    if image is None:
        raise SolverUnavailable("electricity board: canvas snapshot missing")

    debug_path = str(Path(out_dir) / "icons_debug.png") if out_dir else None
    try:
        if debug_path and _accepts(analyze_icons, "debug_path"):
            detail = analyze_icons(image, prompt, debug_path=debug_path)
        else:
            detail = analyze_icons(image, prompt)
    except Exception as exc:  # noqa: BLE001 - solver crash disables the family
        raise SolverUnavailable(f"electricity analyze failed: {exc!r}") from exc

    if not isinstance(detail, dict):
        raise SolverUnavailable("electricity analyze returned no result")

    points: list[list[float]] = []
    for point in detail.get("points") or ():
        try:
            points.append([float(point[0]), float(point[1])])
        except (TypeError, IndexError, KeyError, ValueError):
            continue

    return {
        "family": FAMILY_ELECTRICITY,
        "points": points,
        "detail": dict(detail),
    }


def analyze_towers_board(board: dict, out_dir: str | Path | None = None) -> dict:
    """Snapshot the challenge canvas, run the tower-height solver.

    Returns ``{family, points, detail}`` with canvas-backing (1000x940) click
    points, one per selected tower stack.
    """
    board = board or {}
    prompt = str(board.get("prompt") or "")
    canvas = board.get("canvas") or {}
    analyze_towers = _import_towers()
    image = decode_data_uri(canvas.get("png"))
    if image is None:
        raise SolverUnavailable("towers board: canvas snapshot missing")

    debug_path = str(Path(out_dir) / "towers_debug.png") if out_dir else None
    try:
        if debug_path and _accepts(analyze_towers, "debug_path"):
            detail = analyze_towers(image, prompt, debug_path=debug_path)
        else:
            detail = analyze_towers(image, prompt)
    except Exception as exc:  # noqa: BLE001 - solver crash disables the family
        raise SolverUnavailable(f"towers analyze failed: {exc!r}") from exc

    if not isinstance(detail, dict):
        raise SolverUnavailable("towers analyze returned no result")

    points: list[list[float]] = []
    for point in detail.get("points") or ():
        try:
            points.append([float(point[0]), float(point[1])])
        except (TypeError, IndexError, KeyError, ValueError):
            continue

    return {
        "family": FAMILY_TOWERS,
        "points": points,
        "detail": dict(detail),
    }


DEFAULT_ANALYZERS: dict[str, Callable[..., dict]] = {
    FAMILY_SIZE_GRID: analyze_grid_board,
    FAMILY_IDENTIFY_GRID: analyze_identify_board,
    FAMILY_ELECTRICITY: analyze_electricity_board,
    FAMILY_TOWERS: analyze_towers_board,
    FAMILY_ANIMAL: analyze_animal_board,
    FAMILY_SHAPE_DRAG: analyze_shape_drag_board,
    FAMILY_ODD_ROW: analyze_odd_row_board,
}
