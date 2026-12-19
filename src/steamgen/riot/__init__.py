"""Riot Games login + hCaptcha runner.

Public entry points::

    from steamgen.riot.runner import main, run_challenge
    from steamgen.riot.board import classify_board, canvas_point_to_page

The CLI lives at ``scripts/live/riot_solve.py``.
"""

from steamgen.riot.board import (
    FAMILY_ANIMAL,
    FAMILY_SIZE_GRID,
    FAMILY_UNSUPPORTED,
    SUPPORTED_FAMILIES,
    build_plan,
    canvas_point_to_page,
    classify_board,
    extract_grid_urls,
    prompt_direction,
)
from steamgen.riot.solvers import SolverUnavailable

__all__ = [
    "FAMILY_ANIMAL",
    "FAMILY_SIZE_GRID",
    "FAMILY_UNSUPPORTED",
    "SUPPORTED_FAMILIES",
    "SolverUnavailable",
    "build_plan",
    "canvas_point_to_page",
    "classify_board",
    "extract_grid_urls",
    "prompt_direction",
]
