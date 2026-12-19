"""Single source of truth for on-disk locations.

Historically every module computed ``ROOT = Path(__file__).parents[N]`` and
some live scripts hardcoded ``C:\\Users\\...\\steamgen``.  Importing these
constants instead keeps the package usable from any working directory and
makes it easy to relocate the checkout (set ``STEAMGEN_ROOT`` to override).

Layout::

    <root>/
      src/steamgen/      package code
      scripts/           runnable entry points (collect / research / train / live)
      tests/             offline regression tests
      weights/           model checkpoints (*.pt) -- see ``weight_path``
      artifacts/         captures, embeddings, models, prototypes, runs
      data/              raw + processed datasets
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "ARTIFACTS_DIR",
    "DATA_DIR",
    "ROOT",
    "SCRIPTS_DIR",
    "WEIGHTS_DIR",
    "artifact_path",
    "find_root",
    "weight_path",
]


def find_root(start: Path | None = None) -> Path:
    """Return the checkout root (the directory holding ``pyproject.toml``)."""
    here = (start or Path(__file__)).resolve()
    for parent in (here, *here.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "src").is_dir():
            return parent
    # Editable installs still resolve above; this is only a best-effort fallback.
    return Path(__file__).resolve().parents[2]


ROOT = Path(os.environ.get("STEAMGEN_ROOT", find_root())).resolve()
WEIGHTS_DIR = ROOT / "weights"
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"
SCRIPTS_DIR = ROOT / "scripts"


def weight_path(name: str) -> Path:
    """Resolve a checkpoint from ``weights/``, falling back to the repo root.

    The fallback keeps older checkouts working where ``sam_b.pt`` and friends
    still live at the top level.
    """
    for candidate in (WEIGHTS_DIR / name, ROOT / name):
        if candidate.is_file():
            return candidate
    return WEIGHTS_DIR / name


def artifact_path(*parts: str) -> Path:
    """Join a path under ``artifacts/``."""
    return ARTIFACTS_DIR.joinpath(*parts)
