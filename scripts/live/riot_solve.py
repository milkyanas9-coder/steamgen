"""CLI entry point for the Riot sign-in + hCaptcha runner.

Capture-only by default: logs in, detects the challenge family, runs the solver
and writes the click plan without touching the board.

    $env:RIOT_USER="..."; $env:RIOT_PASS="..."
    python scripts/live/riot_solve.py                       # plan only (Playwright)
    python scripts/live/riot_solve.py --submit              # answer the challenge (Playwright)
    python scripts/live/riot_solve.py --native --submit              # foreground plain Chrome
    python scripts/live/riot_solve.py --native --background --submit # hidden desktop, no focus loss

Artifacts: ``artifacts/runs/riot_solve/<stamp>/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.riot.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
