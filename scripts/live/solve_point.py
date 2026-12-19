#!/usr/bin/env python
"""Entry point: offline solve of one saved point-board screenshot.

Examples
--------
python scripts/live/solve_point.py --board artifacts/runs/steam_client_probe/live_520.png \
    --prompt "Select the item that uses electricity to work" --debug /tmp/vis.png
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SRC = ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from steamgen.solvers.point import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
