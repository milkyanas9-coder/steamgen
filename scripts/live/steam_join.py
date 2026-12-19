"""Entry point: solve one live Steam-client hCaptcha (no submission by default).

Requires the Steam client running with remote debugging on 127.0.0.1:8080 and
the "Create Your Account" window open.  The flow never activates the window
and never sends OS-level input; everything runs through CDP.

Examples
--------
python scripts/live/steam_join.py                 # solve, save token, no submit
python scripts/live/steam_join.py --self-test     # check instrument classifier
python scripts/live/steam_join.py --submit        # solve then submit once
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SRC = ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from steamgen.steam.join_flow import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
