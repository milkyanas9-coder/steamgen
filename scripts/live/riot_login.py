"""CLI entry point: pick a credentials .txt file via Explorer and sign in.

Run from the repo with ``.venv\\Scripts\\python.exe scripts\\live\\riot_login.py``
or use the packaged ``release\\RiotLogin.exe``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steamgen.riot.launcher import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
