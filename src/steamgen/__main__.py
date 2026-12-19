"""Allow ``python -m steamgen``."""

from __future__ import annotations

import sys

from steamgen.cli import main

if __name__ == "__main__":
    sys.exit(main())
