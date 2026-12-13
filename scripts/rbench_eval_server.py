#!/usr/bin/env python3
"""Launch the unified FastWAM HTTP evaluation server for single-arm Panda or dual-arm ARX5."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastwam.eval.server import main  # noqa: E402


if __name__ == "__main__":
    main()
