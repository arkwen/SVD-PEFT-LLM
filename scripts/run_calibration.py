"""CLI entry point for calibration statistics collection."""

import sys
from pathlib import Path

# Allow direct execution as: python scripts/run_calibration.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import main


if __name__ == "__main__":
    main()
