"""CLI entry point for activation-aware SVD compression."""

import sys
from pathlib import Path

# Allow direct execution as: python scripts/run_compression.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.svd_compress import main


if __name__ == "__main__":
    main()
