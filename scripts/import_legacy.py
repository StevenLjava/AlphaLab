#!/usr/bin/env python
"""Convert a local snapshot into parquet panels.

Usage:
    python scripts/import_legacy.py
    python scripts/import_legacy.py --skip-prices   # reuse existing price panels
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.data.providers.legacy_mat import LegacyMatImporter  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-prices", action="store_true", help="keep existing price panels")
    args = parser.parse_args()
    LegacyMatImporter().import_all(skip_prices=args.skip_prices)


if __name__ == "__main__":
    main()
