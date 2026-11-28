#!/usr/bin/env python
"""Build the 500-stock industry-stratified pilot universe."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.universe import build  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=500)
    args = parser.parse_args()
    sample = build(args.size)
    print(sample.groupby("board").size().to_string())
    print(sample.groupby("industry_name").size().sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
