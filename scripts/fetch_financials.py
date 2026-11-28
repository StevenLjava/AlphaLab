#!/usr/bin/env python
"""Fetch Eastmoney point-in-time fundamentals into ``data/raw/eastmoney``.

Examples:
    # smoke test: two periods
    python scripts/fetch_financials.py --start 2024-12-31 --end 2025-12-31 --reports main

    # pilot: 2016-2026, all four reports
    python scripts/fetch_financials.py --start 2016-01-01 --reports main balance income cashflow

Reports:
    main      RPT_F10_FINANCE_MAINFINADATA  (165 cols, correct NOTICE_DATE)
    balance   RPT_DMSK_FN_BALANCE           (values; notice date unreliable)
    income    RPT_DMSK_FN_INCOME
    cashflow  RPT_DMSK_FN_CASHFLOW
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.data.providers.eastmoney import EastmoneyClient, quarter_ends  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--reports", nargs="+", default=["main"], choices=["main", "balance", "income", "cashflow"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="only fetch the last N periods (debug)")
    args = parser.parse_args()

    periods = quarter_ends(args.start, args.end)
    if args.limit:
        periods = periods[-args.limit :]
    print(f"periods: {len(periods)}  {periods[0]} .. {periods[-1]}")
    print(f"reports: {args.reports}  workers={args.workers}")

    client = EastmoneyClient()
    counts = client.fetch_periods(periods, args.reports, workers=args.workers, force=args.force)
    ok = sum(1 for v in counts.values() if v >= 0)
    fail = [k for k, v in counts.items() if v < 0]
    print(f"\ndone: {ok}/{len(counts)} ok, failed: {fail if fail else 'none'}")


if __name__ == "__main__":
    main()
