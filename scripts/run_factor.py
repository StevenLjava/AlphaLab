#!/usr/bin/env python
"""Evaluate a set of factors on the pilot universe.

Examples:
    python scripts/run_factor.py
    python scripts/run_factor.py --factors size turnover reversal_20d pcf --horizons 5 20
    python scripts/run_factor.py --neutralize
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.config import CURATED_DIR, LEGACY_DIR, RAW_DIR, REPORT_DIR  # noqa: E402
from alphalab.data.store import read_table, write_table  # noqa: E402
from alphalab.data.dataset import Dataset  # noqa: E402
from alphalab.factors import REGISTRY  # noqa: E402
from alphalab.pipeline import format_summary, run_factors  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", default=str(CURATED_DIR / "universe_500.parquet"))
    parser.add_argument("--index", default=None, help="指数代码，如 000300.SH；启用动态成分股池")
    parser.add_argument("--full-market", action="store_true", help="全市场 PIT 模式（主板/创业板/科创板）")
    parser.add_argument("--include-bse", action="store_true", help="全市场模式纳入北交所（行业归为“北交所”组）")
    parser.add_argument("--factors", nargs="+", default=None)
    parser.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 20, 120])
    parser.add_argument("--quantiles", type=int, default=10)
    parser.add_argument("--benchmark", default="000300.SH")
    parser.add_argument("--neutralize", action="store_true")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--tag", default="pilot")
    args = parser.parse_args()

    if args.full_market:
        from alphalab.universe import ALL_BOARDS, FULL_BOARDS, full_market_assets

        boards = ALL_BOARDS if args.include_bse else FULL_BOARDS
        assets = full_market_assets(boards)
        start = args.start or "2016-01-01"
        print(f"full market: {len(assets)} stocks  boards={sorted(boards)}  start={start}")
        ds = Dataset(assets=assets, start=start, end=args.end)
        universe_mask = ds.pit_universe_mask(min_history=120, boards=boards, require_industry=True)
        print(f"avg PIT universe: {int(universe_mask.sum(axis=1).mean())}  last={int(universe_mask.iloc[-1].sum())}")
        latest = universe_mask.iloc[-1]
        selected = latest[latest].index
        stocks = read_table(LEGACY_DIR / "stocks.parquet").set_index("asset").reindex(selected)
        meta = stocks[["name", "board"]].reset_index()
        meta["industry_code"] = ds.industry.iloc[-1].reindex(selected).values
        meta["ref_date"] = ds.calendar[-1]
        write_table(meta, CURATED_DIR / "universe_full.parquet")
        print(f"universe_full -> {CURATED_DIR / 'universe_full.parquet'}  ({len(meta)} names)")
        tag = args.tag if args.tag != "pilot" else ("full_market_bse" if args.include_bse else "full_market")
    elif args.index:
        from alphalab.index import INDEX_NAMES, first_snapshot, index_union_assets, membership_mask

        assets = index_union_assets(args.index)
        start = args.start or first_snapshot(args.index).strftime("%Y-%m-%d")
        print(f"index universe: {args.index} {INDEX_NAMES.get(args.index, '')}  union={len(assets)}  start={start}")
        ds = Dataset(assets=assets, start=start, end=args.end)
        universe_mask = membership_mask(args.index, ds.calendar, ds.assets)
        print(f"avg index members on panel dates: {int(universe_mask.sum(axis=1).mean())}")
        tag = args.tag if args.tag != "pilot" else f"index_{args.index.split('.')[0]}"
    else:
        universe = pd.read_parquet(args.universe)
        assets = universe["asset"].tolist()
        print(f"universe: {len(assets)} stocks  industries={universe['industry_name'].nunique()}")
        ds = Dataset(assets=assets, start=args.start or "2016-01-01", end=args.end)
        universe_mask = None
        tag = args.tag
    print(f"panel: {ds.prices.shape[0]} dates x {ds.prices.shape[1]} assets  {ds.calendar[0].date()} .. {ds.calendar[-1].date()}")
    n_reports = len(list((RAW_DIR / 'eastmoney' / 'RPT_F10_FINANCE_MAINFINADATA').glob('*.parquet')))
    print(f'financial reports cached: {n_reports}')

    names = args.factors or [
        "size", "turnover", "reversal_5d", "reversal_10d", "reversal_20d",
        "momentum_120d", "pcf", "pb", "roe",
    ]
    summary, details = run_factors(
        ds,
        names=names,
        horizons=tuple(args.horizons),
        n_quantiles=args.quantiles,
        neutralize=args.neutralize,
        benchmark=args.benchmark,
        universe_mask=universe_mask,
    )

    if summary.empty:
        print("no results")
        return

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = tag if (args.neutralize and "_neut" in tag) else f"{tag}{'_neut' if args.neutralize else ''}"
    csv_path = REPORT_DIR / f"factor_summary_{suffix}.csv"
    summary.to_csv(csv_path, index=False, encoding="utf-8-sig")
    (REPORT_DIR / f"factor_summary_{suffix}.json").write_text(
        summary.to_json(orient="records", force_ascii=False, indent=2)
    )
    print("\n" + format_summary(summary))

    # long-form series for reporting / Streamlit
    series_dir = REPORT_DIR / f"series_{suffix}"
    series_dir.mkdir(parents=True, exist_ok=True)
    ic_rows, q_rows, ls_rows = [], [], []
    for name, res in details.items():
        for h, ic in res.ic.items():
            if len(ic):
                ic_rows.append(pd.DataFrame({"factor": name, "horizon": h, "date": ic.index, "ic": ic.values}))
        for h, q in res.quantiles.items():
            if len(q):
                long = q.reset_index().melt(id_vars="date", var_name="quantile", value_name="ret")
                long["factor"] = name
                long["horizon"] = h
                q_rows.append(long)
        for h, ls in res.long_short.items():
            if len(ls):
                ls_rows.append(pd.DataFrame({"factor": name, "horizon": h, "date": ls.index, "ls": ls.values}))
    if ic_rows:
        pd.concat(ic_rows, ignore_index=True).to_parquet(series_dir / "ic.parquet", index=False)
    if q_rows:
        pd.concat(q_rows, ignore_index=True).to_parquet(series_dir / "quantile.parquet", index=False)
    if ls_rows:
        pd.concat(ls_rows, ignore_index=True).to_parquet(series_dir / "long_short.parquet", index=False)

    print(f"\nsaved -> {csv_path}")
    print(f"series -> {series_dir}")


if __name__ == "__main__":
    main()
