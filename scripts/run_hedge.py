#!/usr/bin/env python
"""Long-only combo + short index-futures hedge (simulated).

We do **not** have intraday futures data; the hedge is simulated as
``portfolio_return - beta * index_return - roll/basis cost`` with a rolling
252-day beta (shifted by one day).  This is a market-beta hedge, not a short of
the bottom-decile basket.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.config import LEGACY_DIR, REPORT_DIR  # noqa: E402

HEDGES = {"000300.SH": "沪深300(IF)", "000905.SH": "中证500(IC)", "000852.SH": "中证1000(IM)"}
COST_ANN = 0.005  # futures roll/basis proxy


def metrics(ret: pd.Series) -> dict:
    ret = ret.dropna()
    nav = (1 + ret).cumprod()
    years = len(ret) / 252.0
    ann = (1 + ret).prod() ** (1 / years) - 1 if years > 0 else np.nan
    vol = ret.std() * np.sqrt(252)
    sharpe = ret.mean() / ret.std() * np.sqrt(252) if ret.std() else np.nan
    mdd = (nav / nav.cummax() - 1).min()
    return {"ann": float(ann), "vol": float(vol), "sharpe": float(sharpe), "mdd": float(mdd), "nav": float(nav.iloc[-1])}


def main() -> None:
    nav = pd.read_parquet(REPORT_DIR / "composite_nav.parquet")
    s = nav[(nav["strategy"] == "combo_ic") & (nav["constraints"] == True)].set_index("date")["nav"].sort_index()
    ret = s.pct_change().dropna()

    bench = pd.read_parquet(LEGACY_DIR / "benchmarks.parquet")
    bench = bench.pivot(index="date", columns="index_code", values="close")
    bench.index = pd.to_datetime(bench.index)

    rows, navs = [], []
    base = metrics(ret)
    rows.append({"hedge": "none", **base, "beta_mean": 1.0})
    for code, label in HEDGES.items():
        bret = bench[code].pct_change().reindex(ret.index)
        common = ret.index.intersection(bret.dropna().index)
        beta = ret[common].cov(bret[common]) / bret[common].var()
        beta_roll = (ret.rolling(252).cov(bret) / bret.rolling(252).var()).shift(1).fillna(1.0)
        hedged = ret - beta_roll * bret - COST_ANN / 252.0
        m = metrics(hedged)
        rows.append({"hedge": label, **m, "beta_mean": float(beta_roll.mean()), "beta_static": float(beta)})
        navs.append(pd.DataFrame({"date": hedged.index, "hedge": label, "nav": (1 + hedged).cumprod().values}))
        print(f"{label:<12} ann={m['ann']:+.1%} sharpe={m['sharpe']:.2f} mdd={m['mdd']:.1%} beta={beta_roll.mean():.2f}")

    df = pd.DataFrame(rows)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT_DIR / "hedge_metrics.csv", index=False, encoding="utf-8-sig")
    if navs:
        pd.concat(navs, ignore_index=True).to_parquet(REPORT_DIR / "hedge_nav.parquet", index=False)
    print(df.round(3).to_string(index=False))
    print(f"saved -> {REPORT_DIR / 'hedge_metrics.csv'}")


if __name__ == "__main__":
    main()
