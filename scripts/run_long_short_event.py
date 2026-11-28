#!/usr/bin/env python
"""Long-short event backtest with borrow cost and execution constraints.

Unlike the statistical Q10-Q1 spread, this version:
  * enters at next open and exits at the next rebalance open
  * skips names that are suspended / limit-up (long entry) / limit-down (long exit)
  * charges 0.2% per side and an 8%/yr borrow fee on the short leg
  * uses 50/50 capital on long and short legs (1x capital, no leverage)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.backtest import EventBacktest  # noqa: E402
from alphalab.composite import factor_panels, ic_weighted_from_parts  # noqa: E402
from alphalab.config import REPORT_DIR  # noqa: E402
from alphalab.data.dataset import Dataset  # noqa: E402
from alphalab.universe import FULL_BOARDS, full_market_assets  # noqa: E402

COST = 0.002
BORROW_ANN = 0.08
HOLD = 20


def perf(ret: pd.Series, ppy: float) -> dict:
    ret = ret.dropna()
    nav = (1 + ret).cumprod()
    ann = nav.iloc[-1] ** (ppy / len(ret)) - 1 if len(ret) else np.nan
    sharpe = ret.mean() / ret.std() * np.sqrt(ppy) if ret.std() else np.nan
    mdd = (nav / nav.cummax() - 1).min()
    return {"ann": float(ann), "sharpe": float(sharpe), "mdd": float(mdd), "nav": float(nav.iloc[-1]), "n": int(len(ret))}


def main() -> None:
    ds = Dataset(assets=full_market_assets(), start="2016-01-01")
    mask = ds.pit_universe_mask(min_history=120, boards=FULL_BOARDS, require_industry=True)
    parts = factor_panels(ds, ["turnover", "reversal_20d", "pb"], neutralize=True)
    combo, _ = ic_weighted_from_parts(parts, ds, horizon=20, window=252, min_periods=60)

    # reuse the execution masks from the event engine
    bt = EventBacktest(ds, combo, top_pct=0.10, holding_days=HOLD, universe_mask=mask)
    cal = ds.calendar
    signals = cal[::HOLD]

    rows = []
    for sig in signals:
        pos = cal.get_loc(sig)
        if pos + 1 + HOLD >= len(cal):
            continue
        entry, exit_ = cal[pos + 1], cal[pos + 1 + HOLD]
        signal = combo.loc[sig].where(mask.loc[sig]).dropna()
        n = max(1, int(len(signal) * 0.10))
        top = list(signal.nlargest(n).index)
        bottom = list(signal.nsmallest(n).index)

        def leg(names: list[str], entry_ok, exit_ok) -> pd.Series:
            valid = [a for a in names if bool(entry_ok.loc[entry, a]) and bool(exit_ok.loc[exit_, a])]
            if not valid:
                return pd.Series(dtype=float)
            p0 = bt.open.loc[entry, valid]
            p1 = bt.open.loc[exit_, valid]
            ok = p0.notna() & p1.notna() & (p0 > 0)
            return (p1[ok] / p0[ok] - 1).dropna()

        rl = leg(top, bt.can_buy, bt.can_sell)
        rs = leg(bottom, bt.can_sell, bt.can_buy)
        if rl.empty or rs.empty:
            continue
        long_net = float(rl.mean()) - 2 * COST
        short_net = -float(rs.mean()) - 2 * COST - BORROW_ANN * HOLD / 252.0
        ls = 0.5 * long_net + 0.5 * short_net
        rows.append({"date": exit_, "long": long_net, "short": short_net, "ls": ls, "n_long": len(rl), "n_short": len(rs)})

    df = pd.DataFrame(rows).set_index("date").sort_index()
    ppy = 252.0 / HOLD
    summary = {
        "long": perf(df["long"], ppy),
        "short": perf(df["short"], ppy),
        "ls": perf(df["ls"], ppy),
    }
    out = pd.DataFrame(summary).T
    out["avg_names_long"] = df["n_long"].mean()
    out["avg_names_short"] = df["n_short"].mean()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORT_DIR / "long_short_event_metrics.csv", encoding="utf-8-sig")
    nav = pd.DataFrame({"date": df.index, "ls": (1 + df["ls"]).cumprod().values, "long": (1 + df["long"]).cumprod().values, "short": (1 + df["short"]).cumprod().values})
    nav.to_parquet(REPORT_DIR / "long_short_event_nav.parquet", index=False)
    print(out.round(3).to_string())
    print(f"saved -> {REPORT_DIR / 'long_short_event_metrics.csv'}")


if __name__ == "__main__":
    main()
