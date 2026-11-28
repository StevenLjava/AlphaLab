#!/usr/bin/env python
"""Capacity check: run the same long-only combo at 1e8, 5e8, 1e9, 2e9."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.backtest import EventBacktest  # noqa: E402
from alphalab.composite import factor_panels, ic_weighted_from_parts  # noqa: E402
from alphalab.config import REPORT_DIR  # noqa: E402
from alphalab.data.dataset import Dataset  # noqa: E402
from alphalab.universe import FULL_BOARDS, full_market_assets  # noqa: E402


def main() -> None:
    ds = Dataset(assets=full_market_assets(), start="2016-01-01")
    mask = ds.pit_universe_mask(min_history=120, boards=FULL_BOARDS, require_industry=True)
    parts = factor_panels(ds, ["turnover", "reversal_20d", "pb"], neutralize=True)
    combo_ic, _ = ic_weighted_from_parts(parts, ds, horizon=20, window=252, min_periods=60)

    rows = []
    for cash in (1e8, 5e8, 1e9, 2e9):
        bt = EventBacktest(
            ds,
            combo_ic,
            top_n=None,
            top_pct=0.10,
            holding_days=20,
            cost=0.002,
            max_participation=0.10,
            universe_mask=mask,
            initial_cash=cash,
            enforce_constraints=True,
        )
        r = bt.run()
        rows.append({"initial_cash": cash, **r.metrics})
        print(
            f"cash={cash/1e8:.0f}亿 ann={r.metrics['ann_ret']:+.1%} sharpe={r.metrics['sharpe']:.2f} "
            f"avg_pos={r.metrics['avg_positions']:.0f} failed_buy={r.metrics['failed_buys']} "
            f"failed_sell={r.metrics['failed_sells']} amount_capped={r.metrics['amount_capped']}"
        )

    df = pd.DataFrame(rows)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT_DIR / "capacity_metrics.csv", index=False, encoding="utf-8-sig")

    # industry/single-name constrained version at 1e8
    risk_rows = []
    for label, kwargs in [
        ("equal", {}),
        ("industry_cap", {"industry_cap": True, "max_industry_mult": 1.5, "max_weight": 0.02}),
    ]:
        bt = EventBacktest(
            ds,
            combo_ic,
            top_n=None,
            top_pct=0.10,
            holding_days=20,
            cost=0.002,
            max_participation=0.10,
            universe_mask=mask,
            initial_cash=1e8,
            enforce_constraints=True,
            **kwargs,
        )
        r = bt.run()
        risk_rows.append({"scheme": label, **r.metrics})
        print(
            f"scheme={label:<12} ann={r.metrics['ann_ret']:+.1%} sharpe={r.metrics['sharpe']:.2f} "
            f"mdd={r.metrics['mdd']:.1%} avg_pos={r.metrics['avg_positions']:.0f}"
        )
    pd.DataFrame(risk_rows).to_csv(REPORT_DIR / "risk_constraints_metrics.csv", index=False, encoding="utf-8-sig")
    print(f"\nsaved -> {REPORT_DIR / 'capacity_metrics.csv'} / risk_constraints_metrics.csv")


if __name__ == "__main__":
    main()
