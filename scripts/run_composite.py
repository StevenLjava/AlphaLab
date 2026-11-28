#!/usr/bin/env python
"""Multi-factor composites + event-driven backtests.

Strategies:
  * single: turnover, reversal_20d, pb (industry-neutralised)
  * combo_eq: equal-weight z-score of the three
  * combo_ic: rolling-252d IC-weighted z-score (weights shifted by 1 day)

Each strategy is run twice: with execution constraints (limit/suspension/amount)
and without, so the constraint impact is visible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.backtest import EventBacktest  # noqa: E402
from alphalab.composite import (  # noqa: E402
    equal_weight_from_parts,
    factor_panels,
    ic_weighted_from_parts,
)
from alphalab.config import CURATED_DIR, REPORT_DIR  # noqa: E402
from alphalab.data.dataset import Dataset  # noqa: E402
from alphalab.data.store import write_table  # noqa: E402
from alphalab.evaluate import evaluate_factor  # noqa: E402
from alphalab.universe import FULL_BOARDS, full_market_assets  # noqa: E402


def main() -> None:
    assets = full_market_assets()
    print(f"assets: {len(assets)}")
    ds = Dataset(assets=assets, start="2016-01-01")
    mask = ds.pit_universe_mask(min_history=120, boards=FULL_BOARDS, require_industry=True)
    print(f"panel {ds.prices.shape}, avg PIT {int(mask.sum(axis=1).mean())}")

    names = ["turnover", "reversal_20d", "pb"]
    parts = factor_panels(ds, names, neutralize=True)
    equal = equal_weight_from_parts(parts, ds)
    icw, weights = ic_weighted_from_parts(parts, ds, horizon=20, window=252, min_periods=60)

    strategies = {
        "turnover": parts["turnover"],
        "reversal_20d": parts["reversal_20d"],
        "pb": parts["pb"],
        "combo_eq": equal,
        "combo_ic": icw,
    }

    # statistical evaluation of the composites (20d, quantile LS)
    eval_rows = []
    for name in ("combo_eq", "combo_ic"):
        res = evaluate_factor(
            name=name,
            category="多因子",
            direction=1,
            factor=strategies[name],
            ds=ds,
            horizons=(20,),
            neutralize=False,
            universe_mask=mask,
        )
        eval_rows.append(res.metrics)
    eval_summary = pd.concat(eval_rows, ignore_index=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    eval_summary.to_csv(REPORT_DIR / "composite_summary.csv", index=False, encoding="utf-8-sig")

    # event backtests
    metrics, navs = [], []
    for name, panel in strategies.items():
        for constrained in (True, False):
            bt = EventBacktest(
                ds,
                panel,
                top_n=None,
                top_pct=0.10,
                holding_days=20,
                cost=0.002,
                max_participation=0.10,
                universe_mask=mask,
                initial_cash=1e8,
                enforce_constraints=constrained,
            )
            result = bt.run()
            metrics.append({"strategy": name, "constraints": constrained, **result.metrics})
            navs.append(
                pd.DataFrame(
                    {
                        "date": result.nav.index,
                        "strategy": name,
                        "constraints": constrained,
                        "nav": result.nav.values,
                    }
                )
            )
            if name == "combo_ic" and constrained and len(result.trades):
                result.trades.to_parquet(REPORT_DIR / "composite_trades_combo_ic.parquet", index=False)
            print(
                f"[bt] {name:<12} constraints={constrained!s:<5} ann={result.metrics['ann_ret']:+.1%} "
                f"sharpe={result.metrics['sharpe']:.2f} mdd={result.metrics['mdd']:.1%} "
                f"avg_pos={result.metrics['avg_positions']:.1f}"
            )

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(REPORT_DIR / "composite_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(navs, ignore_index=True).to_parquet(REPORT_DIR / "composite_nav.parquet", index=False)

    wlong = (
        weights.reset_index()
        .melt(id_vars="date", var_name="factor", value_name="weight")
        .dropna(subset=["weight"])
    )
    wlong.to_parquet(REPORT_DIR / "composite_weights.parquet", index=False)

    universe_ts = pd.DataFrame({"date": ds.calendar, "n_assets": mask.sum(axis=1).to_numpy()})
    universe_ts.to_csv(REPORT_DIR / "universe_full_timeseries.csv", index=False, encoding="utf-8-sig")

    view = metrics_df[
        [
            "strategy", "constraints", "ann_ret", "sharpe", "mdd", "turnover_ann",
            "avg_positions", "failed_buys", "failed_sells", "limit_up_skips", "amount_capped",
        ]
    ].copy()
    for c in ("ann_ret", "mdd", "turnover_ann"):
        view[c] = view[c].map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
    view["sharpe"] = view["sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    print("\n" + view.to_string(index=False))
    print(f"\nsaved -> {REPORT_DIR / 'composite_metrics.csv'}")


if __name__ == "__main__":
    main()
