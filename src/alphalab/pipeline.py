"""Run a batch of factors through the evaluation layer."""

from __future__ import annotations

import pandas as pd

from alphalab.config import HOLDING_PERIODS, N_QUANTILES
from alphalab.evaluate import FactorResult, evaluate_factor, preprocess
from alphalab.factors import REGISTRY, get


def run_factors(
    ds,
    names: list[str] | None = None,
    horizons: tuple[int, ...] = HOLDING_PERIODS,
    n_quantiles: int = N_QUANTILES,
    neutralize: bool = False,
    benchmark: str = "000300.SH",
    universe_mask: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, FactorResult]]:
    names = names or list(REGISTRY)
    summaries = []
    details: dict[str, FactorResult] = {}
    for name in names:
        factor = get(name)
        panel = factor.compute(ds)
        if panel is None or panel.empty:
            print(f"[skip] {name}: empty panel")
            continue
        res = evaluate_factor(
            name=factor.name,
            category=factor.category,
            direction=factor.direction,
            factor=panel,
            ds=ds,
            horizons=horizons,
            n_quantiles=n_quantiles,
            neutralize=neutralize,
            benchmark=benchmark,
            universe_mask=universe_mask,
        )
        summaries.append(res.metrics)
        details[name] = res
        print(f"[ok] {name:<14} " + "  ".join(
            f"h={int(r.horizon)} IC={r.ic_mean:.3f} LS={r.ls_ann:+.1%}" for r in res.metrics.itertuples()
        ))
    summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    if not summary.empty:
        summary = summary.sort_values(["category", "factor", "horizon"]).reset_index(drop=True)
    return summary, details


def format_summary(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "(empty)"
    cols = [
        "factor", "category", "horizon", "ic_mean", "icir", "ic_pos", "ic_t",
        "ls_gross_ann", "ls_ann", "ls_sharpe", "ls_mdd", "cost_drag_ann", "turnover_ann", "top_excess_ann",
    ]
    view = summary[cols].copy()
    for c in ("ic_mean", "icir", "ic_pos", "ic_t"):
        view[c] = view[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
    for c in ("ls_gross_ann", "ls_ann", "ls_mdd", "cost_drag_ann", "turnover_ann", "top_excess_ann"):
        view[c] = view[c].map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
    view["ls_sharpe"] = view["ls_sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    return view.to_string(index=False)
