"""Cross-sectional factor evaluation: IC, quantiles, long-short, turnover.

All functions operate on ``date x asset`` panels.  Semantics follow the
internship code's intent but are vectorised and use **compound** forward returns
(the old code summed daily returns, which is wrong).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alphalab.config import COST_ONE_WAY, N_QUANTILES


# --------------------------------------------------------------------- preprocessing
def mad_winsorize(panel: pd.DataFrame, n: float = 5.0) -> pd.DataFrame:
    """Median +/- n * 1.4826 * MAD, applied per date (cross-section)."""
    med = panel.median(axis=1)
    mad = (panel.sub(med, axis=0)).abs().median(axis=1)
    upper = med + n * 1.4826 * mad
    lower = med - n * 1.4826 * mad
    out = panel.clip(lower=lower, upper=upper, axis=0)
    flat = mad == 0
    if flat.any():
        # degenerate cross-section (e.g. >50% zeros): keep raw values, don't clip to 0
        out.loc[flat] = panel.loc[flat]
    return out


def zscore(panel: pd.DataFrame) -> pd.DataFrame:
    mean = panel.mean(axis=1)
    std = panel.std(axis=1).replace(0, np.nan)
    return panel.sub(mean, axis=0).div(std, axis=0)


def industry_neutralize(panel: pd.DataFrame, industry: pd.DataFrame) -> pd.DataFrame:
    """Demean within industry for each date."""
    ind = industry.reindex_like(panel)
    long = panel.stack(future_stack=True).rename("value").reset_index()
    long.columns = ["date", "asset", "value"]
    ind_long = ind.stack(future_stack=True).rename("industry").reset_index()
    ind_long.columns = ["date", "asset", "industry"]
    long = long.merge(ind_long, on=["date", "asset"], how="left").dropna(subset=["value"])
    if long.empty:
        return panel
    long["neutral"] = long["value"] - long.groupby(["date", "industry"])["value"].transform("mean")
    out = long.pivot(index="date", columns="asset", values="neutral")
    return out.reindex(index=panel.index, columns=panel.columns)


def preprocess(panel: pd.DataFrame, industry: pd.DataFrame | None = None, neutralize: bool = False) -> pd.DataFrame:
    out = mad_winsorize(panel)
    if neutralize and industry is not None:
        out = industry_neutralize(out, industry)
    return zscore(out)


# --------------------------------------------------------------------- IC
def rank_ic(factor: pd.DataFrame, forward: pd.DataFrame, mask: pd.DataFrame, min_obs: int = 30) -> pd.Series:
    """Pairwise Spearman rank IC per date, only over tradable names."""
    mask = mask.reindex(index=factor.index, columns=factor.columns, fill_value=False).astype(bool)
    valid = factor.notna() & forward.notna() & mask
    n = valid.sum(axis=1)
    f = factor.where(valid)
    r = forward.where(valid)
    fr = f.rank(axis=1)
    rr = r.rank(axis=1)
    fm = fr.mean(axis=1)
    rm = rr.mean(axis=1)
    fc = fr.sub(fm, axis=0)
    rc = rr.sub(rm, axis=0)
    cov = (fc * rc).where(valid).sum(axis=1)
    sf = fc.pow(2).where(valid).sum(axis=1)
    sr = rc.pow(2).where(valid).sum(axis=1)
    ic = cov / np.sqrt(sf * sr)
    return ic.where(n >= min_obs).dropna()


def ic_stats(ic: pd.Series, periods_per_year: float = 12.0) -> dict:
    if ic.empty:
        return {"ic_mean": np.nan, "ic_std": np.nan, "icir": np.nan, "ic_pos": np.nan, "ic_t": np.nan, "ic_n": 0}
    mean = ic.mean()
    std = ic.std()
    icir = mean / std if std else np.nan
    t_stat = mean / (std / np.sqrt(len(ic))) if std else np.nan
    # 原始 IR = mean/std；年度化后再乘 sqrt(期数/年)
    icir_ann = icir * np.sqrt(periods_per_year) if np.isfinite(icir) else np.nan
    return {
        "ic_mean": float(mean),
        "ic_std": float(std),
        "icir": float(icir),
        "icir_ann": float(icir_ann),
        "ic_pos": float((ic > 0).mean()),
        "ic_t": float(t_stat),
        "ic_n": int(len(ic)),
    }


# --------------------------------------------------------------------- quantiles / long-short
def rebalance_dates(calendar: pd.DatetimeIndex, horizon: int, start_idx: int = 0) -> pd.DatetimeIndex:
    idx = list(range(start_idx, len(calendar) - horizon, horizon))
    return calendar[idx]


def quantile_panel(
    factor: pd.DataFrame,
    forward: pd.DataFrame,
    mask: pd.DataFrame,
    dates: pd.DatetimeIndex,
    n_quantiles: int = N_QUANTILES,
) -> pd.DataFrame:
    """Mean forward return per quantile at the given rebalance dates."""
    f = factor.reindex(dates)
    mask_d = mask.reindex(index=dates, columns=factor.columns, fill_value=False).astype(bool)
    f = f.where(mask_d)
    fwd = forward.reindex(dates).where(mask_d)

    ranks = f.rank(axis=1, pct=True)
    groups = np.ceil(ranks * n_quantiles).clip(1, n_quantiles).where(f.notna())

    out = {}
    for g in range(1, n_quantiles + 1):
        out[f"Q{g}"] = fwd.where(groups == g).mean(axis=1)
    return pd.DataFrame(out, index=dates)


def turnover_rate(factor: pd.DataFrame, dates: pd.DatetimeIndex, top_n: int = 1, n_quantiles: int = N_QUANTILES) -> pd.Series:
    """One-way turnover of the top quantile between consecutive rebalances."""
    ranks = factor.reindex(dates).rank(axis=1, pct=True)
    groups = np.ceil(ranks * n_quantiles).clip(1, n_quantiles).where(factor.reindex(dates).notna())
    top = groups == n_quantiles if top_n == 1 else groups > n_quantiles - top_n
    prev: set | None = None
    rates = []
    for dt in dates:
        cur = set(top.columns[top.loc[dt].fillna(False).astype(bool).to_numpy()])
        if prev is None or not cur:
            rates.append(np.nan)
        else:
            rates.append(1.0 - len(prev & cur) / len(cur))
        prev = cur
    return pd.Series(rates, index=dates)


def performance(nav_returns: pd.Series, periods_per_year: float, cost_per_turnover: float = COST_ONE_WAY) -> dict:
    if nav_returns.empty:
        return {"ann": np.nan, "sharpe": np.nan, "mdd": np.nan, "nav": np.nan, "n": 0}
    r = nav_returns.dropna()
    if r.empty:
        return {"ann": np.nan, "sharpe": np.nan, "mdd": np.nan, "nav": np.nan, "n": 0}
    nav = (1 + r).cumprod()
    ann = nav.iloc[-1] ** (periods_per_year / len(r)) - 1 if nav.iloc[-1] > 0 else np.nan
    sharpe = r.mean() / r.std() * np.sqrt(periods_per_year) if r.std() else np.nan
    mdd = (nav / nav.cummax() - 1).min()
    return {"ann": float(ann), "sharpe": float(sharpe), "mdd": float(mdd), "nav": float(nav.iloc[-1]), "n": int(len(r))}


# --------------------------------------------------------------------- driver
@dataclass
class FactorResult:
    name: str
    category: str
    direction: int
    metrics: pd.DataFrame
    ic: dict[int, pd.Series] = field(default_factory=dict)
    quantiles: dict[int, pd.DataFrame] = field(default_factory=dict)
    long_short: dict[int, pd.Series] = field(default_factory=dict)
    turnover: dict[int, pd.Series] = field(default_factory=dict)


def evaluate_factor(
    name: str,
    category: str,
    direction: int,
    factor: pd.DataFrame,
    ds,
    horizons: tuple[int, ...] = (5, 10, 20, 120),
    n_quantiles: int = N_QUANTILES,
    neutralize: bool = False,
    benchmark: str = "000300.SH",
    universe_mask: pd.DataFrame | None = None,
) -> FactorResult:
    fac = preprocess(factor * direction, ds.industry, neutralize=neutralize)
    mask = ds.tradable(exclude_st=True)
    if universe_mask is not None:
        mask = mask & universe_mask.reindex(index=mask.index, columns=mask.columns, fill_value=False).astype(bool)

    rows = []
    ic_map, q_map, ls_map, to_map = {}, {}, {}, {}
    for h in horizons:
        fwd = ds.forward_return(h)
        ic = rank_ic(fac, fwd, mask)
        ic_map[h] = ic

        dates = rebalance_dates(ds.calendar, h)
        q = quantile_panel(fac, fwd, mask, dates, n_quantiles=n_quantiles)
        q = q.dropna(how="all")
        q_map[h] = q

        ls = q[f"Q{n_quantiles}"] - q["Q1"]
        ls_map[h] = ls
        to = turnover_rate(fac, q.index, n_quantiles=n_quantiles)
        to_map[h] = to

        ppy = 252.0 / h
        cost = to.fillna(0) * 2 * COST_ONE_WAY  # both legs
        ls_net = ls - cost.reindex(ls.index).fillna(0)
        perf_ls = performance(ls_net, ppy)
        perf_gross = performance(ls, ppy)
        perf_top = performance(q[f"Q{n_quantiles}"], ppy)
        perf_bottom = performance(q["Q1"], ppy)

        bench = ds.benchmark_return(benchmark, h).reindex(q.index)
        top_excess = (q[f"Q{n_quantiles}"] - bench).dropna()
        perf_excess = performance(top_excess, ppy)

        stats = ic_stats(ic, periods_per_year=252.0)
        rows.append(
            {
                "factor": name,
                "category": category,
                "horizon": h,
                **stats,
                "ls_ann": perf_ls["ann"],
                "ls_gross_ann": perf_gross["ann"],
                "ls_sharpe": perf_ls["sharpe"],
                "ls_mdd": perf_ls["mdd"],
                "ls_nav": perf_ls["nav"],
                "ls_n": perf_ls["n"],
                "top_ann": perf_top["ann"],
                "bottom_ann": perf_bottom["ann"],
                "top_excess_ann": perf_excess["ann"],
                "turnover_mean": float(to.mean()) if to.notna().any() else np.nan,
                "turnover_ann": float(to.mean() * ppy) if to.notna().any() else np.nan,
                "cost_drag_ann": float(cost.mean() * ppy) if len(cost) else np.nan,
                "n_rebalance": int(len(q)),
                "avg_names": float(mask.reindex(q.index).sum(axis=1).mean()) if len(q) else np.nan,
                "neutralized": neutralize,
                "benchmark": benchmark,
            }
        )
    return FactorResult(name, category, direction, pd.DataFrame(rows), ic_map, q_map, ls_map, to_map)
