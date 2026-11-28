"""Portfolio construction helpers: industry caps and single-name caps."""

from __future__ import annotations

import numpy as np
import pandas as pd


def industry_capped_weights(
    signal: pd.Series,
    industry: pd.Series,
    benchmark_industry: pd.Series,
    top_pct: float = 0.10,
    max_industry_mult: float = 1.5,
    max_weight: float = 0.02,
    min_industry_cap: float = 0.03,
) -> pd.Series:
    """Select top names, cap industry weights vs the universe, then cap single names.

    ``benchmark_industry`` is the industry distribution of the investable universe
    at the signal date (sums to 1).  Industries with no benchmark weight get a
    floor of ``min_industry_cap`` so BSE/small groups are not forced to zero.
    """
    n = max(1, int(len(signal) * top_pct))
    selected = signal.nlargest(n).index
    ind = industry.reindex(selected).fillna("NA")
    w = pd.Series(1.0 / n, index=selected, dtype="float64")

    for _ in range(6):
        iw = w.groupby(ind).sum()
        cap = (benchmark_industry.reindex(iw.index).fillna(0.0) * max_industry_mult).clip(lower=min_industry_cap)
        over = iw[iw > cap]
        if over.empty:
            break
        excess = float((over - cap[over.index]).sum())
        for name in over.index:
            w.loc[ind.index[ind == name]] *= float(cap[name] / iw[name])
        under = iw[iw < cap]
        if under.empty:
            break
        head = (cap - iw)[under.index]
        if head.sum() <= 0:
            break
        for name in under.index:
            add = excess * float(head[name] / head.sum())
            members = ind.index[ind == name]
            w.loc[members] += add / len(members)

    for _ in range(6):
        over = w[w > max_weight]
        if over.empty:
            break
        excess = float((over - max_weight).sum())
        w.loc[over.index] = max_weight
        under = w[w < max_weight]
        if under.empty:
            break
        w.loc[under.index] += excess * under / under.sum()

    return w / w.sum()
