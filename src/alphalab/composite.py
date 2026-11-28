"""Multi-factor composites: equal weight and rolling-IC weight.

Both composites use direction-adjusted, MAD-winsorized, optionally
industry-neutralised z-scores.  The IC-weighted version uses a rolling mean of
daily rank IC shifted by one day, so weights at *t* only use information up to
*t-1*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphalab.evaluate import preprocess, rank_ic
from alphalab.factors import get


def factor_panels(ds, names: list[str], neutralize: bool = True) -> dict[str, pd.DataFrame]:
    out = {}
    for name in names:
        factor = get(name)
        panel = factor.compute(ds) * factor.direction
        out[name] = preprocess(panel, ds.industry, neutralize=neutralize)
    return out


def equal_weight_from_parts(parts: dict[str, pd.DataFrame], ds) -> pd.DataFrame:
    stacked = pd.concat(parts.values(), keys=list(parts.keys()), names=["factor"])
    return stacked.groupby(level=1).mean().reindex(index=ds.calendar, columns=ds.assets)


def equal_weight(ds, names: list[str], neutralize: bool = True) -> pd.DataFrame:
    return equal_weight_from_parts(factor_panels(ds, names, neutralize=neutralize), ds)


def ic_weighted_from_parts(
    parts: dict[str, pd.DataFrame],
    ds,
    horizon: int = 20,
    window: int = 252,
    min_periods: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = list(parts.keys())
    forward = ds.forward_return(horizon)
    mask = ds.tradable(exclude_st=True)

    ic_df = pd.DataFrame({name: rank_ic(parts[name], forward, mask).reindex(ds.calendar) for name in names})
    roll = ic_df.rolling(window, min_periods=min_periods).mean().shift(1)
    denom = roll.abs().sum(axis=1).replace(0, np.nan)
    weights = roll.div(denom, axis=0)

    num = np.zeros((len(ds.calendar), len(ds.assets)), dtype="float64")
    den = np.zeros_like(num)
    for name in names:
        w = np.nan_to_num(weights[name].to_numpy(), nan=0.0)[:, None]
        p = parts[name]
        arr = p.to_numpy()
        ok = np.isfinite(arr)
        num += np.where(ok, arr, 0.0) * w
        den += ok * np.abs(w)
    with np.errstate(invalid="ignore", divide="ignore"):
        comp = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    composite = pd.DataFrame(comp, index=ds.calendar, columns=ds.assets)
    return composite, weights


def ic_weighted(
    ds,
    names: list[str],
    horizon: int = 20,
    window: int = 252,
    min_periods: int = 60,
    neutralize: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return ic_weighted_from_parts(
        factor_panels(ds, names, neutralize=neutralize),
        ds,
        horizon=horizon,
        window=window,
        min_periods=min_periods,
    )
