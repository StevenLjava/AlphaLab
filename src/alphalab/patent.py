"""Patent-based factors, built with point-in-time discipline.

Only information that was public at the rebalance date is used:
  * patent count / inventor count / invention share / review days
  * **backward** citations (``cit_quantity``) — known when the patent is published
  * ``fw_cit_quantity`` (forward citations) accumulates over time, so using the
    snapshot total for old patents would leak future information.  It is exposed
    behind an explicit flag and lagged by ``fw_lag_years`` when enabled.

Aggregation: trailing 36-month window, mean for citation intensity (keeps the
long tail), log1p to tame skew, then cross-sectional z-score and equal-weight
composite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphalab.config import CURATED_DIR

PATENT_PATH = CURATED_DIR / "patents.parquet"
WINDOW_MONTHS = 36
MIN_MONTHS = 12


_PATENT_CACHE: pd.DataFrame | None = None


def load_patents(assets: list[str] | None = None) -> pd.DataFrame:
    global _PATENT_CACHE
    if not PATENT_PATH.exists():
        return pd.DataFrame()
    if _PATENT_CACHE is None:
        cols = ["asset", "declare_code", "declare_date", "ptype_code", "cit_quantity", "inventor_num", "fw_cit_quantity"]
        pat = pd.read_parquet(PATENT_PATH, columns=cols)
        pat["month"] = pat["declare_date"].dt.to_period("M").dt.to_timestamp("M")
        _PATENT_CACHE = pat
    pat = _PATENT_CACHE
    if assets is not None:
        pat = pat[pat["asset"].isin(assets)]
    return pat


def monthly_patent_metrics(pat: pd.DataFrame, months: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Monthly wide matrices of windowed patent metrics."""
    def _wide(series: pd.Series) -> pd.DataFrame:
        return series.unstack("asset").reindex(index=months, fill_value=0.0)

    n = pat.groupby(["month", "asset"]).size().rename("n")
    cit_sum = pat.groupby(["month", "asset"])["cit_quantity"].sum().rename("cit_sum")
    cit_cnt = pat.groupby(["month", "asset"])["cit_quantity"].count().rename("cit_cnt")
    inv_sum = pat.groupby(["month", "asset"])["inventor_num"].sum().rename("inv_sum")
    inv_cnt = pat.groupby(["month", "asset"])["inventor_num"].count().rename("inv_cnt")
    is_inv = (pat["ptype_code"] == 1).astype(int).rename("is_inv")
    invn = is_inv.groupby([pat["month"], pat["asset"]]).sum().rename("invn")
    fw_sum = pat.groupby(["month", "asset"])["fw_cit_quantity"].sum().rename("fw_sum")
    fw_cnt = pat.groupby(["month", "asset"])["fw_cit_quantity"].count().rename("fw_cnt")

    wide = {
        "n": _wide(n),
        "cit_sum": _wide(cit_sum),
        "cit_cnt": _wide(cit_cnt),
        "inv_sum": _wide(inv_sum),
        "inv_cnt": _wide(inv_cnt),
        "invn": _wide(invn),
        "fw_sum": _wide(fw_sum),
        "fw_cnt": _wide(fw_cnt),
    }
    roll = {k: v.rolling(WINDOW_MONTHS, min_periods=MIN_MONTHS).sum() for k, v in wide.items()}
    return {
        "n": roll["n"],
        "cit_mean": roll["cit_sum"] / roll["n"].where(roll["n"] > 0),
        "inventor_mean": roll["inv_sum"] / roll["inv_cnt"].where(roll["inv_cnt"] > 0),
        "invention_ratio": roll["invn"] / roll["n"].where(roll["n"] > 0),
        "fw_mean": roll["fw_sum"] / roll["fw_cnt"].where(roll["fw_cnt"] > 0),
    }


def _z(panel: pd.DataFrame) -> pd.DataFrame:
    mean = panel.mean(axis=1)
    std = panel.std(axis=1).replace(0, np.nan)
    return panel.sub(mean, axis=0).div(std, axis=0)


def patent_quality(
    ds,
    use_forward_citations: bool = False,
    fw_lag_years: int = 5,
) -> pd.DataFrame:
    """Composite patent-quality factor aligned to the dataset calendar."""
    if not PATENT_PATH.exists():
        return pd.DataFrame(np.nan, index=ds.calendar, columns=ds.assets)

    pat = load_patents(ds.assets)
    if pat.empty:
        return pd.DataFrame(np.nan, index=ds.calendar, columns=ds.assets)

    months = pd.date_range(pat["month"].min(), ds.calendar[-1], freq="ME")
    metrics = monthly_patent_metrics(pat, months)

    parts = [
        _z(np.log1p(metrics["n"])),
        _z(np.log1p(metrics["cit_mean"].fillna(0))),
        _z(np.log1p(metrics["inventor_mean"].fillna(0))),
        _z(metrics["invention_ratio"].fillna(0)),
    ]
    if use_forward_citations and fw_lag_years > 0:
        lagged = metrics["fw_mean"].copy()
        lagged = lagged.shift(fw_lag_years * 12)
        parts.append(_z(np.log1p(lagged.fillna(0))))

    score = pd.concat(parts).groupby(level=0).mean()
    score = score.where(metrics["n"] >= 1)

    daily = score.reindex(score.index.union(ds.calendar)).sort_index().ffill().reindex(ds.calendar)
    return daily.reindex(columns=ds.assets)


def patent_count(ds) -> pd.DataFrame:
    if not PATENT_PATH.exists():
        return pd.DataFrame(np.nan, index=ds.calendar, columns=ds.assets)
    pat = load_patents(ds.assets)
    if pat.empty:
        return pd.DataFrame(np.nan, index=ds.calendar, columns=ds.assets)
    months = pd.date_range(pat["month"].min(), ds.calendar[-1], freq="ME")
    metrics = monthly_patent_metrics(pat, months)
    n = np.log1p(metrics["n"])
    daily = n.reindex(n.index.union(ds.calendar)).sort_index().ffill().reindex(ds.calendar)
    return daily.reindex(columns=ds.assets)


def patent_component(ds, key: str, fw_lag_years: int = 5) -> pd.DataFrame:
    """Single patent metric as a daily panel (for diagnostics / factor screening)."""
    if not PATENT_PATH.exists():
        return pd.DataFrame(np.nan, index=ds.calendar, columns=ds.assets)
    pat = load_patents(ds.assets)
    if pat.empty:
        return pd.DataFrame(np.nan, index=ds.calendar, columns=ds.assets)
    months = pd.date_range(pat["month"].min(), ds.calendar[-1], freq="ME")
    m = monthly_patent_metrics(pat, months)
    if key == "citation":
        raw = np.log1p(m["cit_mean"].fillna(0))
    elif key == "inventors":
        raw = np.log1p(m["inventor_mean"].fillna(0))
    elif key == "invention_ratio":
        raw = m["invention_ratio"]
    elif key == "count":
        raw = np.log1p(m["n"])
    elif key == "fw_citation":
        raw = np.log1p(m["fw_mean"].shift(fw_lag_years * 12))
    else:
        raise ValueError(key)
    raw = raw.where(m["n"] >= 1)
    daily = raw.reindex(raw.index.union(ds.calendar)).sort_index().ffill().reindex(ds.calendar)
    return daily.reindex(columns=ds.assets)
