"""Build the pilot universe: ~500 stocks, stratified by CITIC level-1 industry.

Rules
-----
* reference date = last date with market cap (clipped to today)
* eligible: A-share boards (main / ChiNext / STAR / BSE), listed, not ST,
  has price & market cap, at least ``min_history`` valid trading days
* industry = last valid CITIC code on/before reference date
* allocation proportional to industry size (largest remainder, min 1)
* within an industry pick evenly spaced ranks by market cap, so the sample keeps
  both mega caps and small caps instead of only the top names
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphalab.config import CURATED_DIR, LEGACY_DIR, REPORT_DIR
from alphalab.data.store import read_table, read_wide, write_table

BOARDS = {"主板", "创业板", "科创板", "北交所"}
FULL_BOARDS = {"主板", "创业板", "科创板"}
ALL_BOARDS = {"主板", "创业板", "科创板", "北交所"}
MIN_HISTORY = 120


def _last_value(df: pd.DataFrame, ref: pd.Timestamp, limit: int | None = None) -> pd.Series:
    """Last non-null value per column on/before ``ref``."""
    sub = df.loc[:ref]
    if limit:
        sub = sub.ffill(limit=limit)
    else:
        sub = sub.ffill()
    return sub.iloc[-1]


def full_market_assets(boards: set[str] = FULL_BOARDS) -> list[str]:
    """All A-share board stocks (excludes 新三板 and the single '其他')."""
    stocks = read_table(LEGACY_DIR / "stocks.parquet")
    return stocks[stocks["board"].isin(boards)]["asset"].tolist()


def load_reference_date() -> pd.Timestamp:
    mv = pd.read_parquet(LEGACY_DIR / "market_cap.parquet", columns=["000001.SZ"])
    ref = mv.index.max()
    today = pd.Timestamp.today().normalize()
    return min(ref, today)


def eligible_universe(ref: pd.Timestamp) -> pd.DataFrame:
    stocks = read_table(LEGACY_DIR / "stocks.parquet").set_index("asset")
    mv = read_wide(LEGACY_DIR / "market_cap.parquet", end=str(ref.date()))
    close = read_wide(LEGACY_DIR / "prices_close_adj.parquet", end=str(ref.date()))
    is_st = read_wide(LEGACY_DIR / "is_st.parquet", end=str(ref.date()))
    ind = read_wide(LEGACY_DIR / "industry_code.parquet", end=str(ref.date()))
    ind_map = read_table(LEGACY_DIR / "industry_map.parquet").set_index("code")["industry_name"]

    mv_last = _last_value(mv, ref, limit=20)
    close_last = _last_value(close, ref, limit=20)
    st_last = _last_value(is_st, ref, limit=20)
    ind_last = _last_value(ind, ref)
    n_days = close.notna().sum()

    df = stocks.copy()
    df["market_cap"] = mv_last
    df["close"] = close_last
    df["n_days"] = n_days
    df["is_st"] = st_last.fillna(0).astype(int)
    df["industry_code"] = ind_last.round().astype("Int64")
    df["industry_name"] = df["industry_code"].map(ind_map)

    mask = (
        df["board"].isin(BOARDS)
        & df["market_cap"].notna()
        & (df["market_cap"] > 0)
        & df["close"].notna()
        & (df["n_days"] >= MIN_HISTORY)
        & (df["is_st"] == 0)
        & df["industry_name"].notna()
    )
    out = df[mask].copy()
    out["ref_date"] = ref
    return out.sort_values("market_cap", ascending=False)


def allocate(counts: pd.Series, n_total: int) -> dict[str, int]:
    """Largest-remainder allocation, floor 1 per industry, capped by availability."""
    counts = counts[counts > 0].sort_values(ascending=False)
    if len(counts) > n_total:
        raise ValueError("more industries than target size")
    total = counts.sum()
    quota = counts / total * n_total
    alloc = pd.Series(np.floor(quota), index=counts.index).astype(int).clip(lower=1)

    while alloc.sum() > n_total:
        cand = alloc[alloc > 1].index
        if len(cand) == 0:
            break
        k = (alloc[cand] - quota[cand]).idxmax()
        alloc[k] -= 1

    remainder = (quota - np.floor(quota)).sort_values(ascending=False)
    for k in remainder.index:
        if alloc.sum() >= n_total:
            break
        if alloc[k] < counts[k]:
            alloc[k] += 1

    for k in counts.index:
        if alloc.sum() >= n_total:
            break
        if alloc[k] < counts[k]:
            alloc[k] += 1

    return alloc.to_dict()


def stratified_sample(universe: pd.DataFrame, n_total: int = 500, patent_stocks: set[str] | None = None) -> pd.DataFrame:
    counts = universe.groupby("industry_name").size()
    alloc = allocate(counts, n_total)

    picks = []
    for industry, k in alloc.items():
        sub = universe[universe["industry_name"] == industry].sort_values("market_cap", ascending=False)
        if k >= len(sub):
            chosen = sub.copy()
        else:
            idx = np.linspace(0, len(sub) - 1, k).round().astype(int)
            chosen = sub.iloc[sorted(set(idx))].copy()
        picks.append(chosen)

    sample = pd.concat(picks, ignore_index=False)

    # guarantee at least one patent-holding name per industry where possible
    if patent_stocks:
        sample["has_patent"] = sample["code6"].isin(patent_stocks)
        pat_univ = universe[universe["code6"].isin(patent_stocks)]
        replacements = []
        for industry in sample["industry_name"].unique():
            cur = sample[sample["industry_name"] == industry]
            if cur["has_patent"].any():
                continue
            cand = pat_univ[pat_univ["industry_name"] == industry]
            if cand.empty:
                continue
            add = cand.sort_values("market_cap", ascending=False).iloc[[0]].copy()
            add["has_patent"] = True
            drop_idx = cur.sort_values("market_cap").index[-1]
            sample = sample.drop(index=drop_idx)
            replacements.append(add)
        if replacements:
            sample = pd.concat([sample] + replacements, ignore_index=False)
    else:
        sample["has_patent"] = False

    sample = sample.sort_values(["industry_name", "market_cap"], ascending=[True, False]).reset_index()
    sample["sample_id"] = np.arange(1, len(sample) + 1)
    return sample


def load_patent_stocks() -> set[str]:
    path = CURATED_DIR / "patent_stocks.parquet"
    if not path.exists():
        return set()
    df = pd.read_parquet(path)
    col = "stock_code" if "stock_code" in df.columns else df.columns[0]
    return set(df[col].astype(str).str.split(".").str[0])


def build(n_total: int = 500) -> pd.DataFrame:
    ref = load_reference_date()
    universe = eligible_universe(ref)
    sample = stratified_sample(universe, n_total, load_patent_stocks())

    write_table(universe.reset_index(), CURATED_DIR / "universe_all.parquet")
    write_table(sample, CURATED_DIR / "universe_500.parquet")

    summary = {
        "reference_date": str(ref.date()),
        "eligible": int(len(universe)),
        "sample": int(len(sample)),
        "boards": sample["board"].value_counts().to_dict(),
        "industries": int(sample["industry_name"].nunique()),
        "industry_counts": sample["industry_name"].value_counts().to_dict(),
        "market_cap_median_wan": float(sample["market_cap"].median()),
        "patent_names": int(sample["has_patent"].sum()),
        "min_history_days": MIN_HISTORY,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "universe_500_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return sample


if __name__ == "__main__":
    s = build()
    print(s[["asset", "name", "industry_name", "market_cap"]].head(15).to_string())
    print(f"\nsample={len(s)} industries={s['industry_name'].nunique()} eligible={len(eligible_universe(load_reference_date()))}")
