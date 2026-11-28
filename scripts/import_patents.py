#!/usr/bin/env python
"""Import the patent pickle into a slim parquet table.

The source pickle is ~820 MB; we keep only the columns needed for factor
construction and normalise the stock code to the local ``000001.SZ`` key.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.config import CURATED_DIR, LEGACY_DIR, PATENT_SOURCE  # noqa: E402
from alphalab.data.store import read_table, write_table  # noqa: E402

KEEP = [
    "stock_code",
    "declare_code",
    "declare_date",
    "ptype_code",
    "country",
    "review_days",
    "inventor_num",
    "cit_quantity",
    "patcited_quantity",
    "fw_cit_quantity",
    "patentee_life",
    "is_valid",
]


def main() -> None:
    src = PATENT_SOURCE / "pt_stk_information_st_intl.pkl"
    if not src.exists():
        raise FileNotFoundError(src)
    print(f"reading {src} ...")
    df = pd.read_pickle(src)
    print(f"raw shape: {df.shape}")
    cols = [c for c in KEEP if c in df.columns]
    df = df[cols].copy()

    df["stock_code"] = df["stock_code"].astype(str).str.split(".").str[0].str.zfill(6)
    df["declare_date"] = pd.to_datetime(df["declare_date"], errors="coerce")
    df = df.dropna(subset=["stock_code", "declare_date"])
    for col in ("ptype_code", "review_days", "inventor_num", "cit_quantity",
                "patcited_quantity", "fw_cit_quantity", "patentee_life", "is_valid"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    stocks = read_table(LEGACY_DIR / "stocks.parquet")
    code_map = dict(zip(stocks["code6"], stocks["asset"]))
    df["asset"] = df["stock_code"].map(code_map)
    matched = df["asset"].notna().sum()
    print(f"rows={len(df)}  matched={matched} ({matched / len(df):.1%})  assets={df['asset'].nunique()}")
    df = df.dropna(subset=["asset"])

    write_table(df, CURATED_DIR / "patents.parquet")

    counts = (
        df.groupby("stock_code")
        .agg(n_patents=("declare_code", "nunique"), first_date=("declare_date", "min"), last_date=("declare_date", "max"))
        .reset_index()
    )
    write_table(counts, CURATED_DIR / "patent_stocks.parquet")
    print(f"patents rows -> {len(df)}  stocks -> {len(counts)}")
    print(df.groupby("ptype_code").size().to_string())


if __name__ == "__main__":
    main()
