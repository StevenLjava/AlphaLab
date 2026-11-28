"""Shared helpers for the Streamlit app."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = DATA / "reports"
CURATED = DATA / "curated"
DOCS = ROOT / "docs"

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti TC", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


@st.cache_data(show_spinner=False)
def read_csv(path: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", **kwargs)


@st.cache_data(show_spinner=False)
def read_parquet(path: str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns)


@st.cache_data(show_spinner=False)
def read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def exists(path: Path) -> bool:
    return Path(path).exists()


def latest_summary() -> pd.DataFrame:
    path = REPORTS / "factor_summary_full_market.csv"
    return read_csv(str(path)) if path.exists() else pd.DataFrame()


def neutral_summary() -> pd.DataFrame:
    path = REPORTS / "factor_summary_full_market_neut_all.csv"
    if not path.exists():
        path = REPORTS / "factor_summary_full_market_neut.csv"
    return read_csv(str(path)) if path.exists() else pd.DataFrame()


def industry_map() -> pd.DataFrame:
    path = DATA / "legacy" / "industry_map.parquet"
    return read_parquet(str(path)) if path.exists() else pd.DataFrame()
