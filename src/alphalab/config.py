"""Project-wide paths and research defaults."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("ALPHALAB_DATA_ROOT", str(PROJECT_ROOT / "data")))

# --- optional external sources (override via env vars) ----------------------------
LEGACY_SOURCE = Path(os.environ.get("ALPHALAB_LEGACY_SOURCE", str(DATA_ROOT / "external" / "legacy")))
PATENT_SOURCE = Path(os.environ.get("ALPHALAB_PATENT_SOURCE", str(DATA_ROOT / "external" / "patents")))
IFIND_SOURCE = Path(os.environ.get("ALPHALAB_IFIND_SOURCE", str(DATA_ROOT / "external" / "ifind")))

# --- local store ------------------------------------------------------------------
LEGACY_DIR = DATA_ROOT / "legacy"
RAW_DIR = DATA_ROOT / "raw"
CURATED_DIR = DATA_ROOT / "curated"
REPORT_DIR = DATA_ROOT / "reports"

# --- research defaults ------------------------------------------------------------
START_DATE = "2016-01-01"
END_DATE: str | None = None  # None = latest available

HOLDING_PERIODS = (5, 10, 20, 120)
N_QUANTILES = 10
COST_ONE_WAY = 0.002  # commission + stamp duty + slippage, per side

# --- Eastmoney --------------------------------------------------------------------
EM_BASE = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EM_KLINE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
EM_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
EM_REFERER = "https://data.eastmoney.com/"
EM_PAGE_SIZE = 500
EM_SLEEP = 0.15
EM_RETRIES = 3
EM_TIMEOUT = 30

MAIN_REPORT = "RPT_F10_FINANCE_MAINFINADATA"
BALANCE_REPORT = "RPT_DMSK_FN_BALANCE"
INCOME_REPORT = "RPT_DMSK_FN_INCOME"
CASHFLOW_REPORT = "RPT_DMSK_FN_CASHFLOW"
VALUATION_REPORT = "RPT_VALUEANALYSIS_DET"

for _p in (DATA_ROOT, LEGACY_DIR, RAW_DIR, CURATED_DIR, REPORT_DIR):
    _p.mkdir(parents=True, exist_ok=True)
