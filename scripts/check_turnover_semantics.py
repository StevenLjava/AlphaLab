#!/usr/bin/env python
"""Reverse-engineer the semantics of the local turnover panel.

The local panel has no documentation; we compare it with Eastmoney daily turnover
(``f61``) and its 20-day mean / sum on a sample of stocks.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "data" / "legacy"
REPORTS = ROOT / "data" / "reports"

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"


def secid(code: str) -> str:
    num, suffix = code.split(".")
    market = "1" if suffix == "SH" else "0"
    return f"{market}.{num}"


def fetch_daily_turnover(code: str, start: str = "20240101", end: str = "20241231") -> pd.DataFrame:
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "secid": secid(code),
        "ut": "fa5fd1943c7b386f172d6893dbfba10b",
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": 101,
        "fqt": 2,
        "beg": start,
        "end": end,
    }
    resp = requests.get(url, params=params, headers={"User-Agent": UA, "Referer": "https://quote.eastmoney.com/"}, timeout=20)
    resp.raise_for_status()
    js = resp.json()
    data = (js.get("data") or {}).get("klines") or []
    rows = []
    for line in data:
        parts = line.split(",")
        rows.append({"date": pd.Timestamp(parts[0]), "turnover_em": float(parts[10])})
    return pd.DataFrame(rows)


def main() -> None:
    stocks = pd.read_parquet(LEGACY / "stocks.parquet")
    turnover = pd.read_parquet(LEGACY / "turnover_20.parquet")
    picks = (
        stocks[stocks.board == "主板"].asset.head(10).tolist()
        + stocks[stocks.board == "创业板"].asset.head(5).tolist()
        + stocks[stocks.board == "科创板"].asset.head(5).tolist()
    )
    rows = []
    for code in picks:
        try:
            em = fetch_daily_turnover(code)
            if em.empty:
                continue
            em = em.set_index("date").sort_index()
            em["mean20"] = em["turnover_em"].rolling(20).mean()
            em["sum20"] = em["turnover_em"].rolling(20).sum()
            local = turnover[code].reindex(em.index)
            tmp = pd.DataFrame({"local": local, "daily": em["turnover_em"], "mean20": em["mean20"], "sum20": em["sum20"]}).dropna()
            if len(tmp) < 30:
                continue
            row = {"asset": code, "n": len(tmp), "local_median": tmp["local"].median()}
            for c in ("daily", "mean20", "sum20"):
                row[f"corr_{c}"] = tmp["local"].corr(tmp[c])
                row[f"ratio_{c}"] = (tmp["local"] / tmp[c].replace(0, np.nan)).median()
            rows.append(row)
            time.sleep(0.15)
        except Exception as exc:  # noqa: BLE001
            print("skip", code, exc)

    df = pd.DataFrame(rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS / "turnover_semantics.csv", index=False, encoding="utf-8-sig")
    if df.empty:
        print("no data")
        return
    summary = df[["corr_daily", "corr_mean20", "corr_sum20", "ratio_daily", "ratio_mean20", "ratio_sum20"]].median()
    lines = [
        "# turnover_20 口径核对",
        "",
        f"样本：{len(df)} 只股票，2024 年；对比公开日线换手率。",
        "",
        "| 候选口径 | 中位相关系数 | 中位比值 local / 候选 |",
        "|---|---:|---:|",
        f"| 当日换手率 | {summary['corr_daily']:.4f} | {summary['ratio_daily']:.3f} |",
        f"| 20 日均值 | {summary['corr_mean20']:.4f} | {summary['ratio_mean20']:.3f} |",
        f"| 20 日累计 | {summary['corr_sum20']:.4f} | {summary['ratio_sum20']:.3f} |",
        "",
        "> 相关系数最高、比值最接近 1 的口径即为 local 的实际口径。",
    ]
    (REPORTS / "turnover_semantics.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
