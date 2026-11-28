#!/usr/bin/env python
"""Data-quality report for the pilot dataset.

Checks
------
* legacy panel shapes / date ranges / ST & suspension counts
* financial cache: periods, rows, duplicates, PIT lag (NOTICE_DATE - REPORT_DATE)
* flag the known Eastmoney bug: statement ``NOTICE_DATE`` is shifted ~1 year
* factor coverage on the 500-stock pilot
* optional online cross-check: local market cap vs Eastmoney total market cap
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.config import CURATED_DIR, LEGACY_DIR, RAW_DIR, REPORT_DIR  # noqa: E402
from alphalab.data.dataset import Dataset  # noqa: E402
from alphalab.data.providers.eastmoney import COLUMNS, EastmoneyClient, REPORTS  # noqa: E402
from alphalab.factors import REGISTRY  # noqa: E402

REPORT_LABELS = {
    "RPT_F10_FINANCE_MAINFINADATA": "main",
    "RPT_DMSK_FN_BALANCE": "balance",
    "RPT_DMSK_FN_INCOME": "income",
    "RPT_DMSK_FN_CASHFLOW": "cashflow",
}


def legacy_section(lines: list[str]) -> None:
    manifest_path = LEGACY_DIR / "manifest.json"
    lines.append("## 1. 本地面板\n")
    if not manifest_path.exists():
        lines.append("- manifest 缺失\n")
        return
    manifest = json.loads(manifest_path.read_text())
    lines.append("| 文件 | 形状 | 大小(MB) |")
    lines.append("|---|---|---|")
    for name, entry in manifest.items():
        if name.startswith("_"):
            continue
        lines.append(f"| {name} | {entry.get('shape', '')} | {entry.get('size_mb', '')} |")
    lines.append("")

    st = pd.read_parquet(LEGACY_DIR / "stocks.parquet")
    lines.append(f"- 股票数：{len(st)}（主板 {int((st.board == '主板').sum())} / 创业板 {int((st.board == '创业板').sum())} / 科创板 {int((st.board == '科创板').sum())} / 北交所 {int((st.board == '北交所').sum())} / 新三板 {int((st.board == '新三板').sum())}）")
    is_st = pd.read_parquet(LEGACY_DIR / "is_st.parquet")
    status = pd.read_parquet(LEGACY_DIR / "status.parquet")
    lines.append(f"- ST 标记：最新交易日 {int(is_st.iloc[-1].sum())} 只；status=1（正常交易）{int((status.iloc[-1] == 1).sum())} 只")
    lines.append("")


def financial_section(lines: list[str]) -> pd.DataFrame:
    lines.append("## 2. 财务缓存\n")
    rows = []
    for report_name, label in REPORT_LABELS.items():
        files = sorted((RAW_DIR / "eastmoney" / report_name).glob("*.parquet"))
        if not files:
            lines.append(f"- {label}: 无缓存")
            continue
        frames = [pd.read_parquet(f) for f in files]
        df = pd.concat(frames, ignore_index=True)
        lag = (pd.to_datetime(df["NOTICE_DATE"]) - pd.to_datetime(df["REPORT_DATE"])).dt.days
        dup = int(df.duplicated(subset=["SECUCODE", "REPORT_DATE"]).sum())
        pit_bad = int((lag < 0).sum())
        rows.append(
            {
                "report": label,
                "periods": len(files),
                "rows": len(df),
                "assets": df["SECUCODE"].nunique(),
                "cols": len(df.columns),
                "lag_median": round(float(lag.median()), 1),
                "lag_p1": round(float(lag.quantile(0.01)), 1),
                "lag_p99": round(float(lag.quantile(0.99)), 1),
                "dup": dup,
                "lag_lt_0": pit_bad,
            }
        )
    if rows:
        table = pd.DataFrame(rows)
        lines.append(table.to_markdown(index=False))
        lines.append("")
        lines.append("> 预期：`main` 年报滞后约 90–120 天；`balance/income/cashflow` 若在 470 天左右，说明公告日字段错位，只能取数值、日期一律用 `main` 对齐。")
        lines.append("")
    return pd.DataFrame(rows)


def coverage_section(lines: list[str], assets: list[str]) -> None:
    lines.append("## 3. 样本池与因子覆盖\n")
    ds = Dataset(assets=assets, start="2016-01-01")
    lines.append(f"- 面板：{ds.prices.shape[0]} 个交易日 × {ds.prices.shape[1]} 只；{ds.calendar[0].date()} ~ {ds.calendar[-1].date()}")
    mask = ds.tradable()
    lines.append(f"- 最新交易日可交易数量：{int(mask.iloc[-1].sum())}")
    recent = ds.prices.index[-20:]
    lines.append("")
    lines.append("| 因子 | 类别 | 方向 | 近20日非空率 |")
    lines.append("|---|---|---|---|")
    for name, factor in REGISTRY.items():
        try:
            panel = factor.compute(ds).reindex(recent)
            ratio = float(panel.notna().mean().mean())
        except Exception as exc:  # noqa: BLE001
            ratio = float("nan")
            lines.append(f"| {name} | {factor.category} | {factor.direction} | ERROR: {exc} |")
            continue
        lines.append(f"| {name} | {factor.category} | {factor.direction} | {ratio:.1%} |")
    lines.append("")


def online_section(lines: list[str], assets: list[str]) -> None:
    lines.append("## 4. 本地市值 vs 公开总市值（抽样）\n")
    client = EastmoneyClient()
    stocks = pd.read_parquet(LEGACY_DIR / "stocks.parquet").set_index("asset")
    mv = pd.read_parquet(LEGACY_DIR / "market_cap.parquet")
    sample = [a for a in ["600519.SH", "000001.SZ", "300750.SZ", "000002.SZ", "601318.SH"] if a in stocks.index]
    rows = []
    for asset in sample:
        code = stocks.loc[asset, "code6"]
        for date in ["2024-12-31", "2020-12-31"]:
            if pd.Timestamp(date) not in mv.index:
                continue
            local = float(mv.loc[pd.Timestamp(date), asset]) * 1e4
            try:
                js = client._get(
                    {
                        "reportName": "RPT_VALUEANALYSIS_DET",
                        "columns": "SECURITY_CODE,TRADE_DATE,TOTAL_MARKET_CAP",
                        "filter": f'(SECURITY_CODE="{code}")(TRADE_DATE=\'{date}\')',
                        "pageNumber": 1,
                        "pageSize": 5,
                    }
                )
                data = (js.get("result") or {}).get("data") or []
                remote = float(data[0]["TOTAL_MARKET_CAP"]) if data else np.nan
            except Exception:  # noqa: BLE001
                remote = np.nan
            diff = (local - remote) / remote if remote and not np.isnan(remote) else np.nan
            rows.append({"asset": asset, "date": date, "local_wan": round(local / 1e4, 2), "eastmoney_yuan": remote, "diff": f"{diff:.4%}" if pd.notna(diff) else "n/a"})
    lines.append(pd.DataFrame(rows).to_markdown(index=False))
    lines.append("")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="also cross-check market cap against Eastmoney")
    parser.add_argument("--universe", default=str(CURATED_DIR / "universe_500.parquet"))
    args = parser.parse_args()

    lines = ["# 数据校验报告", "", f"生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}", ""]
    legacy_section(lines)
    financial_section(lines)

    universe = pd.read_parquet(args.universe)
    assets = universe["asset"].tolist()
    coverage_section(lines, assets)
    if args.online:
        online_section(lines, assets)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "data_validation_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
