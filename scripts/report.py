#!/usr/bin/env python
"""Render a Markdown + PNG report from ``run_factor.py`` outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.config import REPORT_DIR  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti TC", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def _fmt(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    pct = {"ls_gross_ann", "ls_ann", "ls_mdd", "cost_drag_ann", "turnover_ann", "top_excess_ann"}
    three = {"ic_mean", "icir", "ic_pos", "ic_t"}
    for c in cols:
        if c not in out.columns or c in ("factor", "category", "horizon"):
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce")
        if c in pct:
            out[c] = out[c].map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
        elif c in three:
            out[c] = out[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
        else:
            out[c] = out[c].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="pilot_v1")
    parser.add_argument("--horizon", type=int, default=20)
    args = parser.parse_args()

    summary_path = REPORT_DIR / f"factor_summary_{args.tag}.csv"
    if not summary_path.exists():
        raise SystemExit(f"missing {summary_path}; run scripts/run_factor.py first")
    summary = pd.read_csv(summary_path)

    fig_dir = REPORT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# 因子评估报告 · {args.tag}", ""]
    lines.append(f"生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}")
    lines.append("")

    h = args.horizon
    view = summary[summary["horizon"] == h].copy()
    view = view.sort_values("ls_sharpe", ascending=False)
    cols = ["factor", "category", "ic_mean", "icir", "ic_pos", "ic_t", "ls_gross_ann", "ls_ann", "ls_sharpe", "ls_mdd", "cost_drag_ann", "turnover_ann", "top_excess_ann"]
    lines.append(f"## 持有期 {h} 天")
    lines.append("")
    lines.append(_fmt(view[cols], cols).to_markdown(index=False))
    lines.append("")

    # --- long-short NAV
    ls_path = REPORT_DIR / f"series_{args.tag}" / "long_short.parquet"
    if ls_path.exists():
        ls = pd.read_parquet(ls_path)
        subset = ls[ls["horizon"] == h]
        top = view.head(6)["factor"].tolist()
        plt.figure(figsize=(12, 6))
        for factor in top:
            s = subset[subset["factor"] == factor].set_index("date")["ls"].sort_index()
            if s.empty:
                continue
            nav = (1 + s.fillna(0)).cumprod()
            plt.plot(nav.index, nav.values, label=factor, linewidth=1.4)
        plt.axhline(1.0, color="gray", linewidth=0.8)
        plt.title(f"多空净值（Q10-Q1，扣费后，持有期 {h} 天）")
        plt.legend(fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        nav_path = fig_dir / f"ls_nav_{args.tag}_h{h}.png"
        plt.savefig(nav_path, dpi=130)
        plt.close()
        lines.append(f"![多空净值](figures/{nav_path.name})")
        lines.append("")

    # --- IC decay
    plt.figure(figsize=(10, 5))
    for factor in view["factor"].tolist():
        sub = summary[summary["factor"] == factor].sort_values("horizon")
        plt.plot(sub["horizon"], sub["ic_mean"], marker="o", label=factor, linewidth=1.2)
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.title("IC 均值随持有期变化")
    plt.xlabel("持有期（交易日）")
    plt.ylabel("Rank IC 均值")
    plt.legend(fontsize=7, ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    ic_path = fig_dir / f"ic_decay_{args.tag}.png"
    plt.savefig(ic_path, dpi=130)
    plt.close()
    lines.append(f"![IC衰减](figures/{ic_path.name})")
    lines.append("")

    if args.tag.startswith("full_market"):
        caveats = [
            "- 全市场 PIT：主板/创业板/科创板，逐日剔除未上市、停牌、ST、上市不足 120 日；北交所/新三板未纳入。",
            "- 多空收益已扣双边成本：`2 × 换手 × 0.2%`；`ls_gross_ann` 为扣费前。",
            "- 未建模涨跌停、成交额约束、冲击成本；组合等权。",
            "- ICIR 为原始 `mean/std`；t 值未做 Newey-West。",
        ]
    elif args.tag.startswith("index_"):
        caveats = [
            "- 指数成分按半年快照动态变化，无成分幸存者偏差；首次快照 2016-06-30 之前不回溯。",
            "- 多空收益已扣双边成本：`2 × 换手 × 0.2%`；`ls_gross_ann` 为扣费前。",
            "- 未建模涨跌停、成交额约束、冲击成本；组合等权。",
            "- ICIR 为原始 `mean/std`；t 值未做 Newey-West。",
        ]
    else:
        caveats = [
            "- 多空收益已扣双边成本：`2 × 换手 × 0.2%`；`ls_gross_ann` 为扣费前。",
            "- 未建模涨跌停、成交额约束、冲击成本；组合等权。",
            "- ICIR 为原始 `mean/std`；t 值未做 Newey-West。",
        ]
    lines += ["## 口径与限制", ""] + caveats + [
        "",
        "完整明细见 `data/reports/factor_summary_" + args.tag + ".csv`。",
    ]

    out = REPORT_DIR / f"report_{args.tag}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
