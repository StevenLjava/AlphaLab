"""One-page sections for the AlphaLab frontend.

Each renderer is called from ``app/AlphaLab.py``; controls live inside the
section body (not the sidebar) so switching modules does not clutter the page.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app.utils import CURATED, DATA, REPORTS, latest_summary, neutral_summary, read_csv, read_parquet, read_text


# --------------------------------------------------------------------- data
def render_data_overview() -> None:
    st.subheader("数据概览")
    ts_path = REPORTS / "universe_full_timeseries.csv"
    if ts_path.exists():
        ts = read_csv(str(ts_path))
        ts["date"] = pd.to_datetime(ts["date"])
        st.markdown("**全市场可投资域（PIT 逐日过滤）**")
        st.line_chart(ts.set_index("date")["n_assets"], height=260)
        st.caption("过滤：上市、停牌、ST、上市不足 120 日、行业非空；主板/创业板/科创板。")

    uni_path = CURATED / "universe_full.parquet"
    if uni_path.exists():
        uni = read_parquet(str(uni_path))
        imap_path = DATA / "legacy" / "industry_map.parquet"
        if imap_path.exists():
            imap = read_parquet(str(imap_path))
            uni = uni.merge(imap[["code", "industry_name"]], left_on="industry_code", right_on="code", how="left")
        ref = uni["ref_date"].iloc[0] if "ref_date" in uni.columns and len(uni) else ""
        st.markdown(f"**最新可投资域：{len(uni):,} 只**（{ref}）")
        c1, c2 = st.columns([2, 3])
        boards = sorted(uni["board"].dropna().unique().tolist())
        sel_boards = c1.multiselect("板块", boards, default=boards)
        query = c2.text_input("搜索代码/名称", "")
        shown = uni[uni["board"].isin(sel_boards)]
        if query:
            shown = shown[
                shown["asset"].str.contains(query, case=False) | shown["name"].str.contains(query, case=False)
            ]
        cols = [c for c in ["asset", "name", "board", "industry_name", "ref_date"] if c in shown.columns]
        st.dataframe(shown[cols].head(500), width="stretch", hide_index=True)
        st.caption(f"显示 {min(len(shown), 500):,} / {len(shown):,} 只")
    else:
        st.info("universe_full.parquet 尚未生成。")

    st.markdown("**数据校验**")
    for name, path in [
        ("研究面板校验", REPORTS / "data_validation_report.md"),
        ("指数成分/权重校验", REPORTS / "ifind_validation.md"),
        ("指数权重复刻校验", REPORTS / "index_weight_check.md"),
    ]:
        if path.exists():
            with st.expander(name):
                st.markdown(read_text(str(path)))


# --------------------------------------------------------------------- factors
def render_factor_analysis() -> None:
    st.subheader("因子分析")
    base = latest_summary()
    if base.empty:
        st.info("还没有全市场因子结果，先运行 `python scripts/run_factor.py --full-market`。")
        return

    neutral = neutral_summary()
    c1, c2, c3 = st.columns([1, 2, 2])
    use_neutral = c1.toggle("行业中性化", value=False, disabled=neutral.empty)
    summary = neutral if (use_neutral and not neutral.empty) else base

    factors = summary["factor"].dropna().unique().tolist()
    factor = c2.selectbox("因子", factors)
    horizons = sorted(summary["horizon"].dropna().unique().tolist())
    horizon = c3.selectbox("持有期（交易日）", horizons, index=horizons.index(20) if 20 in horizons else 0)

    row = summary[(summary["factor"] == factor) & (summary["horizon"] == horizon)]
    if row.empty:
        st.warning("该因子/持有期没有结果")
        return
    r = row.iloc[0]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("IC 均值", f"{r.ic_mean:.3f}")
    m2.metric("ICIR", f"{r.icir:.3f}")
    m3.metric("多空净年化", f"{r.ls_ann:+.1%}")
    m4.metric("夏普", f"{r.ls_sharpe:.2f}")
    m5.metric("最大回撤", f"{r.ls_mdd:.1%}")
    st.caption(
        f"IC>0 占比 {r.ic_pos:.1%}；年化换手 {r.turnover_ann:.0%}；"
        f"年化成本 {r.cost_drag_ann:.1%}；平均股票数 {r.avg_names:.0f}"
    )

    st.markdown("**IC 随持有期变化**")
    sub = summary[summary["factor"] == factor].sort_values("horizon")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(sub["horizon"], sub["ic_mean"], marker="o")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("持有期（交易日）")
    ax.set_ylabel("Rank IC 均值")
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    series_dir = REPORTS / ("series_full_market_neut_all" if use_neutral else "series_full_market")
    ls_path = series_dir / "long_short.parquet"
    q_path = series_dir / "quantile.parquet"

    st.markdown("**多空净值（Q10-Q1）**")
    if ls_path.exists():
        ls = read_parquet(str(ls_path))
        s = ls[(ls["factor"] == factor) & (ls["horizon"] == horizon)].set_index("date")["ls"].sort_index()
        if len(s):
            st.line_chart((1 + s.fillna(0)).cumprod(), height=280)
        else:
            st.info("该组合没有净值序列")
    else:
        st.info("净值序列尚未生成")

    st.markdown("**分组累计收益**")
    if q_path.exists():
        q = read_parquet(str(q_path))
        q = q[(q["factor"] == factor) & (q["horizon"] == horizon)]
        if len(q):
            pv = q.pivot(index="date", columns="quantile", values="ret").sort_index()
            st.line_chart((1 + pv.fillna(0)).cumprod(), height=300)
        else:
            st.info("该组合没有分组收益")
    else:
        st.info("分组收益尚未生成")

    with st.expander("全部因子明细"):
        st.dataframe(summary[summary["horizon"] == horizon], width="stretch", hide_index=True)


# --------------------------------------------------------------------- index
def render_index_compare() -> None:
    st.subheader("指数对比")
    sources = {
        "全市场": REPORTS / "factor_summary_full_market.csv",
        "中证1000": REPORTS / "factor_summary_index_csi1000.csv",
        "中证500": REPORTS / "factor_summary_index_csi500.csv",
        "沪深300": REPORTS / "factor_summary_index_hs300.csv",
    }
    frames = []
    for label, path in sources.items():
        if path.exists():
            df = read_csv(str(path))
            df["universe"] = label
            frames.append(df)
    if not frames:
        st.info("还没有指数/全市场结果")
        return

    all_df = pd.concat(frames, ignore_index=True)
    c1, c2 = st.columns(2)
    hs = sorted(all_df["horizon"].unique())
    h = c1.selectbox("持有期", hs, index=hs.index(20) if 20 in hs else 0)
    view = all_df[all_df["horizon"] == h]
    factors = sorted(view["factor"].unique())
    factor = c2.selectbox("因子", factors)

    pivot = view[view["factor"] == factor].pivot_table(index="universe", columns="factor", values="ls_ann")
    pivot = pivot.reindex([u for u in sources if u in pivot.index])
    st.markdown(f"**{factor} · 多空净年化（{h} 日）**")
    st.bar_chart(pivot, height=300)

    show = view[["universe", "factor", "ic_mean", "icir", "ls_ann", "ls_sharpe", "ls_mdd", "turnover_ann"]].copy()
    for c in ("ls_ann", "ls_mdd", "turnover_ann"):
        show[c] = show[c].map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
    for c in ("ic_mean", "icir"):
        show[c] = show[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
    show["ls_sharpe"] = show["ls_sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    st.dataframe(show, width="stretch", hide_index=True)

    st.markdown(
        """
        - 低换手、反转、小市值在中证1000 里还接近全市场，到中证500/沪深300 快速衰减。
        - 低换手是唯一四个池子都为正的因子；但在沪深300 内只剩约 +3%/年。
        - 低 PB / 低 PCF 在指数内接近 0 或为负，说明价值因子的行业/市值暴露较重。
        """
    )
    if (REPORTS / "index_weight_check.md").exists():
        with st.expander("权重复刻校验"):
            st.markdown(read_text(str(REPORTS / "index_weight_check.md")))


# --------------------------------------------------------------------- backtest
def render_backtest() -> None:
    st.subheader("组合回测")
    metrics_path = REPORTS / "composite_metrics.csv"
    if not metrics_path.exists():
        st.info("还没有组合回测结果，先运行 `python scripts/run_composite.py`。")
        return

    metrics = read_csv(str(metrics_path))
    c1, c2 = st.columns(2)
    strategies = metrics["strategy"].dropna().unique().tolist()
    strategy = c1.selectbox("策略", strategies)
    constrained = c2.toggle("启用涨跌停/停牌/成交额约束", value=True)

    row = metrics[(metrics["strategy"] == strategy) & (metrics["constraints"] == constrained)]
    if row.empty:
        st.warning("没有匹配结果")
        return
    r = row.iloc[0]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("年化收益", f"{r.ann_ret:+.1%}")
    m2.metric("夏普", f"{r.sharpe:.2f}")
    m3.metric("最大回撤", f"{r.mdd:.1%}")
    m4.metric("年化换手", f"{r.turnover_ann:.0%}")
    m5.metric("平均持仓", f"{r.avg_positions:.0f}")
    st.caption(
        f"调仓 {int(r.n_rebalances)} 次；买入失败 {int(r.failed_buys)}；卖出失败 {int(r.failed_sells)}；"
        f"涨停跳过 {int(r.limit_up_skips)}；跌停跳过 {int(r.limit_down_skips)}；"
        f"停牌跳过 {int(r.suspension_skips)}；成交额截断 {int(r.amount_capped)}"
    )

    nav_path = REPORTS / "composite_nav.parquet"
    if nav_path.exists():
        nav = read_parquet(str(nav_path))
        s = nav[(nav["strategy"] == strategy) & (nav["constraints"] == constrained)].set_index("date")["nav"].sort_index()
        if len(s):
            st.markdown("**净值曲线**")
            st.line_chart(s, height=320)

    st.markdown("**全部策略对照**")
    view = metrics[
        [
            "strategy", "constraints", "ann_ret", "sharpe", "mdd", "turnover_ann",
            "avg_positions", "failed_buys", "failed_sells", "amount_capped",
        ]
    ].copy()
    for c in ("ann_ret", "mdd", "turnover_ann"):
        view[c] = view[c].map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
    view["sharpe"] = view["sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    view["constraints"] = view["constraints"].map(lambda x: "约束" if x else "无约束")
    st.dataframe(view, width="stretch", hide_index=True)

    w_path = REPORTS / "composite_weights.parquet"
    if w_path.exists():
        st.markdown("**IC 加权权重（滚动 252 日）**")
        w = read_parquet(str(w_path))
        if len(w):
            pv = w.pivot(index="date", columns="factor", values="weight").sort_index()
            st.line_chart(pv, height=260)

    t_path = REPORTS / "composite_trades_combo_ic.parquet"
    if t_path.exists():
        st.markdown("**combo_ic 最新交易**")
        tr = read_parquet(str(t_path))
        if len(tr):
            st.dataframe(tr.tail(30), width="stretch", hide_index=True)

    if (REPORTS / "composite_summary.csv").exists():
        st.markdown("**多因子统计评估（20 日）**")
        st.dataframe(read_csv(str(REPORTS / "composite_summary.csv")), width="stretch", hide_index=True)

    st.divider()
    st.markdown("### 容量 / 对冲 / 融券压力测试")

    cap_path = REPORTS / "capacity_metrics.csv"
    if cap_path.exists():
        cap = read_csv(str(cap_path))
        show = cap.copy()
        show["initial_cash"] = show["initial_cash"].map(lambda x: f"{x/1e8:.0f} 亿")
        for c in ("ann_ret", "mdd"):
            show[c] = show[c].map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
        show["sharpe"] = show["sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
        st.markdown("**10 亿容量测试**")
        st.dataframe(show, width="stretch", hide_index=True)

    risk_path = REPORTS / "risk_constraints_metrics.csv"
    if risk_path.exists():
        risk = read_csv(str(risk_path))
        view = risk.copy()
        for c in ("ann_ret", "mdd"):
            view[c] = view[c].map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
        view["sharpe"] = view["sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
        st.markdown("**行业/个股约束**")
        st.dataframe(view[["scheme", "ann_ret", "sharpe", "mdd", "avg_positions"]], width="stretch", hide_index=True)

    hedge_path = REPORTS / "hedge_metrics.csv"
    if hedge_path.exists():
        hedge = read_csv(str(hedge_path))
        view = hedge.copy()
        for c in ("ann", "mdd"):
            view[c] = view[c].map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
        view["sharpe"] = view["sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
        st.markdown("**多头 + 股指期货对冲（模拟）**")
        st.dataframe(view[["hedge", "ann", "sharpe", "mdd", "beta_mean"]], width="stretch", hide_index=True)
        nav_path = REPORTS / "hedge_nav.parquet"
        if nav_path.exists():
            hn = read_parquet(str(nav_path))
            st.line_chart(hn.pivot(index="date", columns="hedge", values="nav").sort_index(), height=260)

    ls_path = REPORTS / "long_short_event_metrics.csv"
    if ls_path.exists():
        ls = read_csv(str(ls_path))
        if "Unnamed: 0" in ls.columns:
            ls = ls.rename(columns={"Unnamed: 0": "leg"})
        view = ls.copy()
        for c in ("ann", "mdd"):
            view[c] = view[c].map(lambda x: f"{x:+.1%}" if pd.notna(x) else "")
        view["sharpe"] = view["sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
        st.markdown("**融券版多空事件回测（50/50，8% 借券费）**")
        st.dataframe(view, width="stretch", hide_index=True)
        nav_path = REPORTS / "long_short_event_nav.parquet"
        if nav_path.exists():
            ln = read_parquet(str(nav_path)).set_index("date")
            st.line_chart(ln[["ls", "long", "short"]], height=260)
