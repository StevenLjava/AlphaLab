import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.sections import (  # noqa: E402
    render_backtest,
    render_data_overview,
    render_factor_analysis,
    render_index_compare,
)

st.set_page_config(page_title="AlphaLab · 全市场因子研究", layout="wide")

st.title("📈 AlphaLab · 全市场因子研究")

with st.sidebar:
    st.header("AlphaLab")
    st.caption("全市场 PIT · 16 因子 · 事件回测")
    st.markdown("---")
    st.caption("全市场 PIT · 16 因子 · 事件驱动回测")

module = st.radio(
    "模块",
    ["数据概览", "因子分析", "指数对比", "组合回测"],
    horizontal=True,
    label_visibility="collapsed",
)
st.divider()

if module == "数据概览":
    render_data_overview()
elif module == "因子分析":
    render_factor_analysis()
elif module == "指数对比":
    render_index_compare()
else:
    render_backtest()

st.caption("仅供研究，不构成投资建议。")
