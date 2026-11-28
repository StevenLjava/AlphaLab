"""Factor definitions and a tiny registry.

Every factor returns a ``date x asset`` panel; direction +1 means "larger is
better", -1 means "smaller is better" (the evaluation layer uses it to align
long-short and IC signs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from alphalab.data.dataset import Dataset


@dataclass(frozen=True)
class Factor:
    name: str
    category: str
    direction: int
    compute: Callable[[Dataset], pd.DataFrame]
    description: str = ""


REGISTRY: dict[str, Factor] = {}


def register(factor: Factor) -> Factor:
    REGISTRY[factor.name] = factor
    return factor


def get(name: str) -> Factor:
    if name not in REGISTRY:
        raise KeyError(f"factor not registered: {name}; available={sorted(REGISTRY)}")
    return REGISTRY[name]


# --------------------------------------------------------------------- size
def _size(ds: Dataset) -> pd.DataFrame:
    return np.log(ds.market_cap.where(ds.market_cap > 0))


register(Factor("size", "规模", -1, _size, "ln(总市值)；小市值溢价"))


# --------------------------------------------------------------------- liquidity
def _turnover(ds: Dataset) -> pd.DataFrame:
    return np.log(ds.turnover.where(ds.turnover >= 0) + 1.0)


register(Factor("turnover", "流动性", -1, _turnover, "ln(20日换手率+1)；低换手溢价"))


# --------------------------------------------------------------------- reversal / momentum
def _ret(ds: Dataset, window: int) -> pd.DataFrame:
    px = ds.prices
    if window == 20:
        return ds.ret_20.copy()
    return px / px.shift(window) - 1.0


for _w in (5, 10, 20):
    register(
        Factor(
            f"reversal_{_w}d",
            "反转/动量",
            1,
            lambda ds, w=_w: -_ret(ds, w),
            f"-{_w}日收益率；短期反转",
        )
    )

register(Factor("momentum_120d", "反转/动量", 1, lambda ds: _ret(ds, 120), "120日动量"))


# --------------------------------------------------------------------- value
def _pcf(ds: Dataset) -> pd.DataFrame:
    pcf = ds.valuation("pcf")
    # PCF is unstable when CFO <= 0; keep positive and clip extreme tails in preprocessing
    return pcf.where(pcf > 0)


def _pb(ds: Dataset) -> pd.DataFrame:
    pb = ds.valuation("pb")
    return pb.where(pb > 0)


register(Factor("pcf", "价值", -1, _pcf, "市现率 = 市值 / 经营现金流TTM；越低越便宜"))
register(Factor("pb", "价值", -1, _pb, "市净率 = 市值 / 归母权益；越低越便宜"))


# --------------------------------------------------------------------- quality
def _roe(ds: Dataset) -> pd.DataFrame:
    return ds.fundamental_panel("ROEJQ")


def _gross_margin(ds: Dataset) -> pd.DataFrame:
    return ds.fundamental_panel("XSMLL")


register(Factor("roe", "质量", 1, _roe, "单季 ROE"))
register(Factor("gross_margin", "质量", 1, _gross_margin, "销售毛利率 XSMLL"))


def list_factors() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"name": f.name, "category": f.category, "direction": f.direction, "description": f.description}
            for f in REGISTRY.values()
        ]
    )


# --------------------------------------------------------------------- patent
from alphalab.patent import patent_count as _patent_count  # noqa: E402
from alphalab.patent import patent_quality as _patent_quality  # noqa: E402

register(
    Factor(
        "patent_quality",
        "专利",
        1,
        lambda ds: _patent_quality(ds),
        "专利质量：近3年专利数/被引均值/发明人均值/发明专利占比 的 z 均值（PIT，默认不用前向引证）",
    )
)
register(
    Factor(
        "patent_count",
        "专利",
        1,
        lambda ds: _patent_count(ds),
        "近3年专利数（log1p，PIT）",
    )
)

for _key, _label in [
    ("citation", "专利引证均值（log1p, PIT，仅后向引证）"),
    ("inventors", "发明人均值（log1p, PIT）"),
    ("invention_ratio", "发明专利占比（PIT）"),
    ("fw_citation", "前向被引均值（log1p, 滞后5年）"),
]:
    register(
        Factor(
            f"patent_{_key}",
            "专利",
            1,
            lambda ds, k=_key: __import__("alphalab.patent", fromlist=["patent_component"]).patent_component(ds, k),
            _label,
        )
    )
