# AlphaLab

A 股全市场量化因子研究系统。覆盖因子研究全链路：统一面板、因子计算、IC/分组/多空评估、行业中性化、事件驱动回测与 Streamlit 可视化。

## 亮点

- **全市场 PIT 股票池**：沪深北交易所，逐日剔除未上市、停牌、ST、上市不足 120 日
- **16 个因子**：价值、规模、流动性、反转/动量、质量、专利
- **评估体系**：Rank IC / ICIR、10 分组、Q10-Q1 真多空、换手与成本、基准超额、IC 衰减
- **行业中性化与组合约束**：行业 cap、单票 cap
- **事件驱动回测**：停牌、涨跌停、成交额、整手、次日开盘
- **多因子组合**：等权、滚动 IC 加权；容量、对冲、融券压力测试
- **Streamlit 单页**：总览 / 因子分析 / 指数对比 / 组合回测

## 结果摘要

### 全市场（20 日持有，扣双边 0.2% 成本）

| 因子 | IC | 净年化 | 夏普 | 最大回撤 |
|---|---:|---:|---:|---:|
| turnover | 0.107 | **+26.5%** | **1.21** | -21.2% |
| reversal_10d | 0.048 | +11.5% | 0.71 | -36.3% |
| size | 0.031 | +11.1% | 0.56 | -42.8% |
| reversal_20d | 0.063 | +11.0% | 0.62 | -38.5% |
| pb | 0.062 | +8.5% | 0.47 | -40.3% |
| patent_citation | 0.013 | +7.8% | 0.66 | -22.3% |
| pcf | 0.041 | +4.8% | 0.33 | -40.9% |
| reversal_5d | 0.034 | +1.1% | 0.15 | -36.5% |
| momentum_120d | -0.048 | -15.8% | -0.59 | -85.0% |

行业中性化后：turnover **+27.6% / 夏普 1.55**，pcf +10.2% / 1.12，pb +12.1% / 0.86，reversal_10d +13.0% / 0.90；size 降到 +6.4%，专利引证降到 +5.7%。

### 指数内衰减（20 日，净年化）

| 因子 | 中证1000 | 中证500 | 沪深300 |
|---|---:|---:|---:|
| turnover | +21.9% | +7.3% | +3.1% |
| size | +4.1% | -4.5% | -9.2% |
| pb | +1.9% | -3.6% | -7.6% |
| reversal_20d | +8.2% | -2.9% | -0.9% |

低换手、小市值、反转的收益主要集中在中小盘；进入沪深300 后快速衰减或反向。

### 多因子与事件回测（20 日）

| 策略 | 统计多空净年化 / 夏普 | 多头年化（事件） | 多头夏普 |
|---|---|---|---|
| combo_ic | **+29.2% / 1.65** | +6.5% | 0.42 |
| combo_eq | +26.2% / 1.42 | +5.5% | 0.36 |
| turnover | +26.5% / 1.21 | +5.9% | 0.42 |
| pb | +8.5% / 0.47 | +6.6% | 0.41 |
| reversal_20d | +11.0% / 0.62 | -2.9% | 0.01 |

多空收益主要来自空头；A 股做空受限，所以多头版只有 5–6%。

### 容量 / 对冲 / 融券

| 项目 | 结果 |
|---|---|
| 1 亿 / 10 亿 / 20 亿多头 | +6.5% / +6.2% / +5.2%；10 亿仍可用，20 亿开始衰减 |
| 行业/单票约束（1.5×/2%） | +6.3% / 0.41，改善有限 |
| 多头 + IM 对冲 | +6.5% / 0.60，回撤 -44% → -23% |
| 融券版多空（50/50，8% 借券费） | +5.1% / 0.65 |

## 快速开始

```bash
pip install -e .
streamlit run app/AlphaLab.py
```

常用命令：

```bash
# 单因子评估
python scripts/run_factor.py --full-market --tag full_market

# 多因子组合 + 事件回测
python scripts/run_composite.py

# 容量 / 对冲 / 融券压力测试
python scripts/run_capacity.py
python scripts/run_hedge.py
python scripts/run_long_short_event.py
```

## 目录

```
src/alphalab/
  config.py                 路径与回测参数
  data/                     统一面板、PIT 对齐、估值
  factors.py                因子注册表
  evaluate.py               IC / 分组 / 多空 / 换手
  composite.py              多因子等权 / IC 加权
  backtest.py               事件驱动回测
  portfolio.py              行业 / 单票约束
  index.py                  指数成分与权重
  universe.py               股票池
app/                        Streamlit 单页前端
scripts/                    命令行入口
docs/                       方法、结果与图
```

## 方法要点

- 财务指标按公告日进入面板；前向收益用复利。
- 多空为 Q10-Q1；成本按换手联动，双边 0.2%。
- 事件回测按次日开盘成交，停牌不可交易、涨停不可买、跌停不可卖。
- ICIR 为原始 `mean/std`；t 值未做 Newey-West。

详见 [docs/METHOD.md](docs/METHOD.md)、[docs/RESULTS_FULL_MARKET.md](docs/RESULTS_FULL_MARKET.md)、[docs/RESULTS_BACKTEST.md](docs/RESULTS_BACKTEST.md)、[docs/RESULTS_RISK_CAPACITY.md](docs/RESULTS_RISK_CAPACITY.md)。

## 限制

- 统计多空为等权、无资金约束；事件回测为 long-only 或 50/50 融券版。
- 未建模盘中冲击成本、融券券源、涨跌停排队、部分成交。
- 回测结果基于历史样本，不构成投资建议。
