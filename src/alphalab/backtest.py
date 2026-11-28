"""Event-driven long-only portfolio backtest with A-share execution constraints.

What is modelled
----------------
* signal at close t, execution at open t+1
* suspension (``status != 1`` or missing open)
* limit-up / limit-down at the open (board-specific thresholds)
* amount cap: max participation of a daily amount proxy
  (``market_cap * turnover / 100``; local data has no volume/amount)
* 100-share lots, commission + slippage 0.2% per side
* sell names that leave the target, buy new names with equal budget;
  existing target names are held (no trim) to keep turnover realistic

What is NOT modelled
--------------------
* intraday queue / partial fills
* stamp-duty changes over time (0.2% one-way is a conservative proxy)
* borrow / short leg (this is a long-only portfolio)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alphalab.config import LEGACY_DIR
from alphalab.data.store import read_table


@dataclass
class BacktestResult:
    nav: pd.Series
    daily_returns: pd.Series
    trades: pd.DataFrame
    metrics: dict
    diagnostics: dict = field(default_factory=dict)


class EventBacktest:
    def __init__(
        self,
        ds,
        factor: pd.DataFrame,
        top_n: int | None = 50,
        top_pct: float | None = None,
        holding_days: int = 20,
        cost: float = 0.002,
        max_participation: float = 0.10,
        universe_mask: pd.DataFrame | None = None,
        initial_cash: float = 1e8,
        enforce_constraints: bool = True,
        industry_cap: bool = False,
        max_industry_mult: float = 1.5,
        max_weight: float | None = None,
    ):
        self.ds = ds
        self.factor = factor.reindex(index=ds.calendar, columns=ds.assets)
        self.top_n = top_n
        self.top_pct = top_pct
        self.holding_days = holding_days
        self.cost = cost
        self.max_participation = max_participation
        self.initial_cash = initial_cash
        self.industry_cap = industry_cap
        self.max_industry_mult = max_industry_mult
        self.max_weight = 1.0 if max_weight is None else max_weight

        self.close = ds.prices
        self.close_ffill = self.close.ffill()
        self.open = ds.open_prices
        self.prev_close = self.close.shift(1)
        self.status = ds.status.reindex_like(self.close).fillna(0)
        self.is_st = ds.is_st.reindex_like(self.close).fillna(0)
        self.amount = (ds.market_cap * 1e4) * (ds.turnover / 100.0)

        if universe_mask is None:
            universe_mask = ds.pit_universe_mask()
        self.universe_mask = universe_mask.reindex(index=ds.calendar, columns=ds.assets).fillna(False)

        stocks = read_table(LEGACY_DIR / "stocks.parquet").set_index("asset")
        board = stocks["board"].reindex(ds.assets)
        self.threshold = pd.DataFrame(0.10, index=ds.calendar, columns=ds.assets)
        star = board == "科创板"
        chi = board == "创业板"
        self.threshold.loc[:, star] = 0.20
        self.threshold.loc[self.threshold.index >= pd.Timestamp("2020-08-24"), chi] = 0.20
        bse = board == "北交所"
        self.threshold.loc[:, bse] = 0.30

        open_ret = self.open / self.prev_close - 1.0
        self.limit_up = open_ret >= (self.threshold - 0.005)
        self.limit_down = open_ret <= (-self.threshold + 0.005)
        self.can_buy = (
            (self.status == 1)
            & (self.is_st == 0)
            & self.open.notna()
            & (self.open > 0)
            & (~self.limit_up)
            & (self.amount > 0)
        )
        self.can_sell = (self.status == 1) & self.open.notna() & (self.open > 0) & (~self.limit_down)

        if not enforce_constraints:
            # no limit / suspension / amount cap: used to quantify the constraint impact
            self.limit_up = pd.DataFrame(False, index=self.close.index, columns=self.close.columns)
            self.limit_down = pd.DataFrame(False, index=self.close.index, columns=self.close.columns)
            self.can_buy = self.open.notna() & (self.open > 0)
            self.can_sell = self.open.notna() & (self.open > 0)
            self.max_participation = 1e12

    # ------------------------------------------------------------------ run
    def run(self) -> BacktestResult:
        calendar = self.ds.calendar
        signal_dates = calendar[:: self.holding_days]
        exec_map: dict[pd.Timestamp, pd.Timestamp] = {}
        for sig in signal_dates:
            pos = calendar.get_loc(sig)
            if pos + 1 < len(calendar):
                exec_map[calendar[pos + 1]] = sig
        if not exec_map:
            raise ValueError("no rebalance dates")

        first_exec = min(exec_map)
        dates = calendar[calendar >= first_exec]

        cash = float(self.initial_cash)
        positions: dict[str, int] = {}
        nav_rows: list[tuple[pd.Timestamp, float]] = []
        trades: list[dict] = []
        diag = {
            "rebalances": 0,
            "failed_buys": 0,
            "failed_sells": 0,
            "limit_up_skips": 0,
            "limit_down_skips": 0,
            "suspension_skips": 0,
            "amount_capped": 0,
            "target_names": 0,
        }
        pos_counts: list[int] = []

        for dt in dates:
            if dt in exec_map:
                sig = exec_map[dt]
                diag["rebalances"] += 1
                signal = self.factor.loc[sig].where(self.universe_mask.loc[sig]).dropna()
                n_target = max(1, int(len(signal) * self.top_pct)) if self.top_pct else int(self.top_n or 50)
                if self.industry_cap or self.max_weight < 1.0:
                    from alphalab.portfolio import industry_capped_weights

                    ind_series = self.ds.industry.loc[sig]
                    uni = self.universe_mask.loc[sig]
                    bench = ind_series.reindex(uni[uni].index).fillna("NA").value_counts(normalize=True)
                    weights = industry_capped_weights(
                        signal,
                        ind_series,
                        bench,
                        top_pct=self.top_pct or (n_target / max(1, len(signal))),
                        max_industry_mult=self.max_industry_mult,
                        max_weight=self.max_weight,
                    )
                else:
                    weights = pd.Series(1.0 / n_target, index=signal.nlargest(n_target).index)
                target = list(weights.index)
                diag["target_names"] += len(target)
                target_set = set(target)

                # mark at open for sizing
                equity = cash
                for a, sh in positions.items():
                    px = self.open.loc[dt, a]
                    if not np.isfinite(px):
                        px = self.close_ffill.loc[dt, a]
                    if np.isfinite(px):
                        equity += sh * px

                # 1) sell names that leave the target
                for a in list(positions.keys()):
                    if a in target_set:
                        continue
                    if not bool(self.can_sell.loc[dt, a]):
                        diag["failed_sells"] += 1
                        if bool(self.limit_down.loc[dt, a]):
                            diag["limit_down_skips"] += 1
                        else:
                            diag["suspension_skips"] += 1
                        continue
                    px = float(self.open.loc[dt, a])
                    sh = positions.pop(a)
                    proceeds = sh * px * (1 - self.cost)
                    cash += proceeds
                    trades.append(
                        {"date": dt, "asset": a, "side": "sell", "shares": sh, "price": px, "value": proceeds, "reason": "rebalance_out"}
                    )

                # 2) buy new target names with equal budget
                for a in target:
                    if a in positions:
                        continue
                    if not bool(self.can_buy.loc[dt, a]):
                        diag["failed_buys"] += 1
                        if bool(self.limit_up.loc[dt, a]):
                            diag["limit_up_skips"] += 1
                        else:
                            diag["suspension_skips"] += 1
                        continue
                    px = float(self.open.loc[dt, a])
                    budget_a = equity * float(weights.get(a, 0.0))
                    if not np.isfinite(budget_a) or budget_a <= 0:
                        continue
                    cap_value = self.max_participation * float(self.amount.loc[dt, a])
                    if not np.isfinite(cap_value):
                        cap_value = np.inf
                    spend = min(budget_a, cash, cap_value)
                    if not np.isfinite(spend) or spend <= 0:
                        continue
                    if cap_value < budget_a and spend < budget_a * 0.99:
                        diag["amount_capped"] += 1
                    shares = int(spend / (px * (1 + self.cost)) / 100) * 100
                    if shares <= 0:
                        diag["failed_buys"] += 1
                        continue
                    cost_cash = shares * px * (1 + self.cost)
                    cash -= cost_cash
                    positions[a] = shares
                    trades.append(
                        {"date": dt, "asset": a, "side": "buy", "shares": shares, "price": px, "value": cost_cash, "reason": "rebalance_in"}
                    )

            # mark to close
            equity = cash
            for a, sh in positions.items():
                px = self.close.loc[dt, a]
                if not np.isfinite(px):
                    px = self.close_ffill.loc[dt, a]
                if np.isfinite(px):
                    equity += sh * px
            nav_rows.append((dt, equity))
            pos_counts.append(len(positions))

        nav = pd.Series(dict(nav_rows)).sort_index()
        rets = nav.pct_change().dropna()
        years = len(rets) / 252.0
        total_ret = nav.iloc[-1] / self.initial_cash - 1
        ann = (1 + total_ret) ** (1 / years) - 1 if years > 0 else np.nan
        vol = rets.std() * np.sqrt(252)
        sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() else np.nan
        mdd = (nav / nav.cummax() - 1).min()
        trade_df = pd.DataFrame(trades)
        traded = float(trade_df["value"].sum()) if len(trade_df) else 0.0
        avg_equity = float(nav.mean())
        turnover_ann = traded / avg_equity / years if years > 0 and avg_equity else np.nan
        metrics = {
            "ann_ret": float(ann),
            "ann_vol": float(vol),
            "sharpe": float(sharpe),
            "mdd": float(mdd),
            "total_return": float(total_ret),
            "final_nav": float(nav.iloc[-1] / self.initial_cash),
            "turnover_ann": float(turnover_ann),
            "avg_positions": float(np.mean(pos_counts)) if pos_counts else 0.0,
            "n_rebalances": diag["rebalances"],
            "failed_buys": diag["failed_buys"],
            "failed_sells": diag["failed_sells"],
            "limit_up_skips": diag["limit_up_skips"],
            "limit_down_skips": diag["limit_down_skips"],
            "suspension_skips": diag["suspension_skips"],
            "amount_capped": diag["amount_capped"],
        }
        return BacktestResult(nav=nav, daily_returns=rets, trades=trade_df, metrics=metrics, diagnostics=diag)
