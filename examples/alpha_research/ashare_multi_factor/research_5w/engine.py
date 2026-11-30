"""Budget-capped research strategy and audited upstream vn.py replay."""
import sys
from pathlib import Path

import numpy as np
import polars as pl

PARENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARENT))
from ashare_backtesting import AShareBacktestingEngine  # noqa: E402
from ashare_strategy import AShareMultiFactorStrategy  # noqa: E402


class BudgetStrategy(AShareMultiFactorStrategy):
    allocation_cap = 50000.0

    def get_portfolio_value(self):
        # Include idle profits in actual account equity, independently of buy budget.
        return self.strategy_engine.get_cash_available() + self.get_holding_value()

    def get_cash_available(self):
        equity = self.get_portfolio_value()
        room = max(0.0, min(equity, self.allocation_cap)*self.cash_ratio-self.get_holding_value())
        return min(self.strategy_engine.get_cash_available(), room)

    def calculate_position_plan(self, portfolio_value, scale=1.0):
        capital = min(portfolio_value, self.allocation_cap)
        if capital <= 0:
            return 0, 0.0
        count = max(1, min(self.top_k, int(capital*self.cash_ratio/self.min_order_value)))
        value = min(capital*self.cash_ratio/count, capital*self.max_weight)
        if value < self.min_order_value:
            return 0, 0.0
        return max(0, int(count*scale)), value

    def on_init(self):
        super().on_init()
        self.virtual_nav = 1.0
        self.previous_equity = float(self.strategy_engine.capital)
        self.previous_capital = min(self.previous_equity, self.allocation_cap)
        original_update = self.risk.update

        def update(equity):
            self.virtual_nav *= 1+(equity-self.previous_equity)/self.previous_capital
            original_update(self.virtual_nav*self.allocation_cap)
            self.previous_equity = equity
            self.previous_capital = max(min(equity, self.allocation_cap), self.get_holding_value())
        self.risk.update = update


class AuditedEngine(AShareBacktestingEngine):
    def add_strategy(self, strategy_class, setting, signal_df):
        super().add_strategy(strategy_class, setting, signal_df)
        self.signals_by_day = {k[0]: v for k, v in signal_df.partition_by("datetime", as_dict=True).items()}
        self.empty_signal = signal_df.head(0)
        self.trace = []
        self.failure = None

    def get_signal(self):
        return self.signals_by_day.get(self.datetime.replace(tzinfo=None), self.empty_signal)

    def new_bars(self, dt):
        try:
            super().new_bars(dt)
            equity = self.strategy.get_portfolio_value()
            holding = self.strategy.get_holding_value()
            if not np.isfinite([self.cash, equity, holding]).all() or self.cash < -0.01:
                raise ValueError("Non-finite account state or negative cash")
            self.trace.append({"date": dt.date(), "cash": self.cash, "equity": equity,
                               "holding_value": holding, "positions": len(self.strategy.get_pos_symbols()),
                               "strategy_nav": self.strategy.virtual_nav})
        except Exception as exc:
            self.failure = exc
            raise

    def checked_result(self):
        self.run_backtesting()
        if self.failure:
            raise self.failure
        if not self.trace or self.datetime != max(self.dts) or len(self.trace) != len(self.dts):
            raise ValueError("Incomplete vn.py replay")
        daily = self.calculate_result()
        if daily is None:
            daily = pl.DataFrame({"date": [r["date"] for r in self.trace], "net_pnl": [0.0]*len(self.trace),
                                  "commission": [0.0]*len(self.trace), "trade_count": [0]*len(self.trace)})
        daily = daily.with_columns((pl.col("net_pnl").cum_sum()+self.capital).alias("balance"))
        actual = pl.DataFrame(self.trace)
        np.testing.assert_allclose(daily["balance"].to_numpy(), actual["equity"].to_numpy(), rtol=0, atol=0.01)
        return daily, actual


class ColumnarHistory:
    """Reuse identical AlphaLab bars without millions of persistent Python objects."""

    def __init__(self, lab, symbols, dates, interval, start, end):
        from vnpy.trader.object import BarData
        self.bar_type = BarData
        self.dates = dates
        self.date_index = {d: i for i, d in enumerate(dates)}
        self.symbol_index = {s: i for i, s in enumerate(symbols)}
        self.meta = {}
        self.fields = ["open_price", "high_price", "low_price", "close_price", "volume", "turnover", "open_interest"]
        self.values = np.full((len(dates), len(symbols), len(self.fields)), np.nan)
        for j, symbol in enumerate(symbols):
            bars = lab.load_bar_data(symbol, interval, start, end)
            for bar in bars:
                if bar.datetime not in self.date_index:
                    continue
                self.values[self.date_index[bar.datetime], j] = [getattr(bar, field) for field in self.fields]
                self.meta[symbol] = (bar.symbol, bar.exchange, bar.gateway_name, bar.interval)
            if (j+1) % 500 == 0:
                print("loaded", j+1, "/", len(symbols), "stocks", flush=True)
        self.cached_day = None
        self.cached_bars = {}

    def get(self, key, default=None):
        dt, symbol = key
        if self.cached_day != dt:
            self.cached_day, self.cached_bars = dt, {}
        if symbol in self.cached_bars:
            return self.cached_bars[symbol]
        i, j = self.date_index.get(dt), self.symbol_index.get(symbol)
        if i is None or j is None or symbol not in self.meta or not np.isfinite(self.values[i, j, 0]):
            return default
        name, exchange, gateway, interval = self.meta[symbol]
        bar = self.bar_type(symbol=name, exchange=exchange, gateway_name=gateway, interval=interval,
                            datetime=dt, **dict(zip(self.fields, self.values[i, j], strict=True)))
        self.cached_bars[symbol] = bar
        return bar


def summary(daily, initial=50000.0):
    balances = np.r_[initial, daily["balance"].to_numpy()]
    returns = np.diff(balances)/balances[:-1]
    return {"days": daily.height, "ending_equity": float(balances[-1]),
            "total_return": float(balances[-1]/initial-1),
            "cagr": float((balances[-1]/initial)**(242/daily.height)-1),
            "max_drawdown": float((balances/np.maximum.accumulate(balances)-1).min()),
            "sharpe": float(returns.mean()/returns.std()*np.sqrt(242)) if returns.std() else 0.0,
            "commission": float(daily["commission"].sum()), "fills": int(daily["trade_count"].sum())}
