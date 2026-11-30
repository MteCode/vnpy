"""QMT-plan-compatible order of decisions; offline same-open proxy, not live code."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import polars as pl

from engine import BudgetStrategy, ColumnarHistory, summary
from research import BASE_SETTING, END, save
from strict_engine import StrictAuditedEngine

PARENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARENT/"qmt_builtin"))
import ashare20w_qmt as q  # noqa: E402
from st_filter import filter_st_next_day, require_st_periods  # noqa: E402
from vnpy.alpha import AlphaLab  # noqa: E402
from vnpy.trader.constant import Interval  # noqa: E402
from download_common import filter_boards, parse_boards  # noqa: E402


class SynchronousStrategy(BudgetStrategy):
    def on_init(self):
        super().on_init()
        self.previous_ranks = {}
        self.previous_signal_date = ""
        self.pending = {}
        self.exited = {}
        self.today_sells = set()
        self.refill_limit = 0
        self.scheduled = False
        q.TOP_K = self.top_k

    def on_open(self, bars):
        self.today_sells = set()
        old_positions = self.get_pos_symbols()
        held = {s: (self.get_pos(s), self.entry_prices.get(s, 0), bars[s].open_price)
                for s in old_positions if s in bars}
        today = self.strategy_engine.datetime.strftime("%Y%m%d")
        self.scheduled = self.bar_count % self.rebalance_days == 0
        capital = self.strategy_engine.cash+self.strategy_engine.opening_value()
        count = self.calculate_position_plan(capital)[0]
        self.refill_limit = None if self.scheduled or not old_positions else max(0, count-len(old_positions))
        held_st = {s for s in held if self.strategy_engine.is_st(s, self.strategy_engine.datetime.date())}
        sells = q.plan_sells(held, self.previous_ranks, held_st,
                             bool(self.previous_ranks) and self.scheduled, self.n_drop)
        sells.update({s: reason for s, reason in self.pending.items() if s in old_positions and s not in sells})
        if self.risk.should_liquidate():
            sells.update({s: "组合回撤清仓" for s in old_positions})
            self.refill_limit = 0
        for symbol, reason in sells.items():
            self.pending[symbol] = reason
            bar = bars.get(symbol)
            if bar is None or not bar.volume or bar.open_price <= 0:
                continue
            self.sell(symbol, bar.open_price*0.99, self.get_pos(symbol))
            self.today_sells.add(symbol)
            if reason in ("止损", "止盈"):
                self.exited[symbol] = today

    def on_bars(self, bars):
        engine = self.strategy_engine
        # This stage runs after the engine's first open matching pass (sells).
        if self.previous_ranks and self.risk.can_open() and self.refill_limit != 0:
            capital = engine.cash+engine.opening_value()
            count, slot = self.calculate_position_plan(capital)
            need = max(0, count-len(self.get_pos_symbols()))
            if self.refill_limit is not None:
                need = min(need, self.refill_limit)
            skip = {s for s, day in self.exited.items() if day == self.previous_signal_date}
            candidates = [s for s in sorted(self.previous_ranks, key=self.previous_ranks.get)
                          if not self.get_pos(s) and s not in self.today_sells and s not in skip][:need*5]
            for symbol in candidates:
                if need <= 0:
                    break
                bar = bars.get(symbol)
                if bar is None or bar.volume <= 0 or bar.open_price <= 0 or engine.is_st(symbol, engine.datetime.date()):
                    continue
                factor = bar.close_price/bar.open_interest
                real_open = bar.open_price/factor
                budget = min(slot, engine.cash, max(0, min(capital, 50000)*self.cash_ratio-engine.opening_value()))
                real_shares = int(budget/real_open/100)*100
                if real_shares <= 0 or real_shares*real_open < self.min_order_value:
                    continue
                self.buy(symbol, bar.open_price*1.01, real_shares/factor)
                # Sequential fill confirms actual cash before considering another buy.
                engine.cross_order()
                if self.get_pos(symbol):
                    need -= 1
            self.pending = {s: reason for s, reason in self.pending.items() if self.get_pos(s)}
        # Only now consume the completed day's close and signal for tomorrow.
        self.risk.update(self.get_portfolio_value())
        signal = self.get_signal().sort("signal", descending=True)
        self.previous_ranks = {s: i for i, s in enumerate(signal["vt_symbol"])}
        self.previous_signal_date = engine.datetime.strftime("%Y%m%d")
        self.bar_count += 1


def run(lab_path, primary_folder):
    folder = primary_folder/"timing_controls"
    folder.mkdir(parents=True, exist_ok=True)
    lab = AlphaLab(lab_path)
    signal = pl.read_parquet(primary_folder/"signal_combined.parquet")
    periods = require_st_periods(lab_path)
    prepared = filter_st_next_day(signal, periods)
    dates = sorted(signal["datetime"].unique().to_list())
    symbols = filter_boards(sorted(signal["vt_symbol"].unique().to_list()), parse_boards("star,bse"))
    history = ColumnarHistory(lab, symbols, dates, Interval.DAILY, dates[0], dates[-1])
    ledger = [{"id": f"sync_k{k}", "count": k, "start": "2019-01-01", "end": END,
               "stress": False, "signal": "combined", "timing_proxy": "prior-close ranking, same-open sells then buys"}
              for k in [10, 7]]
    save(folder/"trial_ledger.json", ledger)
    for case in ledger:
        engine = StrictAuditedEngine(lab, st_periods=periods)
        engine.set_parameters(vt_symbols=symbols, interval=Interval.DAILY, start=dates[0], end=dates[-1],
                              capital=50000, annual_days=242)
        engine.add_strategy(SynchronousStrategy, dict(BASE_SETTING, top_k=case["count"], min_days=1), prepared)
        engine.history_data, engine.dts = history, set(dates)
        daily, trace = engine.checked_result()
        result = {**case, **summary(daily), "accounting_reconciled": True, "strict_execution": True,
                  "minimum_cash": float(trace["cash"].min()), "source_sha256": {
                    "timing_control.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "qmt_plan_source": hashlib.sha256((PARENT/"qmt_builtin/ashare20w_qmt.py").read_bytes()).hexdigest()}}
        daily.write_parquet(folder/f"{case['id']}_daily.parquet")
        trace.write_parquet(folder/f"{case['id']}_account.parquet")
        pl.DataFrame([{"datetime": t.datetime, "symbol": t.vt_symbol, "direction": t.direction.value,
                       "price": t.price, "quantity_adjusted": t.volume} for t in engine.trades.values()]).write_parquet(folder/f"{case['id']}_trades.parquet")
        save(folder/f"{case['id']}.json", result)
        print("TIMING CONTROL COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", default="D:/WorkSpace/alpha_lab/ashare10y_v2")
    parser.add_argument("--primary-folder", type=Path, default=Path("D:/WorkSpace/alpha_lab/ashare10y_v2/research/systematic_5w_v2"))
    args = parser.parse_args()
    run(args.lab, args.primary_folder)
