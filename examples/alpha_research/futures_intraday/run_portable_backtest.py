"""Run the actual streaming CTA adapter on downloaded actual-contract minutes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research_engine import FuturesEngine
from vnpy_intraday_channel import IntradayChannelStrategy

HERE = Path(__file__).parent
SPEC = {"size": 10, "pricetick": 1, "margin_rate": 0.20, "open_fixed": 12,
        "open_rate": 0, "close_today_fixed": 12, "close_today_rate": 0,
        "slippage_ticks": 1, "stop_ticks": 10, "max_margin_fraction": 0.30,
        "risk_fraction": 0.005, "daily_loss_fraction": 0.01, "flatten_at": "14:55",
        "sessions": [["09:01", "10:15"], ["10:31", "11:30"], ["13:31", "15:00"]]}


def execute(data, multiplier=1, capital=50_000):
    frame = data.copy()
    # Missing exchange limits remain NaN. Engine rejects ALL flat bars in this
    # preliminary mode. These are never passed off as actual daily limit prices.
    frame["upper_limit"], frame["lower_limit"] = np.nan, np.nan
    frame["session_last"] = frame.datetime.dt.strftime("%H:%M").isin(["10:15", "11:30", "15:00"])
    engine = FuturesEngine(frame, {}, SPEC, multiplier, capital)
    engine.add_strategy(IntradayChannelStrategy, {
        "bar_timestamp": "end", "capital": min(capital, 50_000), "open_fee": 12,
        "close_today_fee": 12, "contract_size": 10, "price_tick": 1, "margin_rate": 0.20,
    })
    engine.strategy.strategy_cash = capital
    daily, trades = engine.results()
    if abs(engine.cash - engine.strategy.strategy_cash) > 1e-6:
        raise AssertionError("CTA adapter ledger and execution ledger disagree")
    return engine, daily, trades


def evaluate(data, output):
    output.mkdir(parents=True, exist_ok=True)
    days = sorted(data.day.unique())
    if len(days) < 160:
        raise ValueError("Need at least 160 complete days for this evaluation")
    # Fixed rule strategy: no model fitting and no test-set parameter tuning.
    # First 120 days are development observation; all later days are holdout.
    development = data[data.day.isin(days[:120])]
    holdout = data[data.day.isin(days[120:])]
    rows = []
    for name, frame, cost in [("development", development, 1), ("holdout", holdout, 1),
                              ("holdout_double_cost", holdout, 2)]:
        engine, daily, trades = execute(frame, cost)
        daily.to_csv(output / f"{name}_daily.csv")
        trades.to_csv(output / f"{name}_trades.csv", index=False)
        balance = 50_000 + daily.net_pnl.cumsum()
        peak = balance.cummax().clip(lower=50_000)
        returns = daily.net_pnl / balance.shift(1, fill_value=50_000)
        sharpe = float(returns.mean() / returns.std() * np.sqrt(240)) if returns.std() else 0.0
        row = {"segment": name, "first": str(frame.day.min().date()), "last": str(frame.day.max().date()),
               "days": len(daily), "fills": len(trades), "round_trips": len(trades) // 2,
               "net_pnl": float(daily.net_pnl.sum()), "ending_equity": engine.cash,
               "return_pct": float((engine.cash / 50_000 - 1) * 100),
               "max_drawdown_pct": float((balance / peak - 1).min() * 100), "sharpe": sharpe,
               "rejections": dict(engine.rejections), "max_margin": engine.max_margin}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    report = {"strategy": "IntradayChannelStrategy", "parameters_selected_using_test": False,
              "broker_fees_verified": False, "daily_price_limits_available": False,
              "assumed_fee_per_lot_each_side": 12, "assumed_customer_margin_rate": 0.20,
              "slippage_ticks_each_side": 1, "qualified_for_live": False,
              "limitations": ["Less than 240 holdout days", "Customer fees/margin unverified",
                              "Missing exchange daily price limits", "No QMT terminal integration test"],
              "segments": rows}
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data/edb_rb/bars.parquet")
    parser.add_argument("--output", type=Path, default=HERE / "output/portable_backtest")
    args = parser.parse_args()
    evaluate(pd.read_parquet(args.data), args.output)


if __name__ == "__main__":
    main()
