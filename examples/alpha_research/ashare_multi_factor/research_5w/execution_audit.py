"""Independent checks against raw daily rows for saved simulated fills."""
import argparse
import json
import math
import sys
from bisect import bisect_right
from datetime import date
from pathlib import Path

import polars as pl
from vnpy.trader.constant import Direction

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from st_filter import require_st_periods, st_symbols_on  # noqa: E402


def audit(lab, output):
    ledger = json.loads((output/"trial_ledger.json").read_text(encoding="utf-8"))
    cases = [c for c in ledger if (output/f"{c['id']}.json").exists()]
    symbols = set()
    frames = {}
    for case in cases:
        frame = pl.read_parquet(output/f"{case['id']}_trades.parquet")
        frames[case["id"]] = frame
        symbols.update(frame["symbol"].unique().to_list())
    raw = {}
    for symbol in sorted(symbols):
        frame = pl.read_parquet(lab/"daily"/f"{symbol}.parquet",
                                columns=["datetime", "close", "volume", "open_interest", "open"])
        raw[symbol] = {d: (close, volume, unadjusted, opening) for d, close, volume, unadjusted, opening in frame.iter_rows()}
    raw_dates = {symbol: sorted(values) for symbol, values in raw.items()}
    st_periods = require_st_periods(str(lab))
    st_cache = {}
    rows = []
    for case in cases:
        trades = frames[case["id"]]
        bad_liquidity, fractional_buys, t1_violations, budget_violations, st_buys = [], [], [], [], []
        positions = {}
        current_day, sellable = None, {}
        reconstructed_cash = 50000.0
        for trade in trades.iter_rows(named=True):
            if current_day != trade["datetime"].date():
                current_day = trade["datetime"].date()
                sellable = positions.copy()
            item = raw[trade["symbol"]].get(trade["datetime"])
            if item is None or item[1] is None or not math.isfinite(item[1]) or item[1] <= 0:
                bad_liquidity.append({"date": str(trade["datetime"]), "symbol": trade["symbol"]})
            if item and item[2] > 0 and trade["direction"] == Direction.LONG.value:
                real_quantity = trade["quantity_adjusted"]*item[0]/item[2]
                if abs(real_quantity/100-round(real_quantity/100)) > 1e-5:
                    fractional_buys.append({"date": str(trade["datetime"]), "symbol": trade["symbol"],
                                            "shares_at_execution_factor": real_quantity})
            sign = 1 if trade["direction"] == Direction.LONG.value else -1
            amount = trade["price"]*trade["quantity_adjusted"]
            fee = max(amount*(0.0005 if case["stress"] else 0.00025), 10 if case["stress"] else 5)+amount*0.00001
            if sign < 0:
                fee += amount*(0.001 if trade["datetime"].date() < date(2023, 8, 28) else 0.0005)
            else:
                day = trade["datetime"].strftime("%Y-%m-%d")
                if day not in st_cache:
                    st_cache[day] = st_symbols_on(st_periods, day)
                if trade["symbol"] in st_cache[day]:
                    st_buys.append({"date": day, "symbol": trade["symbol"]})
                opening_value = 0.0
                for symbol, quantity in positions.items():
                    if quantity <= 1e-6:
                        continue
                    quote = raw[symbol].get(trade["datetime"])
                    if quote and quote[3] > 0:
                        opening_price = quote[3]
                    else:
                        previous = raw_dates[symbol][bisect_right(raw_dates[symbol], trade["datetime"])-1]
                        opening_price = raw[symbol][previous][0]
                    opening_value += quantity*opening_price
                capital = min(reconstructed_cash+opening_value, 50000)
                count = max(1, min(case["count"], int(capital*0.95/2000)))
                slot = min(capital*0.95/count, capital*0.15)
                budget = min(reconstructed_cash, max(0.0, capital*0.95-opening_value), slot)
                if amount+fee > budget+0.02:
                    budget_violations.append({"date": str(trade["datetime"]), "symbol": trade["symbol"],
                                               "cash_required": amount+fee, "allowed_budget": budget})
            if sign < 0:
                if trade["quantity_adjusted"] > sellable.get(trade["symbol"], 0)+1e-6:
                    t1_violations.append({"date": str(trade["datetime"]), "symbol": trade["symbol"]})
                sellable[trade["symbol"]] = sellable.get(trade["symbol"], 0)-trade["quantity_adjusted"]
            positions[trade["symbol"]] = positions.get(trade["symbol"], 0)+sign*trade["quantity_adjusted"]
            reconstructed_cash -= sign*amount+fee
        result = json.loads((output/f"{case['id']}.json").read_text(encoding="utf-8"))
        end_date = result["end"]
        trace = pl.read_parquet(output/f"{case['id']}_account.parquet")
        if abs(reconstructed_cash-trace["cash"][-1]) > 0.02:
            raise ValueError(f"Independent fee/cash reconstruction differs for {case['id']}")
        last_marks, terminal_value = [], 0.0
        for symbol, quantity in positions.items():
            if quantity <= 1e-6:
                continue
            quotes = [(d, item) for d, item in raw[symbol].items() if str(d)[:10] <= end_date]
            dt, item = max(quotes, key=lambda row: row[0])
            value = quantity*item[0]
            terminal_value += value
            if str(dt)[:10] < str(trace["date"][-1]) or item[1] <= 0:
                last_marks.append({"symbol": symbol, "latest_bar": str(dt), "marked_value": value})
        if abs(terminal_value-trace["holding_value"][-1]) > 0.02:
            raise ValueError(f"Terminal holdings reconstruction differs for {case['id']}")
        rows.append({"id": case["id"], "fill_count": trades.height, "zero_volume_or_missing_fills": bad_liquidity,
                     "t1_violations": t1_violations,
                     "buy_budget_violations": budget_violations, "cash_reconciled_independently": True,
                     "st_buys": st_buys,
                     "non_round_lot_buy_fills": fractional_buys, "unquoted_terminal_holdings": last_marks,
                     "terminal_mark_reconciled": True,
                     "unquoted_terminal_value": sum(r["marked_value"] for r in last_marks),
                     "ending_equity_if_unquoted_written_to_zero": result["ending_equity"]-sum(r["marked_value"] for r in last_marks)})
    result = {"completed_cases_audited": len(rows), "rows": rows,
              "zero_volume_or_missing_fills": sum(len(r["zero_volume_or_missing_fills"]) for r in rows),
              "non_round_lot_buy_fills": sum(len(r["non_round_lot_buy_fills"]) for r in rows),
              "t1_violations": sum(len(r["t1_violations"]) for r in rows),
              "buy_budget_violations": sum(len(r["buy_budget_violations"]) for r in rows),
              "st_buys": sum(len(r["st_buys"]) for r in rows),
              "stale_terminal_marks": sum(len(r["unquoted_terminal_holdings"]) for r in rows)}
    (output/"execution_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({k: v for k, v in result.items() if k != "rows"})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, default=Path("D:/WorkSpace/alpha_lab/ashare10y_v2"))
    parser.add_argument("--output", type=Path, default=Path("D:/WorkSpace/alpha_lab/ashare10y_v2/research/systematic_5w_v1"))
    args = parser.parse_args()
    audit(args.lab, args.output)
