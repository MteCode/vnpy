"""Predeclared 12-rule development screen; lock selection before testing later dates."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from vnpy.trader.constant import Offset
from vnpy_ctastrategy.template import CtaTemplate

from research_engine import FuturesEngine

HERE = Path(__file__).parent
CANDIDATES = [
    {"family": family, "lookback": n, "holding": h,
     "name": f"{family}_{n}_{h}"}
    for family, windows, holdings in [
        ("momentum", [10, 30], [15, 45]),
        ("reversion", [20, 60], [15, 45]),
        ("opening_range", [15, 30], [30, 60]),
    ] for n in windows for h in holdings
]
SPEC = {"size": 10, "pricetick": 1, "margin_rate": 0.20, "open_fixed": 12,
        "open_rate": 0, "close_today_fixed": 12, "close_today_rate": 0,
        "slippage_ticks": 1, "stop_ticks": 20, "max_margin_fraction": 0.30,
        "risk_fraction": 0.005, "daily_loss_fraction": 0.01, "flatten_at": "14:55",
        "sessions": [["09:01", "15:00"]]}


def factors(data):
    output = []
    for _, day in data.groupby("day", sort=True):
        day = day.copy()
        previous_close = day.close.shift()
        tr = pd.concat([day.high - day.low, (day.high - previous_close).abs(),
                        (day.low - previous_close).abs()], axis=1).max(axis=1)
        day["atr"] = tr.rolling(20, min_periods=20).mean()
        sigma = day.close.diff().rolling(60).std().replace(0, np.nan)
        for n in [10, 30]:
            day[f"momentum_{n}"] = (day.close - day.close.shift(n)) / (sigma * np.sqrt(n))
        for n in [20, 60]:
            day[f"mean_{n}"] = day.close.rolling(n).mean()
            stdev = day.close.rolling(n).std().replace(0, np.nan)
            day[f"reversion_{n}"] = (day.close - day[f"mean_{n}"]) / stdev
        for n in [15, 30]:
            ready = np.arange(len(day)) >= n
            day[f"upper_{n}"] = np.where(ready, day.high.iloc[:n].max(), np.nan)
            day[f"lower_{n}"] = np.where(ready, day.low.iloc[:n].min(), np.nan)
        output.append(day)
    result = pd.concat(output, ignore_index=True)
    result["upper_limit"], result["lower_limit"] = np.nan, np.nan
    result["session_last"] = result.datetime.dt.strftime("%H:%M").eq("15:00")
    return result


def entry_signal(row, candidate):
    family, n = candidate["family"], candidate["lookback"]
    if family == "momentum":
        value = row[f"momentum_{n}"]
        return 1 if value >= 1.5 else -1 if value <= -1.5 else 0
    if family == "reversion":
        value = row[f"reversion_{n}"]
        return -1 if value >= 2 else 1 if value <= -2 else 0
    return 1 if row.close > row[f"upper_{n}"] else -1 if row.close < row[f"lower_{n}"] else 0


class ResearchRule(CtaTemplate):
    def on_init(self):
        self.candidate = self.cta_engine.candidate
        self.entries = 0
        self.day = None
        self.entry = 0
        self.held = 0
        self.cooldown = 0
        self.planned_stop = 20
        self.active_stop = 20

    def on_bar(self, bar):
        self.cancel_all()
        engine = self.cta_engine
        row = engine.frame.loc[bar.datetime]
        if self.day != bar.datetime.date():
            self.day, self.entries, self.cooldown = bar.datetime.date(), 0, 0
        self.cooldown = max(0, self.cooldown - 1)
        clock = bar.datetime.strftime("%H:%M")
        family, n = self.candidate["family"], self.candidate["lookback"]
        if self.pos:
            self.held += 1
            exit_now = (clock >= "14:55" or engine.day_halted or self.held >= self.candidate["holding"]
                        or self.pos * (bar.close_price - self.entry) <= -self.active_stop)
            if family == "momentum":
                exit_now |= self.pos * row[f"momentum_{n}"] < 0
            elif family == "reversion":
                exit_now |= self.pos * (bar.close_price - row[f"mean_{n}"]) >= 0
            if exit_now:
                if self.pos > 0:
                    self.sell(bar.close_price - 3, 1)
                else:
                    self.cover(bar.close_price + 3, 1)
            return
        max_entries = 1 if family == "opening_range" else 4
        if (engine.day_halted or self.cooldown or self.entries >= max_entries or clock >= "14:40"
                or not np.isfinite(row.atr) or bar.volume <= 0):
            return
        self.planned_stop = min(20, max(8, math.ceil(2 * row.atr)))
        signal = entry_signal(row, self.candidate)
        if signal > 0:
            self.buy(bar.close_price + 3, 1)
        elif signal < 0:
            self.short(bar.close_price - 3, 1)

    def on_trade(self, trade):
        if trade.offset == Offset.OPEN:
            self.entry, self.held, self.active_stop = trade.price, 0, self.planned_stop
            self.entries += 1
        else:
            self.cooldown = 11  # next 10 complete bars cannot re-enter


def simulate(data, candidate, multiplier=1):
    engine = FuturesEngine(data, {}, SPEC, cost_multiplier=multiplier)
    engine.candidate = candidate
    engine.add_strategy(ResearchRule, {})
    daily, trades = engine.results()
    return engine, daily, trades


def metrics(daily, trades, multiplier=1):
    balance = 50_000 + daily.net_pnl.cumsum()
    returns = daily.net_pnl / balance.shift(1, fill_value=50_000)
    sharpe = float(returns.mean() / returns.std() * np.sqrt(240)) if returns.std() else 0.0
    count = len(trades) // 2
    slip = count * 2 * SPEC["pricetick"] * SPEC["size"] * SPEC["slippage_ticks"] * multiplier
    raw = float(daily.net_pnl.sum() + daily.commission.sum() + slip)
    return {"days": len(daily), "round_trips": count, "net_pnl": float(daily.net_pnl.sum()),
            "gross_before_cost": raw, "return_pct": float((balance.iloc[-1] / 50_000 - 1) * 100),
            "max_drawdown_pct": float((balance / balance.cummax().clip(lower=50_000) - 1).min() * 100),
            "sharpe": sharpe, "commission": float(daily.commission.sum()), "slippage": slip}


def run_development(product):
    data = pd.read_parquet(HERE / f"data/edb_{product}/bars.parquet")
    days = sorted(data.day.unique())
    if len(days) < 160:
        raise ValueError("Insufficient complete trading days")
    development = factors(data[data.day.isin(days[:120])])
    output = HERE / f"output/round2/{product}"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for candidate in CANDIDATES:
        engine, daily, trades = simulate(development, candidate)
        row = dict(candidate, **metrics(daily, trades))
        chunks = [float(daily.iloc[i:i+40].net_pnl.sum()) for i in [0, 40, 80]]
        row["profitable_chunks"] = sum(value > 0 for value in chunks)
        row["chunk_pnl"] = chunks
        row["eligible"] = (row["net_pnl"] > 0 and row["round_trips"] >= 30
                           and row["profitable_chunks"] >= 2 and row["max_drawdown_pct"] >= -10)
        daily.to_csv(output / f"development_{candidate['name']}_daily.csv")
        trades.to_csv(output / f"development_{candidate['name']}_trades.csv", index=False)
        row["rejections"] = dict(engine.rejections)
        rows.append(row)
        print(json.dumps({"product": product, **row}, ensure_ascii=False), flush=True)
    (output / "development.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    ranking = sorted([r for r in rows if r["eligible"]], key=lambda row: row["sharpe"], reverse=True)
    chosen = ranking[0] if ranking else None
    stress = None
    if chosen:
        candidate = next(c for c in CANDIDATES if c["name"] == chosen["name"])
        _, daily, trades = simulate(development, candidate, 2)
        stress = metrics(daily, trades, 2)
        if stress["net_pnl"] <= 0:
            chosen = None
    selection = {"product": product, "training_end": str(pd.Timestamp(days[119]).date()),
                 "holdout_start": str(pd.Timestamp(days[120]).date()),
                 "chosen": chosen["name"] if chosen else "cash", "development_stress": stress,
                 "candidate_count": len(CANDIDATES), "cost_assumptions": SPEC,
                 "holdout_contaminated_by_previous_strategy": product == "rb"}
    # Selection is persisted before any later-period candidate replay occurs.
    (output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return selection


def evaluate_locked(product):
    output = HERE / f"output/round2/{product}"
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    data = pd.read_parquet(HERE / f"data/edb_{product}/bars.parquet")
    holdout = data[data.day >= pd.Timestamp(selection["holdout_start"])].copy()
    result = {"selection": selection, "qualified_for_live": False,
              "status": "no_development_candidate" if selection["chosen"] == "cash" else "preliminary_only"}
    if selection["chosen"] != "cash":
        frame = factors(holdout)
        candidate = next(c for c in CANDIDATES if c["name"] == selection["chosen"])
        for multiplier, label in [(1, "holdout"), (2, "holdout_stress")]:
            _, daily, trades = simulate(frame, candidate, multiplier)
            result[label] = metrics(daily, trades, multiplier)
            daily.to_csv(output / f"{label}_daily.csv")
            trades.to_csv(output / f"{label}_trades.csv", index=False)
    result["holdout_days"] = int(holdout.day.nunique())
    (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    # Both products finish development selection BEFORE either holdout is run.
    for product in ["rb", "m"]:
        run_development(product)
    for product in ["rb", "m"]:
        evaluate_locked(product)


if __name__ == "__main__":
    main()
