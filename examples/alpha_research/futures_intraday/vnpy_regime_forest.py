"""Streaming CTA backtest strategy for the research-only regime model."""
import hashlib
import json
import math
from datetime import timedelta
from pathlib import Path

import pandas as pd
from vnpy.trader.constant import Direction, Offset
from vnpy.trader.utility import BarGenerator
from vnpy_ctastrategy.base import EngineType
from vnpy_ctastrategy.template import CtaTemplate

from regime_model import REGIME_FEATURES, JsonForest, make_regime_features
from train_lgbm import entry_time_allowed


class RegimeForestStrategy(CtaTemplate):
    """One-lot daytime research strategy; model validation has not qualified live use."""

    author = "Codex"
    model_file = str(Path(__file__).parent / "output/regime_forest_v1/model.json")
    model_sha256 = ""
    bar_timestamp = "start"
    capital = 50_000.0
    prediction_bp = 0.0
    strategy_cash = 50_000.0
    planned_stop = 20
    parameters = ["model_file", "model_sha256", "bar_timestamp", "capital"]
    variables = ["prediction_bp", "strategy_cash", "planned_stop"]

    def __init__(self, cta_engine, strategy_name, vt_symbol, setting):
        super().__init__(cta_engine, strategy_name, vt_symbol, setting)
        self.bg = BarGenerator(self.on_bar)
        self.rows = []
        self.day = None
        self.entries = self.cooldown = self.held = 0
        self.entry = 0.0
        self.stop_distance = 20
        self.day_start = self.strategy_cash = float(self.capital)
        self.halted = False
        self.last_time = None
        self.forecasts = []

    def on_init(self):
        if self.get_engine_type() != EngineType.BACKTESTING:
            raise RuntimeError("This unqualified research model is restricted to CTA backtesting")
        if self.bar_timestamp not in {"start", "end"} or not 0 < self.capital <= 50_000:
            raise ValueError("Invalid timestamp convention or capital")
        payload = Path(self.model_file).read_bytes()
        if not self.model_sha256 or hashlib.sha256(payload).hexdigest() != self.model_sha256:
            raise ValueError("Configure the exact trained model SHA256")
        self.model = JsonForest(json.loads(payload))
        self.write_log("Loaded research model; one-minute day bars, rb/m, size10 tick1 assumed")

    def on_start(self):
        self.put_event()

    def on_stop(self):
        self.put_event()

    def on_tick(self, tick):
        self.bg.update_tick(tick)

    @staticmethod
    def flatten(dt):
        clock = dt.strftime("%H:%M")
        for start, end, cutoff in [("09:01", "10:15", "10:10"), ("10:31", "11:30", "11:25"),
                                   ("13:31", "15:00", "14:55")]:
            if start <= clock <= end:
                return clock >= cutoff
        return True

    def on_bar(self, bar):
        self.cancel_all()
        try:
            self.process_bar(bar)
        finally:
            self.put_event()

    def process_bar(self, bar):
        dt = bar.datetime.replace(tzinfo=None)
        if self.bar_timestamp == "start":
            dt += timedelta(minutes=1)
        if self.last_time is not None and dt <= self.last_time:
            raise ValueError("Bars must be unique and increasing")
        if self.last_time and dt-self.last_time != timedelta(minutes=1) and self.pos:
            raise ValueError("Position survived a session gap")
        self.last_time = dt
        if self.day != dt.date():
            if self.pos:
                raise ValueError("Position survived a day boundary")
            self.day, self.rows = dt.date(), []
            self.entries = self.cooldown = 0
            self.day_start, self.halted = self.strategy_cash, False
        product = "rb" if bar.symbol.lower().startswith("rb") else "m" if bar.symbol.lower().startswith("m") else ""
        if not product or not bar.symbol[len(product):].isdigit():
            raise ValueError("Only actual rb and m contracts are supported")
        if self.rows and self.rows[-1]["vt_symbol"] != bar.vt_symbol:
            raise ValueError("Unexpected intraday contract switch")
        clock = dt.strftime("%H:%M")
        if not any(start <= clock <= end for start, end in [("09:01", "10:15"), ("10:31", "11:30"), ("13:31", "15:00")]):
            return
        self.rows.append({"datetime": pd.Timestamp(dt), "day": pd.Timestamp(dt.date()), "product": product,
                          "vt_symbol": bar.vt_symbol, "open": bar.open_price, "high": bar.high_price,
                          "low": bar.low_price, "close": bar.close_price, "volume": bar.volume,
                          "close_oi": bar.open_interest})
        equity = self.strategy_cash + self.pos * (bar.close_price - self.entry) * 10
        if equity <= self.day_start * 0.99:
            self.halted = True
        self.cooldown = max(0, self.cooldown - 1)
        if self.pos:
            self.held += 1
            if (self.flatten(dt) or self.halted or self.held >= 30
                    or self.pos * (bar.close_price-self.entry) <= -self.stop_distance):
                if self.pos > 0:
                    self.sell(bar.close_price-3, 1)
                else:
                    self.cover(bar.close_price+3, 1)
            return
        if (not self.trading or self.entries >= 2 or self.cooldown or self.halted or dt.minute % 5
                or not entry_time_allowed(dt) or len(self.rows) < 32 or bar.volume <= 0
                or bar.high_price == bar.low_price):
            return
        frame = make_regime_features(pd.DataFrame(self.rows), include_labels=False)
        row = frame.iloc[-1]
        if not row.feature_ready:
            return
        self.prediction_bp = float(self.model.predict(frame.iloc[[-1]][REGIME_FEATURES])[0])
        self.forecasts.append((dt, self.prediction_bp))
        self.planned_stop = min(20, max(8, math.ceil(2 * row.atr)))
        if bar.close_price * 10 * 0.2 > 0.3 * equity or (self.planned_stop+2)*10+24 > 0.005*equity:
            return
        cost_bp = 44 / (bar.close_price * 10) * 10_000
        if self.prediction_bp > 1.5 * cost_bp:
            self.buy(bar.close_price+3, 1)
        elif self.prediction_bp < -1.5 * cost_bp:
            self.short(bar.close_price-3, 1)

    def on_trade(self, trade):
        if trade.offset == Offset.OPEN:
            self.entry, self.held, self.stop_distance = trade.price, 0, self.planned_stop
            self.entries += 1
        else:
            direction = 1 if trade.direction == Direction.SHORT else -1
            self.strategy_cash += direction * (trade.price-self.entry) * 10 * trade.volume
            self.cooldown = 11
        stress = getattr(self.cta_engine, "cost_multiplier", 1.0)
        self.strategy_cash -= 12 * trade.volume * stress
        self.strategy_cash -= getattr(self.cta_engine, "slippage", 0) * 10 * trade.volume
        self.put_event()
