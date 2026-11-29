"""Next-open, close-observed trade labels and matching CTA replay."""
import math

import numpy as np
import pandas as pd
from vnpy.trader.constant import Offset
from vnpy_ctastrategy.base import EngineType
from vnpy_ctastrategy.template import CtaTemplate

from regime_model import REGIME_FEATURES
from research_engine import FuturesEngine
from round2_research import SPEC

NET_GATE_YUAN = 22.0
SESSIONS = [["09:01", "10:15"], ["10:31", "11:30"], ["13:31", "15:00"]]


def flatten(dt):
    clock = dt.strftime("%H:%M")
    for start, end, cutoff in [("09:01", "10:15", "10:10"), ("10:31", "11:30", "11:25"),
                               ("13:31", "15:00", "14:55")]:
        if start <= clock <= end:
            return clock >= cutoff
    return True


def exit_reason(side, close, entry, stop, held, dt, halted=False):
    change = side * (close - entry)
    if change <= -stop:
        return "stop"
    if change >= 2 * stop:
        return "profit"
    if halted:
        return "daily_loss"
    if flatten(dt):
        return "session"
    if held >= 30:
        return "time"
    return ""


def fill_rejection(row, sign, limit):
    price = row.open + sign
    unknown = not (pd.notna(row.upper_limit) and pd.notna(row.lower_limit))
    if row.volume <= 0 or row.high == row.low and (
            unknown or row.open >= row.upper_limit or row.open <= row.lower_limit):
        return "no_liquidity_or_locked_limit"
    if not unknown and not row.lower_limit <= price <= row.upper_limit:
        return "outside_price_limits"
    if sign > 0 and price > limit or sign < 0 and price < limit:
        return "not_marketable_at_open"
    return ""


def potential_trade(rows, index, side):
    """Independent one-lot label. Full account history is evaluated separately."""
    signal = rows[index]
    stop = min(20, max(8, math.ceil(2 * signal.atr)))
    base = {"side": side, "stop_ticks": stop, "label_start": pd.NaT, "label_end": pd.NaT,
            "label_net_yuan": np.nan, "entered": False, "entry_price": np.nan,
            "exit_price": np.nan, "exit_reason": "censored"}
    if index+1 >= len(rows):
        return base
    first = rows[index+1]
    base["label_start"] = first.datetime
    if (first.datetime-signal.datetime != pd.Timedelta(minutes=1)
            or first.vt_symbol != signal.vt_symbol or first.day != signal.day):
        return base
    rejection = fill_rejection(first, side, signal.close + side*3)
    entry = first.open + side
    if not rejection and (entry*10*0.2 > 50_000*0.3 or (stop+2)*10+24 > 50_000*0.005 or flatten(first.datetime)):
        rejection = "budget_or_time"
    if rejection:
        return dict(base, label_end=first.datetime, label_net_yuan=0.0, exit_reason=rejection)
    base.update(entered=True, entry_price=entry)
    requested = ""
    for k in range(index+1, len(rows)-1):
        row, nxt = rows[k], rows[k+1]
        if (row.day != signal.day or nxt.day != signal.day or row.vt_symbol != signal.vt_symbol
                or nxt.vt_symbol != signal.vt_symbol or nxt.datetime-row.datetime != pd.Timedelta(minutes=1)):
            # The regular strategy must flatten before recess, not at a fabricated price.
            return base
        equity = 50_000 - 12 + side*(row.close-entry)*10
        requested = requested or exit_reason(side, row.close, entry, stop, k-index, row.datetime, equity <= 49_500)
        if not requested:
            continue
        # The engine's global close-observed stop replaces the strategy's limit.
        global_stop = side*(row.close-entry) <= -20 or equity <= 49_500
        limit = row.close*(0.5 if side > 0 else 1.5) if global_stop else row.close-side*3
        if fill_rejection(nxt, -side, limit):
            continue
        exit_price = nxt.open-side
        return dict(base, label_end=nxt.datetime, label_net_yuan=side*(exit_price-entry)*10-24,
                    exit_price=exit_price, exit_reason=requested)
    return base


def make_events(frame):
    records = []
    for _, day in frame.groupby(["product", "day"], sort=True):
        day = day.sort_values("datetime").reset_index(drop=True)
        rows = list(day.itertuples(index=False))
        for i in np.flatnonzero((day.feature_ready & day.entry_allowed).to_numpy()):
            common = day.iloc[i][REGIME_FEATURES + ["datetime", "day", "product", "vt_symbol"]].to_dict()
            for side in [1, -1]:
                records.append(dict(common, **potential_trade(rows, int(i), side)))
    return pd.DataFrame(records)


def uniqueness_weights(events):
    """Average reciprocal concurrency of BOTH directions, normalized on train only."""
    weights = pd.Series(index=events.index, dtype=float)
    for _, group in events.groupby(["product", "day"], sort=False):
        timeline = pd.date_range(group.label_start.min(), group.label_end.max(), freq="min")
        counts = np.zeros(len(timeline))
        spans = []
        for row in group.itertuples():
            start = timeline.get_indexer([row.label_start])[0]
            end = timeline.get_indexer([row.label_end])[0]
            if start < 0 or end < start:
                raise ValueError("Invalid label interval")
            spans.append((row.Index, start, end))
            counts[start:end+1] += 1
        for index, start, end in spans:
            weights.loc[index] = np.mean(1/counts[start:end+1])
    if weights.isna().any() or not (weights > 0).all():
        raise ValueError("Invalid uniqueness weights")
    return weights / weights.mean()


class OutcomeStrategy(CtaTemplate):
    """Research-only CTA, using expected NET yuan rather than gross-return gates."""

    event_time = ""
    fixed_side = 0
    parameters = ["event_time", "fixed_side"]

    def on_init(self):
        if self.get_engine_type() != EngineType.BACKTESTING:
            raise RuntimeError("Unqualified research strategy: backtesting only")
        self.day = None
        self.entries = self.cooldown = self.held = 0
        self.entry = 0.0
        self.planned_stop = self.stop_distance = 20
        self.exit_pending = False

    def on_bar(self, bar):
        self.cancel_all()
        engine = self.cta_engine
        row = engine.frame.loc[bar.datetime]
        if self.day != bar.datetime.date():
            self.day = bar.datetime.date()
            self.entries = self.cooldown = 0
        self.cooldown = max(0, self.cooldown-1)
        if self.pos:
            self.held += 1
            halted = engine.day_halted or engine.equity(bar.close_price) <= 0.99*engine.day_start
            self.exit_pending = self.exit_pending or bool(exit_reason(
                int(self.pos), bar.close_price, self.entry, self.stop_distance, self.held, bar.datetime, halted))
            if self.exit_pending:
                if self.pos > 0:
                    self.sell(bar.close_price-3, 1)
                else:
                    self.cover(bar.close_price+3, 1)
            return
        if self.entries >= 2 or self.cooldown or engine.day_halted or not row.entry_allowed or not row.feature_ready:
            return
        if self.event_time:
            side = self.fixed_side if bar.datetime == pd.Timestamp(self.event_time) else 0
        else:
            long, short = row.predicted_long_net_yuan, row.predicted_short_net_yuan
            side = 1 if long > max(NET_GATE_YUAN, short) else -1 if short > max(NET_GATE_YUAN, long) else 0
        self.planned_stop = min(20, max(8, math.ceil(2*row.atr)))
        if side > 0:
            self.buy(bar.close_price+3, 1)
        elif side < 0:
            self.short(bar.close_price-3, 1)

    def on_trade(self, trade):
        if trade.offset == Offset.OPEN:
            self.entry, self.held, self.stop_distance = trade.price, 0, self.planned_stop
            self.entries += 1
            self.exit_pending = False
        else:
            self.cooldown = 11
            self.exit_pending = False


def simulate_outcomes(frame, stress=1, event_time="", side=0):
    engine = FuturesEngine(frame, {}, dict(SPEC, sessions=SESSIONS), cost_multiplier=stress)
    engine.add_strategy(OutcomeStrategy, {"event_time": event_time, "fixed_side": side})
    daily, trades = engine.results()
    return daily, trades, dict(engine.rejections)
