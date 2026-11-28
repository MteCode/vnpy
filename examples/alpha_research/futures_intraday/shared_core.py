"""Deterministic closed-minute signals shared by vn.py and QMT."""
# FUTURES_CORE-BEGIN
import math
from collections import deque
from datetime import timedelta


class IntradayCore:
    """One-lot daytime channel breakout, trend filter, fixed risk and timed exits."""

    def __init__(self, size=10, tick=1, margin_rate=0.20, roundtrip_fee=24,
                 capital=50_000, stop_ticks=10, channel=20, fast=20, slow=60):
        self.size, self.tick, self.margin_rate = size, tick, margin_rate
        self.roundtrip_fee, self.capital, self.stop_ticks = roundtrip_fee, capital, stop_ticks
        self.channel, self.fast, self.slow = channel, fast, slow
        self.bars = deque(maxlen=max(slow, channel) + 1)
        self.day = None
        self.day_equity = capital
        self.halted = False
        self.last_dt = None
        self.previous_position = 0
        self.held_bars = 0
        self.last_reason = "warmup"

    @staticmethod
    def in_session(dt):
        clock = dt.strftime("%H:%M")
        return ("09:01" <= clock <= "10:15" or "10:31" <= clock <= "11:30"
                or "13:31" <= clock <= "15:00")

    @staticmethod
    def flatten_time(dt):
        clock = dt.strftime("%H:%M")
        return ("10:10" <= clock <= "10:15" or "11:25" <= clock <= "11:30"
                or "14:55" <= clock or clock < "09:01" or not IntradayCore.in_session(dt))

    def update(self, dt, high, low, close, volume, position, entry_price, equity, available):
        if position not in (-1, 0, 1):
            raise ValueError("Only one lot and one direction are supported")
        if not all(math.isfinite(float(v)) for v in [high, low, close, volume, equity, available]):
            raise ValueError("Nonfinite market/account values")
        if close <= 0 or low <= 0 or high < close or low > close or volume < 0:
            raise ValueError("Invalid closed bar")
        if self.last_dt is not None and dt <= self.last_dt:
            raise ValueError("Closed bars must be strictly increasing")
        if self.day != dt.date():
            if position:
                self.halted = True
                self.last_reason = "unexpected_overnight_position"
                return 0
            self.day, self.day_equity, self.halted = dt.date(), equity, False
            self.bars.clear()
            self.previous_position, self.held_bars = 0, 0
        gap = self.last_dt is not None and dt - self.last_dt != timedelta(minutes=1)
        self.last_dt = dt
        if gap:
            self.bars.clear()
        if equity - self.day_equity <= -self.day_equity * 0.01:
            self.halted = True
        self.held_bars = self.held_bars + 1 if position and position == self.previous_position else 0
        self.previous_position = position
        previous = list(self.bars)
        self.bars.append((high, low, close, volume))
        self.last_reason = "hold"
        if self.flatten_time(dt) or self.halted:
            self.last_reason = "session_exit" if not self.halted else "daily_loss_limit"
            return 0
        if position:
            if entry_price <= 0:
                raise ValueError("Held position requires a confirmed entry price")
            if position * (close - entry_price) <= -self.stop_ticks * self.tick:
                self.last_reason = "stop_loss"
                return 0
            if self.held_bars >= 30:
                self.last_reason = "time_exit"
                return 0
            if len(previous) >= self.fast:
                mean = sum(b[2] for b in previous[-self.fast:]) / self.fast
                if position * (close - mean) < 0:
                    self.last_reason = "trend_exit"
                    return 0
            return position
        if len(previous) < self.slow or volume <= 0:
            self.last_reason = "warmup_or_no_volume"
            return 0
        budget = min(self.capital, equity)
        margin = close * self.size * self.margin_rate
        risk = self.stop_ticks * self.tick * self.size + self.roundtrip_fee + 2 * self.tick * self.size
        if budget <= 0 or margin > budget * 0.30 or margin + self.roundtrip_fee > available or risk > budget * 0.005:
            self.last_reason = "one_lot_budget_rejected"
            return 0
        fast_mean = sum(b[2] for b in previous[-self.fast:]) / self.fast
        slow_mean = sum(b[2] for b in previous[-self.slow:]) / self.slow
        mean_volume = sum(b[3] for b in previous[-self.channel:]) / self.channel
        upper = max(b[0] for b in previous[-self.channel:])
        lower = min(b[1] for b in previous[-self.channel:])
        if volume < mean_volume:
            self.last_reason = "volume_filter"
            return 0
        if close > upper and fast_mean > slow_mean:
            self.last_reason = "long_breakout"
            return 1
        if close < lower and fast_mean < slow_mean:
            self.last_reason = "short_breakout"
            return -1
        self.last_reason = "no_signal"
        return 0
# FUTURES_CORE-END
