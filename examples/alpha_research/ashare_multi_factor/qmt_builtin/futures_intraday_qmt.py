# coding: utf-8
# ruff: noqa: F821, N803, UP009, UP031
"""Big QMT FUTURE adapter. Start manually in Model Trading, live mode, Python 3.12.

Account comes from QMT's injected `account` variable, never from a stock config.
Generate standalone GBK copy with make_qmt_copies.py; no local imports at runtime.
"""
import hashlib
import json
import re
from datetime import datetime, timedelta as _minute_delta
from pathlib import Path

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

DRY_RUN = False
STRATEGY_NAME = "FUT_RB_CHANNEL_V1"
SETTINGS_PATH = Path("D:/WorkSpace/vnpy/examples/alpha_research/futures_intraday/data/qmt_settings.json")
ORDER_CHECK_SECONDS = 10
ACTIVE_STATUS = {48, 49, 50, 51, 52, 55}
TERMINAL_STATUS = {53, 54, 56, 57}


def parse_bar_time(value):
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    value = str(value)
    if re.fullmatch(r"\d{14}", value):
        return datetime.strptime(value, "%Y%m%d%H%M%S")
    return datetime.fromisoformat(value).replace(tzinfo=None)


def operation(position, target, is_today=True):
    if position > 0 and target != 1:
        return 2 if is_today else 1
    if position < 0 and target != -1:
        return 5 if is_today else 4
    if not position and target == 1:
        return 0
    if not position and target == -1:
        return 3
    return None


class QmtFuturesController:
    def __init__(self, context, selected_account, settings, api):
        self.context, self.api = context, api
        self.account = str(selected_account or "")
        self.settings = settings
        self.symbol = settings["symbol"]
        if not self.account:
            raise ValueError("Select the FUTURE account in the Model Trading window")
        if not re.fullmatch(r"rb\d{4}\.SF", self.symbol):
            raise ValueError("This adapter supports one actual SHFE rb contract, not continuous symbols")
        if not settings.get("broker_parameters_confirmed"):
            raise ValueError("Fill verified customer margin/fees in the local settings file")
        if settings.get("bar_timestamp") not in {"start", "end"}:
            raise ValueError("Confirm QMT minute timestamp convention in local settings")
        if not 0 < settings["capital"] <= 50_000:
            raise ValueError("Capital must be in (0, 50000]")
        for key in ["contract_size", "price_tick", "stop_ticks", "margin_rate"]:
            if settings[key] <= 0:
                raise ValueError("Invalid contract/risk parameter: " + key)
        if settings["margin_rate"] > 1 or settings["open_fee"] < 0 or settings["close_today_fee"] < 0:
            raise ValueError("Invalid margin fraction or fees")
        self.core = IntradayCore(settings["contract_size"], settings["price_tick"], settings["margin_rate"],
                                 settings["open_fee"] + settings["close_today_fee"],
                                 settings["capital"], settings["stop_ticks"])
        self.pending = None
        self.halted = False
        self.seen_deals = set()
        self.cash = float(settings["capital"])
        self.entry = 0.0
        self.position = 0
        self.last_dt = None
        self.last_decision = None
        self.sequence = 0
        self.state_dir = SETTINGS_PATH.parent / "runtime"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256((self.account + "|" + self.symbol).encode()).hexdigest()[:20]
        self.state_path = self.state_dir / (digest + ".json")
        self.lock_file = None

    def acquire_lock(self):
        import msvcrt
        self.lock_file = self.state_path.with_suffix(".lock").open("a+b")
        self.lock_file.seek(0)
        self.lock_file.write(b"0")
        self.lock_file.flush()
        self.lock_file.seek(0)
        msvcrt.locking(self.lock_file.fileno(), msvcrt.LK_NBLCK, 1)

    def details(self, kind, own=False):
        args = (self.account, "FUTURE", kind, STRATEGY_NAME) if own else (self.account, "FUTURE", kind)
        return self.api["query"](*args)

    def account_data(self):
        accounts = [a for a in self.details("ACCOUNT") if str(a.m_strAccountID) == self.account]
        if len(accounts) != 1 or int(accounts[0].m_nBrokerType) != 1:
            raise ValueError("A single connected FUTURE account is required")
        return accounts[0]

    def position_data(self):
        rows = [p for p in self.details("POSITION")
                if str(p.m_strInstrumentID).lower() == self.symbol.split(".")[0].lower() and p.m_nVolume > 0]
        volume = sum(int(p.m_nVolume) for p in rows)
        if volume > 1:
            raise ValueError("More than one lot or hedged positions found; manual reconciliation required")
        if not rows:
            return 0, 0.0, True
        row = rows[0]
        if int(row.m_nDirection) not in {48, 49}:
            raise ValueError("Unknown position direction")
        return (1 if int(row.m_nDirection) == 48 else -1), float(row.m_dOpenPrice), bool(row.m_bIsToday)

    def start(self):
        self.acquire_lock()
        self.account_data()
        position, _, _ = self.position_data()
        if position:
            raise ValueError("Start requires a flat contract; reconcile existing position manually")
        if any(int(o.m_nOrderStatus) in ACTIVE_STATUS for o in self.details("ORDER", own=True)):
            raise ValueError("Active orders from a previous instance must be reconciled first")
        today = datetime.now().strftime("%Y-%m-%d")
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.cash = float(state["cash"])
            self.seen_deals = set(state["seen_deals"])
            if state.get("day") == today:
                self.core.day = datetime.strptime(today, "%Y-%m-%d").date()
                self.core.day_equity = state["day_equity"]
                self.halted = bool(state["halted"])
        elif self.details("DEAL", own=True):
            raise ValueError("Own fills exist without local ledger; manual reconciliation required")
        self.context.set_universe([self.symbol])
        self.context.set_account(self.account)
        print("[%s] initialized account ****%s, actual contract %s" % (STRATEGY_NAME, self.account[-4:], self.symbol))

    def save(self):
        state = {"cash": self.cash, "day": datetime.now().strftime("%Y-%m-%d"),
                 "day_equity": self.core.day_equity, "halted": self.halted or self.core.halted,
                 "seen_deals": sorted(self.seen_deals)}
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state), encoding="utf-8")
        temporary.replace(self.state_path)

    def reconcile_deals(self):
        deals = sorted(self.details("DEAL", own=True), key=lambda d: (
            str(getattr(d, "m_strTradeDate", "")), str(getattr(d, "m_strTradeTime", "")), str(d.m_strTradeID)))
        for deal in deals:
            if str(deal.m_strInstrumentID).lower() != self.symbol.split(".")[0].lower():
                continue
            key = str(getattr(deal, "m_strTradeDate", "")) + ":" + str(deal.m_strOrderSysID) + ":" + str(deal.m_strTradeID)
            if key in self.seen_deals:
                continue
            if int(deal.m_nDirection) not in {48, 49} or int(deal.m_nOffsetFlag) not in {48, 49, 51, 52}:
                raise ValueError("Unknown futures fill direction/offset")
            sign = 1 if int(deal.m_nDirection) == 48 else -1
            price, volume = float(deal.m_dPrice), int(deal.m_nVolume)
            if volume != 1:
                raise ValueError("Unexpected fill volume")
            if int(deal.m_nOffsetFlag) == 48:
                if self.position:
                    raise ValueError("Duplicate opening fill")
                self.position, self.entry = sign, price
                fee = self.settings["open_fee"]
            else:
                if self.position != -sign:
                    raise ValueError("Closing fill does not match the local ledger")
                self.cash += self.position * (price - self.entry) * self.settings["contract_size"]
                self.position, self.entry = 0, 0
                fee = self.settings["close_today_fee"]
            self.cash -= fee
            self.seen_deals.add(key)
            self.save()

    def check_pending(self, now):
        if self.pending is None:
            return False
        pending = self.pending
        orders = [o for o in self.details("ORDER", own=True) if str(o.m_strRemark) == pending["tag"]]
        age = (now - pending["time"]).total_seconds()
        routed = [o for o in orders if int(o.m_nOrderStatus) in {50, 51, 52, 53, 54, 55, 56} and str(o.m_strOrderSysID)]
        if not routed and age >= ORDER_CHECK_SECONDS:
            self.halted = True
            self.save()
            if not pending.get("warned"):
                print("[ALARM] Order has no broker routing confirmation; new entries halted")
                pending["warned"] = True
        if not orders:
            return True  # Never duplicate an order whose outcome is unknown.
        order = orders[-1]
        status = int(order.m_nOrderStatus)
        if status in TERMINAL_STATUS:
            if status == 57:
                self.halted = True
                print("[ALARM] Broker rejected order; inspect QMT order detail")
            self.pending = None
            self.save()
            return False
        if age >= ORDER_CHECK_SECONDS and str(order.m_strOrderSysID) and not pending.get("cancel_sent"):
            self.api["cancel"](str(order.m_strOrderSysID), self.account, "FUTURE", self.context)
            pending["cancel_sent"] = True
        return True

    def submit(self, op, now):
        tick = self.context.get_full_tick([self.symbol])[self.symbol]
        quote_time = datetime.fromtimestamp(float(tick["time"]) / 1000)
        if abs((now - quote_time).total_seconds()) > 10:
            raise ValueError("Stale tick: no order submitted")
        buy = op in {0, 4, 5}
        price = float(tick["askPrice"][0] if buy else tick["bidPrice"][0])
        detail = self.context.get_instrumentdetail(self.symbol)
        upper, lower = float(detail["UpStopPrice"]), float(detail["DownStopPrice"])
        if not 0 < lower <= price <= upper:
            raise ValueError("No executable quote within exchange limits")
        if op in {0, 3}:
            account_data = self.account_data()
            budget = min(self.cash, float(account_data.m_dBalance), self.settings["capital"])
            margin = price * self.settings["contract_size"] * self.settings["margin_rate"]
            risk = (self.settings["stop_ticks"] * self.settings["price_tick"] * self.settings["contract_size"]
                    + self.settings["open_fee"] + self.settings["close_today_fee"]
                    + 2 * self.settings["price_tick"] * self.settings["contract_size"])
            if (budget <= 0 or margin > budget * 0.30 or risk > budget * 0.005
                    or margin + self.settings["open_fee"] > float(account_data.m_dAvailable)):
                return
        # Same three-tick protection as the vn.py adapter, based on latest close.
        last_close = self.core.bars[-1][2] if self.core.bars else price
        if (buy and price > last_close + 3 * self.settings["price_tick"] or
                not buy and price < last_close - 3 * self.settings["price_tick"]):
            return
        self.sequence += 1
        tag = "%s|%s|%s|%s" % (STRATEGY_NAME, now.strftime("%Y%m%d%H%M%S"), now.microsecond, self.sequence)
        self.pending = {"tag": tag, "time": now, "operation": op}
        # 1101 = lots; 11 = explicit limit; 1 = immediate on current live bar.
        self.api["passorder"](op, 1101, self.account, self.symbol, 11, price, 1,
                              STRATEGY_NAME, 1, tag, self.context)
        print("[%s] order submitted op=%s qty=1; awaiting broker confirmation" % (STRATEGY_NAME, op))

    def feed_closed(self, dt, row, position, entry, equity, available):
        if self.last_dt is not None and dt <= self.last_dt:
            return None
        target = self.core.update(dt, float(row["high"]), float(row["low"]), float(row["close"]),
                                  float(row["volume"]), position, entry, equity, available)
        self.last_dt = dt
        self.last_decision = (dt, target, self.core.last_reason)
        return target

    def poll(self, now):
        self.reconcile_deals()
        if self.check_pending(now):
            return
        account_data = self.account_data()
        position, entry, is_today = self.position_data()
        if position != self.position:
            raise ValueError("Broker position and strategy fills disagree; halt for reconciliation")
        if self.core.day is not None and self.core.day != now.date():
            self.halted = False
        equity = min(self.cash + position * (float(entry) - self.entry) * self.settings["contract_size"],
                     float(account_data.m_dBalance), float(self.settings["capital"]))
        # Actual mark price comes from the most recent closed bar below.
        data = self.context.get_market_data_ex(["high", "low", "close", "volume"], [self.symbol],
                                                period="1m", end_time=now.strftime("%Y%m%d%H%M%S"),
                                                count=300, fill_data=False, subscribe=True).get(self.symbol)
        target = position
        if data is not None:
            for stamp, row in data.sort_index().iterrows():
                dt = parse_bar_time(stamp)
                if self.settings["bar_timestamp"] == "start":
                    dt += _minute_delta(minutes=1)
                if dt.date() != now.date() or dt > now.replace(second=0, microsecond=0) or not self.core.in_session(dt):
                    continue
                marked = self.cash + position * (float(row["close"]) - self.entry) * self.settings["contract_size"]
                decision = self.feed_closed(dt, row, position, entry, min(marked, equity), float(account_data.m_dAvailable))
                if decision is not None:
                    target = decision
        if position and (self.core.flatten_time(now) or self.halted):
            target = 0
        if self.halted and not position:
            return
        # Never trade old bars after reconnecting or on historical initialization.
        if self.last_dt is None or (now - self.last_dt).total_seconds() > 70:
            if not position:
                return
            target = 0
        op = operation(position, target, is_today)
        if op is not None:
            if op in {0, 3} and self.settings["capital"] <= 0:
                return
            self.submit(op, now)
        self.save()


def init(ContextInfo):
    global controller
    settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    controller = QmtFuturesController(ContextInfo, globals().get("account", ""), settings,
                                     {"query": get_trade_detail_data, "cancel": cancel, "passorder": passorder})
    controller.start()
    ContextInfo.run_time("poll", "2nSecond", "2020-01-01 09:00:00")


def handlebar(ContextInfo):
    pass  # One timer is the only order-producing path.


def poll(ContextInfo):
    if not ContextInfo.is_last_bar():
        return
    try:
        controller.poll(datetime.now())
    except Exception as exc:
        controller.halted = True
        controller.save()
        print("[ALARM] Futures strategy halted new entries: %s" % type(exc).__name__)


def stop(ContextInfo):
    if controller.lock_file is not None:
        controller.lock_file.close()
