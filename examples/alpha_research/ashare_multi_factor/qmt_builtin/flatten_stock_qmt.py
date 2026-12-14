# coding: utf-8
# ruff: noqa: F821, N803, UP009, E402
"""Sell supported securities in one cash stock account selected in QMT Model Trading."""
DRY_RUN = False
ACCOUNT_TYPE = "STOCK"
STRATEGY_NAME = "FLAT_STOCK_V1"
BATCH_ID = "manual_20261209_stock_1"
# FLATTEN_CORE-BEGIN
import hashlib
import math
import re
import time
from datetime import datetime, timedelta

TERMINAL = {53, 54, 56, 57}
QUOTE_RETRY_SECONDS = 30
QUOTE_MAX_AGE_SECONDS = 30
TICK_BACKFILL_RETRY_SECONDS = 60
TICK_BACKFILL_WINDOW_SECONDS = 300
TICK_BOOK_FIELDS = ["time", "bidPrice", "askPrice", "bidVol", "askVol"]
ASHARE = re.compile(r"(?:(?:60|68)\d{4}\.SH|(?:00|30)\d{4}\.SZ|(?:(?:4|8)\d{5}|92\d{4})\.BJ)")
ETF = re.compile(r"(?:(?:51|52|56|58)\d{4}\.SH|159\d{3}\.SZ)")
CONVERTIBLE_BOND = re.compile(r"(?:(?:110|111|113|118)\d{3}\.SH|(?:123|127|128)\d{3}\.SZ)")


def integer(value):
    number = float(value)
    if not math.isfinite(number) or number < 0 or number != int(number):
        raise ValueError("Invalid position quantity")
    return int(number)


def inventory(rows, kind):
    result = {}
    for row in rows:
        total = integer(row.m_nPosition if kind == "FUTURE" else row.m_nVolume)
        if not total:
            continue
        code = str(row.m_strInstrumentID) + "." + str(row.m_strExchangeID)
        skip_reason = ""
        if kind == "STOCK":
            direction, op = 48, 24
            available = integer(row.m_nCanUseVolume)
            if not any(pattern.fullmatch(code) for pattern in (ASHARE, ETF, CONVERTIBLE_BOND)):
                available = 0
                skip_reason = "Unsupported cash-market security code"
        else:
            if not re.fullmatch(r"[A-Za-z]+\d{3,4}\.(SF|DF|ZF|IF|INE|GF)", code):
                raise ValueError("Unsupported futures contract: " + code)
            if int(row.m_nHedgeFlag) != 49:
                raise ValueError("Hedge/arbitrage positions require matching hedge instruction")
            direction = int(row.m_nDirection)
            if direction not in {48, 49}:
                raise ValueError("Unknown futures position direction")
            # Close-only four-key operations, never 10..15 (can reverse/open).
            op = 6 if direction == 48 else 8
            available = integer(row.m_nCanCloseVol)
        if available > total:
            raise ValueError("Available quantity exceeds total")
        key = code, direction
        if key in result:
            raise ValueError("Duplicate position summary: " + code)
        result[key] = dict(code=code, direction=direction, op=op, total=total, available=available, skip_reason=skip_reason)
    return result


def quote_timestamp(tick):
    if "time" in tick:
        return float(tick["time"]) / 1000
    # Some QMT snapshots return timetag rather than epoch milliseconds.
    return datetime.strptime(tick["timetag"], "%Y%m%d %H:%M:%S").timestamp()


def close_price(tick, detail, buy, now, require_size=False):
    age = now - quote_timestamp(tick)
    if not math.isfinite(age) or not -2 <= age <= QUOTE_MAX_AGE_SECONDS:
        raise ValueError(f"Stale quote: age={age:.1f}s (allowed -2..{QUOTE_MAX_AGE_SECONDS}s)")
    side = "ask" if buy else "bid"
    price = float(tick[side + "Price"][0])
    if require_size:
        size = float(tick[side + "Vol"][0])
        if not math.isfinite(size) or size <= 0:
            raise ValueError("No size at the executable quote")
    low, high, step = (float(detail[k]) for k in ["DownStopPrice", "UpStopPrice", "PriceTick"])
    if not all(math.isfinite(v) for v in [price, low, high, step]) or not 0 < low <= price <= high or step <= 0:
        raise ValueError("No executable quote within daily limits")
    if abs(price / step - round(price / step)) > .00001:
        raise ValueError("Quote not aligned with price tick")
    return price


class FlattenController:
    def __init__(self, context, selected_account, kind, name, batch, api):
        if not selected_account or kind not in {"STOCK", "FUTURE"}:
            raise ValueError("Select the matching account in Model Trading")
        self.context, self.account, self.kind = context, str(selected_account), kind
        self.name, self.batch, self.api = name, batch, api
        self.key = "flat_" + hashlib.sha256((self.account + kind).encode()).hexdigest()[:20]
        self.started = self.halted = self.done = False
        self.pending = None
        self.remaining = {}
        self.sequence = 0
        self.last_poll = 0
        self.last_warning = 0
        self.quote_warnings = {}
        self.subscribed_ticks = {}
        self.quote_subscriptions = set()
        self.subscription_attempts = {}
        self.tick_backfill_attempts = {}
        self.backfilled_ticks = {}

    def on_quote(self, data):
        for code, tick in data.items():
            if isinstance(tick, dict):
                self.subscribed_ticks[code.upper()] = tick

    def subscribe_positions(self, now):
        for code in sorted({code for (code, _), qty in self.remaining.items() if qty > 0}):
            attempted = self.subscription_attempts.get(code, -math.inf)
            if code in self.quote_subscriptions or now - attempted < QUOTE_RETRY_SECONDS:
                continue
            self.subscription_attempts[code] = now
            try:
                token = self.context.subscribe_quote(code, "tick", "none", "dict", self.on_quote)
                if not isinstance(token, int) or token <= 0:
                    raise ValueError(f"Invalid subscription ID: {token}")
                self.quote_subscriptions.add(code)
                self.log("QUOTE_SUBSCRIBE", f"{code} id={token}")
            except Exception as exc:
                self.log("QUOTE_SUBSCRIBE_FAILED", f"{code} {type(exc).__name__}: {exc}")

    def quote(self, code, now):
        candidates = [(self.subscribed_ticks.get(code.upper()), "subscription")]
        snapshot_error = None
        try:
            snapshots = self.context.get_full_tick([code]) or {}
            candidates.extend((tick, "snapshot") for symbol, tick in snapshots.items() if symbol.upper() == code.upper())
        except Exception as exc:
            snapshot_error = exc
        candidates.append((self.backfilled_ticks.get(code), "tick_readback"))
        valid = []
        for tick, source in candidates:
            try:
                timestamp = quote_timestamp(tick)
                if 0 < timestamp <= now + 2:
                    valid.append((timestamp, tick, source))
            except (TypeError, ValueError, KeyError):
                continue
        if not valid:
            if snapshot_error is not None:
                raise ValueError(f"Quote snapshot unavailable: {snapshot_error}") from snapshot_error
            raise ValueError("No timestamped quote")
        _, tick, source = max(valid, key=lambda entry: entry[0])
        return tick, source

    def backfill_one_tick_window(self, waiting_codes, now):
        for code in waiting_codes:
            attempted = self.tick_backfill_attempts.get(code, -math.inf)
            if now - attempted < TICK_BACKFILL_RETRY_SECONDS:
                continue
            self.tick_backfill_attempts[code] = now
            end_time = datetime.fromtimestamp(now)
            start = (end_time - timedelta(seconds=TICK_BACKFILL_WINDOW_SECONDS)).strftime("%Y%m%d%H%M%S")
            end = end_time.strftime("%Y%m%d%H%M%S")
            self.log("TICK_BACKFILL_REQUEST", f"{code} {start}..{end}")
            try:
                self.api["download"](code, "tick", start, end)
            except Exception as exc:
                self.log("TICK_BACKFILL_ERROR", f"{code} {type(exc).__name__}: {exc}")
                return

            try:
                data = self.context.get_market_data_ex(
                    TICK_BOOK_FIELDS, [code], period="tick", start_time=start, end_time=end,
                    count=1, dividend_type="none", fill_data=False, subscribe=False,
                ) or {}
                rows = next((frame for symbol, frame in data.items() if symbol.upper() == code.upper()), None)
                if rows is None or rows.empty:
                    self.log("TICK_BACKFILL_EMPTY", code)
                    return

                tick = rows.iloc[-1].to_dict()
                if not set(TICK_BOOK_FIELDS).issubset(tick):
                    raise ValueError("Tick readback lacks timestamp or order book fields")
                age = now - quote_timestamp(tick)
                if not -2 <= age <= QUOTE_MAX_AGE_SECONDS:
                    self.log("TICK_BACKFILL_STALE", f"{code} age={age:.1f}s")
                    return

                self.backfilled_ticks[code] = tick
                self.log("TICK_BACKFILL_READBACK", f"{code} age={age:.1f}s")
            except Exception as exc:
                self.log("TICK_BACKFILL_READ_ERROR", f"{code} {type(exc).__name__}: {exc}")
            return

    def log(self, event, message):
        print(f"[{self.name}] {datetime.now().isoformat()} {event} account=****{self.account[-4:]} {message}")

    def query(self, what):
        rows = self.api["query"](self.account, self.kind, what)
        if rows is None:
            raise ValueError("Account query failed: " + what)
        return list(rows)

    def positions(self):
        return inventory(self.query("POSITION_STATISTICS" if self.kind == "FUTURE" else "POSITION"), self.kind)

    def no_active_orders(self):
        if any(int(o.m_nOrderStatus) not in TERMINAL for o in self.query("ORDER")):
            raise ValueError("Existing account order is active; resolve it before flattening")

    def poll(self, now=None):
        now = time.time() if now is None else now
        if self.halted or self.done or now - self.last_poll < 2:
            return
        self.last_poll = now
        if not self.query("ACCOUNT"):
            raise ValueError("Selected account has no account response")
        if not self.started:
            self.no_active_orders()
            saved, error, _ = self.api["get"](self.key)
            if error:
                raise ValueError("Cannot read persistent batch guard")
            if saved == self.batch:
                raise ValueError("This batch already sent orders; inspect before using a new batch ID")
            if any(str(getattr(o, "m_strRemark", "")).startswith(self.name + "|") for o in self.query("ORDER")):
                raise ValueError("Previous flatten order exists today; do not restart blindly")
            inventory_at_start = self.positions()
            self.remaining = {key: p["available"] for key, p in inventory_at_start.items()}
            self.started = True
            self.log("PLAN", repr(self.remaining))
            for position in inventory_at_start.values():
                if position["skip_reason"]:
                    self.log("SKIP_POSITION", f"{position['code']} total={position['total']} {position['skip_reason']}")
        positions = self.positions()
        if self.pending:
            p = self.pending
            orders = [o for o in self.query("ORDER") if str(o.m_strRemark) == p["tag"]]
            if len(orders) > 1:
                raise ValueError("Multiple broker orders share the unique tag")
            routed = orders and str(orders[0].m_strOrderSysID).strip() and int(orders[0].m_nOrderStatus) in {50, 51, 52, 53, 54, 55, 56}
            if not routed and now - p["time"] >= 10:
                raise ValueError("No broker routing confirmation after 10 seconds; no resubmission")
            if orders and int(orders[0].m_nOrderStatus) in TERMINAL:
                order = orders[0]
                if int(order.m_nOrderStatus) != 56 or integer(order.m_nVolumeTraded) != p["qty"]:
                    raise ValueError("Rejected/canceled/partially filled order: inspect remaining position")
                actual = positions.get(p["key"], {}).get("total", 0)
                if actual > p["before"] - p["qty"]:
                    if now - p["time"] >= 60:
                        raise ValueError("Filled order but position has not reconciled")
                    return
                self.remaining[p["key"]] -= p["qty"]
                self.log("FILLED", p["tag"] + " qty=" + str(p["qty"]))
                self.pending = None
            else:
                if now - p["time"] >= 60 and now - self.last_warning >= 60:
                    self.log("WAIT", "Order still active; no automatic cancel or duplicate order")
                    self.last_warning = now
                return
        self.no_active_orders()
        self.subscribe_positions(now)
        waiting_codes = []
        for key, left in self.remaining.items():
            if left <= 0:
                continue
            position = positions.get(key)
            if not position or position["available"] < left:
                raise ValueError("Position changed outside the pending-order reconciliation")
            try:
                code = position["code"]
                quote, quote_source = self.quote(code, now)
                price = close_price(
                    quote, self.context.get_instrumentdetail(code), position["op"] == 8, now,
                    require_size=True,
                )
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                if now - self.quote_warnings.get(code, 0) >= 30:
                    self.log("WAIT_QUOTE", code + " " + str(exc))
                    self.quote_warnings[code] = now
                waiting_codes.append(code)
                continue
            # One futures lot per order; cash securities max 10k units, keeping the final odd lot.
            qty = min(left, 1 if self.kind == "FUTURE" else 10000)
            error, _ = self.api["save"](self.key, self.batch)
            check, read_error, _ = self.api["get"](self.key)
            if error or read_error or check != self.batch:
                raise ValueError("Persistent batch guard could not be verified; no order sent")
            self.sequence += 1
            tag = self.name + "|" + str(int(now)) + "|" + str(self.sequence)
            self.pending = dict(key=key, qty=qty, before=position["total"], time=now, tag=tag)
            self.log("SUBMIT", f"op={position['op']} code={code} qty={qty} limit={price} tag={tag} quote={quote_source}")
            self.api["send"](position["op"], 1101, self.account, position["code"], 11, price, qty, self.name, 1, tag, self.context)
            return
        if any(left > 0 for left in self.remaining.values()):
            self.backfill_one_tick_window(waiting_codes, now)
            return
        self.done = True
        residual = {str(k): p["total"] for k, p in positions.items() if p["total"]}
        self.log("ROUND_DONE", "residual=" + repr(residual) + " (locked/unavailable holdings are not sold)")


def init(ContextInfo):
    global flatten_controller
    flatten_controller = None
    try:
        if bool(getattr(ContextInfo, "do_back_test", False)) or DRY_RUN:
            raise ValueError("This one-shot closer requires Model Trading live mode")
        selected = str(globals().get("account", "") or "")
        if not selected:
            raise ValueError("No account injected by Model Trading")
        ContextInfo.set_account(selected)
        api = {"query": get_trade_detail_data, "send": passorder, "get": get_py_key, "save": save_py_key,
               "download": download_history_data}
        flatten_controller = FlattenController(ContextInfo, selected, ACCOUNT_TYPE, STRATEGY_NAME, BATCH_ID, api)
        flatten_controller.log("READY", "Close selected account holdings on the next live callback; batch=" + BATCH_ID)
    except Exception as exc:
        print("[FLATTEN_STOP] " + str(exc))


def handlebar(ContextInfo):
    if flatten_controller is None or not ContextInfo.is_last_bar():
        return
    try:
        flatten_controller.poll()
    except Exception as exc:
        flatten_controller.halted = True
        flatten_controller.log("ALARM_STOP", str(exc))
# FLATTEN_CORE-END
