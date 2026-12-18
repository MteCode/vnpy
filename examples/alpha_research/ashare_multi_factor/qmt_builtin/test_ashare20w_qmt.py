"""
QMT 内置版的纯函数：得分合成、卖出计划、调仓日、仓位

运行：
    pytest qmt_builtin/test_ashare20w_qmt.py -q
"""

import sys
from pathlib import Path

import math

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import ashare20w_qmt as q   # noqa: E402

@pytest.fixture(autouse=True)
def legacy_order_fixture(monkeypatch):
    # 旧组合回放使用无日期、无柜台的历史快照。实盘门控单独用完整回报测试。
    monkeypatch.setattr(q, "prepare_order", lambda *args: True)
    monkeypatch.setattr(q, "account_ready", lambda day: True)
    monkeypatch.setattr(q, "dated_details", lambda kind, field, day: q.get_trade_detail_data(q.ACCOUNT,"stock",kind))
    monkeypatch.setattr(q.g, "day", "", raising=False)
    monkeypatch.setattr(q.g, "dd_dirty", False, raising=False)



@pytest.fixture(autouse=True)
def historical_20w_profile(monkeypatch):
    """这些是 20 万旧实例的回放用例；5 万默认值单独在 test_ashare5w_qmt.py 验证。"""
    monkeypatch.setattr(q, "MAX_CAPITAL", 200000.0)
    monkeypatch.setattr(q, "MIN_ORDER_VALUE", 10000.0)


def test_score_rank_normalized_and_weighted() -> None:
    nan = float("nan")
    f = {"X": {"a": 1.0, "b": 3.0}, "Y": {"a": 2.0, "b": nan}, "Z": {"a": 3.0, "b": 1.0}}
    s = dict(q.score_table(f, {"a": 0.2, "b": -0.1}))
    # a 排名归一化：X -0.5, Y 0, Z 0.5；b：X 0.5, Z -0.5, Y 缺失记 0
    assert s["X"] == pytest.approx((0.2 * -0.5 + -0.1 * 0.5) / 0.3)
    assert s["Z"] == pytest.approx((0.2 * 0.5 + -0.1 * -0.5) / 0.3)
    assert [c for c, _ in q.score_table(f, {"a": 0.2, "b": -0.1})] == ["Z", "Y", "X"]


def test_ties_get_average_rank() -> None:
    assert q._avg_rank({"A": 1.0, "B": 2.0, "C": 2.0, "D": 3.0}) == {"A": 1.0, "B": 2.5, "C": 2.5, "D": 4.0}


def test_plan_sells_rules() -> None:
    holdings = {
        "STOP": (100, 10.0, 9.1),      # -9%：止损
        "TP": (100, 10.0, 12.6),       # +26%：止盈
        "OUT": (100, 10.0, 10.0),      # 不在股票池
        "LOW1": (100, 10.0, 10.0),     # 排名 30
        "LOW2": (100, 10.0, 10.0),     # 排名 20
        "LOW3": (100, 10.0, 10.0),     # 排名 16
        "KEEP": (100, 10.0, 10.0),     # 排名 3
        "ST": (100, 10.0, 10.0),
    }
    ranks = {"STOP": 1, "TP": 2, "LOW1": 30, "LOW2": 20, "LOW3": 16, "KEEP": 3, "ST": 0}
    s = q.plan_sells(holdings, ranks, {"ST"}, rebalance_day=True)
    assert s == {"ST": "ST", "STOP": "止损", "TP": "止盈", "OUT": "不在股票池",
                 "LOW1": "排名掉出前15", "LOW2": "排名掉出前15"}, "最多淘汰 2 只，先淘汰排名最差的"
    s = q.plan_sells(holdings, ranks, {"ST"}, rebalance_day=False)
    assert set(s) == {"ST", "STOP", "TP"}, "非调仓日只查 ST、止损、止盈"


def test_coverage_shortfall_per_exchange_on_signal_day() -> None:
    codes = [f"600{i:03d}.SH" for i in range(10)] + [f"000{i:03d}.SZ" for i in range(10)]
    bars = {c: {"dates": ["20261027", "20261028"]} for c in codes}
    assert q.coverage_shortfall(codes, bars, "20261028") == []
    # 沪市只下载到 10-27：深市有 10-28，信号日取到 10-28，沪市必须报不全
    for c in codes[:5]:
        bars[c] = {"dates": ["20261026", "20261027"]}
    assert q.coverage_shortfall(codes, bars, "20261028") == [("SH", 10, 5)]
    del bars[codes[5]]
    assert q.coverage_shortfall(codes, bars, "20261028") == [("SH", 10, 4)]


def test_rebalance_day_every_5_trading_days() -> None:
    days = ["20261022", "20261023", "20261026", "20261027", "20261028", "20261029", "20261030"]
    flags = [q.is_rebalance_day(days, d, anchor="20261022") for d in days]
    assert flags == [True, False, False, False, False, True, False]


def test_next_rebalance() -> None:
    days = ["20261021", "20261022", "20261023", "20261026", "20261027", "20261028",
            "20261029", "20261030", "20261102"]
    assert q.next_rebalance(days, "20261029", anchor="20261022") == (0, "20261029")
    assert q.next_rebalance(days, "20261030", anchor="20261022") == (4, "20261105")
    assert q.next_rebalance(days, "20261102", anchor="20261022") == (3, "20261105")
    # 周末：日历最后一天是 10-30，下一个交易日 11-02 算第 1 天
    assert q.next_rebalance(days[:-1], "20261031", anchor="20261022") == (4, "20261105")
    assert q.next_rebalance(days[:-1], "20261101", anchor="20261022") == (4, "20261105")
    # 下一个调仓日跨周末
    assert q.next_rebalance(days, "20261023", anchor="20261022") == (4, "20261029")
    assert q.next_rebalance(days, "20261102", anchor="20261001") is None
    assert q.rebalance_note(days, "20261102", "20261022").startswith("下次调仓 20261105（再过 3 个交易日")
    assert q.rebalance_note(days, "20261029", "20261022") == "今天是调仓日"
    # 锚点在今天以后（改了锚点、还没到那天）
    assert q.next_rebalance(days, "20261105", anchor="20261106") == (1, "20261106")
    assert q.next_rebalance(days, "20261107", anchor="20261110") == (2, "20261110"), "周六到下周二：周一、周二"
    assert q.rebalance_note(days, "20261105", "20261106").startswith("下次调仓 20261106（再过 1 个交易日")
    # 收盘后预览：day 之后的下一个调仓日
    assert q.rebalance_after(days + ["20261103", "20261104", "20261105"], "20261105", "20261106") == (1, "20261106")
    assert q.rebalance_after(days + ["20261103", "20261104", "20261105"], "20261105", "20261022") == (5, "20261112")
    assert q.rebalance_after(days + ["20261103", "20261104"], "20261104", "20261022") == (1, "20261105")


def test_position_plan_caps_at_20w() -> None:
    assert q.position_plan(200000) == (10, pytest.approx(19000))


def test_stock_factors_short_history_no_crash() -> None:
    n = 30
    x = [10 + i / 29 for i in range(n)]
    f = q.stock_factors(x, [v * 1.01 for v in x], [v * 0.99 for v in x], x, [1e6] * n, [1e7] * n, [0.001] * n)
    assert math.isnan(f["ret_60"]) and math.isnan(f["mom_120_20"])
    assert f["ret_5"] == pytest.approx(x[-1] / x[-6] - 1)


def test_load_daily_bars_drops_today_and_suspended() -> None:
    import pandas as pd

    class Ctx:
        def get_market_data_ex(self, fields, codes, **kwargs):
            idx = ["20261023", "20261026", "20261027", "20261028"]
            df = pd.DataFrame({f: [1.0, 2.0, 3.0, 4.0] for f in fields}, index=idx)
            df.loc["20261026", "volume"] = 0          # 停牌日
            return {"A": df, "B": df.iloc[:0]}

    bars = q.load_daily_bars(Ctx(), ["A", "B"], "20261028")
    assert list(bars) == ["A"]
    assert bars["A"]["dates"] == ["20261023", "20261027"], "去掉今天的K线和停牌日"
    assert bars["A"]["close"] == [1.0, 3.0]


def test_load_daily_bars_error_returns_empty() -> None:
    class Ctx:
        def get_market_data_ex(self, *args, **kwargs):
            raise RuntimeError("数据未下载")

    assert q.load_daily_bars(Ctx(), ["A"], "20261028") == {}


def test_load_daily_bars_volume_lots_to_shares() -> None:
    import pandas as pd

    class Ctx:
        def get_market_data_ex(self, fields, codes, **kwargs):
            return {"A": pd.DataFrame({f: [5.0] for f in fields}, index=["20261027"])}

    assert q.load_daily_bars(Ctx(), ["A"], "20261028")["A"]["volume"] == [500.0], "QMT 成交量是手，换成股"


def test_strategy_stock_only_main_board_and_chinext() -> None:
    assert [c for c in ["600000.SH", "000001.SZ", "300750.SZ", "002594.SZ", "688981.SH", "510300.SH",
                        "159915.SZ", "113050.SH", "128136.SZ", "830799.BJ", "000300.SH"]
            if q.is_strategy_stock(c)] == ["600000.SH", "000001.SZ", "300750.SZ", "002594.SZ"]


def test_injected_account(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    assert q.injected_account() == "", "编辑器里运行：没有注入账号"
    monkeypatch.setattr(builtins, "account", "62220000", raising=False)
    assert q.injected_account() == "62220000", "注入在 builtins 里也能取到"
    monkeypatch.setattr(q, "account", "62221111", raising=False)
    assert q.injected_account() == "62221111", "注入在模块全局里优先"


def test_fill_account_only_first_empty_account() -> None:
    from make_qmt_copies import fill_account

    src = 'X = 1\nACCOUNT = ""   # 注释\ny = \'ACCOUNT = ""\'\n'
    assert fill_account(src, "12345678") == 'X = 1\nACCOUNT = "12345678"   # 注释\ny = \'ACCOUNT = ""\'\n'
    assert fill_account(src, "") == src


def test_bars_target_day() -> None:
    days = ["20261030", "20261102", "20261103"]
    assert q.bars_target_day(days, "20261103", "1000") == "", "盘中不补"
    assert q.bars_target_day(days, "20261103", "1534") == ""
    assert q.bars_target_day(days, "20261103", "1535") == "20261103"
    assert q.bars_target_day(days, "20261103", "0700") == "20261102", "开盘前补到上一个交易日"
    assert q.bars_target_day(days[:2], "20261101", "1200") == "20261030", "周末补到周五"


class _Bars:
    def __init__(self, *days: str) -> None:
        self.index = list(days)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, field):
        assert field in ("close", "volume")
        return [1.0] * len(self.index)


def test_update_bars_after_close_and_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    import datetime as dt
    import types

    codes = ["600000.SH", "600001.SH", "000001.SZ", "000002.SZ"]
    local = dict((c, "20261102") for c in codes)
    downloads = []
    sz_ready = {"ok": False}

    def fake_download(code: str, period: str, start: str, end: str) -> None:
        downloads.append(code)
        if code.endswith(".SH") or sz_ready["ok"]:
            local[code] = "20261103"

    class Ctx:
        def get_trading_dates(self, *args):
            return ["20261030", "20261102", "20261103"]

        def get_stock_list_in_sector(self, sector):
            return codes

        def get_market_data_ex(self, fields, stock_codes, **kwargs):
            return {c: _Bars(*(d for d in self.get_trading_dates() if d <= local[c])) for c in stock_codes}

    clock = {"now": dt.datetime(2026, 11, 3, 14, 0)}

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return clock["now"]

    monkeypatch.setattr(q, "_dt", types.SimpleNamespace(datetime=Clock, timedelta=dt.timedelta))
    monkeypatch.setattr(q, "download_history_data", fake_download, raising=False)
    previews = []
    monkeypatch.setattr(q, "evening_preview", lambda ctx, day: previews.append(day))
    q.g.disabled, q.g.bars_day, q.g.bars_target, q.g.bars_tries, q.g.bars_tried_at = False, "", "", 0, None

    q.update_bars(Ctx())
    assert downloads == [], "盘中不补"

    clock["now"] = dt.datetime(2026, 11, 3, 15, 36)
    q.update_bars(Ctx())
    assert len(downloads) == 4 and q.g.bars_day == "", "深市没补全"
    clock["now"] = dt.datetime(2026, 11, 3, 15, 40)
    q.update_bars(Ctx())
    assert len(downloads) == 4, "不到 10 分钟不再试"

    sz_ready["ok"] = True
    clock["now"] = dt.datetime(2026, 11, 3, 15, 47)
    q.update_bars(Ctx())
    assert len(downloads) == 8 and q.g.bars_day == "20261103"
    clock["now"] = dt.datetime(2026, 11, 3, 16, 30)
    q.update_bars(Ctx())
    assert len(downloads) == 8, "补完不再下载"
    assert previews == ["20261103"], "补完打印一次调仓预览"


def test_update_bars_gives_up_after_max_tries(monkeypatch: pytest.MonkeyPatch) -> None:
    import datetime as dt
    import types

    downloads = []

    class Ctx:
        def get_trading_dates(self, *args):
            return ["20261102", "20261103"]

        def get_stock_list_in_sector(self, sector):
            return ["600000.SH"]

        def get_market_data_ex(self, fields, stock_codes, **kwargs):
            return {"600000.SH": _Bars("20261102")}

    clock = {"now": dt.datetime(2026, 11, 3, 15, 40)}

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return clock["now"]

    monkeypatch.setattr(q, "_dt", types.SimpleNamespace(datetime=Clock, timedelta=dt.timedelta))
    monkeypatch.setattr(q, "download_history_data", lambda *a: downloads.append(a), raising=False)
    monkeypatch.setattr(q, "evening_preview", lambda ctx, day: None)
    q.g.disabled, q.g.bars_day, q.g.bars_target, q.g.bars_tries, q.g.bars_tried_at = False, "", "", 0, None
    for i in range(20):
        clock["now"] = dt.datetime(2026, 11, 3, 15, 40) + dt.timedelta(minutes=11 * i)
        q.update_bars(Ctx())
    assert len(downloads) == q.UPDATE_MAX_TRIES


@pytest.fixture
def daily_cache(monkeypatch):
    import datetime as dt
    from types import SimpleNamespace as NS

    clock = NS(now=dt.datetime(2026, 12, 17, 15, 36))
    days = ["20261211", "20261214", "20261215", "20261216", "20261217", "20261218"]
    codes = ["600000.SH", "000001.SZ"]
    frames = {c: _Bars(*days[:-1]) for c in codes}
    requests, previews = [], []

    def read(fields, stocks, **kwargs):
        assert not kwargs["fill_data"] and not kwargs["subscribe"]
        assert kwargs["count"] == 5 and kwargs["end_time"] == "20261217235959"
        return frames

    ctx = NS(get_stock_list_in_sector=lambda sector: codes, get_market_data_ex=read,
             get_trading_dates=lambda *a: days)
    monkeypatch.setattr(q, "g", NS(bars_target=None, bars_day=""))
    monkeypatch.setattr(q, "_dt", NS(datetime=NS(now=lambda: clock.now), timedelta=dt.timedelta))
    monkeypatch.setattr(q, "download_history_data", lambda *a: requests.append(a), raising=False)
    monkeypatch.setattr(q, "evening_preview", lambda ctx, day: previews.append(day))
    return NS(clock=clock, days=days, codes=codes, frames=frames, ctx=ctx, requests=requests,
              previews=previews, run=lambda: q.refresh_daily_history(ctx, clock.now, days))


def test_forced_close_then_independent_morning_check(daily_cache, monkeypatch):
    f = daily_cache
    f.run()
    f.run()
    assert f.requests == [(c, "1d", "20261202", "") for c in f.codes]
    assert f.previews == ["20261217"]
    f.clock.now = f.clock.now.replace(day=18, hour=7, minute=59)
    f.run()
    assert len(f.requests) == 2
    # 前晚和凌晨读到的当天缓存失效，跨日后实际历史只到 14 日。
    for code in f.codes:
        f.frames[code] = _Bars("20261211", "20261214")

    def download(code, *args):
        f.requests.append((code, *args))
        f.frames[code] = _Bars(*f.days[:-1])

    monkeypatch.setattr(q, "download_history_data", download)
    f.clock.now = f.clock.now.replace(hour=8, minute=0)
    f.run()
    assert len(f.requests) == 4 and q.g.bars_day == "20261217"
    assert f.previews == ["20261217"]


def test_middle_gap_blocks_completion_and_scoring(daily_cache, monkeypatch, capsys):
    f = daily_cache
    f.frames["000001.SZ"] = _Bars("20261211", "20261214", "20261217")
    f.run()
    assert not q.g.bars_day and not f.previews
    bars = {c: {"dates": df.index, "close": df["close"]} for c, df in f.frames.items()}
    monkeypatch.setattr(q, "load_daily_bars", lambda *a: bars)
    monkeypatch.setattr(q, "compute_factor_table", lambda *a: pytest.fail("缺日线不能打分"))
    assert q.signal_for(f.ctx, "20261218", record=True) == ({}, "20261217", True)
    output = capsys.readouterr().out
    assert "20261215 SZ 0/1" in output and "20261216 SZ 0/1" in output


def test_cache_cannot_mask_api_failure(daily_cache, monkeypatch):
    def fail(code, *args):
        if code.endswith(".SH"):
            raise RuntimeError("timeout")
        return False

    monkeypatch.setattr(q, "download_history_data", fail)
    daily_cache.run()
    assert not q.g.bars_day and not daily_cache.previews


def test_zero_volume_and_duplicate_dates_cannot_fill_gap(daily_cache):
    f = daily_cache
    import pandas as pd

    f.frames["600000.SH"] = pd.DataFrame(
        {"close": [1]*5, "volume": [1, 1, 0, 1, 1]},
        index=["20261211", "20261214", "20261215", "20261217", "20261217"])
    assert q.bars_shortfall(f.ctx, f.codes, f.days[:-1]) == ["20261215 SH 0/1", "20261216 SH 0/1"]


def test_early_download_stops_at_cutoff(daily_cache, monkeypatch):
    f = daily_cache
    f.clock.now = f.clock.now.replace(day=18, hour=8, minute=29)
    f.frames.clear()

    def slow_download(*args):
        f.requests.append(args)
        f.clock.now = f.clock.now.replace(minute=30)

    monkeypatch.setattr(q, "download_history_data", slow_download)
    f.run()
    f.run()
    assert len(f.requests) == 1 and not q.g.bars_day


def test_copies_default_to_live_trading() -> None:
    from make_qmt_copies import live_trading

    src = 'DRY_RUN = True                     # 注释\nx = "DRY_RUN = True"\nDRY_RUN = True\n'
    assert live_trading(src) == 'DRY_RUN = False                     # 注释\nx = "DRY_RUN = True"\nDRY_RUN = True\n'
    assert live_trading("DRY_RUN = Truex\n") == "DRY_RUN = Truex\n"
    assert "\nDRY_RUN = False " in (Path(__file__).parent / "ashare20w_qmt.py").read_text(encoding="utf-8"), "一律实盘"


def test_orders_not_routed_stop_buying(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """编辑器「运行」或模型交易「模拟」：passorder 不报单，账户里查不到委托 → 报警、不再买"""
    import datetime as dt
    import types

    sent = []
    account_orders = []
    monkeypatch.setattr(q, "DRY_RUN", False)
    monkeypatch.setattr(q, "passorder", lambda *a: sent.append(a), raising=False)

    def fake_detail(account, kind, what):
        return account_orders if what == "order" else []

    monkeypatch.setattr(q, "get_trade_detail_data", fake_detail, raising=False)
    q.g.order_check_at, q.g.phase = None, "checked"
    q.order(None, "600182.SH", "卖", 1500, 10.9, "止损")
    assert len(sent) == 1 and q.g.order_check_at is not None

    q.g.sell_sent_at = q.g.sells_done_at = dt.datetime.now() - dt.timedelta(seconds=q.CASH_SETTLE_SECONDS + 1)
    q.try_buy(None)
    assert q.g.phase == "bought" and len(sent) == 1, "没报到账户：不买"
    assert "委托没有报到账户" in capsys.readouterr().out

    account_orders.append(types.SimpleNamespace(m_strRemark=q.STRATEGY_NAME, m_nOrderStatus=56))
    q.g.phase = "checked"
    q.try_buy(None)
    assert "委托没有报到账户" not in capsys.readouterr().out, "报到了：照常往下走（这里资金为 0 直接返回）"


def test_buy_count() -> None:
    held = dict((c, 1) for c in "abcdefg")
    assert q.buy_count(10, held, {"a", "b", "c"}, set()) == 6, "已成交、持仓还没刷新的卖单按已卖出算"
    assert q.buy_count(10, held, set(), {"x"}) == 2, "未成交的买单占位"
    assert q.buy_count(10, held, set(), {"a"}) == 3, "部分成交的买单已在持仓里，不重复算"
    assert q.buy_count(5, held, set(), set()) == 0


class _Account:
    """假账户：持仓、委托、可用资金；Ctx 给所有股票报同一个价"""

    def __init__(self, held, orders=(), price=5.0):
        import types

        self.positions = [types.SimpleNamespace(m_strInstrumentID=c[:6], m_strExchangeID=c[7:], m_nVolume=1000,
                                                m_nCanUseVolume=1000, m_dOpenPrice=10.0, m_dMarketValue=19000.0)
                          for c in held]
        self.orders = list(orders)
        self.price = price
        self.sent = []

    def detail(self, account, kind, what):
        import types

        return {"position": self.positions, "order": self.orders,
                "account": [types.SimpleNamespace(m_dAvailable=1e7)]}.get(what, [])

    def get_stock_name(self, code):
        return "名" + code[:3]

    def get_full_tick(self, codes):
        return dict((c, {"lastPrice": self.price, "volume": 1}) for c in codes)

    def get_instrumentdetail(self, code):
        return {}

    def install(self, monkeypatch):
        monkeypatch.setattr(q, "DRY_RUN", False)
        monkeypatch.setattr(q, "get_trade_detail_data", self.detail, raising=False)
        monkeypatch.setattr(q, "passorder", lambda *a: self.sent.append(a), raising=False)

    @staticmethod
    def order(code, status, sell):
        import types

        return types.SimpleNamespace(m_strRemark=q.STRATEGY_NAME, m_nOrderStatus=status, m_nOffsetFlag=49 if sell else 48,
                                     m_strInstrumentID=code[:6], m_strExchangeID=code[7:],
                                     m_nVolumeTotalOriginal=3800, m_nVolumeTraded=3800 if status == 56 else 0,
                                     m_dLimitPrice=5.05)


HELD_1106 = ["600182.SH", "002527.SZ", "300777.SZ", "002892.SZ", "301622.SZ", "603135.SH", "603977.SH"]


def _ready_to_buy(ranks, planned=()):
    q.g.ranks = ranks
    q.g.refill_limit, q.g.planned_sells, q.g.exited, q.g.signal_day = None, set(planned), {}, ""
    q.g.phase, q.g.rebalance_today, q.g.order_check_at, q.g.sells_done_at = "checked", True, None, None


def _settled():
    """卖单早已全部完结：资金回报的等待已过"""
    import datetime as dt

    return dt.datetime.now() - dt.timedelta(seconds=q.CASH_SETTLE_SECONDS + 1)


NEW_RANKS = dict((f"60{i:04d}.SH", i) for i in range(20))


def test_try_buy_waits_for_sells_then_stuck_ones_still_count_as_held(monkeypatch: pytest.MonkeyPatch,
                                                                     capsys: pytest.CaptureFixture) -> None:
    """卖单没完结、没等满：继续等。等满还没成交：那几只还在账户里，仍算持仓，只买到 10 只（账户可用资金很大，光靠资金拦不住）"""
    import datetime as dt

    acct = _Account(HELD_1106, [_Account.order(c, 50, True) for c in HELD_1106[:3]])
    acct.install(monkeypatch)
    _ready_to_buy(NEW_RANKS, HELD_1106[:3])

    q.g.sell_sent_at = dt.datetime.now() - dt.timedelta(seconds=q.BUY_WAIT_SECONDS - 5)
    q.try_buy(acct)
    assert q.g.phase == "checked" and acct.sent == [], "卖单没完结、没等满：继续等"

    q.g.sell_sent_at = dt.datetime.now() - dt.timedelta(seconds=q.BUY_WAIT_SECONDS + 1)
    q.try_buy(acct)
    out = capsys.readouterr().out
    assert len(acct.sent) == 3 and "计划买入 3 只，报出 3 只" in out, "7 只还都在账户里，买 3 只就到 10 只，不能超过"
    assert "卖单等到现在还没成交：002527.SZ 300777.SZ 600182.SH" in out and "仍算持仓" in out
    assert "最新价 5.00，限价 5.05" in out, "日志同时打印最新价和保护限价"


@pytest.mark.parametrize("refreshed", [True, False], ids=["持仓已刷新", "持仓回报晚几秒"])
def test_try_buy_after_sells_fill_replays_2026_11_06(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
                                                     refreshed: bool) -> None:
    """2026-11-06：柜台 3 分钟才回报成交，当时等满 120 秒就按 7 只算、只买了 3 只；现在等到成交后买 6 只，到 10 只"""
    import datetime as dt

    held = HELD_1106[3:] if refreshed else HELD_1106
    acct = _Account(held, [_Account.order(c, q.ORDER_FILLED, True) for c in HELD_1106[:3]])
    acct.install(monkeypatch)
    _ready_to_buy(NEW_RANKS, HELD_1106[:3])
    q.g.sell_sent_at, q.g.sells_done_at = dt.datetime.now() - dt.timedelta(seconds=180), _settled()
    q.try_buy(acct)
    assert len(acct.sent) == 6 and "计划买入 6 只，报出 6 只" in capsys.readouterr().out


def test_cash_settle_counts_from_when_sells_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    """柜台 3 分钟才成交：看到全部完结后再等一会儿让资金回报到位，不能从发单时算"""
    import datetime as dt

    acct = _Account(HELD_1106[3:], [_Account.order(c, q.ORDER_FILLED, True) for c in HELD_1106[:3]])
    acct.install(monkeypatch)
    _ready_to_buy(NEW_RANKS, HELD_1106[:3])
    q.g.sell_sent_at = dt.datetime.now() - dt.timedelta(seconds=180)
    q.try_buy(acct)
    assert acct.sent == [] and q.g.phase == "checked" and q.g.sells_done_at is not None
    q.g.sells_done_at = _settled()
    q.try_buy(acct)
    assert len(acct.sent) == 6 and q.g.phase == "bought"


def test_rejected_sell_still_counts_as_held(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """卖单是废单：股票还在账户里，不能按卖掉算"""
    import datetime as dt

    orders = [_Account.order(HELD_1106[0], 57, True)] + [_Account.order(c, q.ORDER_FILLED, True) for c in HELD_1106[1:3]]
    acct = _Account([HELD_1106[0]] + HELD_1106[3:], orders)
    acct.install(monkeypatch)
    _ready_to_buy(NEW_RANKS, HELD_1106[:3])
    q.g.sell_sent_at, q.g.sells_done_at = dt.datetime.now() - dt.timedelta(seconds=30), _settled()
    q.try_buy(acct)
    assert len(acct.sent) == 5, "持仓 5 只（含废单那只），买 5 只到 10 只"


def test_stock_sold_today_is_not_bought_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """今天卖掉的股票即使排名靠前，今天也不买回"""
    import datetime as dt

    sold = "600000.SH"
    acct = _Account(HELD_1106[3:], [_Account.order(sold, q.ORDER_FILLED, True)])
    acct.install(monkeypatch)
    _ready_to_buy(NEW_RANKS, [sold])
    q.g.sell_sent_at, q.g.sells_done_at = dt.datetime.now() - dt.timedelta(seconds=30), _settled()
    q.try_buy(acct)
    codes = [a[3] for a in acct.sent]
    assert sold not in codes and codes[0] == "600001.SH" and len(codes) == 6


def test_rebalance_with_all_sells_blocked_still_buys_without_false_alarm(monkeypatch: pytest.MonkeyPatch,
                                                                         capsys: pytest.CaptureFixture) -> None:
    """调仓日要卖的只有 1 只且跌停，一笔卖单没发出：不能误报"委托没有报到账户"，空位照补"""
    codes = [f"60{i:04d}.SH" for i in range(9)]
    blocked = codes[0]
    acct = _Account(codes, price=10.0)
    acct.install(monkeypatch)
    acct.get_instrumentdetail = lambda code: {"DownStopPrice": 10.0} if code == blocked else {}
    monkeypatch.setattr(q, "trading_days", lambda ctx, count=400: ["20261120"])
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, day: True)
    ranks = dict(NEW_RANKS)
    ranks[blocked] = 100
    _ready_to_buy(ranks)
    q.g.stale, q.g.pending_exit, q.g.sell_sent_at, q.g.phase = False, {}, None, "idle"
    q.daily_check(acct, "20261120")
    assert acct.sent == [] and q.g.sell_sent_at is None and blocked in q.g.pending_exit
    q.try_buy(acct)
    assert "委托没有报到账户" not in capsys.readouterr().out
    assert [a[3] for a in acct.sent] == ["600009.SH"], "跌停那只仍算持仓，补 1 只到 10 只"


def test_restart_does_not_rebuy_orders_filled_but_not_yet_in_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    """买单已成交、持仓回报还没到时重启：不能把同一批再买一遍"""
    bought = [f"60{i:04d}.SH" for i in range(6)]
    acct = _Account(HELD_1106[3:], [_Account.order(c, q.ORDER_FILLED, False) for c in bought])
    acct.install(monkeypatch)
    _ready_to_buy(NEW_RANKS)
    q.g.sell_sent_at = None
    q.try_buy(acct)
    assert acct.sent == []


def test_rejected_buy_moves_on_to_next_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """今天买单被拒的股票，重启补仓时顺延下一名，不重复下"""
    acct = _Account(HELD_1106[3:], [_Account.order("600000.SH", 57, False)])
    acct.install(monkeypatch)
    _ready_to_buy(NEW_RANKS)
    q.g.sell_sent_at = None
    q.try_buy(acct)
    assert [a[3] for a in acct.sent] == [f"60{i:04d}.SH" for i in range(1, 7)]


def test_drop_limit_and_plan_sells_full_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    holdings = dict((c, (1000, 10.0, 10.0)) for c in "ABCDEFG")
    ranks = {"A": 3, "B": 16, "C": 30, "D": 100, "E": 500, "F": 2000, "G": 2700}
    assert set(q.plan_sells(holdings, ranks, set(), True)) == {"F", "G"}, "平时最多 2 只，先卖最差的"
    assert set(q.plan_sells(holdings, ranks, set(), True, None)) == set("BCDEFG"), "不限只数：前 15 以外全卖，前 15 以内的留下"
    assert q.plan_sells(holdings, ranks, set(), False, None) == {}, "非调仓日不按排名卖"
    monkeypatch.setattr(q, "FULL_SWITCH_DAY", "20261113")
    assert q.drop_limit("20261113") is None and q.drop_limit("20261120") == q.N_DROP
    monkeypatch.setattr(q, "FULL_SWITCH_DAY", "")
    assert q.drop_limit("") == q.N_DROP and q.drop_limit("20261113") == q.N_DROP, "没配日期时不生效"


def _full_switch_account(monkeypatch: pytest.MonkeyPatch, today: str):
    """7 只旧持仓都在前 15 名以外（价 10 元 = 成本，不触发止损止盈）"""
    acct = _Account(HELD_1106, price=10.0)
    acct.install(monkeypatch)
    monkeypatch.setattr(q, "FULL_SWITCH_DAY", "20261113")
    monkeypatch.setattr(q, "trading_days", lambda ctx, count=400: [today])
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, day: True)
    ranks = dict(NEW_RANKS)
    ranks.update((c, 100 + 50 * i) for i, c in enumerate(HELD_1106))
    _ready_to_buy(ranks)
    q.g.stale, q.g.pending_exit, q.g.sell_sent_at, q.g.phase = False, {}, None, "idle"
    return acct


def test_full_switch_day_sells_all_old_then_buys_ten(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    import datetime as dt

    acct = _full_switch_account(monkeypatch, "20261113")
    q.daily_check(acct, "20261113")
    assert sorted(a[3] for a in acct.sent if a[0] == 24) == sorted(HELD_1106), "前 15 名以外的 7 只全卖"
    assert "一次换仓" in capsys.readouterr().out

    acct.positions, acct.orders = [], [_Account.order(c, q.ORDER_FILLED, True) for c in HELD_1106]
    q.g.sell_sent_at, q.g.sells_done_at = dt.datetime.now() - dt.timedelta(seconds=180), _settled()
    q.try_buy(acct)
    buys = [a[3] for a in acct.sent if a[0] == 23]
    assert buys == [f"60{i:04d}.SH" for i in range(10)], "卖完后从榜单第 1 名往下买满 10 只"


def test_full_switch_day_with_stuck_sells_never_exceeds_ten(monkeypatch: pytest.MonkeyPatch) -> None:
    """一次换仓时 2 只卖单等满 10 分钟没成交：这 2 只还在账户里，只买 8 只，一共 10 只"""
    import datetime as dt

    acct = _full_switch_account(monkeypatch, "20261113")
    q.daily_check(acct, "20261113")
    acct.positions = acct.positions[:2]
    acct.orders = ([_Account.order(c, 50, True) for c in HELD_1106[:2]]
                   + [_Account.order(c, q.ORDER_FILLED, True) for c in HELD_1106[2:]])
    q.g.sell_sent_at = dt.datetime.now() - dt.timedelta(seconds=q.BUY_WAIT_SECONDS + 1)
    q.try_buy(acct)
    assert len([a for a in acct.sent if a[0] == 23]) == 8


def test_other_rebalance_days_keep_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    acct = _full_switch_account(monkeypatch, "20261120")
    q.daily_check(acct, "20261120")
    assert sorted(a[3] for a in acct.sent if a[0] == 24) == sorted(HELD_1106[-2:]), "11-20 起恢复每次最多 2 只，先卖最差的"


def _handlebar_account(monkeypatch: pytest.MonkeyPatch, now, calendar: list[str]):
    """驱动 handlebar：固定当前时间和交易日历，记录有没有进到每日检查"""
    import datetime as dt
    import types

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    acct = _Account(HELD_1106, price=10.0)
    acct.install(monkeypatch)
    acct.is_last_bar = lambda: True
    monkeypatch.setattr(q._dt, "datetime", Clock)
    monkeypatch.setattr(q, "trading_days", lambda ctx, count=400: calendar)
    monkeypatch.setattr(q, "get_py_key", lambda k: ("", 0, ""), raising=False)
    monkeypatch.setattr(q, "compute_signal", lambda ctx, today: None)
    calls = []
    monkeypatch.setattr(q, "daily_check", lambda ctx, today: calls.append(today))
    monkeypatch.setattr(q.g, "dd_day", "", raising=False)
    monkeypatch.setattr(q.g, "dd_last", None, raising=False)
    q.g.disabled, q.g.day, q.g.ranks, q.g.signal_tried, q.g.order_check_at = False, "", {"600000.SH": 0}, "", None
    q.g.phase = "idle"
    return types.SimpleNamespace(acct=acct, calls=calls)


def test_weekend_tick_does_nothing(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """周日 09:35 QMT 推了行情：不换日、不检查、不下单"""
    from datetime import datetime

    h = _handlebar_account(monkeypatch, datetime(2026, 11, 8, 9, 35), ["20261106"])
    q.handlebar(h.acct)
    assert h.calls == [] and q.g.day == "" and q.g.phase == "idle" and "新交易日" not in capsys.readouterr().out


def test_holiday_weekday_skips_the_check(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """工作日但日历里没有今天（节假日）：今天不检查、不下单"""
    from datetime import datetime

    h = _handlebar_account(monkeypatch, datetime(2026, 10, 2, 9, 35), ["20260930"])
    q.handlebar(h.acct)
    assert h.calls == [] and q.g.phase == "bought" and "按非交易日处理" in capsys.readouterr().out


def test_trading_day_still_runs_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime

    h = _handlebar_account(monkeypatch, datetime(2026, 11, 9, 9, 31, 5), ["20261106", "20261109"])
    q.handlebar(h.acct)
    assert h.calls == ["20261109"]


def _refill_account(monkeypatch: pytest.MonkeyPatch, held, today="20261110"):
    """非调仓日 09:31：持仓 held，成本和现价都是 10 元，不触发止损止盈"""
    acct = _Account(held, price=10.0)
    acct.install(monkeypatch)
    monkeypatch.setattr(q, "trading_days", lambda ctx, count=400: [today])
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, day: False)
    _ready_to_buy(NEW_RANKS)
    q.g.stale, q.g.pending_exit, q.g.sell_sent_at, q.g.phase, q.g.rebalance_today = False, {}, None, "idle", False
    return acct


def _set_prices(acct, prices):
    """个别股票换现价，其余 10 元"""
    acct.get_full_tick = lambda codes: dict((c, {"lastPrice": prices.get(c, 10.0), "volume": 1}) for c in codes)


FULL_NINE = [f"00{i:04d}.SZ" for i in range(1, 10)]


def test_refill_count() -> None:
    assert q.refill_count(200000.0, 7) == 3
    assert q.refill_count(200000.0, 10) == 0
    assert q.refill_count(200000.0, 12) == 0, "多于目标只数：不补，也不能是负数"
    assert q.refill_count(0.0, 0) == 0, "资金取不到：不补"


def test_refill_buys_by_rank_on_ordinary_day(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """非调仓日开盘持仓 7 只：不按排名卖，按排名补 3 只到 10 只"""
    acct = _refill_account(monkeypatch, HELD_1106)
    q.daily_check(acct, "20261110")
    assert acct.sent == [] and q.g.rebalance_today and q.g.refill_limit == 3
    assert "按排名补 3 只" in capsys.readouterr().out
    q.try_buy(acct)
    assert [(a[0], a[3]) for a in acct.sent] == [(23, "600000.SH"), (23, "600001.SH"), (23, "600002.SH")]
    assert q.g.phase == "bought", "只补一次，后面的 tick 不再进来"


def test_no_refill_when_holdings_are_full(monkeypatch: pytest.MonkeyPatch) -> None:
    acct = _refill_account(monkeypatch, FULL_NINE + ["000010.SZ"])
    q.daily_check(acct, "20261110")
    assert acct.sent == [] and not q.g.rebalance_today and q.g.refill_limit == 0


def test_no_refill_without_valid_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    """日线不全、信号没算出来：只查止损止盈，不补仓"""
    acct = _refill_account(monkeypatch, HELD_1106)
    q.g.stale = True
    q.daily_check(acct, "20261110")
    assert acct.sent == [] and not q.g.rebalance_today

    acct = _refill_account(monkeypatch, HELD_1106)
    q.g.ranks = {}
    q.daily_check(acct, "20261110")
    assert acct.sent == [] and not q.g.rebalance_today


def test_exit_is_refilled_next_day_skipping_the_name_just_sold(monkeypatch: pytest.MonkeyPatch) -> None:
    """第 1 天开盘 10 只、1 只止损：当天不补。第 2 天开盘 9 只：补 1 只，止损那只排名还在最前也跳过，买下一名"""
    stopped = "600000.SH"
    acct = _refill_account(monkeypatch, [stopped] + FULL_NINE)
    _set_prices(acct, {stopped: 9.0})
    q.daily_check(acct, "20261110")
    assert [(a[0], a[3]) for a in acct.sent] == [(24, stopped)] and not q.g.rebalance_today, "开盘 10 只，今天不补"

    acct.positions, acct.orders, acct.sent = acct.positions[1:], [], []
    _set_prices(acct, {})
    exited = dict(q.g.exited)
    assert exited == {stopped: "20261110"}
    q.new_day(acct, "20261111")
    _ready_to_buy(NEW_RANKS)
    q.g.exited, q.g.signal_day, q.g.phase, q.g.rebalance_today = exited, "20261110", "idle", False
    q.daily_check(acct, "20261111")
    assert q.g.refill_limit == 1 and q.g.sell_sent_at is None
    q.try_buy(acct)
    assert [(a[0], a[3]) for a in acct.sent] == [(23, "600001.SH")]


def test_just_exited_only_covers_the_signal_day() -> None:
    exited = {"A": "20261110", "B": "20261111"}
    assert q.just_exited(exited, "20261111") == {"B"}, "第二天跳过"
    assert q.just_exited(exited, "20261112") == set(), "第三天起可以再买"
    assert q.just_exited({"A": "20261001"}, "20261001") == {"A"}, "隔着长假：信号日就是卖出日，节后第一天仍跳过"


def test_name_sold_two_days_ago_can_be_bought_again(monkeypatch: pytest.MonkeyPatch) -> None:
    stopped = "600000.SH"
    acct = _refill_account(monkeypatch, FULL_NINE)
    q.g.exited, q.g.signal_day = {stopped: "20261109"}, "20261110"
    q.daily_check(acct, "20261111")
    q.try_buy(acct)
    assert [a[3] for a in acct.sent] == [stopped]


def test_rank_out_sells_are_not_skipped_next_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """按排名调出、ST 卖出的不进跳过名单，只有止损止盈"""
    acct = _full_switch_account(monkeypatch, "20261120")
    q.daily_check(acct, "20261120")
    assert len([a for a in acct.sent if a[0] == 24]) == 2 and q.g.exited == {}


def test_take_profit_only_skips_next_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """止盈和止损一样只跳过第二天，没有 10 天的禁买期"""
    won = "600000.SH"
    acct = _refill_account(monkeypatch, [won] + FULL_NINE)
    _set_prices(acct, {won: 12.6})
    q.daily_check(acct, "20261110")
    assert [(a[0], a[3]) for a in acct.sent] == [(24, won)] and q.g.exited == {won: "20261110"}
    assert not hasattr(q, "REENTRY_DAYS") and not hasattr(q.g, "tp_blocked")


def test_refill_day_new_exit_waits_for_sell_and_is_filled_tomorrow(monkeypatch: pytest.MonkeyPatch) -> None:
    """开盘 8 只、今天又止损 1 只：先等卖单；只补开盘就空着的 2 只，今天卖的第二天再补，也不买回"""
    import datetime as dt

    stopped = "600000.SH"
    acct = _refill_account(monkeypatch, [stopped] + FULL_NINE[:7])
    _set_prices(acct, {stopped: 9.0})
    q.daily_check(acct, "20261110")
    assert [(a[0], a[3]) for a in acct.sent] == [(24, stopped)] and q.g.refill_limit == 2 and q.g.sell_sent_at

    acct.orders = [_Account.order(stopped, 50, True)]
    q.try_buy(acct)
    assert len(acct.sent) == 1 and q.g.phase == "checked", "卖单没完结：先不买"

    acct.positions, acct.orders = acct.positions[1:], [_Account.order(stopped, q.ORDER_FILLED, True)]
    q.g.sell_sent_at, q.g.sells_done_at = dt.datetime.now() - dt.timedelta(seconds=30), _settled()
    q.try_buy(acct)
    assert [a[3] for a in acct.sent if a[0] == 23] == ["600001.SH", "600002.SH"]


def test_refill_day_sells_not_routed_stops_buying(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """补仓日的卖单没报到账户：报警，今天不再下单"""
    stopped = "600000.SH"
    acct = _refill_account(monkeypatch, [stopped] + FULL_NINE[:7])
    _set_prices(acct, {stopped: 9.0})
    q.daily_check(acct, "20261110")
    q.g.sells_done_at = _settled()
    q.try_buy(acct)
    assert [a[0] for a in acct.sent] == [24] and q.g.phase == "bought" and "委托没有报到账户" in capsys.readouterr().out


def test_refill_limit_does_not_leak_to_next_day(monkeypatch: pytest.MonkeyPatch) -> None:
    q.g.day, q.g.refill_limit = "20261110", 2
    q.new_day(None, "20261111")
    assert q.g.refill_limit is None, "第二天调仓日要能补满，不受昨天的上限限制"

    acct = _full_switch_account(monkeypatch, "20261113")
    q.g.refill_limit = 2
    q.daily_check(acct, "20261113")
    assert q.g.refill_limit is None


def test_restart_waits_for_sells_still_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """调仓日重启时重启前的卖单还没完结：和正常调仓一样等，不立刻买"""
    acct = _Account(HELD_1106, [_Account.order(HELD_1106[0], 50, True)])
    acct.install(monkeypatch)
    monkeypatch.setattr(q, "trading_days", lambda ctx, count=400: ["20261113"])
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, today: True)
    _ready_to_buy(NEW_RANKS)
    q.g.stale = False
    q.resume_today(acct, "20261113", "0935")
    assert q.g.sell_sent_at is not None and q.g.phase == "checked"
    q.try_buy(acct)
    assert acct.sent == [] and q.g.phase == "checked"


def test_protective_prices_stay_inside_price_band() -> None:
    assert q.buy_limit(10.00, 9.99, 11.0) == 10.08, "卖一低于最新价时按卖一算"
    assert q.buy_limit(5.27, 5.28, 5.79) == 5.33
    assert q.buy_limit(5.00, 5.00, 0) == 5.05, "浮点误差不能把 5.05 取成 5.04"
    assert q.buy_limit(10.70, 10.70, 10.75) == 10.75, "不超过涨停价"
    assert q.buy_limit(10.00, 0.0, 0) == 10.10, "没有卖一用最新价"
    assert q.sell_limit(10.00, 10.05, 9.0) == 9.95, "买一高于最新价时按买一算"
    assert q.sell_limit(5.00, 5.00, 0) == 4.95, "浮点误差不能把 4.95 取成 4.96"
    assert q.sell_limit(9.20, 9.20, 9.15) == 9.15, "不低于跌停价"
    assert q.sell_limit(10.00, 0.0, 0) == 9.90, "没有买一用最新价"
    for cents in range(100, 20000, 7):
        ask = cents / 100
        buy, sell = q.buy_limit(ask, ask, 0), q.sell_limit(ask, ask, 0)
        assert ask <= buy <= ask * 1.02 + 1e-9, "能和卖一成交，且不超出笼子"
        assert ask * 0.98 - 1e-9 <= sell <= ask, "能和买一成交，且不超出笼子"


def test_orders_use_best_ask_and_bid(monkeypatch: pytest.MonkeyPatch) -> None:
    """下单价取盘口：买看卖一、卖看买一；五档取不到时退回最新价"""
    acct = _Account(HELD_1106, [])
    acct.install(monkeypatch)
    acct.get_full_tick = lambda codes: dict(
        (c, {"lastPrice": 10.0, "volume": 1, "askPrice": [9.99, 10.0], "bidPrice": [9.98, 9.97]}) for c in codes)
    assert q.ticks(acct, ["600000.SH"])["600000.SH"][4:] == (9.99, 9.98)
    _ready_to_buy(NEW_RANKS)
    q.g.sell_sent_at = None
    q.try_buy(acct)
    assert acct.sent and all(a[5] == 10.08 for a in acct.sent), "9.99 × 1.01 向下取整"
    acct.get_full_tick = lambda codes: dict((c, {"lastPrice": 10.0, "volume": 1, "askPrice": [], "bidPrice": None}) for c in codes)
    assert q.ticks(acct, ["600000.SH"])["600000.SH"][4:] == (0.0, 0.0)


def test_restart_on_rebalance_day_only_buys_shortfall(monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture) -> None:
    """调仓日重启、今天已下过单：不卖；持仓 7 只 + 1 笔买单未成交 → 再买 2 只，不重复买那 1 只"""
    filled_sells = [_Account.order(c, 56, True) for c in ("600999.SH", "000999.SZ", "300999.SZ")]
    acct = _Account(HELD_1106, filled_sells + [_Account.order("600000.SH", 50, False)])
    acct.install(monkeypatch)
    monkeypatch.setattr(q, "trading_days", lambda ctx, count=400: ["20261106"])
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, today: True)
    q.g.ranks = dict((f"60{i:04d}.SH", i) for i in range(20))
    q.g.refill_limit, q.g.planned_sells, q.g.stale, q.g.exited, q.g.signal_day = None, set(), False, {}, ""

    q.resume_today(acct, "20261106", q.CATCHUP_DEADLINE[:2] + "00")
    assert q.g.phase == "checked" and q.g.rebalance_today and q.g.sell_sent_at is None
    q.try_buy(acct)
    codes = [a[3] for a in acct.sent]
    assert codes == ["600001.SH", "600002.SH"] and all(a[0] == 23 for a in acct.sent), "只买不卖，跳过已有买单的"
    assert "只把持仓补到目标只数" in capsys.readouterr().out

    q.resume_today(acct, "20261106", q.CATCHUP_DEADLINE)
    assert q.g.phase == "bought" and "之后不再补仓" in capsys.readouterr().out
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, today: False)
    q.resume_today(acct, "20261106", "0945")
    assert q.g.phase == "bought" and "不再重复检查" in capsys.readouterr().out


def test_preview_rebalance(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """预览：止损、排名掉出前 15 的卖，按排名补满；不下单、不改状态"""
    import types

    def pos(code, volume, cost, value):
        sym, ex = code.split(".")
        return types.SimpleNamespace(m_strInstrumentID=sym, m_strExchangeID=ex, m_nVolume=volume,
                                     m_nCanUseVolume=volume, m_dOpenPrice=cost, m_dMarketValue=value)

    positions = [pos("600182.SH", 1500, 12.15, 17085), pos("300777.SZ", 1000, 18.76, 19450),
                 pos("002892.SZ", 2300, 8.20, 20700), pos("603977.SH", 1800, 10.15, 17910)]
    prices = {"600182.SH": 11.0, "300777.SZ": 19.45, "002892.SZ": 9.0, "603977.SH": 9.95}

    def fake_detail(account, kind, what):
        if what == "position":
            return positions
        if what == "account":
            return [types.SimpleNamespace(m_dAvailable=1e7)]
        return []

    class Ctx:
        def get_stock_name(self, code):
            return "*ST坏" if code == "000002.SZ" else "名" + code[:3]

        def get_full_tick(self, codes):
            return dict((c, {"lastPrice": prices[c], "volume": 1}) for c in codes)

        def get_instrumentdetail(self, code):
            return {}

    sent = []
    monkeypatch.setattr(q, "get_trade_detail_data", fake_detail, raising=False)
    monkeypatch.setattr(q, "passorder", lambda *a: sent.append(a), raising=False)
    ranks = {"000001.SZ": 0, "000002.SZ": 1, "603977.SH": 2, "600000.SH": 3, "600001.SH": 4,
             "002892.SZ": 30, "300777.SZ": 40, "600182.SH": 5}
    ranks.update((f"60{i:04d}.SH", 10 + i) for i in range(10))
    q.g.ranks, q.g.exited = {"keep": 1}, {"600000.SH": "20261105"}
    q.preview_rebalance(Ctx(), ranks, "20261105", "预览")
    out = capsys.readouterr().out
    assert "600182.SH 名600  名次 6" in out and "卖（止损）" in out
    assert out.count("卖（排名掉出前15）") == 2
    assert "预计卖出 3 只，买入 9 只" in out, "4 - 3 = 1 只留下，补到 10 只"
    assert "买 600000.SH" not in out, "信号日当天止损止盈卖掉的不买"
    assert "买 000001.SZ" in out and "000002.SZ" not in out, "ST 不买"
    assert "买 603977.SH" not in out, "已持有的不买"
    assert sent == [] and q.g.ranks == {"keep": 1}, "预览不下单、不改状态"


def test_two_stage_scores_match_local_two_stage() -> None:
    """QMT 版两段式得分与本地 two_stage_signal.two_stage 逐只一致（含平局、因子缺值、成交额不够的）"""
    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from conditional_screen import pool_mask
    from two_stage_signal import two_stage

    rng = np.random.default_rng(11)
    n = 400
    codes = [f"{600000 + k}.SH" for k in range(n)]
    comp = rng.normal(size=n)
    amount = rng.choice([1e6, 6e6, 2e7, 8e7], size=n)
    amihud = rng.integers(0, 30, size=n).astype(float)        # 取整数：制造大量平局
    amt20 = rng.integers(0, 30, size=n).astype(float) * 1e7
    amihud[rng.choice(n, 20, replace=False)] = np.nan
    amt20[rng.choice(n, 20, replace=False)] = np.nan

    factors = {c: {"amount_1": amount[k], "amihud_20": amihud[k], "amount_20": amt20[k]} for k, c in enumerate(codes)}
    got = dict(q.two_stage_scores(list(zip(codes, comp, strict=True)), factors))

    pool = pool_mask(comp[None, :], (amount >= q.POOL_MIN_AMOUNT)[None, :], q.POOL_KEEP)
    want = two_stage(comp[None, :], pool, [amihud[None, :], -amt20[None, :]])[0]
    assert np.array_equal(np.array([got[c] for c in codes]), want), "逐只完全相等，排名才不会因浮点差异错位"
    order = [c for c, _ in q.two_stage_scores(list(zip(codes, comp, strict=True)), factors)]
    assert order == [codes[k] for k in np.argsort(-want, kind="stable")]
    assert len(set(want[pool[0]])) == pool[0].sum(), "池内平局已按现行得分拆开"


def test_two_stage_factors_match_lab_definition() -> None:
    """stock_factors 里的 amount_20、amihud_20 与本地 two_stage_signal.LAB_FACTORS 一致"""
    from datetime import datetime, timedelta

    import numpy as np
    import polars as pl

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from two_stage_signal import lab_factor_frame

    rng = np.random.default_rng(5)
    n = 140
    c = list(10 * np.exp(np.cumsum(rng.normal(0, 0.02, n))))
    a = list(rng.uniform(5e6, 5e7, n))
    o = h = l_ = c
    v = [1e6] * n
    f = q.stock_factors(o, h, l_, c, v, a, [0.0] * n)
    df = pl.DataFrame({"datetime": [datetime(2026, 1, 1) + timedelta(days=k) for k in range(n)],
                       "close": c, "volume": v, "turnover": a})
    lab = lab_factor_frame(df, ["amihud_20", "amount_20"])
    assert f["amount_1"] == a[-1]
    assert f["amount_20"] == pytest.approx(lab["amount_20"][-1], rel=1e-12)
    assert f["amihud_20"] == pytest.approx(lab["amihud_20"][-1], rel=1e-12)
    short = q.stock_factors(o[:20], h[:20], l_[:20], c[:20], v[:20], a[:20], [0.0] * 20)
    assert math.isnan(short["amihud_20"]), "不足 21 根K线（20 个日收益）为空，与本地 rolling_sum 一致"


# ======================================================================
# 组合回撤清仓（状态存 QMT 服务器，不读写本地文件）
# ======================================================================
def test_strategy_reads_no_files_and_imports_nothing_extra() -> None:
    """QMT 内置策略运行时不能读文件：源文件里不能出现 open，也不能多 import"""
    import ast

    tree = ast.parse(Path(q.__file__).read_text(encoding="utf-8"))
    calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "open" not in calls
    imports = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imports |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imports == {"datetime", "math", "sys", "json"}


def test_drawdown_same_days_as_backtest_risk_manager() -> None:
    """随机净值路径：QMT 每个交易日开盘是否在清仓期，与回测前一天收盘的风控档位完全一致"""
    import random

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from risk_manager import RiskLevel, RiskManager

    fires = 0
    random.seed(7)
    days = [str(20200000 + i) for i in range(500)]
    for _ in range(30):
        risk = RiskManager(max_drawdown=q.DD_LIMIT, reduce_drawdown=-1.0, cooldown_days=q.DD_COOLDOWN_DAYS)
        nav = 200000.0
        risk.update(nav)
        index, peak, fire = 1.0, 1.0, ""
        for i in range(1, len(days) - 1):
            rate = random.gauss(0.0005, 0.03)
            nav *= 1 + rate
            before = risk.halt_count
            risk.update(nav)
            index, peak, fire = q.update_drawdown(index, peak, fire, days[i], rate, q.halt_elapsed(days, days[i], fire))
            assert (fire == days[i]) == (risk.halt_count > before)
            assert q.in_drawdown_halt(days, days[i + 1], fire) == (risk.level == RiskLevel.HALT)
            fires += risk.halt_count > before
    assert fires > 30, "随机路径要真的触发过清仓，这个对照才有意义"


def test_in_drawdown_halt_covers_ten_trading_days() -> None:
    days = [f"2026{i:04d}" for i in range(1, 16)]
    assert not q.in_drawdown_halt(days, days[1], ""), "没有触发"
    assert not q.in_drawdown_halt(days, days[0], days[0]), "触发是收盘后的事，当天开盘不算"
    assert all(q.in_drawdown_halt(days, days[i], days[0]) for i in range(1, 11))
    assert not q.in_drawdown_halt(days, days[11], days[0]), "第 11 个交易日开盘买回"
    assert not q.in_drawdown_halt(days, days[3], "20990101"), "触发日不在日历里：不算清仓期"


def test_day_return_counts_trades_and_fees() -> None:
    deals = [("600000.SH", True, 1000, 19000.0, 30.0), ("600001.SH", False, 1000, 20000.0, 5.0)]
    assert q.deals_net_cash(deals) == pytest.approx(-1035.0)
    assert q.day_return(190000.0, 200000.0, 191035.0, -1035.0) == pytest.approx(0.0), "换股本身不是盈亏，只有手续费和涨跌才是"
    assert q.day_return(190000.0, 200000.0, 186000.0, 0.0) == pytest.approx(-0.02)


def test_volumes_match() -> None:
    last = {"600000.SH": 1000, "600001.SH": 500}
    deals = [("600000.SH", True, 1000, 1.0, 0.0), ("600002.SH", False, 300, 1.0, 0.0)]
    assert q.volumes_match(last, deals, {"600001.SH": 500, "600002.SH": 300})
    assert not q.volumes_match(last, deals, {"600001.SH": 500}), "买的没进持仓"
    assert not q.volumes_match(last, [], {}), "持仓查询突然返回空，不能当成全亏了"
    assert not q.volumes_match({"600000.SH": 1000}, [], {"600000.SH": 1300}), "送转股"


def _deal(code, sell, volume, amount, fee=0.0):
    import types

    return types.SimpleNamespace(m_strInstrumentID=code[:6], m_strExchangeID=code[7:], m_nOffsetFlag=49 if sell else 48,
                                 m_strTradeID=str(id(code)), m_strOrderSysID=code, m_nVolume=volume, m_dPrice=amount / volume, m_dTradeAmount=amount, m_dComssion=fee)


DD_DAYS = [f"202611{i:02d}" for i in range(1, 21)]


def _close_account(monkeypatch: pytest.MonkeyPatch, held):
    """收盘记净值用的假账户：10 只，每只市值 19000，账户可用资金 1000 万"""
    acct = _Account(held, price=10.0)
    acct.install(monkeypatch)
    acct.deals = []
    detail = acct.detail
    monkeypatch.setattr(q, "get_trade_detail_data", lambda a, k, w: acct.deals if w == "deal" else detail(a, k, w), raising=False)
    monkeypatch.setattr(q, "trading_days", lambda ctx, count=400: DD_DAYS)
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, day: False)
    for name, value in (("dd_index", 1.0), ("dd_peak", 1.0), ("dd_fire_day", ""), ("dd_day", ""), ("dd_last", None),
                        ("dd_empty_wait", ""), ("dd_state_known", True), ("dd_loaded", True)):
        monkeypatch.setattr(q.g, name, value, raising=False)
    acct.store = {}
    monkeypatch.setattr(q, "get_py_key", lambda key: (acct.store.get(key, ""), 0, ""), raising=False)
    monkeypatch.setattr(q, "save_py_key", lambda key, value: (acct.store.__setitem__(key, value), (0, ""))[1], raising=False)
    _ready_to_buy(NEW_RANKS)
    q.g.stale, q.g.pending_exit, q.g.sell_sent_at, q.g.phase, q.g.rebalance_today = False, {}, None, "idle", False
    return acct


def _close(acct, day, each=None):
    import datetime as dt

    if each is not None:
        for p in acct.positions:
            p.m_dMarketValue = each
    q.drawdown_close(acct, dt.datetime.strptime(day + "1505", "%Y%m%d%H%M"))


FULL_TEN = FULL_NINE + ["000010.SZ"]


def test_drawdown_waits_for_the_close(monkeypatch: pytest.MonkeyPatch) -> None:
    import datetime as dt

    acct = _close_account(monkeypatch, FULL_TEN)
    q.drawdown_close(acct, dt.datetime(2026, 11, 1, 15, 4))
    assert q.g.dd_last is None, "15:05 之前不记"
    _close(acct, DD_DAYS[0])
    assert q.g.dd_last[0] == DD_DAYS[0] and q.g.dd_index == 1.0, "第一天只记基准"


def test_drawdown_halt_sells_all_waits_ten_days_then_buys_back(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)
    _close(acct, DD_DAYS[0], 19000.0)
    _close(acct, DD_DAYS[1], 19000.0 - 3200.0)          # 10 只共亏 3.2 万 = 20 万的 -16%
    assert q.g.dd_fire_day == DD_DAYS[1] and q.g.dd_index == pytest.approx(0.84)
    assert "触发清仓" in capsys.readouterr().out
    assert acct.sent == [], "触发当天收盘不下单"

    # 第二天 09:31：全部卖出，调仓日也不买
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, day: True)
    q.daily_check(acct, DD_DAYS[2])
    assert sorted(a[3] for a in acct.sent) == sorted(FULL_TEN) and {a[0] for a in acct.sent} == {24}
    assert not q.g.rebalance_today and "全部卖出、不买入" in capsys.readouterr().out
    q.g.sell_sent_at = None

    # 成交后空仓
    acct.deals = [_deal(c, True, 1000, 15800.0, 30.0) for c in FULL_TEN]
    acct.positions = []
    _close(acct, DD_DAYS[2])
    acct.deals = []

    # 空仓期每天都不买；第 10 个交易日收盘后最高点重算
    sent = len(acct.sent)
    for k in range(3, 12):
        q.new_day(acct, DD_DAYS[k])
        q.g.ranks = NEW_RANKS
        q.daily_check(acct, DD_DAYS[k])
        assert not q.g.rebalance_today and len(acct.sent) == sent, DD_DAYS[k]
        _close(acct, DD_DAYS[k])
    assert q.g.dd_fire_day == "" and q.g.dd_peak == q.g.dd_index
    assert "清仓期结束" in capsys.readouterr().out

    # 第 11 个交易日买回 10 只，不再清仓
    q.new_day(acct, DD_DAYS[12])
    q.g.ranks = NEW_RANKS
    q.daily_check(acct, DD_DAYS[12])
    assert q.g.rebalance_today
    q.g.sell_sent_at = None
    q.try_buy(acct)
    assert len(acct.sent) == sent + 10 and {a[0] for a in acct.sent[sent:]} == {23}


def test_halt_keeps_trying_limit_down_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """跌停卖不掉的留到第二天接着卖"""
    acct = _close_account(monkeypatch, FULL_TEN)
    q.g.dd_fire_day = DD_DAYS[1]
    blocked = FULL_TEN[0]
    real = acct.get_instrumentdetail
    acct.get_instrumentdetail = lambda code: {"DownStopPrice": 10.0} if code == blocked else real(code)
    q.daily_check(acct, DD_DAYS[2])
    assert blocked not in [a[3] for a in acct.sent] and q.g.pending_exit == {blocked: q.DD_SELL_REASON}


def test_restart_during_halt_does_not_buy(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    acct = _close_account(monkeypatch, [])
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, day: True)
    q.g.dd_fire_day = DD_DAYS[1]
    q.resume_today(acct, DD_DAYS[3], "1000")
    assert q.g.phase == "bought" and "不买入" in capsys.readouterr().out


def test_preview_says_no_trades_during_halt(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)
    q.g.dd_fire_day = DD_DAYS[1]
    q.preview_rebalance(acct, NEW_RANKS, DD_DAYS[1], "预览")
    assert "不调仓、不买入" in capsys.readouterr().out


def test_cash_flows_do_not_look_like_losses(monkeypatch: pytest.MonkeyPatch) -> None:
    """账户出入金：可用资金变了，但持仓和成交没变，净值不动"""
    import types

    acct = _close_account(monkeypatch, FULL_TEN)
    detail = q.get_trade_detail_data
    cash = {"now": 1e7}
    monkeypatch.setattr(q, "get_trade_detail_data",
                        lambda a, k, w: [types.SimpleNamespace(m_dAvailable=cash["now"])] if w == "account" else detail(a, k, w), raising=False)
    _close(acct, DD_DAYS[0], 19000.0)
    cash["now"] = 5e6
    _close(acct, DD_DAYS[1], 19000.0)
    assert q.g.dd_index == pytest.approx(1.0) and q.g.dd_fire_day == ""


@pytest.mark.parametrize("case", ["持仓突然查不到", "送转股", "漏了一天", "盈亏离谱"])
def test_bad_data_never_triggers_a_sell(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, case: str) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)
    _close(acct, DD_DAYS[0], 19000.0)
    day = DD_DAYS[1]
    if case == "持仓突然查不到":
        acct.positions = []
    elif case == "送转股":
        acct.positions[0].m_nVolume = 1300
        acct.positions[0].m_dMarketValue = 10000.0
    elif case == "漏了一天":
        day = DD_DAYS[3]
        for p in acct.positions:
            p.m_dMarketValue = 10000.0
    else:
        for p in acct.positions:
            p.m_dMarketValue = 5000.0
    _close(acct, day)
    assert q.g.dd_index == pytest.approx(1.0) and q.g.dd_fire_day == ""
    assert "净值待核" in capsys.readouterr().out
    assert q.g.dd_last[0] == DD_DAYS[0], "保留最后有效断点"


def test_missing_market_value_retries_next_minute(monkeypatch: pytest.MonkeyPatch) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)
    _close(acct, DD_DAYS[0], 19000.0)
    acct.positions[0].m_dMarketValue = 0.0
    _close(acct, DD_DAYS[1])
    assert q.g.dd_day == DD_DAYS[0] and q.g.dd_index == 1.0, "市值还没回报：今天还没算，下一分钟再试"


def test_error_in_drawdown_does_not_stop_bars_update(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """记净值出错只报警，收盘补日线照常"""
    acct = _close_account(monkeypatch, FULL_TEN)
    monkeypatch.setattr(q.g, "disabled", False, raising=False)
    import datetime as dt
    class Clock(dt.datetime):
        @classmethod
        def now(cls):
            return cls(2026,11,2,15,10)
    monkeypatch.setattr(q._dt, "datetime", Clock)
    monkeypatch.setattr(q, "drawdown_close", lambda ctx, now: 1 / 0)
    monkeypatch.setattr(q, "bars_target_day", lambda *a: "")
    q.update_bars(acct)
    assert "记录组合净值出错" in capsys.readouterr().out


def _empty_restart(monkeypatch: pytest.MonkeyPatch, held=()):
    """刚重启（内存里什么都没有）"""
    acct = _close_account(monkeypatch, list(held))
    monkeypatch.setattr(q.g, "dd_empty_wait", "", raising=False)
    monkeypatch.setattr(q.g, "dd_state_known", False, raising=False)
    return acct


def test_empty_restart_waits_ten_trading_days_then_builds(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """清仓期内重启：账户空仓、内存里没有触发日，不能马上买回"""
    acct = _empty_restart(monkeypatch)
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, day: True)
    for k in range(5, 15):
        q.new_day(acct, DD_DAYS[k])
        q.g.ranks = NEW_RANKS
        q.daily_check(acct, DD_DAYS[k])
        assert not q.g.rebalance_today and acct.sent == [], DD_DAYS[k]
    assert "不买入" in capsys.readouterr().out
    q.new_day(acct, DD_DAYS[15])
    q.g.ranks = NEW_RANKS
    q.daily_check(acct, DD_DAYS[15])
    assert q.g.rebalance_today, "等满 10 个交易日后建仓"
    q.try_buy(acct)
    assert len(acct.sent) == 10


def test_empty_at_restart_is_never_a_reason_to_sell(monkeypatch: pytest.MonkeyPatch) -> None:
    """持仓查询在重启后第一次偶尔返回空：第二天看到持仓就取消等待，不卖、照常补仓"""
    acct = _empty_restart(monkeypatch)
    q.daily_check(acct, DD_DAYS[5])
    assert q.g.dd_empty_wait == DD_DAYS[4] and acct.sent == []

    real = _Account(HELD_1106, price=10.0)
    acct.positions = real.positions
    q.new_day(acct, DD_DAYS[6])
    q.g.ranks = NEW_RANKS
    q.daily_check(acct, DD_DAYS[6])
    assert q.g.dd_empty_wait == "" and acct.sent == [] and q.g.refill_limit == 3


def test_restart_with_holdings_does_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    acct = _empty_restart(monkeypatch, FULL_TEN)
    q.daily_check(acct, DD_DAYS[5])
    assert q.g.dd_empty_wait == "" and q.g.dd_state_known


def test_empty_restart_build_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    acct = _empty_restart(monkeypatch)
    monkeypatch.setattr(q, "DD_EMPTY_START_BUILD", True)
    q.daily_check(acct, DD_DAYS[5])
    assert q.g.rebalance_today, "用户确认要马上建仓"


def test_empty_after_known_halt_buys_back_on_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    """粘贴时带了清仓触发日：清仓期满当天建仓，不再多等"""
    acct = _empty_restart(monkeypatch)
    q.g.dd_fire_day = DD_DAYS[0]
    q.daily_check(acct, DD_DAYS[11])
    assert q.g.rebalance_today and q.g.dd_empty_wait == ""


def test_restart_during_empty_wait_does_not_buy(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    acct = _empty_restart(monkeypatch)
    monkeypatch.setattr(q, "is_rebalance_day", lambda days, day: True)
    q.resume_today(acct, DD_DAYS[5], "1000")
    assert q.g.phase == "bought" and q.g.dd_empty_wait == DD_DAYS[4] and "不买入" in capsys.readouterr().out


def _restart():
    """模拟重启：内存清空，只有 QMT 服务器上的记录还在"""
    q.g.dd_index, q.g.dd_peak, q.g.dd_fire_day, q.g.dd_empty_wait = 1.0, 1.0, "", ""
    q.g.dd_state_known, q.g.dd_loaded, q.g.dd_day, q.g.dd_last = False, False, "", None
    q.g.pending_exit = {}
    q.load_dd_state()


def test_dd_state_round_trip() -> None:
    last = ("20261110", 132090.0, 200000.0, {"600000.SH": 1000, "300001.SZ": 500})
    assert q.decode_dd_state(q.encode_dd_state(0.9163, 1.0, "20261109", last)) == (0.9163, 1.0, "20261109", last)
    empty = ("20261110", 0.0, 200000.0, {})
    assert q.decode_dd_state(q.encode_dd_state(1.0, 1.0, "", empty)) == (1.0, 1.0, "", empty)


@pytest.mark.parametrize("bad", ["乱码", "2|1|1||20261110|1|1|", "1|x|1||20261110|1|1|", "1|-1|1||20261110|1|1|", "1|1|1||abc|1|1|",
                                 "1|1|1||20261110|1|1|600000.SH:abc", "20261110-120418|-0.0837|20261110|0.9163|1.0000"])
def test_bad_state_is_rejected(bad: str) -> None:
    assert q.decode_dd_state(bad) is None


def test_restart_gives_same_drawdown_as_no_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    """重启后第二天的盈亏也照常算，和没重启完全一样"""
    def run(restart):
        acct = _close_account(monkeypatch, FULL_TEN)
        _close(acct, DD_DAYS[0], 19000.0)
        _close(acct, DD_DAYS[1], 18000.0)
        if restart:
            _restart()
        _close(acct, DD_DAYS[2], 17500.0)
        return q.g.dd_index, q.g.dd_peak, q.g.dd_last[0]

    assert run(True) == run(False) == (pytest.approx(0.92625), 1.0, DD_DAYS[2])


def test_restart_after_close_does_not_count_the_day_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)
    _close(acct, DD_DAYS[0], 19000.0)
    _close(acct, DD_DAYS[1], 18000.0)
    _restart()
    _close(acct, DD_DAYS[1], 18000.0)
    assert q.g.dd_index == pytest.approx(0.95) and q.g.dd_day == DD_DAYS[1]


def test_restart_during_halt_keeps_selling_and_not_buying(monkeypatch: pytest.MonkeyPatch) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)
    _close(acct, DD_DAYS[0], 19000.0)
    _close(acct, DD_DAYS[1], 15800.0)
    _restart()
    assert q.g.dd_fire_day == DD_DAYS[1]

    monkeypatch.setattr(q, "is_rebalance_day", lambda days, day: True)
    q.daily_check(acct, DD_DAYS[2])
    assert sorted(a[3] for a in acct.sent) == sorted(FULL_TEN) and not q.g.rebalance_today

    acct.deals = [_deal(c, True, 1000, 15800.0, 30.0) for c in FULL_TEN]
    acct.positions = []
    _close(acct, DD_DAYS[2])
    acct.deals = []
    _restart()
    sent = len(acct.sent)
    q.daily_check(acct, DD_DAYS[3])
    assert not q.g.rebalance_today and len(acct.sent) == sent, "空仓期内重启不买回"
    assert q.g.dd_empty_wait == "", "状态读到了，不用再多等"


def test_empty_account_with_a_record_builds_without_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """读到了状态、不在清仓期：空仓就是真的该建仓"""
    acct = _close_account(monkeypatch, [])
    _close(acct, DD_DAYS[4])
    _restart()
    q.daily_check(acct, DD_DAYS[5])
    assert q.g.rebalance_today and q.g.dd_empty_wait == ""


@pytest.mark.parametrize("fail", ["返回错误", "抛异常"])
def test_read_failure_never_overwrites_the_record_and_retries(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, fail: str) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)
    _close(acct, DD_DAYS[0], 19000.0)
    _close(acct, DD_DAYS[1], 18000.0)
    good, saved = q.get_py_key, dict(acct.store)

    def broken(key):
        if fail == "抛异常":
            raise RuntimeError("no server")
        return "", -1, "no server"

    monkeypatch.setattr(q, "get_py_key", broken, raising=False)
    _restart()
    assert not q.g.dd_loaded and "读 QMT 里存的组合回撤状态失败" in capsys.readouterr().out
    _close(acct, DD_DAYS[2], 17500.0)
    assert acct.store == saved and "今天不保存" in capsys.readouterr().out

    monkeypatch.setattr(q, "get_py_key", good, raising=False)
    _close(acct, DD_DAYS[2], 17500.0)
    assert q.g.dd_loaded and q.g.dd_index == pytest.approx(0.95*0.975) and q.g.dd_last[0] == DD_DAYS[2], "恢复后接着原来的回撤算"
    assert "状态已存" in capsys.readouterr().out and acct.store != saved


@pytest.mark.parametrize("fail", ["存失败", "读回来不一样", "抛异常"])
def test_save_failure_only_warns(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, fail: str) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)

    def broken_save(key, value):
        if fail == "抛异常":
            raise RuntimeError("no server")
        return (1, "full") if fail == "存失败" else (0, "")

    monkeypatch.setattr(q, "save_py_key", broken_save, raising=False)
    _close(acct, DD_DAYS[0], 19000.0)
    assert q.g.dd_last[0] == DD_DAYS[0] and "重启会丢" in capsys.readouterr().out


def test_saved_message_is_in_the_daily_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)
    _close(acct, DD_DAYS[0], 19000.0)
    out = capsys.readouterr().out
    assert "组合净值" in out and "状态已存" in out and acct.store[q.DD_STATE_KEY].startswith("1|")


def test_ignore_up_to_clears_old_state_only(monkeypatch: pytest.MonkeyPatch) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)
    _close(acct, DD_DAYS[0], 19000.0)
    _close(acct, DD_DAYS[1], 18000.0)
    monkeypatch.setattr(q, "DD_STATE_IGNORE_UP_TO", DD_DAYS[1])
    _restart()
    assert q.g.dd_index == 1.0 and q.g.dd_last is None and not q.g.dd_state_known

    _close(acct, DD_DAYS[2], 18000.0)
    _restart()
    assert q.g.dd_last[0] == DD_DAYS[2], "之后存的照常用，常量不用改回来"


def test_bad_record_blocks_overwrite(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    acct = _close_account(monkeypatch, FULL_TEN)
    acct.store[q.DD_STATE_KEY] = "乱码"
    _restart()
    assert not q.g.dd_loaded and not q.g.dd_state_known and q.g.dd_index == 1.0 and "格式不对" in capsys.readouterr().out


def test_init_reads_state_from_qmt(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    acct = _close_account(monkeypatch, FULL_TEN)
    _close(acct, DD_DAYS[0], 19000.0)
    _close(acct, DD_DAYS[1], 18000.0)
    monkeypatch.setattr(q, "ACCOUNT", "acct")
    monkeypatch.setattr(q, "rebalance_note", lambda *a: "")
    q.init(types.SimpleNamespace(set_account=lambda a: None, schedule_run=lambda *a: None))
    assert q.g.dd_loaded and q.g.dd_index == pytest.approx(0.95) and q.g.dd_last[0] == DD_DAYS[1] and q.g.dd_day == DD_DAYS[1]
