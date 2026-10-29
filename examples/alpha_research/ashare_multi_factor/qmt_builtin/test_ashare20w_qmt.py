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


def test_spearman() -> None:
    assert q.spearman(["A", "B", "C", "D"], ["A", "B", "C", "D"]) == (1.0, 4)
    assert q.spearman(["A", "B", "C", "D"], ["D", "C", "B", "A"]) == (-1.0, 4)
    rho, n = q.spearman(["A", "B", "X", "C"], ["A", "Y", "B", "C"])
    assert (rho, n) == (1.0, 3), "只比共同代码"


def test_check_external_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(q, "MIN_EXTERNAL_COUNT", 5)
    codes = [f"600{i:03d}.SH" for i in range(20)]
    own = [(c, -i) for i, c in enumerate(codes)]
    msg = {"type": "signal", "signal_day": "20261029", "scores": [[c, -i] for i, c in enumerate(codes)]}

    scores, note, block = q.check_external_signal(msg, "20261029", own, False)
    assert scores[0] == ("600000.SH", 0.0) and not block and "排名相关 1.0000" in note

    assert q.check_external_signal(None, "20261029", own, False)[0] is None
    assert q.check_external_signal({**msg, "signal_day": "20261028"}, "20261029", own, False)[:3:2] == (None, False), \
        "信号日不是上一个交易日：不用，但不阻止用本策略信号调仓"
    assert q.check_external_signal({**msg, "scores": msg["scores"][:4]}, "20261029", own, False)[0] is None

    reversed_msg = {**msg, "scores": msg["scores"][::-1]}
    scores, note, block = q.check_external_signal(reversed_msg, "20261029", own, False)
    assert scores is None and block, "与本策略信号相关性太低：当天不调仓"

    scores, note, block = q.check_external_signal(reversed_msg, "20261029", own, True)
    assert scores is not None and not block and "无法交叉核对" in note, "本策略日线不全时直接用外部信号"

    star = {**msg, "scores": [["688001.SH", 1.0]] + msg["scores"]}
    assert q.check_external_signal(star, "20261029", own, False)[0][0][0] == "600000.SH", "剔除科创板"


def test_fill_missing_bars_downloads_only_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import pandas as pd

    have = {"A.SH": ["20261027", "20261028"], "B.SZ": ["20261027"]}
    downloaded = []

    def download(code, period, start, end):
        downloaded.append((code, period, start, end))
        have[code] = have[code] + [start]

    class Ctx:
        def get_market_data_ex(self, fields, codes, **kwargs):
            return {c: pd.DataFrame({f: [1.0] * len(have[c]) for f in fields}, index=have[c]) for c in codes}

    monkeypatch.setattr(q, "download_history_data", download, raising=False)
    bars = q.load_daily_bars(Ctx(), ["A.SH", "B.SZ"], "20261029")
    bars = q.fill_missing_bars(Ctx(), ["A.SH", "B.SZ"], bars, "20261028", "20261029")
    assert downloaded == [("B.SZ", "1d", "20261028", "20261028")]
    assert bars["B.SZ"]["dates"][-1] == "20261028"


def test_fill_missing_bars_without_download_function() -> None:
    bars = {"A.SH": {"dates": ["20261027"]}}
    assert q.fill_missing_bars(None, ["A.SH"], bars, "20261028", "20261029") is bars
