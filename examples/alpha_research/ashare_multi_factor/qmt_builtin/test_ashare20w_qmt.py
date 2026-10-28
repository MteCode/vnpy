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


def test_infer_includes_today() -> None:
    # 不含今天：最后一根 = 昨收
    assert q.infer_includes_today([([9.8, 10.0], 10.0), ([20.0, 21.0], 21.0), ([5.0, 5.1], 5.1)]) is False
    # 含今天：倒数第二根 = 昨收；今天的K线停在昨收（开盘前）或已有集合竞价价的都不计票/计票
    samples = [([10.0, 10.2], 10.0), ([21.0, 20.5], 21.0), ([5.1, 5.1], 5.1), ([7.0, 7.3], 7.0)]
    assert q.infer_includes_today(samples) is True
    # 能判断的不足 3 只、或者互相矛盾：判断不出
    assert q.infer_includes_today([([10.0, 10.2], 10.0), ([5.1, 5.1], 5.1)]) is None
    assert q.infer_includes_today([([10.0, 10.2], 10.0), ([21.0, 20.5], 21.0), ([9.8, 10.0], 10.0)]) is None
    assert q.infer_includes_today([([], 10.0), ([10.0], 10.0)]) is None


def test_load_daily_bars_ex_drops_today_and_suspended() -> None:
    import pandas as pd

    class Ctx:
        def get_market_data_ex(self, fields, codes, **kwargs):
            idx = ["20261023", "20261026", "20261027", "20261028"]
            df = pd.DataFrame({f: [1.0, 2.0, 3.0, 4.0] for f in fields}, index=idx)
            df.loc["20261026", "volume"] = 0          # 停牌日
            return {"A": df, "B": df.iloc[:0]}

    bars = q.load_daily_bars_ex(Ctx(), ["A", "B"], "20261028")
    assert list(bars) == ["A"]
    assert bars["A"]["dates"] == ["20261023", "20261027"], "去掉今天的K线和停牌日"
    assert bars["A"]["close"] == [1.0, 3.0]


def test_load_daily_bars_ex_unavailable_returns_none() -> None:
    class Ctx:
        def get_market_data_ex(self, *args, **kwargs):
            raise ImportError("No module named 'pandas'")

    assert q.load_daily_bars_ex(Ctx(), ["A"], "20261028") is None
