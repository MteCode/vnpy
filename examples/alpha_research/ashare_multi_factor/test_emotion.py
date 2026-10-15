"""
情绪龙头：涨停识别的测试

涨停价算错一分钱，涨停/一字板/开盘封死全都判错，候选池、标签和"次日能不能
买到"跟着全错，而且不会报错。所以这一层必须有测试兜住。

运行：
    pytest test_emotion.py -v
"""

import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from emotion_data import (                                            # noqa: E402
    attach_limits,
    limit_pct,
    limit_prices,
    round_price,
    round_price_vec,
)


# ----------------------------------------------------------------------
# 涨跌幅与取整
# ----------------------------------------------------------------------
def test_limit_pct_main_board() -> None:
    assert limit_pct("600000.SSE", date(2026, 10, 14)) == 0.10
    assert limit_pct("000001.SZSE", date(2018, 1, 2)) == 0.10


def test_limit_pct_chinext_regime_change() -> None:
    """创业板 2020-08-24 注册制改革起涨跌幅从10%变为20%"""
    assert limit_pct("300750.SZSE", date(2020, 8, 21)) == 0.10
    assert limit_pct("300750.SZSE", date(2020, 8, 24)) == 0.20
    assert limit_pct("301622.SZSE", date(2026, 10, 14)) == 0.20


def test_round_half_up_not_bankers() -> None:
    """交易所是四舍五入，不是银行家舍入；也不能被浮点尾差带偏"""
    assert round_price(2.675) == 2.68           # float 里 2.675 实际是 2.67499999...
    assert round_price(10.005) == 10.01
    assert round_price(9.9 * 1.1) == 10.89      # 9.9*1.1 = 10.890000000000001


def test_known_limit_prices() -> None:
    """几个手算核对过的涨跌停价"""
    assert limit_prices(8.28, 0.10) == (9.11, 7.45)       # 8.28*1.1=9.108 → 9.11；*0.9=7.452 → 7.45
    assert limit_prices(19.50, 0.20) == (23.40, 15.60)
    assert limit_prices(1.81, 0.10) == (1.99, 1.63)       # 1.991 → 1.99；1.629 → 1.63


def test_vectorized_matches_decimal() -> None:
    """
    向量化取整与逐个 Decimal 取整完全一致

    千万行上只能用向量化版本，它要是在某些价格上差一分钱，涨停就会漏判。
    覆盖 1~300 元、10%/20% 两档，含大量正好落在半分上的价格。
    """
    rng = np.random.default_rng(20261015)
    pre = np.round(rng.uniform(1, 300, 200_000), 2)

    for pct in (0.10, 0.20):
        ref = np.array([limit_prices(p, pct) for p in pre])     # 全程十进制，作为标准答案
        for col, factor in ((0, 1 + pct), (1, 1 - pct)):
            vec = round_price_vec(pre * factor)
            mismatch = np.flatnonzero(np.abs(vec - ref[:, col]) > 1e-9)
            assert mismatch.size == 0, (
                f"pct={pct} factor={factor} 有 {mismatch.size} 个不一致，"
                f"例 pre={pre[mismatch[:3]]} vec={vec[mismatch[:3]]} ref={ref[mismatch[:3], col]}"
            )


def test_half_cent_rounds_up() -> None:
    """
    正好落在半分上的要进位

    4.35 × 0.9 = 3.915，交易所跌停价 3.92。先浮点相乘再取整会得到 3.91
    （4.35*0.9 在浮点里是 3.91499999…）——这正是原先参考实现的错误。
    """
    assert limit_prices(4.35, 0.10)[1] == 3.92
    assert limit_prices(41.55, 0.10)[1] == 37.40
    assert limit_prices(262.45, 0.10)[1] == 236.21


# ----------------------------------------------------------------------
# 涨停、一字、炸板、开盘封死
# ----------------------------------------------------------------------
def panel_row(**kw) -> dict:
    row = {
        "datetime": datetime(2026, 10, 14), "vt_symbol": "600000.SSE",
        "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
        "pre_close": 10.0, "suspended": False, "amount": 1e7,
    }
    row.update(kw)
    return row


def flags(**kw) -> dict:
    df = attach_limits(pl.DataFrame([panel_row(**kw)]).with_columns(pl.col("datetime").cast(pl.Datetime("us"))))
    return df.row(0, named=True)


def test_sealed_limit_up() -> None:
    """收在涨停价：涨停，不是炸板"""
    r = flags(open=10.2, high=11.0, low=10.1, close=11.0)
    assert r["limit_up"] == 11.0
    assert r["is_zt"] and not r["zhaban"] and not r["one_word"]


def test_one_word_board() -> None:
    """全天封在涨停价：一字板，开盘就封死，次日按开盘价是买不到的"""
    r = flags(open=11.0, high=11.0, low=11.0, close=11.0)
    assert r["is_zt"] and r["one_word"] and r["open_zt"]


def test_zhaban() -> None:
    """摸到涨停但没封住：炸板，不算涨停"""
    r = flags(open=10.2, high=11.0, low=10.1, close=10.6)
    assert r["zhaban"] and not r["is_zt"]


def test_one_cent_below_is_not_limit_up() -> None:
    """差一分钱就不是涨停：容差只能吸收浮点误差，不能吞掉一个价位"""
    r = flags(open=10.2, high=10.99, low=10.1, close=10.99)
    assert not r["is_zt"] and not r["zhaban"]


def test_limit_down_and_open_dt() -> None:
    """跌停与开盘跌停（次日开盘卖不出去）"""
    r = flags(open=9.0, high=9.3, low=9.0, close=9.0)
    assert r["limit_down"] == 9.0
    assert r["is_dt"] and r["open_dt"]


def test_chinext_uses_20pct_after_reform() -> None:
    """创业板改革后 +10% 不算涨停"""
    r = flags(vt_symbol="300777.SZSE", open=10.2, high=11.0, low=10.1, close=11.0)
    assert r["limit_up"] == 12.0
    assert not r["is_zt"]


def test_suspended_is_never_limit_up() -> None:
    """停牌日价格不动，不能被当成涨停或跌停"""
    r = flags(open=11.0, high=11.0, low=11.0, close=11.0, suspended=True)
    assert not r["is_zt"] and not r["is_dt"] and not r["tradable"]


@pytest.mark.parametrize("pre", [1.81, 3.33, 7.77, 12.35, 99.99])
def test_actual_limit_close_detected(pre: float) -> None:
    """收盘价恰好等于交易所涨停价时一定识别为涨停"""
    up, _ = limit_prices(pre, 0.10)
    r = flags(pre_close=pre, open=pre, high=up, low=pre, close=up)
    assert r["is_zt"], f"昨收 {pre} 涨停价 {up} 没识别出来"


# ----------------------------------------------------------------------
# 回测模拟
# ----------------------------------------------------------------------
from emotion_backtest import Costs, simulate, STAMP_CUT                # noqa: E402

D = [date(2026, 3, 2), date(2026, 3, 3), date(2026, 3, 4), date(2026, 3, 5)]
NO_COST = Costs(commission=0, min_commission=0, transfer=0, stamp_old=0, stamp_new=0, slippage=0)


def bars(prices: dict, open_dt: dict | None = None) -> dict:
    """{(代码, 日期): (复权开盘, 复权收盘, 可交易, 开盘跌停)}"""
    open_dt = open_dt or {}
    return {(s, d): (o, c, True, open_dt.get((s, d), False)) for (s, d), (o, c) in prices.items()}


def test_buy_next_open_sell_following_open() -> None:
    """t 日选出，t+1 开盘买，t+2 开盘卖，收益只取两个开盘价之间"""
    mkt = bars({("A", D[1]): (10.0, 12.0), ("A", D[2]): (11.0, 9.0)})
    eq, trades = simulate({D[0]: ["A"]}, mkt, D[:3], 100_000, 1, NO_COST)

    assert len(trades) == 1
    assert trades[0]["buy"] == D[1] and trades[0]["sell"] == D[2]
    assert trades[0]["ret"] == pytest.approx(0.10)
    assert eq[-1][1] == pytest.approx(110_000)


def test_never_sells_on_buy_day() -> None:
    """T+1：买入当天的收盘就算大涨也不能卖"""
    mkt = bars({("A", D[1]): (10.0, 11.0)})
    _, trades = simulate({D[0]: ["A"]}, mkt, D[:2], 100_000, 1, NO_COST)

    assert trades == []


def test_open_limit_down_holds_until_sellable() -> None:
    """开盘跌停卖不出，顺延到下一个交易日开盘"""
    mkt = bars(
        {("A", D[1]): (10.0, 10.0), ("A", D[2]): (9.0, 9.0), ("A", D[3]): (8.5, 8.5)},
        open_dt={("A", D[2]): True},
    )
    _, trades = simulate({D[0]: ["A"]}, mkt, D, 100_000, 1, NO_COST)

    assert len(trades) == 1
    assert trades[0]["sell"] == D[3]
    assert trades[0]["ret"] == pytest.approx(-0.15)


def test_costs_are_charged() -> None:
    """平盘进出，亏掉的正好是两边冲击成本与手续费"""
    c = Costs()
    mkt = bars({("A", D[1]): (10.0, 10.0), ("A", D[2]): (10.0, 10.0)})
    eq, trades = simulate({D[0]: ["A"]}, mkt, D[:3], 100_000, 1, c)

    assert trades[0]["ret"] < -2 * c.slippage
    assert eq[-1][1] < 100_000 * (1 - 2 * c.slippage)


def test_stamp_tax_halved_after_cut() -> None:
    """2023-08-28 起印花税从千1降到万5"""
    c = Costs()
    before = c.sell_fee(100_000, date(2023, 8, 25))
    after = c.sell_fee(100_000, STAMP_CUT)

    assert before - after == pytest.approx(100_000 * 0.0005)
