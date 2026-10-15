"""
ST 过滤的测试：信号日与成交日（下一个交易日）都不能是 ST

运行：
    pytest test_st_filter.py -q
"""

import sys
from datetime import datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from st_filter import filter_st, filter_st_next_day                   # noqa: E402

D = [datetime(2026, 3, d) for d in (2, 3, 4, 5)]


def signal() -> pl.DataFrame:
    rows = [(d, s, 1.0) for d in D for s in ("600001.SSE", "600002.SSE", "600003.SSE")]
    return pl.DataFrame(rows, schema=["datetime", "vt_symbol", "signal"], orient="row")


def periods(*items: tuple[str, datetime, datetime]) -> pl.DataFrame:
    return pl.DataFrame(list(items), schema=["vt_symbol", "start", "end"], orient="row")


def test_st_on_signal_day_removed() -> None:
    p = periods(("600001.SSE", D[1], D[1]))
    out = filter_st_next_day(signal(), p)
    assert out.filter((pl.col("datetime") == D[1]) & (pl.col("vt_symbol") == "600001.SSE")).height == 0


def test_st_from_next_day_removed_on_signal_day() -> None:
    """3 月 4 日戴帽：3 月 3 日的信号会在 3 月 4 日成交，必须剔除；3 月 2 日的不受影响"""
    p = periods(("600002.SSE", D[2], datetime(2099, 1, 1)))
    out = filter_st_next_day(signal(), p)
    kept = out.filter(pl.col("vt_symbol") == "600002.SSE")["datetime"].to_list()
    assert kept == [D[0]]
    # 只按当天剔除的旧做法会漏掉 3 月 3 日这一条
    assert filter_st(signal(), p).filter(pl.col("vt_symbol") == "600002.SSE")["datetime"].to_list() == D[:2]


def test_other_stocks_untouched() -> None:
    p = periods(("600002.SSE", D[2], datetime(2099, 1, 1)))
    out = filter_st_next_day(signal(), p)
    assert out.filter(pl.col("vt_symbol") == "600003.SSE").height == 4
    assert set(out.columns) == {"datetime", "vt_symbol", "signal"}


def test_last_day_has_no_next_day() -> None:
    """最后一个信号日没有下一天，只按当天判断，不能因为 next_dt 为空被误删"""
    out = filter_st_next_day(signal(), periods(("600009.SSE", D[0], D[3])))
    assert out.height == signal().height
