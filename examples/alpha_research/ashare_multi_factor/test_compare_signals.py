"""
compare_signals：复利年化与最大回撤区间

运行：
    pytest test_compare_signals.py -q
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from compare_signals import compound_annual, drawdown_period   # noqa: E402


def curve(values: list[float]) -> pl.DataFrame:
    return pl.DataFrame({
        "date": [date(2024, 1, 1) + timedelta(days=i) for i in range(len(values))],
        "balance": values,
    })


def test_compound_annual_uses_trading_days() -> None:
    """242 个交易日翻一倍 = 年化 100%；484 天翻一倍 = 年化约 41.4%"""
    assert compound_annual(curve([100.0] * 241 + [200.0]), "balance", 100.0) == pytest.approx(1.0)
    assert compound_annual(curve([100.0] * 483 + [200.0]), "balance", 100.0) == pytest.approx(2 ** 0.5 - 1)


def test_drawdown_period_picks_peak_before_trough() -> None:
    """后来的新高不能当成最大回撤的起点"""
    start, end, dd = drawdown_period(curve([100, 120, 90, 60, 110, 130, 100]), "balance")
    assert (start, end) == ("2024-01-02", "2024-01-04")
    assert dd == pytest.approx(-0.5)
