"""
参数逐年滚动选择：选 Y 年参数时不能用到 Y 年及以后的结果

运行：
    pytest test_walkforward_params.py -q
"""

import sys
from datetime import date
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from walkforward_params import chained_daily, select_by_year, yearly_returns   # noqa: E402


def balances(path: dict[str, list[float]]) -> pl.DataFrame:
    """每组参数每年一个年末净值（每年只放两天：年中、年末）"""
    rows = []
    for name, ends in path.items():
        for i, b in enumerate(ends):
            y = 2019 + i
            rows += [{"variant": name, "date": date(y, 6, 30), "balance": b},
                     {"variant": name, "date": date(y, 12, 31), "balance": b}]
    return pl.DataFrame(rows)


def test_choice_uses_only_past_years() -> None:
    # A 前两年好、后面崩；B 前两年差、2021 年暴涨
    df = balances({"A": [120.0, 144.0, 72.0], "B": [100.0, 100.0, 300.0]})
    picks = select_by_year(yearly_returns(df, 100.0), first_oos_year=2020)
    assert picks["chosen"].to_list() == ["A", "A"], "2021 年只能看 2019-2020，应选 A，哪怕 B 当年更好"
    assert picks["ret"].to_list() == pytest.approx([0.2, -0.5])


def test_future_change_does_not_alter_past_choices() -> None:
    base = balances({"A": [120.0, 144.0, 150.0], "B": [110.0, 150.0, 160.0]})
    changed = balances({"A": [120.0, 144.0, 999.0], "B": [110.0, 150.0, 1.0]})
    p1 = select_by_year(yearly_returns(base, 100.0), 2020)
    p2 = select_by_year(yearly_returns(changed, 100.0), 2020)
    assert p1["chosen"].to_list() == p2["chosen"].to_list()


def test_chained_curve_follows_chosen_variant() -> None:
    df = balances({"A": [120.0, 144.0, 72.0], "B": [100.0, 100.0, 300.0]})
    picks = pl.DataFrame({"year": [2020, 2021], "chosen": ["A", "B"]})
    chained = chained_daily(df, picks, 100.0)
    # 2020 年 A 的收益 +20%，2021 年 B 的收益 +200%
    assert chained["balance"][-1] == pytest.approx(100 * 1.2 * 3.0)
