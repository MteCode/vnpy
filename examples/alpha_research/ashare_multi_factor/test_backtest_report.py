"""
详细回测报告的核心计算：逐笔配对、回撤区间、卖出原因、月度矩阵

运行：
    pytest test_backtest_report.py -q
"""

import sys
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from vnpy.trader.constant import Direction

sys.path.insert(0, str(Path(__file__).parent))

import backtest_report as br                                          # noqa: E402

D = [date(2026, 3, d) for d in (2, 3, 4, 5, 6, 9, 10)]


def trade(d: date, sym: str, direction: Direction, price: float, volume: float):
    return SimpleNamespace(datetime=datetime.combine(d, datetime.min.time()), vt_symbol=sym,
                           direction=direction, price=price, volume=volume)


def test_round_trips_fifo_and_partial_sell() -> None:
    """两次买入、一次部分卖出、一次卖完：按先进先出配对，手续费按数量分摊"""
    trades = pl.DataFrame([
        {"datetime": datetime(2026, 3, 2), "date": D[0], "vt_symbol": "A", "name": "", "direction": "买入",
         "price": 10.0, "volume": 100, "amount": 1000.0, "fee_est": 1.0, "reason": "买入"},
        {"datetime": datetime(2026, 3, 3), "date": D[1], "vt_symbol": "A", "name": "", "direction": "买入",
         "price": 12.0, "volume": 100, "amount": 1200.0, "fee_est": 1.2, "reason": "买入"},
        {"datetime": datetime(2026, 3, 5), "date": D[3], "vt_symbol": "A", "name": "", "direction": "卖出",
         "price": 15.0, "volume": 150, "amount": 2250.0, "fee_est": 3.0, "reason": "止盈"},
        {"datetime": datetime(2026, 3, 9), "date": D[5], "vt_symbol": "A", "name": "", "direction": "卖出",
         "price": 9.0, "volume": 50, "amount": 450.0, "fee_est": 0.6, "reason": "止损"},
    ])
    trips = br.round_trips(trades, D)

    first, second = trips.row(0, named=True), trips.row(1, named=True)
    # 第一笔卖 150 股：100 股成本 10 + 50 股成本 12
    assert first["cost"] == pytest.approx(100 * 10 + 50 * 12)
    assert first["buy_date"] == D[0] and first["hold_days"] == 3
    assert first["fees"] == pytest.approx(1.0 + 0.6 + 3.0)
    assert first["net_pnl"] == pytest.approx(150 * 15 - 1600 - 4.6)
    # 第二笔卖剩下的 50 股，成本 12
    assert second["cost"] == pytest.approx(50 * 12)
    assert second["net_pnl"] == pytest.approx(50 * 9 - 600 - 0.6 - 0.6)
    assert second["reason"] == "止损"


def test_drawdown_episodes() -> None:
    daily = pl.DataFrame({"date": D, "balance": [100.0, 110, 99, 105, 111, 100, 104]})
    ep = br.drawdown_episodes(daily)
    deepest = ep.row(0, named=True)
    assert deepest["peak_date"] == D[1] and deepest["trough_date"] == D[2]
    assert deepest["recovery_date"] == D[4]
    assert deepest["depth"] == pytest.approx(99 / 110 - 1)
    # 最后一段还没恢复
    assert ep.filter(pl.col("recovery_date").is_null()).height == 1


def test_sell_reasons_from_logs() -> None:
    """收盘时触发止损，次日开盘卖出记为止损；组合清仓作用于当时全部持仓；其余为调仓卖出"""
    engine = SimpleNamespace(
        trades={i: t for i, t in enumerate([
            trade(D[0], "A", Direction.LONG, 10, 100), trade(D[0], "B", Direction.LONG, 10, 100),
            trade(D[0], "C", Direction.LONG, 10, 100),
            trade(D[2], "A", Direction.SHORT, 9, 100),            # 3 月 3 日收盘触发止损
            trade(D[4], "B", Direction.SHORT, 9, 100),            # 3 月 5 日组合清仓
            trade(D[4], "C", Direction.SHORT, 9, 100),
            trade(D[5], "A", Direction.LONG, 10, 100), trade(D[6], "A", Direction.SHORT, 11, 100),
        ])},
        logs=["2026-03-03 00:00:00  触发止损 A 成本10.00 现价9.00 浮亏-10.00%",
              "2026-03-05 00:00:00  组合风控触发清仓：回撤-16%"],
        sizes={}, long_rates={}, short_rates={},
    )
    sells = br.trades_frame(engine, {}).filter(pl.col("direction") == "卖出")
    assert sells["reason"].to_list() == ["止损", "组合清仓", "组合清仓", "调仓卖出"]


def test_year_month_matrix_compounds_to_year() -> None:
    monthly = pl.DataFrame({"period": ["2025-01", "2025-02", "2026-01"], "return": [0.10, -0.05, 0.02]})
    m = br.year_month_matrix(monthly, "return")
    assert m.filter(pl.col("年") == "2025")["全年"].item() == pytest.approx(1.10 * 0.95 - 1)
    assert m.filter(pl.col("年") == "2026")["2月"].item() is None
