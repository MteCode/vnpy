"""
数据下载的回归测试

重点锁定"单位标定必须用不复权数据"这条规则。这个bug不会报错，
只会让Amihud非流动性、成交额、vwap相关的因子静默失效，因此必须有测试兜住。

运行：
    pytest test_download_common.py -v
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from download_common import calibrate_units, check_adjusted_bars, to_vt_symbol     # noqa: E402


# 2024-01-02 浦发银行（600000）的真实数据
# 真实收盘价6.60元，成交2206.67万股，成交额1.46亿元
RAW_CLOSE: float = 6.60
SHARES: float = 22_066_700.0
YUAN: float = 146_066_304.0

# 各数据源对同一天数据的不同表达方式
SOURCE_SAMPLES: dict[str, tuple[float, float, tuple[int, int]]] = {
    # 数据源: (成交量, 成交额, 期望的(成交量倍数, 成交额倍数))
    "baostock": (SHARES, YUAN, (1, 1)),                     # 股 / 元
    "qmt": (SHARES / 100, YUAN, (100, 1)),                  # 手 / 元
    "tushare": (SHARES / 100, YUAN / 1000, (100, 1000)),    # 手 / 千元
}

# 后复权价格：600000在这一天的后复权价，复权因子约14.8倍
HFQ_CLOSE: float = 97.5531


@pytest.mark.parametrize("source", list(SOURCE_SAMPLES))
def test_calibrate_with_raw_price(source: str) -> None:
    """用不复权价格标定，三个数据源都应得到正确单位"""
    volume, amount, expected = SOURCE_SAMPLES[source]

    result = calibrate_units([RAW_CLOSE] * 5, [volume] * 5, [amount] * 5, expected=expected)

    assert result == expected, f"{source}的单位标定错误：得到{result}，期望{expected}"


@pytest.mark.parametrize("source", list(SOURCE_SAMPLES))
def test_calibrate_with_adjusted_price_is_wrong(source: str) -> None:
    """
    用后复权价格标定必然出错，这正是本次修复的bug

    后复权把价格放大了14.8倍，而成交额始终是真实金额，
    比值会被整体缩小同样的倍数，落到错误的候选组合上。
    这个测试把"不能用复权数据标定"这条规则固化下来。
    """
    volume, amount, expected = SOURCE_SAMPLES[source]

    result = calibrate_units([HFQ_CLOSE] * 5, [volume] * 5, [amount] * 5)

    assert result != expected, (
        f"{source}用后复权价标定竟然得到了正确结果{result}，"
        f"说明这个测试样本没有体现复权的影响，需要换一个复权因子更大的样本"
    )


def test_qmt_calibrate_requests_unadjusted_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """QMT的标定必须向xtdata请求不复权数据"""
    xtquant = pytest.importorskip("xtquant")

    import download_data_qmt as qmt

    captured: dict = {}

    def fake_load(xt_symbols, start, end, *, dividend_type):
        captured["dividend_type"] = dividend_type
        volume, amount, _ = SOURCE_SAMPLES["qmt"]
        return {
            xt_symbols[0]: pd.DataFrame({
                "close": [RAW_CLOSE] * 5,
                "volume": [volume] * 5,
                "amount": [amount] * 5,
            })
        }

    monkeypatch.setattr(qmt, "load_market_data", fake_load)
    monkeypatch.setattr(
        xtquant.xtdata, "download_history_data", lambda *a, **k: None
    )

    result = qmt.calibrate("600000.SH", "20240101", "20240131")

    assert captured["dividend_type"] == "none", (
        f"标定用了{captured['dividend_type']}复权数据，必须用none"
    )
    assert result == (100, 1)


def test_tushare_calibrate_uses_unadjusted_interface() -> None:
    """tushare的标定必须走daily接口（不复权），不能走pro_bar(adj='hfq')"""
    pytest.importorskip("tushare")

    import inspect

    import download_data_tushare as tsd

    # 剔除docstring再检查，否则文档里提到的"不能用hfq"会被误判成代码在用hfq
    source = inspect.getsource(tsd.calibrate)
    body = source.replace(tsd.calibrate.__doc__ or "", "")

    assert "pro.daily" in body, "tushare标定必须使用不复权的daily接口"
    assert "adj=" not in body, "tushare标定不能传复权参数"


def test_baostock_calibrate_uses_unadjusted_flag() -> None:
    """baostock的标定必须使用adjustflag=3（不复权）"""
    pytest.importorskip("baostock")

    import inspect

    import download_data_baostock as bsd

    source = inspect.getsource(bsd.calibrate)

    assert 'adjustflag="3"' in source, "baostock标定必须使用adjustflag=3（不复权）"


def test_check_adjusted_bars_does_not_compare_vwap() -> None:
    """
    复权数据上的合理性检查不能拿 turnover/volume 与最高最低价比较

    后复权价格与真实成交额不同量纲，这样比必然误报。
    """
    import inspect

    source = inspect.getsource(check_adjusted_bars)

    assert "turnover / bar.volume" not in source
    assert "high_price" in source, "至少要检查价格区间的自洽性"


@pytest.mark.parametrize(("code", "expected"), [
    ("600000.SH", "600000.SSE"),
    ("000001.SZ", "000001.SZSE"),
    ("830799.BJ", "830799.BSE"),
    ("sh.600000", "600000.SSE"),
    ("sz.300750", "300750.SZSE"),
    ("bj.830799", "830799.BSE"),
    ("600000.SSE", "600000.SSE"),
])
def test_to_vt_symbol(code: str, expected: str) -> None:
    """各数据源的代码格式都要能转成vt_symbol"""
    assert to_vt_symbol(code) == expected


def test_calibrate_falls_back_when_no_sample() -> None:
    """没有可用样本时退回数据源声明的单位，而不是崩溃"""
    result = calibrate_units([], [], [], expected=(100, 1))
    assert result == (100, 1)


# ----------------------------------------------------------------------
# 板块识别
# ----------------------------------------------------------------------
@pytest.mark.parametrize(("vt_symbol", "expected"), [
    ("600000.SSE", "沪市主板"),
    ("601398.SSE", "沪市主板"),
    ("603288.SSE", "沪市主板"),
    ("688981.SSE", "科创板"),
    ("689009.SSE", "科创板"),
    ("000001.SZSE", "深市主板"),
    ("002415.SZSE", "深市主板"),
    ("300750.SZSE", "创业板"),
    ("301236.SZSE", "创业板"),
    ("830799.BSE", "北交所"),
    ("920008.BSE", "北交所"),      # 北交所新代码以920开头，前缀匹配会漏
])
def test_get_board(vt_symbol: str, expected: str) -> None:
    """板块识别要覆盖北交所的新老代码"""
    from download_common import get_board

    assert get_board(vt_symbol).value == expected


def test_filter_boards_excludes_star_and_bse() -> None:
    """10万本金开不了科创板和北交所权限，必须能从股票池剔除"""
    from download_common import Board, filter_boards

    symbols = ["600000.SSE", "688981.SSE", "300750.SZSE", "830799.BSE", "000001.SZSE"]
    kept = filter_boards(symbols, {Board.STAR, Board.BSE})

    assert kept == ["600000.SSE", "300750.SZSE", "000001.SZSE"]


def test_filter_boards_empty_exclude_keeps_all() -> None:
    """不排除任何板块时原样返回"""
    from download_common import filter_boards

    symbols = ["600000.SSE", "688981.SSE"]
    assert filter_boards(symbols, set()) == symbols


def test_parse_boards() -> None:
    """命令行简称解析"""
    from download_common import Board, parse_boards

    assert parse_boards("star,bse") == {Board.STAR, Board.BSE}
    assert parse_boards(" STAR , chinext ") == {Board.STAR, Board.CHINEXT}
    assert parse_boards("") == set()


def test_parse_boards_rejects_unknown() -> None:
    """无法识别的板块名要报错，而不是静默忽略"""
    from download_common import parse_boards

    with pytest.raises(ValueError, match="无法识别的板块"):
        parse_boards("star,创业板")


def test_board_limit_pct_matches_exchange_rules() -> None:
    """涨跌幅上限：主板10%、创业板科创板20%、北交所30%"""
    from download_common import BOARD_LIMIT_PCT, Board

    assert BOARD_LIMIT_PCT[Board.SSE_MAIN] < 0.10
    assert BOARD_LIMIT_PCT[Board.SZSE_MAIN] < 0.10
    assert 0.10 < BOARD_LIMIT_PCT[Board.CHINEXT] < 0.20
    assert 0.10 < BOARD_LIMIT_PCT[Board.STAR] < 0.20
    assert 0.20 < BOARD_LIMIT_PCT[Board.BSE] < 0.30


def test_strategy_uses_shared_board_logic() -> None:
    """策略的涨跌停判断必须复用同一套板块识别，避免两处规则不一致"""
    pytest.importorskip("polars")

    from ashare_strategy import AShareMultiFactorStrategy
    from download_common import BOARD_LIMIT_PCT, get_board

    for vt_symbol in ["600000.SSE", "688981.SSE", "300750.SZSE", "830799.BSE"]:
        expected = BOARD_LIMIT_PCT[get_board(vt_symbol)]
        actual = AShareMultiFactorStrategy.get_limit_pct(None, vt_symbol)
        assert actual == expected, f"{vt_symbol} 涨跌幅上限不一致"


def test_chinext_302_segment() -> None:
    """
    302 号段也是创业板

    原先只认 300/301，302132（中航成飞）被当成深市主板，涨跌停按10%算，
    与交易所实际的20%不符。
    """
    from download_common import Board, get_board

    assert get_board("302132.SZSE") == Board.CHINEXT
    assert get_board("300750.SZSE") == Board.CHINEXT
    assert get_board("301622.SZSE") == Board.CHINEXT
    assert get_board("002892.SZSE") == Board.SZSE_MAIN
    assert get_board("000001.SZSE") == Board.SZSE_MAIN


def test_qmt_deadline_refuses_trading_hours() -> None:
    """工作日 08:30~15:30 不启动 QMT 批量下载；收盘后启动，截止到次日 08:30"""
    from datetime import datetime

    from download_common import qmt_deadline

    with pytest.raises(SystemExit):
        qmt_deadline("08:30", now=datetime(2026, 10, 16, 11, 0))          # 周五盘中
    assert qmt_deadline("08:30", now=datetime(2026, 10, 16, 19, 0)) == datetime(2026, 10, 17, 8, 30)
    assert qmt_deadline("08:30", now=datetime(2026, 10, 16, 2, 0)) == datetime(2026, 10, 16, 8, 30)
    # 周六白天、或者显式 force，都放行
    assert qmt_deadline("08:30", now=datetime(2026, 10, 17, 11, 0)) == datetime(2026, 10, 18, 8, 30)
    assert qmt_deadline("08:30", force=True, now=datetime(2026, 10, 16, 11, 0)) == datetime(2026, 10, 17, 8, 30)


def test_is_stock_symbol_excludes_indexes() -> None:
    from download_common import is_stock_symbol

    assert is_stock_symbol("600000.SSE") and is_stock_symbol("688981.SSE")
    assert is_stock_symbol("000001.SZSE") and is_stock_symbol("300750.SZSE") and is_stock_symbol("302132.SZSE")
    assert not is_stock_symbol("000300.SSE") and not is_stock_symbol("000951.SSE")
    assert not is_stock_symbol("399006.SZSE")


def test_universe_includes_mid_month_listing(tmp_path) -> None:
    """月中上市的新股当月就进股票池；月中退市的当月仍在"""
    from datetime import datetime as dt
    from types import SimpleNamespace

    import polars as pl

    from download_common import build_universe_components

    for sym, first, last in [("600001.SSE", dt(2022, 11, 1), dt(2023, 1, 31)),
                             ("001256.SZSE", dt(2022, 12, 5), dt(2023, 1, 31)),
                             ("600002.SSE", dt(2022, 11, 1), dt(2022, 12, 14))]:
        pl.DataFrame({"datetime": [first, last]}).write_parquet(tmp_path / f"{sym}.parquet")

    lab = SimpleNamespace(daily_path=tmp_path)
    comp = build_universe_components(lab, ["600001.SSE", "001256.SZSE", "600002.SSE"], "ASHARE")
    assert sorted(comp["2022-12-01"]) == ["001256.SZSE", "600001.SSE", "600002.SSE"]
    assert sorted(comp["2023-01-01"]) == ["001256.SZSE", "600001.SSE"]
    assert comp["2022-11-01"] == ["600001.SSE", "600002.SSE"]
