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
