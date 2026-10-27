# coding: utf-8
# ruff: noqa: UP009, UP031, F821  （QMT 内置 Python 3.6，不用第三方库）
"""
大 QMT 环境检测（第二轮）：不依赖 numpy/pandas 的取数接口

先在「数据管理」补充：板块数据、沪深A股日线（一年以上）、指数日线。
新建 Python 策略，粘贴本文件，主图 000300.SH、周期 1 日，点运行，把日志全部复制回来。只打印，不下单。
"""

import time


def show(name, fn):
    try:
        value = fn()
        text = repr(value)
        print("%-40s %s" % (name, text[:400]))
    except Exception as e:
        print("%-40s 出错：%s: %s" % (name, type(e).__name__, e))


def init(ContextInfo):
    print("=== 时间 ===", time.strftime("%Y-%m-%d %H:%M:%S"))

    print("=== 股票池 ===")
    for sector in ("沪深A股", "上证A股", "深证A股"):
        show("get_stock_list_in_sector(%s)" % sector, lambda s=sector: len(ContextInfo.get_stock_list_in_sector(s)))

    print("=== 交易日历 ===")
    show("get_trading_dates('SH', '', '', 5)", lambda: ContextInfo.get_trading_dates("SH", "", "", 5, "1d"))
    show("get_trading_dates('000300.SH', '', '', 5)", lambda: ContextInfo.get_trading_dates("000300.SH", "", "", 5, "1d"))
    show("get_trading_dates('600000.SH', 20261001..)",
         lambda: ContextInfo.get_trading_dates("600000.SH", "20261001", "", -1, "1d"))

    print("=== 日线（不依赖 pandas） ===")
    codes = ["600000.SH", "000001.SZ", "000300.SH"]
    show("set_universe", lambda: ContextInfo.set_universe(codes))
    for field in ("close", "open", "volume", "amount"):
        show("get_history_data(5, 1d, %s, 等比后复权)" % field,
             lambda f=field: ContextInfo.get_history_data(5, "1d", f, 4))
    show("get_history_data(5, close, 不复权)", lambda: ContextInfo.get_history_data(5, "1d", "close", 0))
    show("get_history_data(5, close, skip_paused=False)",
         lambda: ContextInfo.get_history_data(5, "1d", "close", 4, False))
    show("get_history_data(260, close) 长度",
         lambda: dict((k, len(v)) for k, v in ContextInfo.get_history_data(260, "1d", "close", 4).items()))

    print("=== 当前K线时间（判断取到的最后一根是不是今天） ===")
    show("barpos", lambda: ContextInfo.barpos)
    show("bar timetag", lambda: timetag_to_datetime(ContextInfo.get_bar_timetag(ContextInfo.barpos), "%Y%m%d %H%M%S"))
    show("get_full_tick 000300.SH",
         lambda: dict((k, v) for k, v in ContextInfo.get_full_tick(["000300.SH"])["000300.SH"].items()
                      if k in ("timetag", "lastPrice", "lastClose")))

    print("=== 其他取数接口 ===")
    show("get_market_data(close, count=3)",
         lambda: ContextInfo.get_market_data(["close"], stock_code=["600000.SH"], period="1d", count=3,
                                             dividend_type="back_ratio"))
    show("download_history_data 是否存在", lambda: callable(download_history_data))
    print("=== 检测结束 ===")


def handlebar(ContextInfo):
    pass
