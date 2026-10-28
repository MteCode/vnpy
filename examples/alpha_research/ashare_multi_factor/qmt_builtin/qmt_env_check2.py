# coding: utf-8
# ruff: noqa: UP009, UP031, F821  （兼容 QMT 内置 Python 3.6 与 3.12）
"""
大 QMT 环境检测（第二轮）：取数接口。Python 3.6 只能用 get_history_data；3.12 带 pandas，可用 get_market_data_ex（带日期）

先在「数据管理」补充：板块数据、沪深A股日线（一年以上）、指数日线。
新建 Python 策略，粘贴本文件，主图 000300.SH、周期 1 日，点运行，把日志全部复制回来。只打印，不下单。
"""

import sys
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
    print("=== Python ===", sys.version)
    show("import numpy", lambda: __import__("numpy").__version__)
    show("import pandas", lambda: __import__("pandas").__version__)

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

    print("=== get_market_data_ex（需要 pandas，带日期） ===")
    show("get_market_data_ex 最近 3 根",
         lambda: dict((k, (list(df.index), df["close"].tolist(), df["volume"].tolist()))
                      for k, df in ContextInfo.get_market_data_ex(
                          ["open", "close", "volume"], ["600000.SH", "000001.SZ"], period="1d", count=3,
                          dividend_type="back_ratio", fill_data=False, subscribe=False).items()))
    show("get_market_data_ex 列名", lambda: list(ContextInfo.get_market_data_ex(
        [], ["600000.SH"], period="1d", count=1, dividend_type="back_ratio", subscribe=False)["600000.SH"].columns))
    codes_all = ContextInfo.get_stock_list_in_sector("沪深A股")
    t0 = time.time()
    show("get_market_data_ex 全市场 260 根",
         lambda: (len(codes_all), sum(1 for df in ContextInfo.get_market_data_ex(
             ["open", "high", "low", "close", "volume", "amount"], codes_all, period="1d", count=261,
             dividend_type="back_ratio", fill_data=False, subscribe=False).values() if len(df))))
    print("全市场取数耗时 %.1f 秒" % (time.time() - t0))
    print("=== 检测结束 ===")


def handlebar(ContextInfo):
    pass
