# coding: utf-8
# ruff: noqa: UP009, UP031, F821  （timetag_to_datetime 等由 QMT 注入）
"""
大 QMT 环境检测：策略要用到的取数接口（QMT 官方 Python 3.12）

先在「数据管理」补充：板块数据、沪深A股日线（一年以上）、指数日线。
新建 Python 策略，Python 版本选 3.12，粘贴本文件，主图 000300.SH、周期 1 日，点运行，把日志全部复制回来。
只打印，不下单。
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
    if sys.version_info < (3, 12):
        print("!!! 不是 Python 3.12：在 QMT 的 Python 设置里切到 3.12 再运行")
    show("import pandas", lambda: __import__("pandas").__version__)

    print("=== 股票池 ===")
    for sector in ("沪深A股", "上证A股", "深证A股"):
        show("get_stock_list_in_sector(%s)" % sector, lambda s=sector: len(ContextInfo.get_stock_list_in_sector(s)))

    print("=== 交易日历 ===")
    show("get_trading_dates('SH', '', '', 5)", lambda: ContextInfo.get_trading_dates("SH", "", "", 5, "1d"))

    print("=== 名称、涨跌停价、最新行情 ===")
    show("get_stock_name 600000.SH", lambda: ContextInfo.get_stock_name("600000.SH"))
    show("get_instrumentdetail 600000.SH",
         lambda: dict((k, v) for k, v in (ContextInfo.get_instrumentdetail("600000.SH") or {}).items()
                      if k in ("InstrumentName", "UpStopPrice", "DownStopPrice")))
    show("get_full_tick 600000.SH",
         lambda: dict((k, v) for k, v in ContextInfo.get_full_tick(["600000.SH"])["600000.SH"].items()
                      if k in ("timetag", "lastPrice", "lastClose", "volume")))
    show("bar timetag", lambda: timetag_to_datetime(ContextInfo.get_bar_timetag(ContextInfo.barpos), "%Y%m%d %H%M%S"))

    print("=== 日线 get_market_data_ex（等比后复权，带日期） ===")
    show("最近 3 根（日期, 收盘, 成交量）",
         lambda: dict((k, (list(df.index), df["close"].tolist(), df["volume"].tolist()))
                      for k, df in ContextInfo.get_market_data_ex(
                          ["open", "close", "volume"], ["600000.SH", "000001.SZ"], period="1d", count=3,
                          dividend_type="back_ratio", fill_data=False, subscribe=False).items()))
    show("列名", lambda: list(ContextInfo.get_market_data_ex(
        [], ["600000.SH"], period="1d", count=1, dividend_type="back_ratio", subscribe=False)["600000.SH"].columns))
    codes_all = ContextInfo.get_stock_list_in_sector("沪深A股")
    t0 = time.time()
    show("全市场 261 根（股票数, 有数据的）",
         lambda: (len(codes_all), sum(1 for df in ContextInfo.get_market_data_ex(
             ["open", "high", "low", "close", "volume", "amount"], codes_all, period="1d", count=261,
             dividend_type="back_ratio", fill_data=False, subscribe=False).values() if len(df))))
    print("全市场取数耗时 %.1f 秒" % (time.time() - t0))
    print("=== 检测结束 ===")


def handlebar(ContextInfo):
    pass
