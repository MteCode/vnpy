# coding: gbk
# 【复制粘贴用】打开本文件全选复制，粘贴进 QMT 策略编辑器；不要用 QMT「导入」导入本文件
# ruff: noqa: UP009, UP031, F821  （timetag_to_datetime 等由 QMT 注入）
"""
大 QMT 环境检测：策略要用到的取数接口（QMT 官方 Python 3.12）

先在「数据管理」补充：板块数据、沪深A股日线（一年以上）、指数日线。
新建 Python 策略，Python 版本选 3.12，粘贴本文件，主图 000300.SH、周期 1 日，点运行，把日志全部复制回来。
只打印，不下单。交易查询用运行界面里选的资金账号（也可在 ACCOUNT 里填写），没有账号则跳过。
"""

import sys
import time

ACCOUNT = ""   # 留空：用 QMT 运行界面里选的资金账号


def show(name, fn):
    try:
        value = fn()
        text = repr(value)
        print("%-40s %s" % (name, text[:400]))
    except Exception as e:
        print("%-40s 出错：%s: %s" % (name, type(e).__name__, e))


def fields(obj, names):
    return dict((n, getattr(obj, n, "<没有>")) for n in names)


def check_trade(ContextInfo):
    """只查询，不下单：策略要用的持仓、资金、委托字段，以及历史成交接口是否存在"""
    print("=== 交易查询（只读） ===")
    ContextInfo.set_account(ACCOUNT)
    acc = get_trade_detail_data(ACCOUNT, "stock", "account")
    show("资金 字段", lambda: fields(acc[0], ("m_dBalance", "m_dAvailable", "m_dStockValue")) if acc else "无")
    pos = get_trade_detail_data(ACCOUNT, "stock", "position")
    show("持仓 只数", lambda: len(pos))
    show("持仓 字段（第一只）",
         lambda: fields(pos[0], ("m_strInstrumentID", "m_strExchangeID", "m_strInstrumentName", "m_nVolume",
                                 "m_nCanUseVolume", "m_dOpenPrice", "m_dMarketValue", "m_dLastPrice")) if pos else "无持仓")
    show("持仓 代码", lambda: ["%s.%s" % (p.m_strInstrumentID, p.m_strExchangeID) for p in pos])
    orders = get_trade_detail_data(ACCOUNT, "stock", "order")
    show("今日委托 条数", lambda: len(orders))
    show("委托 字段（第一条）",
         lambda: fields(orders[0], ("m_strInstrumentID", "m_nOrderStatus", "m_strRemark")) if orders else "无委托")
    show("get_history_trade_detail_data 是否存在", lambda: callable(get_history_trade_detail_data))
    show("历史成交（近 10 天，前 3 条）",
         lambda: [fields(d, ("m_strInstrumentID", "m_strTradeDate", "m_nDirection", "m_nVolume", "m_dPrice",
                             "m_strRemark", "m_strStrategyName"))
                  for d in get_history_trade_detail_data(ACCOUNT, "stock", "deal",
                                                         time.strftime("%Y%m%d", time.localtime(time.time() - 10 * 86400)),
                                                         time.strftime("%Y%m%d"))[:3]])


def injected_account():
    """QMT 在「模型交易」里按运行界面选的账号注入的变量 account（可能在模块全局，也可能在 builtins）；编辑器里「运行」时没有"""
    try:
        return str(account or "")
    except NameError:
        return ""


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
    global ACCOUNT
    ACCOUNT = ACCOUNT or injected_account()
    print("=== 运行界面选的账号 ===", "****" + ACCOUNT[-4:] if ACCOUNT else "没有")
    if ACCOUNT:
        check_trade(ContextInfo)
    else:
        print("=== 交易查询：没有资金账号，跳过 ===")
    print("=== 检测结束 ===")


def handlebar(ContextInfo):
    pass
