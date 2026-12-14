# coding: utf-8
# ruff: noqa: UP009, UP031, F821  （get_trade_detail_data 等由 QMT 注入）
"""
大 QMT 检测：历史成交接口能不能用、成交回报有哪些字段

用来判断组合回撤清仓能不能每天从券商成交记录重算净值（这样重启后自动接上，不用手填）。
新建一个 Python 策略（不要粘到正在跑的策略里），Python 版本选 3.12，粘贴本文件，主图 000300.SH、周期 1 日，点运行。
只打印，不下单，不读写文件，不取全市场行情，正在跑的策略不用停。
"""

import time

ACCOUNT = ""   # 留空：用 QMT 运行界面里选的资金账号

TAG = "[deal_probe]"
START = "20261001"
DEAL_FIELDS = ("m_strInstrumentID", "m_strExchangeID", "m_strTradeDate", "m_strTradeTime", "m_nDirection", "m_nOffsetFlag",
               "m_nVolume", "m_dPrice", "m_dTradeAmount", "m_dComssion", "m_strRemark")
POSITION_FIELDS = ("m_strInstrumentID", "m_strExchangeID", "m_nVolume", "m_dMarketValue", "m_dSettlementPrice", "m_strOpenDate",
                   "m_strTradingDay")
ACCOUNT_FIELDS = ("m_strTradingDay", "m_dBalance", "m_dAvailable", "m_dStockValue")


def show(name, fn):
    try:
        print("%s %s：%s" % (TAG, name, repr(fn())[:900]))
    except Exception as e:
        print("%s %s 出错：%s: %s" % (TAG, name, type(e).__name__, e))


def m_names(obj):
    """对象上所有 m_ 开头的字段名（只有名字，不打印账号）"""
    return sorted(a for a in dir(obj) if a.startswith("m_"))


def pick(obj, names):
    return dict((n, getattr(obj, n, "<没有>")) for n in names)


def date_span(rows):
    """条数和成交日期范围"""
    dates = sorted(set(str(getattr(r, "m_strTradeDate", "")) for r in rows))
    return {"条数": len(rows), "日期数": len(dates), "最早": dates[0] if dates else "", "最晚": dates[-1] if dates else ""}


def history(what, today):
    return get_history_trade_detail_data(ACCOUNT, "stock", what, START, today)


def injected_account():
    """QMT 在「模型交易」里按运行界面选的账号注入的变量 account；编辑器里「运行」时没有"""
    try:
        return str(account or "")
    except NameError:
        return ""


def init(ContextInfo):
    global ACCOUNT
    ACCOUNT = ACCOUNT or injected_account()
    print("%s 开始 %s，账号 %s" % (TAG, time.strftime("%Y-%m-%d %H:%M:%S"), "****" + ACCOUNT[-4:] if ACCOUNT else "没有"))
    if not ACCOUNT:
        print("%s 没有资金账号，结束" % TAG)
        return
    ContextInfo.set_account(ACCOUNT)
    today = time.strftime("%Y%m%d")

    acc = get_trade_detail_data(ACCOUNT, "stock", "account")
    show("当前资金", lambda: pick(acc[0], ACCOUNT_FIELDS) if acc else "无")

    deals = get_trade_detail_data(ACCOUNT, "stock", "deal")
    show("今日成交 条数", lambda: len(deals))
    show("今日成交 字段", lambda: pick(deals[0], DEAL_FIELDS) if deals else "今天没有成交")

    show("get_history_trade_detail_data 是否存在", lambda: callable(get_history_trade_detail_data))
    show("历史成交 范围（%s 起）" % START, lambda: date_span(history("deal", today)))
    show("历史成交 字段名", lambda: m_names(history("deal", today)[0]))
    show("历史成交 第一条", lambda: pick(history("deal", today)[0], DEAL_FIELDS))
    show("历史成交 最后一条", lambda: pick(history("deal", today)[-1], DEAL_FIELDS))
    show("历史持仓 条数", lambda: len(history("position", today)))
    show("历史持仓 第一条", lambda: pick(history("position", today)[0], POSITION_FIELDS))
    show("历史资金 条数", lambda: len(history("account", today)))
    show("历史资金 第一条", lambda: pick(history("account", today)[0], ACCOUNT_FIELDS))
    print("%s 结束" % TAG)


def handlebar(ContextInfo):
    pass
