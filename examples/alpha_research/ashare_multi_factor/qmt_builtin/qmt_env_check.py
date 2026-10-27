# coding: utf-8
# ruff: noqa: UP009, UP031, F821  （QMT 内置 Python 3.6）
"""
大 QMT 内置 Python 环境检测：只打印，不下单、不读写文件

新建 Python 策略，粘贴本文件，主图任选（如 000300.SH）、周期 1 日，点运行，把日志全部复制回来。
"""

import sys

# QMT 内置 Python 3.6 不带 numpy/pandas。用 pip 下载的 Python 3.6 版本解压在这里
# （numpy 1.19.5、pandas 1.1.5 是支持 3.6 的最后版本）
PYLIB_PATH = r"D:\NEW-QMT\pylibs36\site-packages"
if PYLIB_PATH not in sys.path:
    sys.path.insert(0, PYLIB_PATH)


def init(ContextInfo):
    print("=== Python 版本 ===")
    print(sys.version)
    print("prefix:", sys.prefix)
    print("=== 模块搜索路径 sys.path（第三方库要放在其中某个目录） ===")
    for x in sys.path:
        print("  ", x)

    print("=== 第三方库 ===")
    for name in ("numpy", "pandas", "scipy", "talib", "statsmodels", "sklearn"):
        try:
            mod = __import__(name)
            print("%-12s 可用 %s" % (name, getattr(mod, "__version__", "")))
        except Exception as e:
            print("%-12s 不可用：%s" % (name, e))

    print("=== QMT 接口 ===")
    code = "600000.SH"
    checks = [
        ("get_stock_list_in_sector", lambda: len(ContextInfo.get_stock_list_in_sector("沪深A股"))),
        ("get_trading_dates", lambda: ContextInfo.get_trading_dates("000300.SH", "", "", 3, "1d")),
        ("get_stock_name", lambda: ContextInfo.get_stock_name(code)),
        ("get_instrumentdetail", lambda: dict((k, v) for k, v in (ContextInfo.get_instrumentdetail(code) or {}).items()
                                              if k in ("InstrumentName", "UpStopPrice", "DownStopPrice", "PreClose"))),
        ("get_full_tick", lambda: dict((k, v) for k, v in (ContextInfo.get_full_tick([code]).get(code) or {}).items()
                                       if k in ("lastPrice", "lastClose", "volume", "timetag"))),
        ("get_market_data_ex", lambda: repr(ContextInfo.get_market_data_ex(
            ["close", "volume", "amount"], [code], period="1d", count=3,
            dividend_type="back_ratio", fill_data=False)).replace("\n", " | ")[:300]),
        ("get_history_data", lambda: _history(ContextInfo, code)),
    ]
    for name, fn in checks:
        try:
            print("%-26s %s" % (name, fn()))
        except Exception as e:
            print("%-26s 出错：%s: %s" % (name, type(e).__name__, e))

    print("=== 交易接口（填了账号才查） ===")
    account = "填你的资金账号"
    if account.isdigit():
        for kind in ("account", "position", "order"):
            try:
                rows = get_trade_detail_data(account, "stock", kind)
                print("%-10s %d 条" % (kind, len(rows)))
                if rows:
                    print("  字段：", [a for a in dir(rows[0]) if a.startswith("m_")][:40])
            except Exception as e:
                print("%-10s 出错：%s: %s" % (kind, type(e).__name__, e))
    print("=== 检测结束 ===")


def _history(ContextInfo, code):
    ContextInfo.set_universe([code])
    data = ContextInfo.get_history_data(3, "1d", "close", 4)
    return repr(data)[:200]


def handlebar(ContextInfo):
    pass
