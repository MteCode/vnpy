# coding: utf-8
# ruff: noqa: UP009, UP031, F821, N803  （download_history_data 等由 QMT 注入）
"""
日线下载检测：决定"每天收盘后补日线"能不能写进 ashare20w 策略

测两种下载方式（收盘后 15:30 以后跑，盘中不要跑）：
1. QMT 内置 download_history_data 逐只下载：抽 SAMPLE 只，看每只多久
2. QMT 官方 Python 3.12 自带的 xtquant：能不能在策略里 import，download_history_data2 一次下载全部沪深A股要多久

第 2 种成功时，沪深A股日线就补到最新了，相当于在「数据管理」里补了一次。
新建 Python 策略（Python 3.12），粘贴本文件，主图 000300.SH、周期日线，点运行，把日志全部复制回来。
只打印，不下单，不读写文件。
"""

import datetime as _dt
import time

SECTOR = "沪深A股"
DAYS_BACK = 10           # 下载最近几个自然日
SAMPLE = 30              # 逐只下载抽样数


def latest_dates(ContextInfo, codes):
    """{代码: 最新日线日期}"""
    data = ContextInfo.get_market_data_ex(["close"], codes, period="1d", count=3,
                                          dividend_type="back_ratio", fill_data=False, subscribe=False)
    out = {}
    for code, df in data.items():
        if df is not None and len(df):
            out[code] = str(df.index[-1]).replace("-", "")[:8]
    return out


def coverage(ContextInfo, codes, day, label):
    t0 = time.time()
    dates = latest_dates(ContextInfo, codes)
    for ex in ("SH", "SZ"):
        part = [c for c in codes if c.endswith(ex)]
        ok = sum(1 for c in part if dates.get(c) == day)
        print("[检测] %s：%s %d 只，日线到 %s 的 %d 只" % (label, ex, len(part), day, ok))
    print("[检测] （取数用了 %.1f 秒）" % (time.time() - t0))


def init(ContextInfo):
    now = _dt.datetime.now()
    today = now.strftime("%Y%m%d")
    days = [str(d)[:8] for d in ContextInfo.get_trading_dates("SH", "", "", 5, "1d")]
    done = [d for d in days if d < today or (d == today and now.strftime("%H%M") >= "1530")]
    day = done[-1] if done else ""
    start = (now - _dt.timedelta(days=DAYS_BACK)).strftime("%Y%m%d")
    codes = ContextInfo.get_stock_list_in_sector(SECTOR)
    print("[检测] 现在 %s，交易日历最后 5 天 %s，应有日线到 %s；%s %d 只；下载起点 %s"
          % (now.strftime("%H:%M"), days, day, SECTOR, len(codes), start))
    if now.strftime("%H%M") < "1530" and now.strftime("%H%M") >= "0830":
        print("[检测] 现在是盘中，收盘后 15:30 以后再跑。结束")
        return
    coverage(ContextInfo, codes, day, "下载前")

    # 1. 内置逐只下载
    sample = codes[:SAMPLE]
    t0 = time.time()
    try:
        for code in sample:
            download_history_data(code, "1d", start, "")
        cost = time.time() - t0
        print("[检测] 1. 内置 download_history_data：%d 只用了 %.1f 秒，每只 %.2f 秒，全部 %d 只估计 %.0f 分钟"
              % (len(sample), cost, cost / len(sample), len(codes), cost / len(sample) * len(codes) / 60))
    except Exception as e:
        print("[检测] 1. 内置 download_history_data 出错：%s: %s" % (type(e).__name__, e))

    # 2. xtquant 批量下载
    try:
        from xtquant import xtdata
        print("[检测] 2. xtquant 导入成功：%s" % xtdata.__file__)
    except Exception as e:
        print("[检测] 2. xtquant 导入失败：%s: %s" % (type(e).__name__, e))
        return
    progress = {"n": 0}

    def on_progress(data):
        progress["n"] += 1
        if progress["n"] % 500 == 0 or data.get("finished") == data.get("total"):
            print("[检测]    进度 %s/%s（%.0f 秒）" % (data.get("finished"), data.get("total"), time.time() - t0))

    t0 = time.time()
    try:
        xtdata.download_history_data2(codes, "1d", start, "", on_progress)
        print("[检测] 2. download_history_data2：%d 只用了 %.1f 秒" % (len(codes), time.time() - t0))
    except Exception as e:
        print("[检测] 2. download_history_data2 出错（%.1f 秒后）：%s: %s" % (time.time() - t0, type(e).__name__, e))
        return
    coverage(ContextInfo, codes, day, "批量下载后")


def handlebar(ContextInfo):
    pass
