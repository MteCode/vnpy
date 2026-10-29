# coding: utf-8
# ruff: noqa: UP009, UP031, F821, B905  （g、STRATEGY_NAME、MARKET_SECTOR 等由引用它的 QMT 侧文件定义；download_history_data 由 QMT 注入）
"""
QMT 侧：收盘后把全市场日线、交易日历、证券简称经共享内存送给本机外部进程（qmt_signal_bridge.py）

不单独运行。BARS-BEGIN/BARS-END 段由 make_qmt_copies.py 原样嵌入需要它的 QMT 侧文件（目前是 qmt_vnpy_agent.py）。
引用它的文件须定义：g.bars_ch（ShmChannel(SHM_BARS)）、g.pushed_day、STRATEGY_NAME、MARKET_SECTOR、BENCHMARK、
MIN_COVERAGE、BARS_PUSH_DAYS，并 import time。

2026-10-29 从 ashare20w_qmt.py 移出：策略本体不与外部进程通信。消息格式见 qmt_signal_bridge.FIELDS。
"""

# BARS-BEGIN
BAR_FIELDS = ["open", "high", "low", "close", "volume", "amount"]


def trading_days(ContextInfo, count=400):
    days = ContextInfo.get_trading_dates("SH", "", "", count, "1d")
    return [str(d)[:8] for d in days]


def build_bars_message(day, calendar, names, bars, raw_close, index_bars):
    """
    送给外部进程的收盘日线

    bars：{代码: {"dates": [...], "open": [...], ...}}（等比后复权，成交量单位手）；raw_close：{代码: {日期: 不复权收盘价}}
    每只股票一行一天：[日期, 开, 高, 低, 收, 量, 额, 不复权收盘]
    """
    def rows(bar, raw):
        out = []
        for i, d in enumerate(bar["dates"]):
            out.append([d] + [bar[f][i] for f in BAR_FIELDS] + [raw.get(d)])
        return out
    return {
        "type": "bars",
        "day": day,
        "fields": ["date"] + BAR_FIELDS + ["raw_close"],
        "volume_unit": "lot",
        "calendar": calendar,
        "names": names,
        "bars": dict((c, rows(b, raw_close.get(c, {}))) for c, b in bars.items()),
        "index": dict((c, rows(b, {})) for c, b in index_bars.items()),
    }


def fetch_lists(ContextInfo, fields, codes, count, dividend_type):
    """get_market_data_ex 转成 {代码: {"dates": [...], 字段: [...]}}（含今天、含停牌日的原样数据）"""
    data = ContextInfo.get_market_data_ex(fields, codes, period="1d", count=count, dividend_type=dividend_type,
                                          fill_data=False, subscribe=False)
    out = {}
    for code, df in data.items():
        if df is None or not len(df):
            continue
        bar = {"dates": [str(x).replace("-", "")[:8] for x in df.index]}
        for field in fields:
            bar[field] = [float(x) for x in df[field].tolist()]
        out[code] = bar
    return out


def push_bars(ContextInfo, today):
    """收盘后把最近 BARS_PUSH_DAYS 天的全市场日线、交易日历、证券简称送给外部进程；当天日线不全就 5 分钟后再试"""
    t0 = time.time()
    codes = ContextInfo.get_stock_list_in_sector(MARKET_SECTOR)
    try:
        bars = fetch_lists(ContextInfo, BAR_FIELDS, codes, BARS_PUSH_DAYS, "back_ratio")
        fresh = [c for c in codes if c in bars and bars[c]["dates"][-1] == today]
        missing = [c for c in codes if c not in fresh]
        if len(fresh) < len(codes) * MIN_COVERAGE and "download_history_data" in globals():
            print("[%s] %s 日线只有 %d/%d 只，补充下载缺的 %d 只……" % (STRATEGY_NAME, today, len(fresh), len(codes),
                                                                 len(missing)))
            for code in missing:
                download_history_data(code, "1d", today, today)
            bars = fetch_lists(ContextInfo, BAR_FIELDS, codes, BARS_PUSH_DAYS, "back_ratio")
            fresh = [c for c in codes if c in bars and bars[c]["dates"][-1] == today]
        if len(fresh) < len(codes) * MIN_COVERAGE:
            print("[%s] %s 日线只有 %d/%d 只，没有送出；请在「数据管理」补充今天的沪深A股日线，5 分钟后再试"
                  % (STRATEGY_NAME, today, len(fresh), len(codes)))
            return
        raw = fetch_lists(ContextInfo, ["close"], list(bars), BARS_PUSH_DAYS, "none")
        raw_close = dict((c, dict(zip(b["dates"], b["close"]))) for c, b in raw.items())
        index_bars = fetch_lists(ContextInfo, BAR_FIELDS, [BENCHMARK], BARS_PUSH_DAYS, "none")
        names = dict((c, ContextInfo.get_stock_name(c)) for c in codes)
        calendar = trading_days(ContextInfo, 300)
        msg = build_bars_message(today, calendar, names, bars, raw_close, index_bars)
        seq = g.bars_ch.write(msg)
    except Exception as e:
        print("[%s] 送日线出错（%s: %s），5 分钟后再试" % (STRATEGY_NAME, type(e).__name__, e))
        return
    g.pushed_day = today
    print("[%s] 已把 %s 收盘日线送给外部：%d 只（当天有日线 %d 只），第 %d 条，用时 %.1f 秒"
          % (STRATEGY_NAME, today, len(bars), len(fresh), seq, time.time() - t0))
# BARS-END
