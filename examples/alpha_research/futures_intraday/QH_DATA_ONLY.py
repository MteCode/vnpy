# coding: gbk
# ruff: noqa: F821, N803
"""Standalone QMT data-only model. No account lookup, signals or orders."""

import re
from datetime import datetime, timedelta

PATTERN = re.compile(r"(rb|hc|bu|fu)[0-9]{4}\.SF")
PERIODS = ("5m", "1m", "1d")
LAST_RUN = ""


def refresh(ContextInfo):
    global LAST_RUN
    now = datetime.now()
    today = now.strftime("%Y%m%d")
    if LAST_RUN == today:
        return
    codes = sorted(
        set(
            s
            for s in ContextInfo.get_stock_list_in_sector("SF")
            if PATTERN.fullmatch(s)
        )
    )
    if not codes:
        print("[QH_DATA] EMPTY_SECTOR")
        return
    start = (now - timedelta(days=14)).strftime("%Y%m%d000000")
    end = now.strftime("%Y%m%d%H%M%S")
    if now.hour >= 15:
        LAST_RUN = today
    for period in PERIODS:
        current = 0
        for code in codes:
            try:
                download_history_data(code, period, start, end)
                data = ContextInfo.get_market_data_ex(
                    ["close", "volume"],
                    [code],
                    period=period,
                    start_time=start,
                    end_time=end,
                    count=-1,
                    dividend_type="none",
                    fill_data=False,
                    subscribe=False,
                )
                rows = data.get(code)
                latest = (
                    str(rows.index.max())
                    if rows is not None and not rows.empty
                    else "-"
                )
                current += int(latest.startswith(today))
                print("[QH_DATA] READBACK", code, period, latest)
            except Exception as e:
                print("[QH_DATA] ERROR", code, period, type(e).__name__)
        print("[QH_DATA] COVERAGE", period, today, current, len(codes))


def init(ContextInfo):
    refresh(ContextInfo)


def handlebar(ContextInfo):
    if ContextInfo.is_last_bar() and datetime.now().hour >= 15:
        refresh(ContextInfo)
