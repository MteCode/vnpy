# coding: gbk
# ruff: noqa: F821, N803, UP009
"""Download actual Shanghai Futures Exchange contracts into the QMT cache."""

import re
from datetime import datetime


# Leave empty to include current and available expired SHFE contracts. To
# select specific contracts, use a tuple such as ("rb2701.SF", "au2702.SF").
CONTRACTS = ()
PERIOD = "1m"
START_DATE = "20251210"
END_DATE = "20261209"
FIELDS = ["open", "high", "low", "close", "volume"]
LOG_PREFIX = "[FUTURES_DOWNLOAD]"
SHFE_SECTORS = ("SF", "\u4e0a\u671f\u6240\u671f\u8d27")  # Named QMT sector alias.
SHFE_CONTRACT = re.compile(r"[A-Za-z]+(?P<delivery>[0-9]{2}(?:0[1-9]|1[0-2]))\.SF")


def validate_config():
    if any(not SHFE_CONTRACT.fullmatch(code) for code in CONTRACTS):
        raise ValueError("CONTRACTS must contain actual SHFE codes such as rb2701.SF")
    if PERIOD not in ("1m", "5m", "1d"):
        raise ValueError("PERIOD must be 1m, 5m or 1d")
    if any(len(value) != 8 or not value.isdigit() for value in (START_DATE, END_DATE)):
        raise ValueError("START_DATE and END_DATE must use YYYYMMDD")
    if datetime.strptime(START_DATE, "%Y%m%d") > datetime.strptime(END_DATE, "%Y%m%d"):
        raise ValueError("START_DATE must be on or before END_DATE")


def select_contracts(ContextInfo):
    if CONTRACTS:
        return list(dict.fromkeys(CONTRACTS))

    active = set()
    for sector in SHFE_SECTORS:
        try:
            members = ContextInfo.get_stock_list_in_sector(sector) or []
            active = {code for code in members if SHFE_CONTRACT.fullmatch(code)}
        except Exception as exc:
            print(f"{LOG_PREFIX} SECTOR_ERROR {sector} {type(exc).__name__}: {exc}")
            continue
        print(f"{LOG_PREFIX} SECTOR {sector} actual_contracts={len(active)}")
        if active:
            break

    expired = set()
    try:
        members = ContextInfo.get_his_contract_list("SF") or []
        for member in members:
            code = member if "." in member else member + ".SF"
            match = SHFE_CONTRACT.fullmatch(code)
            if match and match["delivery"] >= START_DATE[2:6]:
                expired.add(code)
    except Exception as exc:
        print(f"{LOG_PREFIX} EXPIRED_LIST_ERROR SF {type(exc).__name__}: {exc}")

    print(f"{LOG_PREFIX} EXPIRED_LIST market=SF eligible={len(expired)}")
    contracts = sorted(active | expired)
    if not contracts:
        raise ValueError("No SHFE contracts found. Refresh the QMT sector list or set CONTRACTS explicitly.")
    return contracts


def download_contract(ContextInfo, code, start_time, end_time):
    print(f"{LOG_PREFIX} REQUEST {code} {PERIOD} {start_time}..{end_time}")
    try:
        download_history_data(code, PERIOD, start_time, end_time)
    except Exception as exc:
        print(f"{LOG_PREFIX} DOWNLOAD_ERROR {code} {type(exc).__name__}: {exc}")
        return "error", "", ""

    try:
        data = ContextInfo.get_market_data_ex(
            FIELDS, [code], period=PERIOD, start_time=start_time, end_time=end_time,
            count=-1, dividend_type="none", fill_data=False, subscribe=False,
        )
        bars = data.get(code)
        if bars is None or bars.empty:
            print(f"{LOG_PREFIX} EMPTY {code} rows=0")
            return "empty", "", ""

        missing_fields = set(FIELDS).difference(bars.columns)
        if missing_fields:
            raise ValueError("missing bar fields: " + ", ".join(sorted(missing_fields)))

        bars = bars[bars["close"] > 0]
        if bars.empty:
            print(f"{LOG_PREFIX} EMPTY {code} rows=0 reason=no_positive_close")
            return "empty", "", ""
        first = str(bars.index.min())
        last = str(bars.index.max())
        duplicate_count = int(bars.index.duplicated().sum())
        print(
            f"{LOG_PREFIX} READBACK {code} rows={len(bars)} "
            f"first={first} last={last} duplicates={duplicate_count}"
        )
        return "readback", first, last
    except Exception as exc:
        print(f"{LOG_PREFIX} READ_ERROR {code} {type(exc).__name__}: {exc}")
        return "error", "", ""


def init(ContextInfo):
    try:
        validate_config()
    except ValueError as exc:
        print(f"{LOG_PREFIX} CONFIG_ERROR {exc}")
        return

    try:
        contracts = select_contracts(ContextInfo)
    except ValueError as exc:
        print(f"{LOG_PREFIX} NO_CONTRACTS {exc}")
        return

    start_time = START_DATE + "000000"
    end_time = min(END_DATE + "235959", datetime.now().strftime("%Y%m%d%H%M%S"))
    if end_time < start_time:
        print(f"{LOG_PREFIX} CONFIG_ERROR start of range is in the future")
        return

    results = {"readback": 0, "empty": 0, "error": 0}
    first_seen = []
    last_seen = []
    print(
        f"{LOG_PREFIX} START market=SF contracts={len(contracts)} "
        f"period={PERIOD} request={start_time}..{end_time}"
    )
    for code in contracts:
        result, first, last = download_contract(ContextInfo, code, start_time, end_time)
        results[result] += 1
        if result == "readback":
            first_seen.append(first)
            last_seen.append(last)

    end_day_count = sum(last.startswith(end_time[:8]) for last in last_seen)
    print(
        f"{LOG_PREFIX} COVERAGE earliest={min(first_seen, default='-')} "
        f"latest={max(last_seen, default='-')} end_date={end_time[:8]} "
        f"contracts_on_end_date={end_day_count}"
    )
    print(
        f"{LOG_PREFIX} DONE readback={results['readback']} "
        f"empty={results['empty']} error={results['error']}"
    )


def handlebar(ContextInfo):
    pass
