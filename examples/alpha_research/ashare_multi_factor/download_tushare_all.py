"""
tushare 全量数据下载：本账号有权限的接口全部拉下来，自 1990 年起

接口与权限（2026-10-15 逐个实测，没权限的不在表里）
----------------------------------------------------
按交易日逐日拉：日线、复权因子、每日指标、涨跌停价、停复牌、个股资金流、
    沪深港通持股、融资融券明细、龙虎榜（个股/机构席位）、大宗交易、
    指数每日指标、场内基金日线与复权因子、基金份额
按股票逐只拉（含已退市，避免幸存者偏差）：利润表、资产负债表、现金流量表、
    财务指标、业绩预告、业绩快报、分红送股、主营构成、前十大股东、
    前十大流通股东、股东户数、股东增减持、股权质押
按区间整段拉：股票列表（上市/退市/暂停）、交易日历、上市公司信息、新股、
    更名记录、财报披露计划、限售解禁、券商盈利预测、回购、指数列表、常用指数日线与成分权重、
    申万行业分类与历史成分（带纳入/剔除日期）、概念板块、基金列表、
    沪深港通资金流、融资融券汇总、Shibor、CPI/PPI/货币供应/GDP

没有权限、不在本脚本里的：分钟线（stk_mins 每小时1次，全市场分钟线用
download_minute_qmt.py）、技术因子、筹码分布、同花顺/东财概念与资金流、
涨停榜、申万行业日线、新闻公告；概念板块（concept）每小时限 1 次，
会被自动跳过，概念成分改用 QMT 每日快照（snapshot_concepts.py）。

断点续传
--------
逐日数据一天一个文件，已有的跳过；但最近 5 个交易日每次都重拉——有些数据
（融资融券、港股通持股、龙虎榜）当晚或次日才发布，第一次拉到的可能是空的。
逐只数据超过 --refresh-days 天的重拉。区间数据每次整段重拉（都不大）。

限频：遇到"每分钟 N 次"就等一分钟再试，并把该接口的调用间隔放慢；遇到
"每小时/每天 N 次"说明不适合全量拉，该接口本次跳过并在日志里写明。

多个接口并行（限频按接口计），默认 4 个一起拉。

输出：<out>/<接口名>/...parquet；日志同时写 <out>/log/tushare_YYYYMMDD.log

用法：
    python download_tushare_all.py
    python download_tushare_all.py --only daily moneyflow     # 只拉部分接口
    python download_tushare_all.py --list                     # 列出全部接口
"""

import argparse
import re
import warnings
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import polars as pl

# 按交易日逐日拉的接口
BY_DATE: list[str] = [
    "daily", "adj_factor", "daily_basic", "stk_limit", "suspend_d", "moneyflow",
    "hk_hold", "margin_detail", "top_list", "top_inst", "block_trade",
    "index_dailybasic", "fund_daily", "fund_adj", "fund_share", "share_float",
]
# 不是按交易日（trade_date）查询的逐日接口：限售解禁按公告日。按月整段拉会超过翻页上限
DATE_PARAM: dict[str, str] = {"share_float": "ann_date"}

# 按股票逐只拉的接口
BY_STOCK: list[str] = [
    "income", "balancesheet", "cashflow", "fina_indicator", "forecast", "express",
    "dividend", "fina_mainbz", "top10_holders", "top10_floatholders", "stk_holdernumber",
    "stk_holdertrade", "pledge_stat",
]
# 这些接口按股票拉时不接受起止日期，拉全部历史
NO_DATE_RANGE: set[str] = {"dividend", "pledge_stat"}

INDEXES: list[str] = [
    "000001.SH", "000016.SH", "000300.SH", "000905.SH", "000852.SH", "000688.SH",
    "399001.SZ", "399006.SZ", "000951.CSI", "932000.CSI",
]

RECENT_REFETCH: int = 5

# 每个交易日都应当有数据的接口；早于 FIRST_DAY 的空文件是真的没有数据，不重拉
ALWAYS_NONEMPTY: set[str] = {"daily", "adj_factor", "daily_basic", "stk_limit", "moneyflow", "margin_detail",
                             "index_dailybasic", "fund_daily", "fund_adj"}
COVER_LIKE_DAILY: set[str] = {"adj_factor", "daily_basic", "stk_limit", "moneyflow"}
# 1990 年代复权因子、每日指标本身就不全（不是下载残缺），从 1998 年起才校验，免得每次重拉
FIRST_DAY: dict[str, str] = {"daily": "19901219", "adj_factor": "19980101", "daily_basic": "19980101",
                             "stk_limit": "20070101", "moneyflow": "20100101", "margin_detail": "20100331",
                             "index_dailybasic": "20040101", "fund_daily": "20050101", "fund_adj": "20050101"}
warnings.simplefilter("ignore", FutureWarning)              # pandas 合并含空列的表时的提示，不影响结果
LOG_LOCK = threading.Lock()
LOG_FILE: Path | None = None


class SkipDataset(Exception):
    """接口不适合全量拉（无权限、每小时/每天限频），本次跳过"""


def log(msg: str) -> None:
    line: str = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    with LOG_LOCK:
        print(line, flush=True)
        if LOG_FILE:
            with LOG_FILE.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


class Client:
    """带限频退避与翻页的调用封装，每个接口各自记调用间隔"""

    def __init__(self) -> None:
        import tushare as ts
        self.pro = ts.pro_api()
        self.interval: dict[str, float] = {}
        self.last: dict[str, float] = {}
        self.calls: int = 0

    def _once(self, api: str, kw: dict) -> pd.DataFrame:
        for attempt in range(8):
            wait: float = self.interval.get(api, 0) - (time.time() - self.last.get(api, 0))
            if wait > 0:
                time.sleep(wait)
            self.last[api] = time.time()
            try:
                self.calls += 1
                df = getattr(self.pro, api)(**kw)
                return df if df is not None else pd.DataFrame()
            except Exception as e:                                    # noqa: BLE001
                msg: str = str(e)
                if "权限" in msg:
                    raise SkipDataset(f"没有权限：{msg[:60]}") from e
                m = re.search(r"(\d+)次/(分钟|小时|天)", msg)
                if m:
                    n, unit = int(m.group(1)), m.group(2)
                    if unit != "分钟":
                        raise SkipDataset(f"限频每{unit} {n} 次，不适合全量拉") from e
                    if api not in self.interval:
                        log(f"  {api} 限频每分钟 {n} 次，放慢调用")
                    self.interval[api] = max(self.interval.get(api, 0), 60 / n * 1.05)
                    time.sleep(61)
                    continue
                if attempt >= 3:
                    raise
                time.sleep(5 * (attempt + 1))                         # 网络抖动
        raise RuntimeError(f"{api} {kw} 反复限频")

    def query(self, api: str, **kw) -> pd.DataFrame:
        """
        调一次接口，结果行数是整百时视为可能被截断，用 offset 继续翻页

        各接口单次上限都是整百（100、3000、5800、6000……），自然结果恰好整百的
        很少，多翻一页的代价可以忽略。
        """
        frames: list[pd.DataFrame] = []
        offset: int = 0
        while True:
            df: pd.DataFrame = self._once(api, {**kw, **({"offset": offset} if offset else {})})
            # 不支持 offset 的接口会把同一页再返回一遍，不能当成新数据
            if frames and not df.empty and df.head(5).equals(frames[-1].head(5)):
                break
            if not df.empty:
                frames.append(df)
            if df.empty or len(df) % 100 != 0:
                break
            offset += len(df)
            if offset > 2_000_000:
                raise RuntimeError(f"{api} {kw} 翻页异常")
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path = path.with_suffix(".tmp")
    if df.empty:
        pl.DataFrame().write_parquet(tmp)
    else:
        pl.from_pandas(df.astype({c: "string" for c in df.columns if df[c].dtype == object})).write_parquet(
            tmp, compression="zstd")
    tmp.replace(path)


def load(out: Path, name: str) -> pl.DataFrame:
    """读回某个接口的全部文件（各文件列类型可能不同，按宽松规则合并）"""
    frames: list[pl.DataFrame] = [pl.read_parquet(p) for p in sorted((out / name).rglob("*.parquet"))]
    frames = [f for f in frames if f.height]
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


# ----------------------------------------------------------------------
# 三类拉法
# ----------------------------------------------------------------------
def row_count(path: Path) -> int:
    import pyarrow.parquet as pq
    return pq.read_metadata(path).num_rows


def is_empty_file(path: Path) -> bool:
    return row_count(path) == 0


def by_date(c: Client, out: Path, api: str, days: list[str]) -> str:
    """
    逐日拉。每个交易日都该有数据的接口（ALWAYS_NONEMPTY），已有文件但是空的也重拉：
    tushare 偶尔对某一天返回空表（2026 年实测 adj_factor 空了 15 天、stk_limit 空了 9 天），
    当成已完成就永远补不回来了
    """
    folder: Path = out / api
    recent: set[str] = set(days[-RECENT_REFETCH:])
    first: str = FIRST_DAY.get(api, "")

    def need(d: str) -> bool:
        p: Path = folder / d[:4] / f"{d}.parquet"
        if d in recent or not p.exists():
            return True
        if api in ALWAYS_NONEMPTY and d >= first and is_empty_file(p):
            return True
        # 覆盖面应与日线相当的接口：行数不到当天日线的 90% 视为不完整（tushare 偶尔返回残缺结果且不报错）
        if api in COVER_LIKE_DAILY and d >= first:
            ref: Path = out / "daily" / d[:4] / f"{d}.parquet"
            if ref.exists() and row_count(p) < 0.9 * row_count(ref):
                return True
        return False

    todo: list[str] = [d for d in days if need(d)]
    rows: int = 0
    for i, d in enumerate(todo, 1):
        df: pd.DataFrame = c.query(api, **{DATE_PARAM.get(api, "trade_date"): d})
        save(df, folder / d[:4] / f"{d}.parquet")
        rows += len(df)
        if i % 250 == 0:
            log(f"  {api} {i}/{len(todo)} 天，{rows:,} 行")
    return f"{len(todo)} 天（共 {len(days)} 天），{rows:,} 行"


def by_stock(c: Client, out: Path, api: str, codes: list[str], start: str, end: str, refresh_days: int) -> str:
    folder: Path = out / api
    fresh: float = time.time() - refresh_days * 86400
    # 文件为空的也重拉：tushare 偶尔对正常上市的公司返回空表（2026-10 实测财务指标空了上百只）。
    # 真的没有数据的老股票每次会多一次调用，总共几百次，可以接受
    todo: list[str] = [s for s in codes
                       if not (p := folder / f"{s}.parquet").exists() or p.stat().st_mtime < fresh
                       or is_empty_file(p)]
    rows: int = 0
    for i, s in enumerate(todo, 1):
        kw: dict = {"ts_code": s} if api in NO_DATE_RANGE else {"ts_code": s, "start_date": start, "end_date": end}
        df: pd.DataFrame = c.query(api, **kw)
        save(df, folder / f"{s}.parquet")
        rows += len(df)
        if i % 500 == 0:
            log(f"  {api} {i}/{len(todo)} 只，{rows:,} 行")
    return f"{len(todo)} 只（共 {len(codes)} 只），{rows:,} 行"


def years(start: str, end: str) -> list[tuple[str, str]]:
    return [(max(start, f"{y}0101"), min(end, f"{y}1231")) for y in range(int(start[:4]), int(end[:4]) + 1)]


def months(start: str, end: str) -> list[tuple[str, str]]:
    """按月切区间：数据量大的接口一年一段会超过翻页上限（offset 不能超过 10 万）"""
    out: list[tuple[str, str]] = []
    d: datetime = datetime.strptime(start[:6] + "01", "%Y%m%d")
    while d.strftime("%Y%m%d") <= end:
        nxt: datetime = (d + timedelta(days=32)).replace(day=1)
        out.append((max(start, d.strftime("%Y%m%d")), min(end, (nxt - timedelta(days=1)).strftime("%Y%m%d"))))
        d = nxt
    return out


def quarters(start: str, end: str) -> list[str]:
    return [f"{y}{q}" for y in range(int(start[:4]), int(end[:4]) + 1)
            for q in ("0331", "0630", "0930", "1231") if f"{y}{q}" <= end]


def whole(c: Client, out: Path, api: str, start: str, end: str) -> str:
    """区间类：整段重拉，写成 <out>/<api>/<api>.parquet（或分块）"""
    parts: list[pd.DataFrame] = []

    if api == "stock_basic":
        fields: str = ("ts_code,symbol,name,area,industry,fullname,enname,cnspell,market,exchange,"
                       "curr_type,list_status,list_date,delist_date,is_hs,act_name,act_ent_type")
        parts = [c.query(api, list_status=s, fields=fields) for s in ("L", "D", "P")]
    elif api == "trade_cal":
        parts = [c.query(api, exchange=e, start_date="19900101", end_date=f"{int(end[:4]) + 1}1231")
                 for e in ("SSE", "SZSE", "BSE")]
    elif api == "stock_company":
        parts = [c.query(api, exchange=e) for e in ("SSE", "SZSE", "BSE")]
    elif api == "index_basic":
        parts = [c.query(api, market=m) for m in ("SSE", "SZSE", "CSI", "SW", "CICC", "MSCI", "OTH")]
    elif api == "index_classify":
        parts = [c.query(api, src=s, level=lv) for s in ("SW2021", "SW2014") for lv in ("L1", "L2", "L3")]
    elif api == "index_member_all":
        l1: pd.DataFrame = c.query("index_classify", src="SW2021", level="L1")
        parts = [c.query(api, l1_code=code, is_new=flag) for code in l1["index_code"] for flag in ("Y", "N")]
    elif api == "fund_basic":
        parts = [c.query(api, market=m) for m in ("E", "O")]
    elif api == "namechange":
        # 逐年拉并核对：2026-10-15 实测 2023 年只返回了 5 条（正常 500 多条）且不报错。
        # 2000 年后每年都有数百条更名，少于 100 条就重试
        for a, b in years("19900101", end):
            df = c.query(api, start_date=a, end_date=b)
            for _ in range(3):
                if a < "20000101" or len(df) >= 100:
                    break
                log(f"  namechange {a[:4]} 年只有 {len(df)} 条，疑似不完整，重试")
                time.sleep(5)
                df = c.query(api, start_date=a, end_date=b)
            parts.append(df)
    elif api == "disclosure_date":
        parts = [c.query(api, end_date=q) for q in quarters(start, end)]
    elif api in ("index_daily", "index_weight"):
        for code in INDEXES:
            for a, b in years(start, end):
                df = c.query(api, **({"ts_code": code} if api == "index_daily" else {"index_code": code}),
                             start_date=a, end_date=b)
                parts.append(df)
    elif api == "concept":
        parts = [c.query(api)]
    elif api == "concept_detail":
        concepts: pd.DataFrame = load(out, "concept").to_pandas()
        if concepts.empty:
            raise SkipDataset("依赖的 concept 没拉到（该接口每小时限 1 次），概念成分用 QMT 每日快照")
        id_col: str = "code" if "code" in concepts.columns else "ts_code"
        parts = [c.query(api, id=i) for i in concepts[id_col].dropna().unique()]
    elif api == "report_rc":
        parts = [c.query(api, start_date=a, end_date=b) for a, b in months(start, end)]
    elif api in ("cn_cpi", "cn_ppi", "cn_m"):
        parts = [c.query(api, start_m=start[:6], end_m=end[:6])]
    elif api == "cn_gdp":
        parts = [c.query(api, start_q=f"{start[:4]}Q1", end_q=f"{end[:4]}Q4")]
    else:                                                             # 按日期区间的通用接口
        parts = [c.query(api, start_date=a, end_date=b) for a, b in years(start, end)]

    parts = [p for p in parts if not p.empty]
    df = pd.concat(parts, ignore_index=True).drop_duplicates() if parts else pd.DataFrame()
    save(df, out / api / f"{api}.parquet")
    return f"{len(df):,} 行"


WHOLE: list[str] = [
    "stock_basic", "trade_cal", "stock_company", "new_share", "namechange", "disclosure_date",
    "report_rc", "repurchase", "index_basic", "index_daily", "index_weight",
    "index_classify", "index_member_all", "concept", "concept_detail", "fund_basic",
    "moneyflow_hsgt", "margin", "shibor", "cn_cpi", "cn_ppi", "cn_m", "cn_gdp",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="tushare 全量数据下载")
    parser.add_argument("--out", default=r"D:\WorkSpace\alpha_lab\tushare")
    parser.add_argument("--start", default="19900101", help="tushare 最早到 1990 年；早年很多接口没有数据，空调用很快")
    parser.add_argument("--end", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--only", nargs="*", default=[], help="只拉这些接口")
    parser.add_argument("--workers", type=int, default=4, help="同时拉的接口数")
    parser.add_argument("--refresh-days", type=int, default=7, help="逐只数据超过多少天重拉")
    parser.add_argument("--limit-stocks", type=int, default=0, help="逐只接口只拉前 N 只，试跑用")
    parser.add_argument("--list", action="store_true")
    return parser.parse_args()


def main() -> int:
    global LOG_FILE
    args: argparse.Namespace = parse_args()
    if args.list:
        for group, names in (("逐日", BY_DATE), ("逐只", BY_STOCK), ("区间", WHOLE)):
            print(group, " ".join(names))
        return 0

    out: Path = Path(args.out)
    (out / "log").mkdir(parents=True, exist_ok=True)
    LOG_FILE = out / "log" / f"tushare_{datetime.now():%Y%m%d}.log"

    # 先拉股票列表与交易日历，后面两类都要用
    c0 = Client()
    log(f"区间 {args.start} ~ {args.end}，输出 {out}")
    log(f"stock_basic：{whole(c0, out, 'stock_basic', args.start, args.end)}")
    log(f"trade_cal：{whole(c0, out, 'trade_cal', args.start, args.end)}")

    cal: pl.DataFrame = load(out, "trade_cal").filter(
        (pl.col("exchange") == "SSE") & (pl.col("is_open").cast(pl.Int32) == 1))
    # 当天收盘后的数据要到傍晚才齐，20 点前不拉当天
    last: str = args.end if datetime.now().hour >= 20 or args.end < datetime.now().strftime("%Y%m%d") else \
        (datetime.strptime(args.end, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
    days: list[str] = sorted(d for d in cal["cal_date"].to_list() if args.start <= d <= last)
    codes: list[str] = sorted(set(load(out, "stock_basic")["ts_code"].to_list()))
    if args.limit_stocks:
        codes = codes[: args.limit_stocks]
    log(f"交易日 {len(days)} 个（{days[0]} ~ {days[-1]}），股票 {len(codes)} 只（含退市、暂停上市）")

    jobs: list[tuple[str, str]] = ([("date", a) for a in BY_DATE] + [("stock", a) for a in BY_STOCK]
                                   + [("whole", a) for a in WHOLE if a not in ("stock_basic", "trade_cal")])
    if args.only:
        jobs = [j for j in jobs if j[1] in args.only]
    # concept_detail 依赖 concept，放到最后单独跑
    tail: list[tuple[str, str]] = [j for j in jobs if j[1] == "concept_detail"]
    jobs = [j for j in jobs if j[1] != "concept_detail"]

    results: dict[str, str] = {}

    def run(job: tuple[str, str]) -> tuple[str, str]:
        kind, api = job
        c = Client()
        t0: float = time.time()
        log(f"开始 {api}")
        try:
            if kind == "date":
                msg = by_date(c, out, api, days)
            elif kind == "stock":
                msg = by_stock(c, out, api, codes, args.start, args.end, args.refresh_days)
            else:
                msg = whole(c, out, api, args.start, args.end)
            msg = f"完成 {msg}，{c.calls} 次调用，{(time.time() - t0) / 60:.1f} 分钟"
        except SkipDataset as e:
            msg = f"跳过：{e}"
        except Exception as e:                                        # noqa: BLE001
            msg = f"失败：{type(e).__name__} {str(e)[:120]}（已下的保留，重跑会续传）"
        log(f"{api}：{msg}")
        return api, msg

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(run, j) for j in jobs]):
            api, msg = fut.result()
            results[api] = msg
    for j in tail:
        api, msg = run(j)
        results[api] = msg

    log("汇总：")
    for api, msg in results.items():
        log(f"  {api:20s} {msg}")
    failed: list[str] = [a for a, m in results.items() if m.startswith("失败")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
