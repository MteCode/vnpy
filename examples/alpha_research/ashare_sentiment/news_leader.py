"""
消息面选龙头：把最新的新闻快讯和最近一个交易日的涨停、人气数据对起来，按固定规则排出各题材的龙头

这个脚本不回测、不下单，只整理信息，输出一份报告。规则是固定的：
  - 题材 = 东财概念板块（去掉「融资融券」「破净股」这类不是题材的板块），成分用最近一份快照
  - 消息热度 = 新闻标题和正文里提到这个题材名的条数（收盘后的单独数）
  - 盘面强度 = 这个题材当天涨停几只、跌停几只、板块涨跌幅。题材按「涨停有多集中」排：
    涨停数比「按全市场涨停比例、这么多成分该有几只」多出多少个标准差（成分几百只的大板块不会靠数量排到前面）
  - 龙头 = 题材里当天涨停的股票，按 连板数多 -> 首次封板早 -> 封板资金大 排第一的
  - 只看主板 + 创业板、非 ST

另外列出上一个交易日以来的公司公告（重组、合同、增减持、停复牌、异动核查等，按标题关键词分类）和新闻联播。

每次运行都把抓到的新闻、公告原文存一份（带发布时间），攒下来以后可以回测。

在 akshare 的独立环境里运行：
    D:\\WorkSpace\\.venv_akshare\\Scripts\\python.exe news_leader.py
    D:\\WorkSpace\\.venv_akshare\\Scripts\\python.exe news_leader.py --news-only    # 只存新闻、公告，不出报告

计划任务（run_news.bat）：AShareNewsSnapshot 每天 07:00 ~ 23:00 每 2 小时存一次新闻和公告（东财快讯只给最新 200 条，
约 4.5 小时，不多存就会漏）；AShareNewsReport 周一到周五 08:50、18:30 出报告，最新一份是 news/latest_report.md。
"""

import argparse
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

os.environ.setdefault("TQDM_DISABLE", "1")

SECTOR: Path = Path(r"D:\WorkSpace\alpha_lab\sector")
DAILY_BASIC: Path = Path(r"D:\WorkSpace\alpha_lab\tushare\daily_basic")
OUT: Path = Path(r"D:\WorkSpace\alpha_lab\sentiment\news")

# 不是题材的板块：指数成分、资金持仓、财报、地域、风格、「昨日涨停」这类统计
NOT_THEME = re.compile(
    r"融资融券|股通$|重仓|减仓|增仓|新进|央国企改革|沪企改革|创业板综|创业成份|富时罗素|标准普尔|MSCI|连续亏损|盘股$|盘成长$|盘价值$"
    r"|微盘精选|破增发|破发股|破净|\d{4}(中报|三季报|一季报|年报)|QFII|中证\d|深成\d|深证\d|上证\d|HS300|央视50|茅指数|宁组合"
    r"|西部大开发|一带一路|长江三角|深圳特区|成渝特区|粤港自贸|海南自贸|上海自贸|湖北自贸|滨海新区|雄安新区|京津冀|东北振兴|自由贸易港"
    r"|昨日|转债标的|增持计划|低价股|百元股|股权分散|股权集中|股权激励|股权转让|参股|AH股|AB股|B股|GDR|超跌股|市净率|市盈率|ST股"
    r"|贬值受益|外资背景|养老金|次新股|PPP模式|社保|最近多板|趋势股|独角兽|中字头|周期股|风格$|东方财富热股|高成长股|红利|微利股"
    r"|价值股|行业龙头|百日新高|近期新高|历史新高|稀缺资源|近期摘帽|IPO受益|权重股|题材股|科创板做市|证金持股|信托重仓|反转股"
    r"|密集调研|券商金股|大基金持股|举牌|北交所概念|REITs|中特估|专精特新|乡村振兴|新型城镇化|新型工业化|统一大市场|军民融合"
    r"|超级品牌|节能环保|新材料|^新能源$|高端装备|内贸流通")
MAIN_OR_CHINEXT = re.compile(r"^(60|00|30)\d{4}\.")
HOT_KEYWORD_STOCKS: int = 30        # 人气前多少名去查「因为什么题材热」

# 公告按标题分类（顺序就是优先级，一条公告只归第一个匹配的类）；不在这些类里的不列
NOTICE_KINDS: dict[str, str] = {
    "异动 / 监管": r"异常波动|严重异常|停牌核查|问询函|关注函|监管函|警示函|立案|行政处罚|纪律处分",
    "停牌 / 复牌": r"停牌|复牌",
    "重组 / 收购": r"重组|收购|购买资产|发行股份购买|吸收合并|控制权|要约|股权转让",
    "合同 / 中标": r"中标|重大合同|签订.{0,20}合同|签署.{0,20}(合同|协议)|订单|战略合作",
    "业绩": r"预增|扭亏|业绩预告|业绩快报|预盈",
    "增持 / 回购": r"增持|回购",
    "减持 / 风险": r"减持|风险提示|退市|诉讼|仲裁|冻结|终止",
}
NOTICE_NOISE: str = r"限制性股票|股权激励|注销|回购.{0,6}(进展|结果)|法律意见|核查意见|独立意见|实施细则|提示性公告的更正"
NOISE_TYPES: tuple[str, ...] = ("法律意见书", "保荐/核查意见", "专项说明/独立意见", "调研活动", "议事规则/实施细则",
                                "独立董事候选人声明", "独立董事提名人声明")


def log(msg: str) -> None:
    print(f"{datetime.now():%H:%M:%S} | {msg}", flush=True)


def keywords(board: str) -> list[str]:
    """板块名 -> 在新闻里搜的词：去掉「概念」「概念股」，括号里的别名也算。少于 2 个字的不要"""
    parts = re.split(r"[()（）/]", board)
    words = [re.sub(r"概念股$|概念$", "", p).strip() for p in parts]
    return [w for w in dict.fromkeys(words) if len(w) >= 2]


# ----------------------------------------------------------------------
# 新闻
# ----------------------------------------------------------------------
def fetch_news(ak) -> pl.DataFrame:                                    # noqa: ANN001
    """几个来源的最新快讯：source、time、title、text。哪个来源失败就跳过"""
    def em(df) -> list[tuple]:                                         # noqa: ANN001
        return [("东财", str(r["发布时间"]), r["标题"], r["摘要"]) for _, r in df.iterrows()]

    def cls(df) -> list[tuple]:                                        # noqa: ANN001
        return [("财联社", f"{r['发布日期']} {r['发布时间']}", r["标题"], r["内容"]) for _, r in df.iterrows()]

    def ths(df) -> list[tuple]:                                        # noqa: ANN001
        return [("同花顺", str(r["发布时间"]), r["标题"], r["内容"]) for _, r in df.iterrows()]

    def sina(df) -> list[tuple]:                                       # noqa: ANN001
        return [("新浪", str(r["时间"]), "", r["内容"]) for _, r in df.iterrows()]

    def cctv(df) -> list[tuple]:                                       # noqa: ANN001
        return [("新闻联播", f"{str(r['date'])[:4]}-{str(r['date'])[4:6]}-{str(r['date'])[6:8]} 19:00:00", r["title"], r["content"])
                for _, r in df.iterrows()]

    today = date.today()
    days = [f"{today - timedelta(days=1):%Y%m%d}", f"{today:%Y%m%d}"]
    sources = [*[("news_cctv", {"date": d}, cctv) for d in days],
               ("stock_info_global_em", {}, em), ("stock_info_global_cls", {"symbol": "全部"}, cls),
               ("stock_info_global_cls", {"symbol": "重点"}, cls), ("stock_info_global_ths", {}, ths),
               ("stock_info_global_sina", {}, sina), ("stock_info_cjzc_em", {}, lambda df: em(df.head(3)))]
    rows: list[tuple] = []
    for name, kw, parse in sources:
        try:
            rows += parse(getattr(ak, name)(**kw))
        except Exception as e:                                         # noqa: BLE001  一个来源坏了不影响别的
            log(f"  {name} 失败：{type(e).__name__} {str(e)[:80]}")
    df = pl.DataFrame(rows, schema=["source", "time", "title", "text"], orient="row").with_columns(
        pl.col("time").str.slice(0, 19).str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
        pl.col("title").fill_null(""), pl.col("text").fill_null(""))
    return df.drop_nulls("time").unique(["source", "time", "title"]).sort("time")


def save_news(news: pl.DataFrame, now: datetime) -> None:
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    news.with_columns(pl.lit(now).alias("fetched_at")).write_parquet(raw / f"{now:%Y%m%d_%H%M%S}.parquet")


def load_news(since: date) -> pl.DataFrame:
    """since 那天及以后存下来的全部新闻（去重）"""
    files = [f for f in sorted((OUT / "raw").glob("*.parquet")) if f.stem[:8] >= f"{since:%Y%m%d}"]
    return pl.concat([pl.read_parquet(f) for f in files]).unique(["source", "time", "title"]).sort("time")


def fetch_notices(ak, days: list[date]) -> pl.DataFrame:              # noqa: ANN001
    """
    东财公告大全，每个公告日一份，存到 news/notices/<日期>.parquet（同一天后抓的覆盖先抓的，后抓的更全）。
    返回这些天的全部公告：vt_symbol、name、title、kind（东财的公告类型）、day
    """
    folder = OUT / "notices"
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for d in days:
        path = folder / f"{d:%Y%m%d}.parquet"
        try:
            df = pl.from_pandas(ak.stock_notice_report(symbol="全部", date=f"{d:%Y%m%d}")).select(
                pl.col("代码").cast(pl.String).alias("code"), pl.col("名称").alias("name"), pl.col("公告标题").alias("title"),
                pl.col("公告类型").alias("kind"), pl.lit(d).alias("day"))
            if df.height:
                df.write_parquet(path)
        except Exception as e:                                         # noqa: BLE001
            log(f"  公告 {d} 失败：{type(e).__name__} {str(e)[:80]}")
        if path.exists():
            frames.append(pl.read_parquet(path))
    if not frames:
        return pl.DataFrame(schema={"vt_symbol": pl.String, "name": pl.String, "title": pl.String, "kind": pl.String, "day": pl.Date})
    code = pl.col("code").str.zfill(6)
    return pl.concat(frames).filter(code.str.contains(r"^(60|00|30)")).with_columns(
        pl.when(code.str.starts_with("6")).then(code + ".SSE").otherwise(code + ".SZSE").alias("vt_symbol")
    ).drop("code").unique(["vt_symbol", "title"])


def classify_notices(notices: pl.DataFrame) -> pl.DataFrame:
    """只留 NOTICE_KINDS 里的类，加 category、amount（标题里的金额，亿元）；去掉 ST"""
    cat = pl.lit(None, dtype=pl.String)
    for name, pattern in reversed(NOTICE_KINDS.items()):
        cat = pl.when(pl.col("title").str.contains(pattern)).then(pl.lit(name)).otherwise(cat)
    yi_ = pl.col("title").str.extract(r"(\d+(?:\.\d+)?)\s*亿", 1).cast(pl.Float64, strict=False)
    wan = pl.col("title").str.extract(r"(\d+(?:\.\d+)?)\s*万元", 1).cast(pl.Float64, strict=False) / 1e4
    return notices.filter(~pl.col("name").str.contains("ST|退") & ~pl.col("kind").is_in(NOISE_TYPES)
                          & ~pl.col("title").str.contains(NOTICE_NOISE)).with_columns(
        cat.alias("category"), pl.coalesce(yi_, wan).alias("amount")).drop_nulls("category")


def market_cap() -> pl.DataFrame:
    """最近一份 tushare 每日指标里的总市值（亿元）。拿不到返回空表"""
    try:
        f = latest(DAILY_BASIC / str(date.today().year))
        vt = pl.col("ts_code").str.replace(r"\.SH$", ".SSE").str.replace(r"\.SZ$", ".SZSE")
        return pl.read_parquet(f, columns=["ts_code", "total_mv"]).select(vt.alias("vt_symbol"), (pl.col("total_mv") / 1e4).alias("mv"))
    except Exception:                                                  # noqa: BLE001
        return pl.DataFrame(schema={"vt_symbol": pl.String, "mv": pl.Float64})


def count_mentions(news: pl.DataFrame, words: dict[str, list[str]]) -> dict[str, list[int]]:
    """每个名字在哪些新闻里出现过（返回新闻的行号）"""
    body = (news["title"] + " " + news["text"]).to_list()
    return {name: [i for i, t in enumerate(body) if any(w in t for w in ws)] for name, ws in words.items()}


# ----------------------------------------------------------------------
# 盘面
# ----------------------------------------------------------------------
def latest(folder: Path) -> Path:
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{folder} 里没有文件，先跑 ashare_sector/download_em_sector.py")
    return files[-1]


def load_market() -> dict:
    """最近一个交易日的涨停池等（17:30 的任务存的），只留主板 + 创业板、非 ST"""
    def pool(kind: str, day: str | None = None) -> pl.DataFrame:
        f = latest(SECTOR / "em_pool" / kind) if day is None else SECTOR / "em_pool" / kind / f"{day}.parquet"
        df = pl.read_parquet(f) if f.exists() else pl.DataFrame({"vt_symbol": [], "名称": []}, schema={"vt_symbol": pl.String, "名称": pl.String})
        return df.filter(pl.col("vt_symbol").str.contains(MAIN_OR_CHINEXT.pattern) & ~pl.col("名称").str.contains("ST|退"))

    day = latest(SECTOR / "em_pool" / "zt").stem
    cons_file = latest(SECTOR / "em_board" / "concept" / "cons")
    cons = pl.read_parquet(cons_file, columns=["board_name", "vt_symbol", "name"]).filter(
        pl.col("vt_symbol").str.contains(MAIN_OR_CHINEXT.pattern))
    cons = cons.filter(~pl.col("board_name").map_elements(lambda b: bool(NOT_THEME.search(b)), return_dtype=pl.Boolean))
    hot_file = latest(SECTOR / "em_hot" / "top")
    code = pl.col("代码").str.replace(r"^(SH|SZ|BJ)", "")
    hot = pl.read_parquet(hot_file).with_columns(
        pl.when(code.str.starts_with("6")).then(code + ".SSE").otherwise(code + ".SZSE").alias("vt_symbol"))
    return {"day": day, "zt": pool("zt", day), "zb": pool("zb", day), "dt": pool("dt", day), "prev": pool("prev", day),
            "strong": pool("strong", day), "cons": cons, "cons_day": cons_file.stem,
            "hot": hot, "hot_day": hot_file.stem}


def board_change(ak) -> pl.DataFrame:                                  # noqa: ANN001
    """各板块当天涨跌幅（东财板块异动接口）。失败返回空表"""
    try:
        df = pl.from_pandas(ak.stock_board_change_em())
        return df.select(pl.col("板块名称").alias("board_name"), pl.col("涨跌幅").cast(pl.Float64).alias("chg")).unique("board_name")
    except Exception as e:                                             # noqa: BLE001
        log(f"  板块涨跌幅拿不到：{type(e).__name__} {str(e)[:80]}")
        return pl.DataFrame(schema={"board_name": pl.String, "chg": pl.Float64})


def hot_keywords(ak, hot: pl.DataFrame, n: int) -> pl.DataFrame:       # noqa: ANN001
    """人气前 n 名各自是因为什么题材热：vt_symbol、concept、heat（东财人气榜的「热门概念」）"""
    rows = []
    for code, vt in hot.sort("当前排名").head(n).select("代码", "vt_symbol").iter_rows():
        try:
            df = ak.stock_hot_keyword_em(symbol=str(code))
            newest = df[df["时间"] == df["时间"].max()]
            rows += [(vt, r["概念名称"], float(r["热度"])) for _, r in newest.iterrows()]
        except Exception:                                              # noqa: BLE001, S110
            pass
        time.sleep(0.3)
    return pl.DataFrame(rows, schema={"vt_symbol": pl.String, "concept": pl.String, "heat": pl.Float64}, orient="row")


def theme_table(mkt: dict, chg: pl.DataFrame, mentions_all: dict[str, list[int]], mentions_late: dict[str, list[int]]) -> pl.DataFrame:
    """每个题材一行：成分数、涨停数、炸板数、跌停数、板块涨跌幅、新闻条数（全部 / 收盘后）"""
    cons = mkt["cons"]
    flag = lambda name: pl.col("vt_symbol").is_in(mkt[name]["vt_symbol"].to_list()).sum().alias(f"n_{name}")     # noqa: E731
    t = cons.group_by("board_name").agg(pl.len().alias("size"), flag("zt"), flag("zb"), flag("dt"))
    t = t.join(chg, on="board_name", how="left").with_columns(
        pl.col("board_name").map_elements(lambda b: len(mentions_all.get(b, [])), return_dtype=pl.Int64).alias("news"),
        pl.col("board_name").map_elements(lambda b: len(mentions_late.get(b, [])), return_dtype=pl.Int64).alias("news_late"))
    n_all = cons["vt_symbol"].n_unique()

    def concentration(name: str) -> pl.Expr:
        p = min(max(mkt[name].height / n_all, 1e-6), 0.5)
        return ((pl.col(f"n_{name}") - pl.col("size") * p) / (pl.col("size") * p * (1 - p)).sqrt()).alias(f"z_{name}")

    return t.with_columns(concentration("zt"), concentration("dt")).sort(["z_zt", "board_name"], descending=[True, False])


def leaders(mkt: dict, board: str) -> pl.DataFrame:
    """题材里当天涨停的股票，按 连板数多 -> 首次封板早 -> 封板资金大 排序，第一个是龙头"""
    members = mkt["cons"].filter(pl.col("board_name") == board)["vt_symbol"].to_list()
    return mkt["zt"].filter(pl.col("vt_symbol").is_in(members)).sort(
        ["连板数", "首次封板时间", "封板资金", "vt_symbol"], descending=[True, False, True, False])


# ----------------------------------------------------------------------
# 报告
# ----------------------------------------------------------------------
def hms(s: str) -> str:
    s = str(s).zfill(6)
    return f"{s[:2]}:{s[2:4]}:{s[4:]}"


def yi(x: float) -> str:
    return f"{x / 1e8:.2f} 亿"


def stock_line(r: dict, rank: dict[str, int], why: dict[str, str]) -> str:
    code = r["vt_symbol"].split(".")[0]
    extra = f"，人气第 {rank[r['vt_symbol']]}" if r["vt_symbol"] in rank else ""
    reason = f"，人气题材：{why[r['vt_symbol']]}" if r["vt_symbol"] in why else ""
    return (f"{r['名称']}（{code}）{r['连板数']} 连板，首次封板 {hms(r['首次封板时间'])}，炸板 {r['炸板次数']} 次，"
            f"封板资金 {yi(r['封板资金'])}，成交额 {yi(r['成交额'])}{extra}{reason}")


def notice_line(r: dict) -> str:
    size = ""
    if r.get("amount") is not None and r.get("mv"):
        size = f"（金额约占总市值 {r['amount'] / r['mv']:.0%}）"
    return f"{r['name']}（{r['vt_symbol'][:6]}）{r['day']:%m-%d} [{r['category']}] {r['title'][:70]}{size}"


def notice_sections(mkt: dict, notices: pl.DataFrame) -> list[str]:
    if notices.is_empty():
        return ["## 公告", "", "没有拿到公告。", ""]
    watch = {**{vt: "涨停" for vt in mkt["zt"]["vt_symbol"]}, **{vt: "跌停" for vt in mkt["dt"]["vt_symbol"]}}
    for vt, rk in mkt["hot"].select("vt_symbol", "当前排名").iter_rows():
        watch.setdefault(vt, f"人气第 {rk}")
    out = [f"## 涨停股、跌停股、人气前 100 的公告（{notices['day'].min():%m-%d} 起）", ""]
    mine = notices.filter(pl.col("vt_symbol").is_in(list(watch)))
    for r in mine.sort(["category", "vt_symbol"]).iter_rows(named=True):
        out.append(f"- {watch[r['vt_symbol']]}：{notice_line(r)}")
    if mine.is_empty():
        out.append("没有。")
    out += ["", "## 全市场的重大公告", ""]
    for cat in ("异动 / 监管", "停牌 / 复牌", "重组 / 收购", "合同 / 中标", "业绩"):
        g = notices.filter(pl.col("category") == cat)
        if g.is_empty():
            continue
        if cat == "合同 / 中标":
            g = g.with_columns((pl.col("amount") / pl.col("mv")).alias("ratio")).sort(["ratio", "amount"], descending=True, nulls_last=True)
        out.append(f"**{cat}**（{g.height} 条{'，按金额占市值排' if cat == '合同 / 中标' else ''}）")
        out += [f"- {notice_line(r)}" for r in g.head(12).iter_rows(named=True)]
        out.append("")
    return out


def report(mkt: dict, themes: pl.DataFrame, news: pl.DataFrame, late: pl.DataFrame, mentions_late: dict[str, list[int]],
           stock_news: dict[str, list[int]], kw: pl.DataFrame, notices: pl.DataFrame, now: datetime, top: int) -> str:
    zt, prev = mkt["zt"], mkt["prev"]
    rank = dict(mkt["hot"].select("vt_symbol", "当前排名").iter_rows())
    dt_set = set(mkt["dt"]["vt_symbol"].to_list())
    why = {vt: "、".join(g.sort("heat", descending=True).head(2)["concept"].to_list())
           for (vt,), g in kw.partition_by("vt_symbol", as_dict=True).items()} if kw.height else {}
    out = [f"# 消息面选龙头，{now:%Y-%m-%d %H:%M}", "",
           f"盘面数据是 {mkt['day']} 收盘的；概念成分是 {mkt['cons_day']} 的快照；人气榜是 {mkt['hot_day']} 17:30 的；"
           f"新闻 {news.height} 条（{news['time'].min():%m-%d %H:%M} ~ {news['time'].max():%m-%d %H:%M}），其中收盘后 {late.height} 条；"
           f"分类后的公告 {notices.height} 条。",
           "只看主板 + 创业板、非 ST。这是按固定规则整理的信息，没有回测过，不是买入建议。", ""]

    out += ["## 今天的市场情绪", "",
            f"- 涨停 {zt.height} 只，炸板 {mkt['zb'].height} 只，跌停 {mkt['dt'].height} 只。",
            f"- 最高 {zt['连板数'].max() if zt.height else 0} 连板；2 连板以上 {zt.filter(pl.col('连板数') >= 2).height} 只。"]
    if prev.height:
        out.append(f"- 昨天涨停的 {prev.height} 只今天平均 {prev['涨跌幅'].mean():+.2f}%，上涨的占 {(prev['涨跌幅'] > 0).mean():.0%}。")
    out.append("")

    out += ["## 连板梯队", ""]
    for r in zt.filter(pl.col("连板数") >= 2).sort(["连板数", "首次封板时间"], descending=[True, False]).iter_rows(named=True):
        out.append(f"- {stock_line(r, rank, why)}，{r['所属行业']}")
    out.append("")

    out += ["## 新闻提到最多的题材（收盘后）", "", "| 题材 | 收盘后新闻 | 全部新闻 | 今天涨停 | 今天跌停 | 板块涨跌幅 | 按规则的龙头 |", "|---|---|---|---|---|---|---|"]
    for r in themes.filter(pl.col("news_late") > 0).sort(["news_late", "n_zt"], descending=True).head(top).iter_rows(named=True):
        lead = leaders(mkt, r["board_name"])
        name = f"{lead['名称'][0]}（{lead['连板数'][0]} 板）" if lead.height else "今天没有涨停的"
        chg = "" if r["chg"] is None else f"{r['chg']:+.2f}%"
        out.append(f"| {r['board_name']} | {r['news_late']} | {r['news']} | {r['n_zt']} | {r['n_dt']} | {chg} | {name} |")
    out.append("")

    out += ["## 今天涨停最集中的题材和龙头", ""]
    for r in themes.filter(pl.col("n_zt") >= 2).head(top).iter_rows(named=True):
        chg = "" if r["chg"] is None else f"，板块 {r['chg']:+.2f}%"
        out.append(f"### {r['board_name']}：涨停 {r['n_zt']} 只，炸板 {r['n_zb']} 只，跌停 {r['n_dt']} 只{chg}，"
                   f"新闻 {r['news']} 条（收盘后 {r['news_late']} 条），成分 {r['size']} 只")
        for i, s in enumerate(leaders(mkt, r["board_name"]).iter_rows(named=True)):
            out.append(f"- {'**龙头** ' if i == 0 else ''}{stock_line(s, rank, why)}")
        for i in mentions_late.get(r["board_name"], [])[-3:]:
            out.append(f"  - 新闻 {late['time'][i]:%H:%M} {late['source'][i]}：{(late['title'][i] or late['text'][i])[:60]}")
        out.append("")

    out += ["## 今天跌停最集中的题材", ""]
    for r in themes.filter(pl.col("n_dt") >= 2).sort("z_dt", descending=True).head(5).iter_rows(named=True):
        members = mkt["cons"].filter(pl.col("board_name") == r["board_name"])["vt_symbol"].to_list()
        names = mkt["dt"].filter(pl.col("vt_symbol").is_in(members))["名称"].to_list()
        out.append(f"- {r['board_name']}：成分 {r['size']} 只，跌停 {r['n_dt']} 只（{'、'.join(names)}），涨停 {r['n_zt']} 只")
    out.append("")

    if kw.height:
        agg = kw.filter(~pl.col("concept").map_elements(lambda b: bool(NOT_THEME.search(b)), return_dtype=pl.Boolean)).group_by(
            "concept").agg(pl.col("heat").sum(), pl.len().alias("n")).sort("heat", descending=True).head(15)
        out += [f"## 人气前 {HOT_KEYWORD_STOCKS} 名集中在哪些题材", "",
                "、".join(f"{c}（{n} 只，热度 {h:.0f}）" for c, h, n in agg.iter_rows()), ""]

    zt_set = set(zt["vt_symbol"].to_list())
    out += ["## 人气榜前 20", "", "| 排名 | 股票 | 今天涨跌 | 涨停 / 跌停 | 人气题材 |", "|---|---|---|---|---|"]
    for r in mkt["hot"].sort("当前排名").head(20).iter_rows(named=True):
        out.append(f"| {r['当前排名']} | {r['股票名称']}（{r['代码'][-6:]}） | {r['涨跌幅']:+.2f}% | "
                   f"{'涨停' if r['vt_symbol'] in zt_set else '跌停' if r['vt_symbol'] in dt_set else ''} | {why.get(r['vt_symbol'], '')} |")
    out.append("")

    out += notice_sections(mkt, notices)

    cctv = late.filter(pl.col("source") == "新闻联播")
    if cctv.height:
        out += ["## 新闻联播（收盘后）", ""]
        out += [f"- {r['time']:%m-%d} {r['title']}" for r in cctv.iter_rows(named=True)
                if r["title"] not in ("国内联播快讯", "国际联播快讯")]
        out.append("")

    out += ["## 收盘后提到涨停股、人气股的新闻", ""]
    seen: set[int] = set()
    for name, idx in stock_news.items():
        for i in idx[-2:]:
            if i not in seen:
                seen.add(i)
                out.append(f"- {late['time'][i]:%H:%M} {late['source'][i]}，{name}：{(late['title'][i] or late['text'][i])[:80]}")
    out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--news-only", action="store_true", help="只抓新闻、公告存档，不出报告")
    ap.add_argument("--top", type=int, default=10, help="报告里列多少个题材")
    ap.add_argument("--quiet", action="store_true", help="不把报告全文打到屏幕上（计划任务用，免得日志太长）")
    args = ap.parse_args()
    import akshare as ak

    now = datetime.now()
    fresh = fetch_news(ak)
    save_news(fresh, now)
    log(f"这次抓到新闻 {fresh.height} 条，{fresh['time'].min()} ~ {fresh['time'].max()}")
    if args.news_only:
        notices = fetch_notices(ak, [now.date() - timedelta(days=1), now.date()])
        log(f"公告 {notices.height} 条")
        return

    mkt = load_market()
    close = datetime.strptime(mkt["day"] + " 15:00:00", "%Y%m%d %H:%M:%S")
    news = load_news(close.date() - timedelta(days=2))
    late = news.filter(pl.col("time") >= close)
    days = [close.date() + timedelta(days=k) for k in range((now.date() - close.date()).days + 1)]
    notices = classify_notices(fetch_notices(ak, days)).join(market_cap(), on="vt_symbol", how="left")
    words = {b: keywords(b) for b in mkt["cons"]["board_name"].unique().to_list()}
    mentions_all, mentions_late = count_mentions(news, words), count_mentions(late, words)
    names = pl.concat([mkt["zt"].select("名称"), mkt["hot"].head(HOT_KEYWORD_STOCKS).select(pl.col("股票名称").alias("名称"))])["名称"].unique().to_list()
    stock_news = {n: idx for n, idx in count_mentions(late, {n: [n] for n in names}).items() if idx}
    themes = theme_table(mkt, board_change(ak), mentions_all, mentions_late)
    kw = hot_keywords(ak, mkt["hot"], HOT_KEYWORD_STOCKS)

    text = report(mkt, themes, news, late, mentions_late, stock_news, kw, notices, now, args.top)
    path = OUT / f"report_{now:%Y%m%d_%H%M}.md"
    path.write_text(text, encoding="utf-8")
    (OUT / "latest_report.md").write_text(text, encoding="utf-8")
    themes.write_csv(OUT / f"themes_{now:%Y%m%d_%H%M}.csv")
    if not args.quiet:
        print(text)
    log(f"报告在 {path}")


if __name__ == "__main__":
    main()
