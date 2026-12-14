"""
底仓做 T：5 条规则 + LightGBM 9 种组合，前段挑、后段确认（做法见 ETF_T.md）

运行：
    python etf_t_scan.py               # 结果写到 alpha_lab/etf_intraday/t_*
    python etf_t_scan.py --slip 0.5    # 单边半跳
"""

import argparse
import time
from datetime import date

import numpy as np
import polars as pl

from etf_data import LAB, LOOKBACK, MIN_PRICE, MIN_RANGE, OUT_DIR, daily_table, load_bars
from etf_engine import Costs
from etf_features import HORIZONS, add_labels, features
from etf_model import DEV_START, LgbFit, cost_bp, walk_forward
from etf_rules import Bars
from etf_scan import TEST_START, select, summarize
from etf_t_engine import simulate_t
from etf_t_rules import all_t_rules

MIN_AMOUNT_T: float = 2e8
MAX_TRIPS: int = 2
THRESHOLDS_BP: tuple[float, ...] = (0.0, 5.0, 10.0)

CROSS_BORDER = "港|恒生|H股|中概|QDII|美元|纳斯达克|纳指|标普|日经|东证|德国|法国|沙特|巴西|东南亚|亚太|全球|海外"
BROAD = (
    "沪深300指数|中证500指数|中证1000指数|中证2000指数|中证A500|中证A50指数|中证A100|中证800指数|中证100指数|"
    "上证50指数|上证180指数|上证综合|上证指数|深证成份|深证100|深证300|创业板指数|创业板50|创业板综合|创业板200|"
    "科创50|科创板50|科创100|科创200|科创板综合|科创创业50|双创50|北证50|国证2000|MSCI中国A50"
)


def t1_etfs() -> pl.DataFrame:
    """A 股股票 ETF（T+1）：vt_symbol、name、group（broad 宽基 / sector 行业主题）"""
    fb = pl.read_parquet(LAB / "tushare" / "fund_basic" / "fund_basic.parquet").filter(
        (pl.col("market") == "E") & (pl.col("fund_type") == "股票型")
        & pl.col("ts_code").str.slice(0, 2).is_in(["51", "56", "58", "15"]))
    text = pl.col("name").fill_null("") + "|" + pl.col("benchmark").fill_null("")
    fb = fb.filter(~text.str.contains(CROSS_BORDER))
    group = pl.when(pl.col("benchmark").fill_null("").str.contains(BROAD)).then(pl.lit("broad")).otherwise(pl.lit("sector"))
    vt = pl.col("ts_code").str.replace(r"\.SH$", ".SSE").str.replace(r"\.SZ$", ".SZSE")
    return fb.select(vt.alias("vt_symbol"), "name", group.alias("group")).unique("vt_symbol").sort("vt_symbol")


def t_eligible(daily: pl.DataFrame) -> pl.DataFrame:
    """做 T 的可交易条件（只用前一天及以前）：前 20 天日均成交额 >= 2 亿、振幅中位数 >= 0.6%、前收 >= 1 元"""
    ok = (pl.col("amount20") >= MIN_AMOUNT_T) & (pl.col("range20") >= MIN_RANGE) & (pl.col("pre_close") >= MIN_PRICE)
    return daily.with_columns(ok.fill_null(False).alias("eligible"))


def load_universe(etfs: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """逐只读，至少有一天能做的才留下 5 分钟线（全读进来太占内存）"""
    bars_list, daily_list = [], []
    for vt in etfs["vt_symbol"]:
        try:
            bars = load_bars([vt])
        except ValueError:          # 没有文件
            continue
        daily = t_eligible(daily_table(bars))
        if daily["eligible"].any():
            bars_list.append(bars)
            daily_list.append(daily)
    return pl.concat(bars_list), pl.concat(daily_list)


def per_etf(df: pl.DataFrame):
    """按只切片：(vt_symbol, group, 起始行, 行数)"""
    return df.with_row_index("i").group_by("vt_symbol", maintain_order=True).agg(
        pl.col("group").first(), pl.col("i").first().alias("a"), pl.len().alias("n")).iter_rows()


def run_one(part: pl.DataFrame, long, short, costs: Costs, max_hold: int = 0) -> list[tuple]:
    b = Bars.from_frame(part)
    dates = part["date"].unique().sort().to_list()
    res = simulate_t(b, long, short, part["eligible"].fill_null(False).to_numpy(),
                     part["up_limit"].fill_null(np.inf).to_numpy(), part["down_limit"].fill_null(0.0).to_numpy(),
                     costs, max_hold=max_hold, max_trips=MAX_TRIPS)
    return [(dates[t.day - 1], t.side, t.entry_minute, t.exit_minute, t.gross, t.net, t.forced, t.stuck) for t in res.trades]


def run_rules(df: pl.DataFrame, costs: Costs) -> list[tuple]:
    rows = []
    rules = all_t_rules()
    for vt, group, a, n in per_etf(df):
        part = df.slice(a, n)
        b = Bars.from_frame(part)
        for r_idx, rule in enumerate(rules):
            long, short = rule.fn(b)
            for t in run_one(part, long, short, costs):
                rows.append((r_idx, rule.family, rule.name, vt, group, *t))
    return rows


def run_model(df: pl.DataFrame, preds: dict[str, np.ndarray], costs: Costs, first_id: int) -> list[tuple]:
    rows = []
    cost = cost_bp(df["close"].to_numpy(), costs)
    k = first_id
    for name, hold in HORIZONS.items():
        for theta in THRESHOLDS_BP:
            p = preds[name]
            go_long = np.nan_to_num(p - cost, nan=-np.inf) >= theta
            go_short = np.nan_to_num(-p - cost, nan=-np.inf) >= theta
            label = f"模型 持有{'到 14:55' if hold == 0 else f' {hold} 根'}，门槛 {theta:g}bp"
            for vt, group, a, n in per_etf(df):
                part = df.slice(a, n)
                if not (go_long[a:a + n].any() or go_short[a:a + n].any()):
                    continue
                none = np.zeros(n, dtype=bool)
                long = (go_long[a:a + n], none, np.full(n, np.nan))
                short = (go_short[a:a + n], none, np.full(n, np.nan))
                for t in run_one(part, long, short, costs, max_hold=hold):
                    rows.append((k, "model", label, vt, group, *t))
            k += 1
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slip", type=float, default=1.0, help="单边滑点（跳）")
    args = ap.parse_args()
    costs = Costs(slip_ticks=args.slip)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    etfs = t1_etfs()
    bars, daily = load_universe(etfs)
    df = add_labels(features(bars, daily, etfs, xs_eligible_only=True))
    del bars
    elig = daily.filter(pl.col("eligible"))
    print(f"A 股股票 ETF {etfs.height} 只，至少一天能做的 {df['vt_symbol'].n_unique()} 只"
          f"（宽基 {df.filter(pl.col('group') == 'broad')['vt_symbol'].n_unique()}），"
          f"平均每天能做 {elig.height / elig['date'].n_unique():.0f} 只；{df['date'].min()} ~ {df['date'].max()}；"
          f"前 {LOOKBACK} 天只用来算条件；用时 {(time.time() - t0) / 60:.1f} 分钟")
    print("能做的 ETF 每天前收价中位数", elig["pre_close"].median(), "，一跳中位数",
          f"{(0.001 / elig['pre_close']).median() * 1e4:.1f}bp")

    rows = run_rules(df, costs)
    print(f"规则跑完，用时 {(time.time() - t0) / 60:.1f} 分钟")
    preds = {}
    for name in HORIZONS:
        preds[name] = walk_forward(df, f"lab_{name}", LgbFit())
    rows += run_model(df, preds, costs, first_id=len(all_t_rules()))

    trades = pl.DataFrame(rows, schema=["rule", "family", "name", "vt_symbol", "group", "date", "side", "entry_minute",
                                        "exit_minute", "gross", "net", "forced", "stuck"], orient="row")
    trades = trades.with_columns(
        pl.when(pl.col("date") < TEST_START).then(pl.lit("train")).otherwise(pl.lit("test")).alias("split"))
    # 规则从能做的第一天起算；模型只有 DEV_START 以后有预测
    trades = trades.filter((pl.col("family") != "model") | (pl.col("date") >= DEV_START))
    tag = f"slip{args.slip:g}"
    trades.write_parquet(OUT_DIR / f"t_trades_{tag}.parquet")
    result = select(summarize(trades, ["rule", "family", "name"]))
    result.write_csv(OUT_DIR / f"t_scan_{tag}.csv")
    by_side = summarize(trades, ["rule", "family", "name", "side"])
    by_group = summarize(trades, ["rule", "family", "name", "group"])
    by_side.write_csv(OUT_DIR / f"t_scan_by_side_{tag}.csv")
    by_group.write_csv(OUT_DIR / f"t_scan_by_group_{tag}.csv")

    cols = ["rule", "name", "trades", "daily_bp", "gross_bp", "t", "month_pos", "train_ok", "picked",
            "trades_test", "daily_bp_test", "gross_bp_test", "t_test", "test_ok"]
    short = ["rule", "split", "trades", "daily_bp", "gross_bp", "t"]
    with pl.Config(tbl_rows=80, tbl_cols=20, fmt_str_lengths=30, tbl_width_chars=260, float_precision=2):
        print(result.select(cols))
        print(by_side.select(*short[:1], "side", *short[1:]))
        print(by_group.select(*short[:1], "group", *short[1:]))
    stuck = trades["stuck"].sum()
    print(f"共 {trades.height:,} 笔，收盘没了结的 {stuck} 笔；用时 {(time.time() - t0) / 60:.1f} 分钟，结果在 {OUT_DIR}")


if __name__ == "__main__":
    main()
