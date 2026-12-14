"""
跑全部日内规则，前段挑、后段确认

挑选办法（跑之前定好，见 ETF_INTRADAY.md）：
- 前段 TRAIN（2025-11-11 ~ 2026-06-30）、后段 TEST（2026-07-01 ~ 数据最后一天）
- 每天把当天平仓的所有交易的净收益取平均，得到日收益序列；t 值按这个序列算（同一天各只 ETF 的交易高度相关，不能当独立样本）
- 前段合格：日均净收益 > 0、t >= 2、交易 >= 200 笔、至少 2/3 的月份为正
- 每个规则族取前段 t 最高的一条合格规则，后段日均净收益 > 0 且 t >= 1 才算确认

运行：
    python etf_scan.py                 # 结果写到 alpha_lab/etf_intraday/
    python etf_scan.py --slip 0.5      # 换滑点（跳）看敏感性，不改挑选口径
"""

import argparse
import time
from datetime import date

import numpy as np
import polars as pl

from etf_data import OUT_DIR, daily_table, load_bars, t0_etfs
from etf_engine import Costs, simulate
from etf_rules import Bars, all_rules

TEST_START: date = date(2026, 7, 1)
MIN_T: float = 2.0
MIN_TRADES: int = 200
MIN_MONTH_SHARE: float = 2 / 3
CONFIRM_T: float = 1.0


def run(costs: Costs) -> pl.DataFrame:
    etfs = t0_etfs()
    bars = load_bars(etfs["vt_symbol"].to_list())
    daily = daily_table(bars)
    use = daily.filter(pl.col("eligible"))["vt_symbol"].unique().to_list()
    print(f"T+0 ETF {etfs.height} 只，有 5 分钟线 {bars['vt_symbol'].n_unique()} 只，至少一天能做的 {len(use)} 只；"
          f"{bars['date'].min()} ~ {bars['date'].max()}")
    rules = all_rules()
    rows: list[tuple] = []
    group = dict(etfs.select("vt_symbol", "group").iter_rows())
    for k, vt in enumerate(sorted(use)):
        df = bars.filter(pl.col("vt_symbol") == vt).join(
            daily.select("vt_symbol", "date", "eligible", "up_limit", "down_limit"), on=["vt_symbol", "date"], how="left")
        b = Bars.from_frame(df)
        dates = df["date"].unique().sort().to_list()
        eligible = df["eligible"].fill_null(False).to_numpy()
        up = df["up_limit"].fill_null(np.inf).to_numpy()
        down = df["down_limit"].fill_null(0.0).to_numpy()
        for r_idx, rule in enumerate(rules):
            res = simulate(b, rule.fn(b), eligible, up, down, costs)
            for t in res.trades:
                rows.append((r_idx, vt, group[vt], dates[t.day - 1], t.entry_minute, t.exit_minute, t.gross, t.net, t.forced, t.stuck))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(use)}")
    trades = pl.DataFrame(rows, schema=["rule", "vt_symbol", "group", "date", "entry_minute", "exit_minute",
                                        "gross", "net", "forced", "stuck"], orient="row")
    names = pl.DataFrame({"rule": list(range(len(rules))), "family": [r.family for r in rules], "name": [r.name for r in rules]})
    return trades.join(names, on="rule").with_columns(
        pl.when(pl.col("date") < TEST_START).then(pl.lit("train")).otherwise(pl.lit("test")).alias("split"))


def summarize(trades: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """按 by + split 汇总；日收益 = 当天各笔净收益的平均"""
    daily = trades.group_by([*by, "split", "date"]).agg(pl.col("net").mean().alias("d_net"), pl.col("gross").mean().alias("d_gross"))
    monthly = daily.group_by([*by, "split", pl.col("date").dt.truncate("1mo").alias("m")]).agg(pl.col("d_net").mean().alias("m_net"))
    months = monthly.group_by([*by, "split"]).agg((pl.col("m_net") > 0).mean().alias("month_pos"))
    stat = daily.group_by([*by, "split"]).agg(
        pl.len().alias("days"),
        (pl.col("d_net").mean() * 1e4).alias("daily_bp"),
        (pl.col("d_gross").mean() * 1e4).alias("gross_bp"),
        (pl.col("d_net").mean() / pl.col("d_net").std() * pl.len().sqrt()).alias("t"),
    )
    per_trade = trades.group_by([*by, "split"]).agg(
        pl.len().alias("trades"), (pl.col("net").mean() * 1e4).alias("trade_bp"), (pl.col("net") > 0).mean().alias("win"),
        pl.col("forced").mean().alias("forced_share"),
    )
    return per_trade.join(stat, on=[*by, "split"]).join(months, on=[*by, "split"]).sort([*by, "split"])


def select(summary: pl.DataFrame) -> pl.DataFrame:
    wide = summary.filter(pl.col("split") == "train").join(
        summary.filter(pl.col("split") == "test").drop("split"), on=["rule", "family", "name"], how="left", suffix="_test")
    ok = (pl.col("daily_bp") > 0) & (pl.col("t") >= MIN_T) & (pl.col("trades") >= MIN_TRADES) & (pl.col("month_pos") >= MIN_MONTH_SHARE)
    wide = wide.with_columns(ok.alias("train_ok"))
    picked = wide.filter(pl.col("train_ok") & (pl.col("family") != "baseline")).sort("t", descending=True).unique("family", keep="first")
    return wide.with_columns(
        pl.col("rule").is_in(picked["rule"].implode()).alias("picked"),
        ((pl.col("daily_bp_test") > 0) & (pl.col("t_test") >= CONFIRM_T)).alias("test_ok"),
    ).sort("rule")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slip", type=float, default=1.0, help="单边滑点（跳）")
    ap.add_argument("--commission", type=float, default=0.0001)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    trades = run(Costs(slip_ticks=args.slip, commission=args.commission))
    tag = f"slip{args.slip:g}"
    trades.write_parquet(OUT_DIR / f"trades_{tag}.parquet")
    summary = summarize(trades, ["rule", "family", "name"])
    result = select(summary)
    result.write_csv(OUT_DIR / f"scan_{tag}.csv")
    summarize(trades, ["rule", "family", "name", "group"]).write_csv(OUT_DIR / f"scan_by_group_{tag}.csv")
    cols = ["rule", "name", "trades", "daily_bp", "gross_bp", "t", "month_pos", "train_ok", "picked",
            "trades_test", "daily_bp_test", "gross_bp_test", "t_test", "test_ok"]
    with pl.Config(tbl_rows=60, tbl_cols=20, fmt_str_lengths=36, tbl_width_chars=260, float_precision=2):
        print(result.select(cols))
    print(f"用时 {(time.time() - t0) / 60:.1f} 分钟，结果在 {OUT_DIR}")


if __name__ == "__main__":
    main()
