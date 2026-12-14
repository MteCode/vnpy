"""
第二轮：LightGBM 预测日内收益，预测值减成本超过门槛才买

做法在跑之前写进了 ETF_INTRADAY.md「第二轮」，这里照做：
- 按月滚动：预测某个月只用这个月 1 号以前的数据训练，每月重训
- 前段 2026-02 ~ 2026-06 在 H × 门槛 共 12 种组合里挑，后段 2026-07 ~ 2026-10 只用来确认
- 合格标准与第一轮相同（etf_scan.py）

运行：
    python etf_model.py            # 结果写到 alpha_lab/etf_intraday/model_*
"""

import argparse
import time
from datetime import date

import lightgbm as lgb
import numpy as np
import polars as pl

from etf_data import OUT_DIR, TICK, daily_table, load_bars, t0_etfs
from etf_engine import LAST_SIGNAL, Costs, simulate
from etf_features import FEATURES, HORIZONS, add_labels, features
from etf_rules import Bars
from etf_scan import CONFIRM_T, MIN_MONTH_SHARE, MIN_T, MIN_TRADES, summarize

DEV_START: date = date(2026, 2, 1)
TEST_START: date = date(2026, 7, 1)
THRESHOLDS_BP: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0)
CLIP_Q: float = 0.005
PARAMS: dict = dict(
    n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=1000,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=-1, verbose=-1, random_state=0,
)


class LgbFit:
    """训练一个模型，返回预测函数（单位 bp）；留着最后一个模型看特征重要性"""

    def __init__(self) -> None:
        self.last: lgb.LGBMRegressor | None = None

    def __call__(self, x: np.ndarray, y: np.ndarray):
        lo, hi = np.quantile(y, [CLIP_Q, 1 - CLIP_Q])
        model = lgb.LGBMRegressor(**PARAMS)
        model.fit(x, np.clip(y, lo, hi) * 1e4)
        self.last = model
        return model.predict


def next_month(d: date) -> date:
    return date(d.year + d.month // 12, d.month % 12 + 1, 1)


def windows(dates: np.ndarray, first: date = DEV_START) -> list[tuple[date, np.ndarray, np.ndarray]]:
    """每个预测月：(月初, 训练行 = 月初以前, 预测行 = 这个月)。dates 是 numpy datetime64[D]"""
    out = []
    m = first
    last = dates.max().astype("datetime64[D]").item()
    while m <= last:
        nxt = next_month(m)
        train = dates < np.datetime64(m)
        test = (dates >= np.datetime64(m)) & (dates < np.datetime64(nxt))
        if test.any():
            out.append((m, train, test))
        m = nxt
    return out


def walk_forward(df: pl.DataFrame, label: str, fit) -> np.ndarray:
    """逐月训练、预测；只用能做的日子、14:40 以前、有标签的行训练。没有预测的行为 nan"""
    x = df.select(FEATURES).cast(pl.Float32).to_numpy()
    y = df[label].to_numpy()
    trainable = (df["eligible"].fill_null(False) & (df["minute"] <= LAST_SIGNAL) & df[label].is_not_null()).to_numpy()
    pred = np.full(df.height, np.nan)
    for m, train, test in windows(df["date"].to_numpy()):
        tr = train & trainable
        pred[test] = fit(x[tr], y[tr])(x[test])
        print(f"  {label} {m:%Y-%m}：训练 {tr.sum():,} 行，预测 {test.sum():,} 行")
    return pred


def cost_bp(close: np.ndarray, costs: Costs) -> np.ndarray:
    """来回成本（bp）：买卖各 slip_ticks 跳 + 双边佣金；开仓前就知道"""
    return (2 * costs.slip_ticks * TICK / close + 2 * costs.commission) * 1e4


def trade(df: pl.DataFrame, pred: np.ndarray, hold: int, theta: float, costs: Costs) -> list[tuple]:
    """预测值 - 成本 >= theta 时买，持有 hold 根（0 表示拿到 14:55）"""
    edge = pred - cost_bp(df["close"].to_numpy(), costs)
    signal = np.nan_to_num(edge, nan=-np.inf) >= theta
    rows: list[tuple] = []
    bounds = df.with_row_index("i").group_by("vt_symbol", maintain_order=True).agg(
        pl.col("i").first().alias("a"), pl.len().alias("n"), pl.col("group").first())
    for vt, a, n, group in bounds.iter_rows():
        part = df.slice(a, n)
        if not signal[a:a + n].any():
            continue
        b = Bars.from_frame(part)
        dates = part["date"].unique().sort().to_list()
        sig = (signal[a:a + n], np.zeros(n, dtype=bool), np.full(n, np.nan))
        res = simulate(b, sig, part["eligible"].fill_null(False).to_numpy(), part["up_limit"].fill_null(np.inf).to_numpy(),
                       part["down_limit"].fill_null(0.0).to_numpy(), costs, max_hold=hold)
        for t in res.trades:
            rows.append((vt, group, dates[t.day - 1], t.entry_minute, t.exit_minute, t.gross, t.net, t.forced, t.stuck))
    return rows


def choose(summary: pl.DataFrame) -> pl.DataFrame:
    key = ["horizon", "theta"]
    wide = summary.filter(pl.col("split") == "train").join(
        summary.filter(pl.col("split") == "test").drop("split"), on=key, how="left", suffix="_test")
    ok = (pl.col("daily_bp") > 0) & (pl.col("t") >= MIN_T) & (pl.col("trades") >= MIN_TRADES) & (pl.col("month_pos") >= MIN_MONTH_SHARE)
    wide = wide.with_columns(ok.alias("train_ok"))
    best = wide.filter(pl.col("train_ok")).sort("t", descending=True).head(1)
    picked = pl.lit(False)
    if best.height:
        picked = (pl.col("horizon") == best["horizon"][0]) & (pl.col("theta") == best["theta"][0])
    return wide.with_columns(
        picked.alias("picked"),
        ((pl.col("daily_bp_test") > 0) & (pl.col("t_test") >= CONFIRM_T)).alias("test_ok"),
    ).sort(key)


def split_expr() -> pl.Expr:
    return pl.when(pl.col("date") < TEST_START).then(pl.lit("train")).otherwise(pl.lit("test")).alias("split")


def diagnostics(df: pl.DataFrame, costs: Costs) -> tuple[pl.DataFrame, pl.DataFrame]:
    """每天预测和实际收益的秩相关（IC）；按预测值分 10 档的实际收益和成本。只看能做、14:40 以前的行"""
    base = df.filter(pl.col("eligible").fill_null(False) & (pl.col("minute") <= LAST_SIGNAL) & (pl.col("date") >= DEV_START))
    base = base.with_columns(split_expr(), pl.Series("cost", cost_bp(base["close"].to_numpy(), costs)))
    ics, decs = [], []
    for name in HORIZONS:
        p, lab = f"pred_{name}", f"lab_{name}"
        sub = base.filter(pl.col(p).is_not_nan() & pl.col(lab).is_not_null())
        ic = sub.group_by("split", "date").agg(pl.corr(p, lab, method="spearman").alias("ic")).group_by("split").agg(
            pl.lit(name).alias("horizon"), pl.len().alias("days"), pl.col("ic").mean().alias("ic_mean"),
            (pl.col("ic").mean() / pl.col("ic").std() * pl.len().sqrt()).alias("ic_t"))
        ics.append(ic)
        dec = sub.with_columns(pl.col(p).qcut(10, labels=[str(k) for k in range(1, 11)]).over("split").alias("decile"))
        decs.append(dec.group_by("split", "decile").agg(
            pl.lit(name).alias("horizon"), pl.len().alias("rows"), pl.col(p).mean().alias("pred_bp"),
            (pl.col(lab).mean() * 1e4).alias("gross_bp"), pl.col("cost").mean().alias("cost_bp"),
            (pl.col(lab) * 1e4 - pl.col("cost")).mean().alias("net_bp")))
    return pl.concat(ics).sort("horizon", "split"), pl.concat(decs).sort("horizon", "split", "decile")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slip", type=float, default=1.0, help="单边滑点（跳）")
    args = ap.parse_args()
    costs = Costs(slip_ticks=args.slip)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    etfs = t0_etfs()
    bars = load_bars(etfs["vt_symbol"].to_list())
    daily = daily_table(bars)
    use = daily.filter(pl.col("eligible"))["vt_symbol"].unique()
    df = add_labels(features(bars, daily, etfs).filter(pl.col("vt_symbol").is_in(use.implode())))
    del bars
    print(f"{df['vt_symbol'].n_unique()} 只，{df.height:,} 行，{df['date'].min()} ~ {df['date'].max()}，"
          f"特征 {len(FEATURES)} 个，用时 {(time.time() - t0) / 60:.1f} 分钟")

    importance = []
    for name in HORIZONS:
        fit = LgbFit()
        df = df.with_columns(pl.Series(f"pred_{name}", walk_forward(df, f"lab_{name}", fit)))
        gain = fit.last.booster_.feature_importance("gain")
        importance.append(pl.DataFrame({"horizon": name, "feature": FEATURES, "gain_share": gain / gain.sum()}))

    rows = []
    for name, hold in HORIZONS.items():
        for theta in THRESHOLDS_BP:
            for r in trade(df, df[f"pred_{name}"].to_numpy(), hold, theta, costs):
                rows.append((name, theta, *r))
    trades = pl.DataFrame(rows, schema=["horizon", "theta", "vt_symbol", "group", "date", "entry_minute", "exit_minute",
                                        "gross", "net", "forced", "stuck"], orient="row").with_columns(split_expr())
    tag = f"slip{args.slip:g}"
    trades.write_parquet(OUT_DIR / f"model_trades_{tag}.parquet")
    result = choose(summarize(trades, ["horizon", "theta"]))
    result.write_csv(OUT_DIR / f"model_scan_{tag}.csv")
    summarize(trades, ["horizon", "theta", "group"]).write_csv(OUT_DIR / f"model_scan_by_group_{tag}.csv")
    ic, dec = diagnostics(df, costs)
    ic.write_csv(OUT_DIR / f"model_ic_{tag}.csv")
    dec.write_csv(OUT_DIR / f"model_deciles_{tag}.csv")
    imp = pl.concat(importance)
    imp.write_csv(OUT_DIR / "model_importance.csv")
    df.select("vt_symbol", "datetime", "date", "eligible", "close", *[f"lab_{n}" for n in HORIZONS],
              *[f"pred_{n}" for n in HORIZONS]).write_parquet(OUT_DIR / "model_preds.parquet")

    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=260, float_precision=2):
        print(ic)
        print(dec.select("horizon", "split", "decile", "rows", "pred_bp", "gross_bp", "cost_bp", "net_bp"))
        print(imp.sort("gain_share", descending=True).group_by("horizon", maintain_order=True).head(8))
        print(result.select("horizon", "theta", "trades", "daily_bp", "gross_bp", "t", "month_pos", "train_ok", "picked",
                            "trades_test", "daily_bp_test", "gross_bp_test", "t_test", "test_ok"))
    print(f"用时 {(time.time() - t0) / 60:.1f} 分钟，结果在 {OUT_DIR}")


if __name__ == "__main__":
    main()
