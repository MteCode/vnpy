"""
尾盘买、次日卖：扫描候选规则，前半段选、后半段确认

选法（跑之前定好）
------------------
- 候选：14 个 14:50 能算出的特征 × 两个方向 × 5 个卖出时刻（次日 09:30 集合竞价、09:35、10:00、10:30、14:50），共 140 组
- 每组每天买名次最前的 10 只，扣掉 0.302% 的来回成本
- 只看前半段：要求日均净收益 > 0、至少 2/3 的月份为正，在满足条件的组里选 t 值最高的一组
- 后半段只用来确认选中的这一组，不再换规则。候选太多，前半段第一名有运气成分，后半段才算数

样本只有约 12 个月，只覆盖一种行情。
"""

import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from overnight_backtest import COST_ROUND_TRIP, Settings, eligible, simulate, stats    # noqa: E402
from overnight_panel import EXIT_BARS, FEATURES, OUT                                   # noqa: E402

MIN_STOCKS: int = 2000          # 符合条件的股票少于这么多的日子不用（分钟线开头几周只有少数股票）
TOP_N: int = 10


def add_forward(panel: pl.DataFrame) -> pl.DataFrame:
    """每行加上下一个交易日的卖出价（已按复权因子折算）；下一个交易日停牌的为空"""
    days = panel.select("date").unique().sort("date").with_columns(pl.col("date").shift(-1).alias("next_date"))
    nxt = panel.select(pl.col("vt_symbol"), pl.col("date").alias("next_date"), pl.col("adj_factor").alias("adj_n"), *[pl.col(x).alias(x + "_n") for x in EXIT_BARS])
    out = panel.join(days, on="date", how="left").join(nxt, on=["vt_symbol", "next_date"], how="left")
    return out.with_columns(*[(pl.col(x + "_n") * pl.col("adj_n") / pl.col("adj_factor") / pl.col("entry_px") - 1).alias("g_" + x) for x in EXIT_BARS])


def period_stats(daily: pl.DataFrame, value: str) -> dict[str, float]:
    s = daily[value]
    months = daily.group_by(pl.col("date").dt.strftime("%Y-%m")).agg(pl.col(value).sum())
    std = float(s.std() or 0.0)
    return {"days": daily.height, "bp": float(s.mean()) * 1e4, "t": float(s.mean()) / std * daily.height ** 0.5 if std else 0.0,
            "pos_months": int((months[value] > 0).sum()), "months": months.height}


def scan(elig: pl.DataFrame, first: set, second: set) -> pl.DataFrame:
    rows: list[dict] = []
    for feat in FEATURES:
        base = elig.drop_nulls(feat)
        for sign, side in ((1, "高"), (-1, "低")):
            top = base.with_columns((pl.col(feat) * sign).rank("ordinal", descending=True).over("date").alias("rk")).filter(pl.col("rk") <= TOP_N)
            for x in EXIT_BARS:
                daily = top.drop_nulls("g_" + x).group_by("date").agg(pl.col("g_" + x).mean().alias("gross"), pl.len().alias("n")).sort("date")
                daily = daily.with_columns((pl.col("gross") - COST_ROUND_TRIP).alias("net"))
                a = period_stats(daily.filter(pl.col("date").is_in(first)), "net")
                b = period_stats(daily.filter(pl.col("date").is_in(second)), "net")
                rows.append({"feature": feat, "side": side, "exit": x, "bp1": a["bp"], "t1": a["t"], "pos1": a["pos_months"], "months1": a["months"],
                             "bp2": b["bp"], "t2": b["t"], "pos2": b["pos_months"], "months2": b["months"]})
    return pl.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    panel = pl.read_parquet(OUT / "panel.parquet")
    forward = add_forward(panel)
    feasible = eligible(forward).filter(pl.col("entry_px").is_not_null() & (pl.col("entry_px") < pl.col("up_limit") - 1e-6))

    counts = feasible.group_by("date").len().filter(pl.col("len") >= MIN_STOCKS).sort("date")
    days: list = counts["date"].to_list()
    half: int = len(days) // 2
    first, second = set(days[:half]), set(days[half:])
    print(f"可用 {len(days)} 天：{days[0]} ~ {days[-1]}，每天符合条件 {counts['len'].min()} ~ {counts['len'].max()} 只")
    print(f"前半段 {days[0]} ~ {days[half - 1]}（{half} 天），后半段 {days[half]} ~ {days[-1]}（{len(days) - half} 天）")
    use = feasible.filter(pl.col("date").is_in(days))

    print(f"\n基线：所有符合条件的股票等权（来回成本 {COST_ROUND_TRIP:.3%}），日均收益，单位万分之一")
    for x in EXIT_BARS:
        d = use.drop_nulls("g_" + x).group_by("date").agg(pl.col("g_" + x).mean().alias("gross")).sort("date").with_columns((pl.col("gross") - COST_ROUND_TRIP).alias("net"))
        a, b = d.filter(pl.col("date").is_in(first)), d.filter(pl.col("date").is_in(second))
        print(f"  {x}  前半段 毛 {a['gross'].mean() * 1e4:6.1f} 净 {a['net'].mean() * 1e4:6.1f}   后半段 毛 {b['gross'].mean() * 1e4:6.1f} 净 {b['net'].mean() * 1e4:6.1f}")

    table = scan(use, first, second)
    table.write_csv(OUT / "scan.csv")
    qualified = table.filter((pl.col("bp1") > 0) & (pl.col("pos1") * 3 >= pl.col("months1") * 2)).sort("t1", descending=True)
    print(f"\n140 组里前半段合格 {qualified.height} 组。按前半段 t 值排的前 10（后半段列仅供对照，选择时不看）：")
    for r in qualified.head(10).iter_rows(named=True):
        print(f"  {r['feature']:13s}{r['side']}  {r['exit']}  前半段 {r['bp1']:7.1f}bp t={r['t1']:5.2f} 正月 {r['pos1']}/{r['months1']}   后半段 {r['bp2']:7.1f}bp t={r['t2']:5.2f} 正月 {r['pos2']}/{r['months2']}")
    print(f"\n全部 140 组后半段净收益为正的：{table.filter(pl.col('bp2') > 0).height} 组")
    if qualified.is_empty():
        print("前半段没有合格的规则：扣完成本都不赚钱，到此为止")
        return

    best = qualified.row(0, named=True)
    print(f"\n选中：{best['feature']} 取{best['side']}，次日 {best['exit']} 卖出")
    sign = 1 if best["side"] == "高" else -1
    ranked = use.drop_nulls(best["feature"]).with_columns((pl.col(best["feature"]) * sign).rank("ordinal", descending=True).over("date").alias("rank")).filter(pl.col("rank") <= TOP_N * 3).select("date", "vt_symbol", "rank")
    window = panel.filter(pl.col("date").is_in(days))

    report: dict = {"choice": best, "first_end": str(days[half - 1])}
    for slip in (0.0, 0.0005, 0.001, 0.002):
        res = simulate(window, ranked, best["exit"], Settings(slippage=slip))
        eq = res.equity
        cut = eq.filter(pl.col("date").is_in(first)).height
        s1 = stats(eq[:cut], 200_000.0)
        s2 = stats(eq[cut:], float(eq["equity"][cut - 1]))
        print(f"  单边滑点 {slip:.2%}  前半段 总收益 {s1['total']:7.1%} 回撤 {s1['max_dd']:7.1%} 夏普 {s1['sharpe']:5.2f}   "
              f"后半段 总收益 {s2['total']:7.1%} 回撤 {s2['max_dd']:7.1%} 夏普 {s2['sharpe']:5.2f}   成交 {len(res.trades)} 笔  {res.rejects}")
        report[f"slip_{slip}"] = {"first": s1, "second": s2, "trades": len(res.trades), "rejects": res.rejects}
        if slip == 0.001:
            eq.write_parquet(OUT / "equity_chosen.parquet")
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
