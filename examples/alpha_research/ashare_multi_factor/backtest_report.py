"""
详细回测报告：一次回测生成 Excel（多工作表）+ HTML（图表）

vnpy 自带的统计只有一组汇总数字。这里从回测引擎的逐日结果、成交记录和策略日志里
还原出完整明细：

    概览        参数、收益（含复利年化）、风险、交易统计、风控触发次数
    每日        净值、日收益、累计收益、回撤、基准、超额、持仓数、仓位、现金、成交、手续费
    每月        年 × 月收益矩阵（策略 / 基准 / 超额）
    每年        收益、基准、超额、年内最大回撤、夏普、成交笔数、逐笔胜率
    回撤        最深的 10 次回撤：峰值、谷底、恢复日期、幅度、天数
    成交明细    每一笔成交，含估算手续费与卖出原因（调仓 / 止损 / 止盈 / 组合清仓）
    逐笔盈亏    先进先出配对的每一次买卖：持有天数、盈亏、收益率、卖出原因
    每日持仓    每天收盘的持仓明细：数量、收盘价、市值、权重
    个股贡献    每只股票累计盈亏、交易次数、胜率（含期末未平仓的浮动盈亏）
    卖出原因    各卖出原因的次数、胜率、平均收益
    风控日志    策略写的全部日志（止损、止盈、清仓等）

两个口径要注意：
- vnpy 报告的"年化收益"是 总收益率 ÷ 年数（单利）。这里另给复利年化（CAGR），
  区间越长、赚得越多，两者差得越大
- 逐笔盈亏的手续费按回测引擎的费率估算，与引擎逐日扣的手续费口径一致

用法（在代码里）：
    from backtest_report import build_report
    paths = build_report(engine, lab, out_dir, title="walkforward", params={...})
"""

from collections import defaultdict, deque
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from vnpy.trader.constant import Direction

TRADING_DAYS: int = 242
REASON_KEYS: list[tuple[str, str]] = [("触发移动止盈", "移动止盈"), ("触发止盈", "止盈"), ("触发止损", "止损")]


# ----------------------------------------------------------------------
# 基础序列
# ----------------------------------------------------------------------
def daily_frame(engine, capital: float) -> pl.DataFrame:
    """逐日净值与持仓概况"""
    df: pl.DataFrame = engine.daily_df.select(["date", "net_pnl", "commission", "turnover", "trade_count"])
    df = df.with_columns((capital + pl.col("net_pnl").cum_sum()).alias("balance"))
    df = df.with_columns(
        (pl.col("balance") / pl.col("balance").shift(1).fill_null(capital) - 1).alias("ret"),
        (pl.col("balance") / capital - 1).alias("cum_ret"),
    ).with_columns((pl.col("balance") / pl.col("balance").cum_max() - 1).alias("drawdown"))

    # 每日收盘持仓市值、持仓数
    pos_value: dict[date, float] = {}
    pos_count: dict[date, int] = {}
    for d, dr in engine.daily_results.items():
        v: float = 0.0
        n: int = 0
        for sym, pos in dr.end_poses.items():
            if pos:
                v += pos * dr.close_prices.get(sym, 0) * engine.sizes.get(sym, 1)
                n += 1
        pos_value[d], pos_count[d] = v, n

    df = df.with_columns(
        pl.col("date").replace_strict(pos_value, default=0.0).alias("position_value"),
        pl.col("date").replace_strict(pos_count, default=0).cast(pl.Int64).alias("positions"),
    ).with_columns(
        (pl.col("balance") - pl.col("position_value")).alias("cash"),
        (pl.col("position_value") / pl.col("balance")).alias("exposure"),
    )
    return df


def attach_benchmark(df: pl.DataFrame, lab, symbol: str) -> pl.DataFrame:
    path: Path = lab.daily_path / f"{symbol}.parquet"
    if not path.exists():
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias("bench_ret"),
                               pl.lit(None, dtype=pl.Float64).alias("bench_cum"))
    b: pl.DataFrame = pl.read_parquet(path, columns=["datetime", "close"]).select(
        pl.col("datetime").dt.date().alias("date"), pl.col("close").alias("bench_close"))
    df = df.join(b, on="date", how="left").with_columns(pl.col("bench_close").forward_fill())
    first: float = float(df["bench_close"].drop_nulls()[0]) if df["bench_close"].drop_nulls().len() else np.nan
    return df.with_columns(
        (pl.col("bench_close") / pl.col("bench_close").shift(1) - 1).fill_null(0).alias("bench_ret"),
        (pl.col("bench_close") / first - 1).alias("bench_cum"),
    ).with_columns(((1 + pl.col("cum_ret")) / (1 + pl.col("bench_cum")) - 1).alias("excess_cum"))


# ----------------------------------------------------------------------
# 成交、卖出原因、逐笔盈亏
# ----------------------------------------------------------------------
def parse_logs(engine) -> list[tuple[date, str, str]]:
    """策略日志 -> [(决定日期, 代码或'*', 原因)]；'*' 表示组合清仓，作用于当时全部持仓"""
    events: list[tuple[date, str, str]] = []
    for line in engine.logs:
        stamp, _, msg = line.partition("  ")
        try:
            d: date = datetime.fromisoformat(stamp.strip()).date()
        except ValueError:
            continue
        if "组合风控触发清仓" in msg:
            events.append((d, "*", "组合清仓"))
            continue
        for key, reason in REASON_KEYS:
            if msg.startswith(key):
                sym: str = msg[len(key):].strip().split(" ")[0]
                events.append((d, sym, reason))
                break
    return events


def name_at(names: "Names | dict", vt_symbol: str, d: date) -> str:
    return names.at(vt_symbol, d) if isinstance(names, Names) else names.get(vt_symbol, "")


def trades_frame(engine, names: "Names | dict") -> pl.DataFrame:
    """
    成交明细，附估算手续费与卖出原因

    原因来自策略日志：收盘时"触发止损/止盈 X"，次日开盘卖出 X；"组合风控触发清仓"
    作用于当时的全部持仓。没有对应日志的卖出就是调仓卖出。
    """
    trades = sorted(engine.trades.values(), key=lambda t: t.datetime)
    events = sorted(parse_logs(engine), key=lambda e: e[0])

    pending: dict[str, str] = {}
    pos: dict[str, float] = defaultdict(float)
    ei: int = 0
    rows: list[dict] = []
    for t in trades:
        d: date = t.datetime.date()
        # 决定日早于成交日的事件先落地（收盘决定、次日开盘成交）
        while ei < len(events) and events[ei][0] < d:
            _, sym, reason = events[ei]
            if sym == "*":
                # 组合清仓不覆盖已有的个股原因（同一天先触发了止损的，仍记为止损）
                for s, v in pos.items():
                    if v > 0:
                        pending.setdefault(s, reason)
            else:
                pending[sym] = reason
            ei += 1

        is_buy: bool = t.direction == Direction.LONG
        amount: float = t.price * t.volume * engine.sizes.get(t.vt_symbol, 1)
        rate: float = (engine.long_rates if is_buy else engine.short_rates).get(t.vt_symbol, 0)
        if is_buy:
            reason = "买入"
            pos[t.vt_symbol] += t.volume
        else:
            reason = pending.pop(t.vt_symbol, "调仓卖出")
            pos[t.vt_symbol] -= t.volume
        rows.append({
            "datetime": t.datetime, "date": d, "vt_symbol": t.vt_symbol, "name": name_at(names, t.vt_symbol, d),
            "direction": "买入" if is_buy else "卖出", "price": t.price, "volume": t.volume,
            "amount": amount, "fee_est": amount * rate, "reason": reason,
        })
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def round_trips(trades: pl.DataFrame, trade_dates: list[date]) -> pl.DataFrame:
    """先进先出配对：每一笔卖出与对应的买入批次，算持有天数（交易日）与净盈亏"""
    if trades.is_empty():
        return pl.DataFrame()
    day_index: dict[date, int] = {d: i for i, d in enumerate(trade_dates)}
    lots: dict[str, deque] = defaultdict(deque)
    rows: list[dict] = []
    for r in trades.sort("datetime").iter_rows(named=True):
        if r["direction"] == "买入":
            lots[r["vt_symbol"]].append([r["date"], r["price"], r["volume"], r["fee_est"]])
            continue

        left: float = r["volume"]
        cost, buy_fee, first_buy = 0.0, 0.0, None
        q: deque = lots[r["vt_symbol"]]
        while left > 1e-9 and q:
            lot = q[0]
            take: float = min(left, lot[2])
            share: float = take / lot[2]
            cost += lot[1] * take
            buy_fee += lot[3] * share
            lot[3] -= lot[3] * share
            lot[2] -= take
            left -= take
            first_buy = first_buy or lot[0]
            if lot[2] <= 1e-9:
                q.popleft()
        matched: float = r["volume"] - left
        if matched <= 0:
            continue
        sell_value: float = r["price"] * matched
        sell_fee: float = r["fee_est"] * matched / r["volume"]
        net: float = sell_value - cost - buy_fee - sell_fee
        rows.append({
            "vt_symbol": r["vt_symbol"], "name": r["name"], "buy_date": first_buy, "sell_date": r["date"],
            "hold_days": day_index.get(r["date"], 0) - day_index.get(first_buy, 0),
            "volume": matched, "buy_price": cost / matched, "sell_price": r["price"],
            "cost": cost, "proceeds": sell_value, "fees": buy_fee + sell_fee,
            "net_pnl": net, "return": net / (cost + buy_fee) if cost else 0.0, "reason": r["reason"],
        })
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def holdings_frame(engine, names: "Names | dict", daily: pl.DataFrame) -> pl.DataFrame:
    bal: dict[date, float] = dict(zip(daily["date"], daily["balance"], strict=True))
    rows: list[dict] = []
    for d, dr in engine.daily_results.items():
        for sym, pos in dr.end_poses.items():
            if pos:
                close: float = dr.close_prices.get(sym, 0)
                value: float = pos * close * engine.sizes.get(sym, 1)
                rows.append({"date": d, "vt_symbol": sym, "name": name_at(names, sym, d), "volume": pos,
                             "close": close, "market_value": value, "weight": value / bal.get(d, np.nan)})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
def drawdown_episodes(daily: pl.DataFrame, top: int = 10) -> pl.DataFrame:
    dates: list[date] = daily["date"].to_list()
    bal: np.ndarray = daily["balance"].to_numpy()
    rows: list[dict] = []
    peak_i: int = 0
    i: int = 0
    while i < len(bal):
        if bal[i] >= bal[peak_i]:
            peak_i = i
            i += 1
            continue
        trough_i: int = i
        while i < len(bal) and bal[i] < bal[peak_i]:
            if bal[i] < bal[trough_i]:
                trough_i = i
            i += 1
        recovered: bool = i < len(bal)
        rows.append({
            "peak_date": dates[peak_i], "trough_date": dates[trough_i],
            "recovery_date": dates[i] if recovered else None,
            "depth": bal[trough_i] / bal[peak_i] - 1,
            "days_to_trough": trough_i - peak_i,
            "days_to_recover": (i - trough_i) if recovered else None,
            "total_days": (i - peak_i) if recovered else len(bal) - 1 - peak_i,
        })
        if recovered:
            peak_i = i
    df = pl.DataFrame(rows) if rows else pl.DataFrame()
    return df.sort("depth").head(top) if not df.is_empty() else df


def period_returns(daily: pl.DataFrame, capital: float, fmt: str) -> pl.DataFrame:
    """按周期（月 '%Y-%m' / 年 '%Y'）的策略、基准收益"""
    g = daily.with_columns(pl.col("date").dt.strftime(fmt).alias("period")).group_by("period", maintain_order=True)
    p: pl.DataFrame = g.agg(pl.col("balance").last(), pl.col("bench_close").last(),
                            pl.col("drawdown").min().alias("min_dd_raw"),
                            pl.col("ret").std().alias("std"), pl.col("ret").mean().alias("mean"),
                            pl.col("trade_count").sum().alias("trades"))
    first_bench = daily["bench_close"].drop_nulls()
    b0: float = float(first_bench[0]) if first_bench.len() else np.nan
    p = p.with_columns(
        (pl.col("balance") / pl.col("balance").shift(1).fill_null(capital) - 1).alias("return"),
        (pl.col("bench_close") / pl.col("bench_close").shift(1).fill_null(b0) - 1).alias("bench_return"),
    ).with_columns((pl.col("return") - pl.col("bench_return")).alias("excess"))
    return p


def year_month_matrix(monthly: pl.DataFrame, col: str) -> pl.DataFrame:
    m = monthly.with_columns(pl.col("period").str.slice(0, 4).alias("年"),
                             (pl.col("period").str.slice(5, 2).cast(pl.Int32).cast(pl.Utf8) + "月").alias("月"))
    wide = m.pivot(on="月", index="年", values=col)
    order: list[str] = ["年"] + [f"{i}月" for i in range(1, 13) if f"{i}月" in wide.columns]
    wide = wide.select(order)
    year_total = m.group_by("年").agg(((1 + pl.col(col)).product() - 1).alias("全年"))
    return wide.join(year_total, on="年", how="left").sort("年")


def yearly_dd(daily: pl.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for (y,), g in daily.group_by(pl.col("date").dt.year(), maintain_order=True):
        bal: np.ndarray = g["balance"].to_numpy()
        out[str(y)] = float((bal / np.maximum.accumulate(bal) - 1).min())
    return out


def summary(daily: pl.DataFrame, trips: pl.DataFrame, trades: pl.DataFrame, engine, capital: float,
            params: dict) -> list[tuple[str, str, object]]:
    ret: np.ndarray = daily["ret"].to_numpy()
    bal: np.ndarray = daily["balance"].to_numpy()
    n: int = len(bal)
    years: float = n / TRADING_DAYS
    total: float = bal[-1] / capital - 1
    cagr: float = (bal[-1] / capital) ** (1 / years) - 1 if bal[-1] > 0 else -1.0
    vol: float = float(ret.std(ddof=1) * np.sqrt(TRADING_DAYS))
    down: np.ndarray = ret[ret < 0]
    sharpe: float = float(ret.mean() / ret.std(ddof=1) * np.sqrt(TRADING_DAYS)) if ret.std() > 0 else 0.0
    sortino: float = float(ret.mean() / down.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(down) > 1 else 0.0
    max_dd: float = float(daily["drawdown"].min())
    dd_i: int = int(daily["drawdown"].arg_min())
    peak_i: int = int(np.argmax(bal[: dd_i + 1])) if dd_i else 0

    # 最长回撤（从峰值到恢复，交易日）
    longest, cur = 0, 0
    for x in daily["drawdown"].to_numpy():
        cur = cur + 1 if x < 0 else 0
        longest = max(longest, cur)

    bench_total: float = float(daily["bench_cum"][-1]) if daily["bench_cum"].drop_nulls().len() else np.nan
    bench_cagr: float = (1 + bench_total) ** (1 / years) - 1 if not np.isnan(bench_total) else np.nan
    b: np.ndarray = daily["bench_ret"].fill_null(0).to_numpy()
    beta: float = float(np.cov(ret, b)[0, 1] / np.var(b, ddof=1)) if np.var(b) > 0 else np.nan
    alpha: float = float((ret.mean() - beta * b.mean()) * TRADING_DAYS) if not np.isnan(beta) else np.nan
    track: float = float((ret - b).std(ddof=1) * np.sqrt(TRADING_DAYS))
    info_ratio: float = float((ret - b).mean() * TRADING_DAYS / track) if track else np.nan

    monthly = period_returns(daily, capital, "%Y-%m")
    risk = engine.strategy.risk
    wins = trips.filter(pl.col("net_pnl") > 0) if not trips.is_empty() else trips
    losses = trips.filter(pl.col("net_pnl") <= 0) if not trips.is_empty() else trips
    gross_win: float = float(wins["net_pnl"].sum()) if not wins.is_empty() else 0.0
    gross_loss: float = float(-losses["net_pnl"].sum()) if not losses.is_empty() else 0.0

    rows: list[tuple[str, str, object]] = [("参数", k, v) for k, v in params.items()]
    rows += [
        ("区间", "首个交易日", str(daily["date"][0])), ("区间", "最后交易日", str(daily["date"][-1])),
        ("区间", "交易日数", n), ("区间", "年数", round(years, 2)),
        ("收益", "初始资金", capital), ("收益", "期末资金", round(float(bal[-1]), 2)),
        ("收益", "总收益率", total), ("收益", "复利年化（CAGR）", cagr),
        ("收益", "vnpy口径年化（总收益÷年数，单利）", total / years),
        ("收益", "基准总收益", bench_total), ("收益", "基准复利年化", bench_cagr),
        ("收益", "超额总收益（相对基准）", (1 + total) / (1 + bench_total) - 1 if not np.isnan(bench_total) else np.nan),
        ("收益", "Alpha（年化）", alpha), ("收益", "Beta", beta), ("收益", "信息比率", info_ratio),
        ("风险", "年化波动率", vol), ("风险", "最大回撤", max_dd),
        ("风险", "最大回撤峰值日", str(daily["date"][peak_i])), ("风险", "最大回撤谷底日", str(daily["date"][dd_i])),
        ("风险", "最长回撤（交易日）", longest), ("风险", "跟踪误差", track),
        ("风险调整", "夏普", sharpe), ("风险调整", "索提诺", sortino),
        ("风险调整", "卡玛（CAGR/最大回撤）", cagr / abs(max_dd) if max_dd else np.nan),
        ("日度", "盈利天数占比", float((ret > 0).mean())), ("日度", "最好的一天", float(ret.max())),
        ("日度", "最差的一天", float(ret.min())),
        ("月度", "盈利月份占比", float((monthly["return"] > 0).mean())),
        ("月度", "最好的月份", float(monthly["return"].max())), ("月度", "最差的月份", float(monthly["return"].min())),
        ("交易", "成交笔数", trades.height if not trades.is_empty() else 0),
        ("交易", "完整买卖次数（逐笔）", trips.height),
        ("交易", "逐笔胜率", wins.height / trips.height if trips.height else np.nan),
        ("交易", "平均每笔收益率", float(trips["return"].mean()) if trips.height else np.nan),
        ("交易", "平均盈利（元）", float(wins["net_pnl"].mean()) if wins.height else np.nan),
        ("交易", "平均亏损（元）", float(losses["net_pnl"].mean()) if losses.height else np.nan),
        ("交易", "盈亏比（总盈利/总亏损）", gross_win / gross_loss if gross_loss else np.nan),
        ("交易", "平均持有（交易日）", float(trips["hold_days"].mean()) if trips.height else np.nan),
        ("交易", "总手续费（引擎）", float(daily["commission"].sum())),
        ("交易", "年化换手（成交额/平均资产）", float(daily["turnover"].sum() / bal.mean() / years)),
        ("仓位", "平均仓位", float(daily["exposure"].mean())), ("仓位", "平均持仓数", float(daily["positions"].mean())),
        ("风控", "个股止损次数", risk.stop_loss_count),
        ("风控", "个股止盈次数", getattr(risk, "take_profit_count", 0) + getattr(risk, "trail_count", 0)),
        ("风控", "组合清仓次数", risk.halt_count),
    ]
    return rows


# ----------------------------------------------------------------------
# 输出
# ----------------------------------------------------------------------
class Names:
    """
    股票名称（按时点）：成交、持仓那一天的名称，而不是今天的

    用今天的名称会误导：例如 600581 在 2023 年叫"八一钢铁"，2026-03-31 才戴帽成"*ST八钢"，
    按今天的名称看 2023 年的成交，像是买了 ST。tushare namechange 给出各名称的生效区间。
    """

    def __init__(self, tushare_dir: Path) -> None:
        self.current: dict[str, str] = {}
        self.history: dict[str, list[tuple[str, str, str]]] = {}
        to_vt = (pl.col("ts_code").str.slice(0, 6) + "." + pl.when(pl.col("ts_code").str.slice(7) == "SH")
                 .then(pl.lit("SSE")).when(pl.col("ts_code").str.slice(7) == "SZ").then(pl.lit("SZSE"))
                 .otherwise(pl.lit("BSE")))
        basic: Path = tushare_dir / "stock_basic" / "stock_basic.parquet"
        if basic.exists():
            sb = pl.read_parquet(basic, columns=["ts_code", "name"]).with_columns(to_vt.alias("vt"))
            self.current = dict(zip(sb["vt"], sb["name"], strict=True))
        nc_path: Path = tushare_dir / "namechange" / "namechange.parquet"
        if nc_path.exists():
            nc = pl.read_parquet(nc_path, columns=["ts_code", "name", "start_date", "end_date"]).with_columns(
                to_vt.alias("vt"), pl.col("end_date").fill_null("29991231")).sort("start_date")
            for vt, name, a, b in nc.select(["vt", "name", "start_date", "end_date"]).iter_rows():
                self.history.setdefault(vt, []).append((a, b, name))

    def at(self, vt_symbol: str, d: date) -> str:
        key: str = d.strftime("%Y%m%d")
        for a, b, name in self.history.get(vt_symbol, []):
            if a <= key <= b:
                return name
        return self.current.get(vt_symbol, "")


def load_names(tushare_dir: Path) -> Names:
    return Names(tushare_dir)


PCT_COLS: set[str] = {"ret", "cum_ret", "drawdown", "exposure", "bench_ret", "bench_cum", "excess_cum", "return",
                      "bench_return", "excess", "depth", "weight", "年内最大回撤", "胜率", "平均收益率"}

CN: dict[str, str] = {
    "date": "日期", "balance": "净值(元)", "net_pnl": "当日盈亏", "ret": "日收益率", "cum_ret": "累计收益",
    "drawdown": "回撤", "bench_close": "基准收盘", "bench_ret": "基准日收益", "bench_cum": "基准累计",
    "excess_cum": "累计超额", "positions": "持仓数", "position_value": "持仓市值", "cash": "现金",
    "exposure": "仓位", "trade_count": "成交笔数", "turnover": "成交额", "commission": "手续费",
    "datetime": "成交时间", "vt_symbol": "代码", "name": "名称", "direction": "方向", "price": "价格",
    "volume": "数量", "amount": "成交额", "fee_est": "估算手续费", "reason": "原因",
    "buy_date": "买入日", "sell_date": "卖出日", "hold_days": "持有交易日", "buy_price": "买入均价",
    "sell_price": "卖出价", "cost": "买入成本", "proceeds": "卖出金额", "fees": "手续费", "return": "收益率",
    "close": "收盘价", "market_value": "市值", "weight": "权重", "peak_date": "峰值日", "trough_date": "谷底日",
    "recovery_date": "恢复日", "depth": "回撤幅度", "days_to_trough": "下跌交易日", "days_to_recover": "恢复交易日",
    "total_days": "总交易日", "period": "期间", "bench_return": "基准收益", "excess": "超额",
}


def write_excel(path: Path, sheets: list[tuple[str, pl.DataFrame]]) -> None:
    import xlsxwriter

    with xlsxwriter.Workbook(str(path)) as wb:
        for name, df in sheets:
            if df.is_empty():
                df = pl.DataFrame({"说明": ["无数据"]})
            pct: list[str] = [c for c in df.columns if c in PCT_COLS or c.endswith("月") or c == "全年"]
            renamed: pl.DataFrame = df.rename({c: CN.get(c, c) for c in df.columns})
            fmt: dict = {CN.get(c, c): "0.00%" for c in pct}
            fmt.update({CN.get(c, c): "#,##0.00" for c in df.columns
                        if c not in pct and df[c].dtype in (pl.Float64, pl.Float32)})
            renamed.write_excel(workbook=wb, worksheet=name, column_formats=fmt, autofit=True,
                                header_format={"bold": True, "bg_color": "#DDEBF7"}, freeze_panes=(1, 0))


def overview_frame(rows: list[tuple[str, str, object]]) -> pl.DataFrame:
    pct_items: set[str] = {"总收益率", "复利年化（CAGR）", "vnpy口径年化（总收益÷年数，单利）", "基准总收益", "基准复利年化",
                           "超额总收益（相对基准）", "Alpha（年化）", "年化波动率", "最大回撤", "跟踪误差", "盈利天数占比",
                           "最好的一天", "最差的一天", "盈利月份占比", "最好的月份", "最差的月份", "逐笔胜率",
                           "平均每笔收益率", "平均仓位"}

    def show(k: str, v: object) -> str:
        if isinstance(v, float):
            if np.isnan(v):
                return "-"
            return f"{v:.2%}" if k in pct_items else f"{v:,.4f}" if abs(v) < 100 else f"{v:,.2f}"
        return str(v)

    return pl.DataFrame({"类别": [r[0] for r in rows], "指标": [r[1] for r in rows],
                         "数值": [show(r[1], r[2]) for r in rows]})


def write_html(path: Path, title: str, overview: pl.DataFrame, daily: pl.DataFrame, monthly_mat: pl.DataFrame,
               yearly: pl.DataFrame) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.5, 0.25, 0.25], vertical_spacing=0.05,
                        subplot_titles=("累计收益：策略 vs 基准", "回撤", "仓位与持仓数"),
                        specs=[[{}], [{}], [{"secondary_y": True}]])
    x = daily["date"].to_list()
    fig.add_trace(go.Scatter(x=x, y=daily["cum_ret"], name="策略", line={"width": 1.6}), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=daily["bench_cum"], name="基准", line={"width": 1.2, "dash": "dot"}), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=daily["drawdown"], name="回撤", fill="tozeroy", line={"width": 1}), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=daily["exposure"], name="仓位", line={"width": 1}), 3, 1)
    fig.add_trace(go.Scatter(x=x, y=daily["positions"], name="持仓数", line={"width": 1}), 3, 1, secondary_y=True)
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    fig.update_yaxes(tickformat=".0%", row=3, col=1)
    fig.update_layout(height=900, hovermode="x unified", margin={"l": 50, "r": 30, "t": 50, "b": 30})

    months: list[str] = [c for c in monthly_mat.columns if c.endswith("月")]
    z = monthly_mat.select(months).to_numpy().astype(float)
    heat = go.Figure(go.Heatmap(z=z, x=months, y=monthly_mat["年"].to_list(), colorscale="RdYlGn", zmid=0,
                                text=[[("" if np.isnan(v) else f"{v:.1%}") for v in row] for row in z],
                                texttemplate="%{text}", hovertemplate="%{y} %{x}: %{z:.2%}<extra></extra>"))
    heat.update_layout(title="月度收益", height=60 + 32 * len(monthly_mat), yaxis={"autorange": "reversed"},
                       margin={"l": 50, "r": 30, "t": 50, "b": 30})

    bar = go.Figure([go.Bar(x=yearly["period"], y=yearly["return"], name="策略"),
                     go.Bar(x=yearly["period"], y=yearly["bench_return"], name="基准")])
    bar.update_layout(title="年度收益", barmode="group", yaxis={"tickformat": ".0%"}, height=380,
                      margin={"l": 50, "r": 30, "t": 50, "b": 30})

    def table(df: pl.DataFrame) -> str:
        head: str = "".join(f"<th>{c}</th>" for c in df.columns)
        body: str = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in df.iter_rows())
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    mm: pl.DataFrame = monthly_mat.with_columns(
        [pl.col(c).map_elements(lambda v: "" if v is None else f"{v:.2%}", return_dtype=pl.Utf8)
         for c in monthly_mat.columns if c != "年"])
    html: str = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title} 回测报告</title>
<style>body{{font-family:-apple-system,"Microsoft YaHei",sans-serif;margin:16px;color:#222;background:#fff}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0}} th,td{{border:1px solid #ddd;padding:4px 8px;text-align:right}}
th{{background:#f2f5f9}} td:first-child,th:first-child{{text-align:left}} .wrap{{overflow-x:auto}}</style></head><body>
<h1>{title} 回测报告</h1><p>明细数据（每日、成交、逐笔、持仓）见同目录的 Excel 文件。</p>
<h2>概览</h2><div class="wrap">{table(overview)}</div>
{fig.to_html(full_html=False, include_plotlyjs=True)}
{heat.to_html(full_html=False, include_plotlyjs=False)}
<h2>月度收益表</h2><div class="wrap">{table(mm)}</div>
{bar.to_html(full_html=False, include_plotlyjs=False)}
</body></html>"""
    path.write_text(html, encoding="utf-8")


def build_report(engine, lab, out_dir: str | Path, title: str, params: dict, benchmark: str = "000300.SSE",
                 tushare_dir: str | Path = r"D:\WorkSpace\alpha_lab\tushare") -> dict[str, Path]:
    """回测跑完（calculate_result 之后）调用，返回 {'excel': 路径, 'html': 路径}"""
    out: Path = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    capital: float = float(engine.capital)
    names: Names = load_names(Path(tushare_dir))

    daily: pl.DataFrame = attach_benchmark(daily_frame(engine, capital), lab, benchmark)
    trades: pl.DataFrame = trades_frame(engine, names)
    trips: pl.DataFrame = round_trips(trades, daily["date"].to_list())
    holdings: pl.DataFrame = holdings_frame(engine, names, daily)

    monthly: pl.DataFrame = period_returns(daily, capital, "%Y-%m")
    yearly: pl.DataFrame = period_returns(daily, capital, "%Y")
    ydd: dict[str, float] = yearly_dd(daily)
    win_by_year: dict[str, float] = {}
    if not trips.is_empty():
        for (y,), g in trips.group_by(pl.col("sell_date").dt.year()):
            win_by_year[str(y)] = float((g["net_pnl"] > 0).mean())
    yearly = yearly.with_columns(
        pl.col("period").replace_strict(ydd, default=None).alias("年内最大回撤"),
        (pl.col("mean") / pl.col("std") * np.sqrt(TRADING_DAYS)).alias("夏普"),
        pl.col("period").replace_strict(win_by_year, default=None).alias("胜率"),
    ).select(["period", "return", "bench_return", "excess", "年内最大回撤", "夏普", "trades", "胜率"])

    overview: pl.DataFrame = overview_frame(summary(daily, trips, trades, engine, capital, params))

    # 个股贡献：已平仓逐笔 + 期末持仓浮动盈亏
    contrib: pl.DataFrame = pl.DataFrame()
    if not trips.is_empty():
        contrib = trips.group_by(["vt_symbol", "name"]).agg(
            pl.col("net_pnl").sum().alias("已实现盈亏"), pl.len().alias("交易次数"),
            (pl.col("net_pnl") > 0).mean().alias("胜率"), pl.col("return").mean().alias("平均收益率"),
            pl.col("hold_days").mean().alias("平均持有交易日"),
        ).sort("已实现盈亏", descending=True)
    reasons: pl.DataFrame = pl.DataFrame()
    if not trips.is_empty():
        reasons = trips.group_by("reason").agg(
            pl.len().alias("次数"), (pl.col("net_pnl") > 0).mean().alias("胜率"),
            pl.col("return").mean().alias("平均收益率"), pl.col("net_pnl").sum().alias("合计盈亏"),
            pl.col("hold_days").mean().alias("平均持有交易日"),
        ).sort("次数", descending=True)

    logs: pl.DataFrame = pl.DataFrame({"日志": [str(x) for x in engine.logs]})
    daily_out: pl.DataFrame = daily.select([
        "date", "balance", "net_pnl", "ret", "cum_ret", "drawdown", "bench_close", "bench_ret", "bench_cum",
        "excess_cum", "positions", "position_value", "cash", "exposure", "trade_count", "turnover", "commission"])
    monthly_out: pl.DataFrame = monthly.select(["period", "return", "bench_return", "excess", "trades"])

    stamp: str = datetime.now().strftime("%Y%m%d_%H%M%S")
    excel: Path = out / f"{title}_{stamp}.xlsx"
    html: Path = out / f"{title}_{stamp}.html"
    write_excel(excel, [
        ("概览", overview), ("每日", daily_out), ("每月", monthly_out),
        ("月度矩阵_策略", year_month_matrix(monthly, "return")),
        ("月度矩阵_基准", year_month_matrix(monthly, "bench_return")),
        ("月度矩阵_超额", year_month_matrix(monthly, "excess")),
        ("每年", yearly), ("回撤", drawdown_episodes(daily)), ("成交明细", trades), ("逐笔盈亏", trips),
        ("每日持仓", holdings), ("个股贡献", contrib), ("卖出原因", reasons), ("风控日志", logs),
    ])
    write_html(html, title, overview, daily, year_month_matrix(monthly, "return"), yearly)
    return {"excel": excel, "html": html}
