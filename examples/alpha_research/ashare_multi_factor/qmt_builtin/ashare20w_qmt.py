# coding: utf-8
# ruff: noqa: UP009, UP031, E741, F821, N803  （QMT 内置 Python 版本较老，刻意用 % 格式化；passorder 等由 QMT 注入）
"""
ashare20w 多因子策略 —— 大 QMT 内置 Python 版

选股和交易全部在 QMT 内部完成，运行时不读写任何文件、不连接任何网络，
符合券商"信号完全在 QMT 系统内部产生、不与外部环境交互"的要求。

与本地版（run_walkforward.py 生成信号 + live_strategy.py 交易）的对应关系
------------------------------------------------------------------
信号：43 个日线量价因子（ashare_dataset.py）在剔除 ST 后的截面上排序归一化到 [-0.5, 0.5]，
      按当年因子权重（训练期 RankIC，写死在 WEIGHTS 里）加权，得分 = Σ w·r / Σ|w|。
      行情用 QMT 等比后复权日线（back_ratio），停牌日（成交量为 0）不计入，与实验室数据一致。
交易：每天 09:31 检查一次（与本地实盘相同）：
      - 持仓 ST：当天卖出
      - 止损：最新价 ≤ 成本 × (1 + STOP_LOSS) 卖出
      - 止盈：最新价 ≥ 成本 × (1 + TAKE_PROFIT) 卖出，REENTRY_DAYS 个交易日内不买回
      - 调仓日（每 REBALANCE_DAYS 个交易日）：卖出已不在股票池的、排名掉出前 15 的最多 N_DROP 只，
        卖单成交后按排名补足到 TOP_K 只，单只 = min(资金 × 95% / 10, 资金 × 15%)
      - 策略资金 = min(账户总资产, MAX_CAPITAL)

与本地版的差异（没有文件可存状态）
--------------------------------
- 调仓日按交易日历推算：从 REBALANCE_ANCHOR 起每 REBALANCE_DAYS 个交易日一次
- "止盈后不买回"名单、"已触发待卖"名单只存在内存里，重启 QMT 策略会清空
- 本账户的全部股票持仓都视为本策略持仓（账户只跑这一个策略）

使用
----
1. QMT「数据管理」里补充沪深 A 股、沪深300 的日线数据（之后每天收盘后补一次）
2. 新建 Python 策略，粘贴本文件；主图选 000300.SH、周期 1 分钟；运行模式选「模拟」
3. 改 ACCOUNT 为资金账号；DRY_RUN = True 时只打印、不下单。先空跑几天，核对打印的
   前 20 名与本地信号一致、拟下单合理，再改为 False
4. 每年 1 月用本地 export_qmt_weights.py 生成当年权重，替换 WEIGHTS 段

兼容 QMT 内置的较老 Python（3.6）与 pandas：不使用 3.7+ 语法与新版库接口。
"""

import datetime as _dt
import math
import sys

# QMT 内置 Python 3.6 不带 numpy/pandas。用 pip 下载的 Python 3.6 版本解压在这里
# （numpy 1.19.5、pandas 1.1.5 是支持 3.6 的最后版本）
PYLIB_PATH = r"D:\NEW-QMT\pylibs36\site-packages"
if PYLIB_PATH not in sys.path:
    sys.path.insert(0, PYLIB_PATH)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# ======================================================================
# 参数
# ======================================================================
ACCOUNT = "填你的资金账号"
STRATEGY_NAME = "ashare20w"
DRY_RUN = True                     # True：只打印拟下单，不真的下单

MAX_CAPITAL = 200000.0             # 策略资金上限（硬约束 20 万）
TOP_K = 10                         # 持仓数
N_DROP = 2                         # 每次调仓最多淘汰数
BUFFER_RATIO = 1.5                 # 排名缓冲：掉出前 TOP_K × 1.5 才淘汰
REBALANCE_DAYS = 5                 # 调仓周期（交易日）
REBALANCE_ANCHOR = "20261022"      # 最近一次调仓日（与本地实盘对齐），此后每 5 个交易日一次
CASH_RATIO = 0.95
MAX_WEIGHT = 0.15
MIN_ORDER_VALUE = 10000.0
STOP_LOSS = -0.08
TAKE_PROFIT = 0.25
REENTRY_DAYS = 10
PRICE_ADD = 0.02                   # 限价偏移：买 +2%、卖 -2%
CHECK_TIME = "0931"                # 每天检查时点
CHECK_DEADLINE = "1000"            # 过了这个时点才启动的，当天不再检查（防止盘中重启重复调仓）
SIGNAL_TIME = "0920"               # 每天开盘前算信号的时点（用到前一交易日收盘）
BUY_WAIT_SECONDS = 120             # 卖单最长等待
CASH_SETTLE_SECONDS = 15           # 卖单成交后等资金刷新
HISTORY_DAYS = 260                 # 取多少个交易日的日线（最长窗口 120 日 + 余量）
MARKET_SECTOR = "沪深A股"
BENCHMARK = "000300.SH"

# ======================================================================
# 当年因子权重（训练期 RankIC）。由本地 export_qmt_weights.py 生成，勿手改
# ======================================================================
# WEIGHTS-BEGIN
WEIGHTS_YEAR = 0
WEIGHTS = {}
# WEIGHTS-END


# ======================================================================
# 因子计算（纯 numpy/pandas，可在本地导入测试）
# ======================================================================
EPS = 1e-12


def _tail(x, w):
    return x[-w:] if len(x) >= w else x


def _nanmean(x):
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else np.nan


def _nanstd(x):
    x = x[~np.isnan(x)]
    return float(x.std()) if len(x) else np.nan        # 总体标准差（ddof=0）


def ts_mean(x, w):
    return _nanmean(_tail(x, w))


def ts_std(x, w):
    return _nanstd(_tail(x, w))


def ts_max(x, w):
    t = _tail(x, w)
    t = t[~np.isnan(t)]
    return float(t.max()) if len(t) else np.nan


def ts_min(x, w):
    t = _tail(x, w)
    t = t[~np.isnan(t)]
    return float(t.min()) if len(t) else np.nan


def ts_sum(x, w):
    """窗口内必须有 w 个有效值，否则为空（与 polars rolling_sum 默认一致）"""
    if len(x) < w:
        return np.nan
    t = x[-w:]
    if np.isnan(t).any():
        return np.nan
    return float(t.sum())


def ts_corr(x, y, w):
    a = _tail(x, w)
    b = _tail(y, w)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 2:
        return np.nan
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def _regression(y, w):
    """最近 w 个值对 x = 0..w-1 回归：(slope, intercept, r2)；不足 w 个有效值为空"""
    if len(y) < w:
        return np.nan, np.nan, np.nan
    t = y[-w:]
    if np.isnan(t).any():
        return np.nan, np.nan, np.nan
    n = float(w)
    x = np.arange(w, dtype=float)
    sum_x = n * (n - 1) / 2
    sum_x2 = (n - 1) * n * (2 * n - 1) / 6
    sum_y = t.sum()
    sum_xy = (x * t).sum()
    slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x)
    mean_x = (n - 1) / 2
    mean_y = sum_y / n
    intercept = mean_y - slope * mean_x
    var_x = sum_x2 / n - mean_x * mean_x
    var_y = t.var()
    cov = sum_xy / n - mean_x * mean_y
    r2 = cov * cov / (var_x * var_y) if var_y > 0 else np.nan
    return slope, intercept, r2


def _shift1(x):
    out = np.empty_like(x)
    out[0] = np.nan
    out[1:] = x[:-1]
    return out


def _ret(c, w):
    return c[-1] / c[-1 - w] - 1 if len(c) > w else np.nan


def stock_factors(o, h, l, c, v, a, mkt):
    """
    一只股票最后一个交易日的 43 个因子值

    o/h/l/c：等比后复权价；v：成交量；a：成交额（元）；mkt：同一批交易日的全市场等权日收益。
    均为按交易日先后排列、已去掉停牌日的 numpy 数组。定义与 ashare_dataset.py 一一对应。
    """
    f = {}
    cp = _shift1(c)
    r1 = c / cp - 1
    abs_r1 = np.abs(r1)

    for w in (1, 5, 10, 20, 60, 120):
        f["ret_%d" % w] = _ret(c, w)
    f["mom_120_20"] = c[-21] / c[-121] - 1 if len(c) > 120 else np.nan
    f["sharpe_mom_20"] = _ret(c, 20) / (ts_std(r1, 20) + EPS)

    for w in (5, 20, 60):
        f["vol_%d" % w] = ts_std(r1, w)
    f["amp_20"] = ts_mean((h - l) / cp, 20)
    f["max_ret_20"] = ts_max(r1, 20)
    f["min_ret_20"] = ts_min(r1, 20)
    f["updown_vol_20"] = ts_sum(np.fmax(r1, 0.0), 20) / (ts_sum(abs_r1, 20) + EPS)

    f["ln_amount_20"] = math.log(ts_mean(a, 20) + 1)
    f["amount_ratio_5"] = ts_mean(a, 5) / (ts_mean(a, 20) + EPS)
    f["volume_ratio"] = v[-1] / (ts_mean(v, 20) + EPS)
    f["illiq_20"] = ts_mean(abs_r1 / (a + 1), 20) * 1e8
    f["vstd_20"] = ts_std(v, 20) / (ts_mean(v, 20) + EPS)

    f["corr_pv_20"] = ts_corr(c, v, 20)
    f["corr_rv_20"] = ts_corr(r1, v / _shift1(v), 20)
    rv = abs_r1 * v
    f["wvma_20"] = ts_std(rv, 20) / (ts_mean(rv, 20) + EPS)

    for w in (5, 20, 60):
        f["bias_%d" % w] = c[-1] / (ts_mean(c, w) + EPS) - 1
    lo, hi = ts_min(l, 20), ts_max(h, 20)
    f["rsv_20"] = (c[-1] - lo) / (hi - lo + EPS)
    slope, intercept, r2 = _regression(c, 20)
    f["slope_20"] = slope / c[-1]
    f["rsqr_20"] = r2
    f["resi_20"] = (c[-1] - (slope * 19 + intercept)) / c[-1]
    d = c - cp
    f["rsi_14"] = ts_sum(np.fmax(d, 0.0), 14) / (ts_sum(np.abs(d), 14) + EPS)
    # 平盘日复权价末位可能有浮点误差（如 26.134228967887164 -> ...168），会被算成上涨。
    # 本地版在归一化后的价格上比较，误差有时被抹掉、有时不会，两边约 1% 的股票在这一项上差一天；
    # 直接比较与本地版最接近（加容差反而差得更多），该因子权重很小，对排名影响可忽略
    up = np.where(np.isnan(cp), np.nan, (c > cp) * 1.0)
    f["up_ratio_20"] = ts_mean(up, 20)

    f["kmid"] = (c[-1] - o[-1]) / (o[-1] + EPS)
    f["klen"] = (h[-1] - l[-1]) / (o[-1] + EPS)
    f["kup"] = (h[-1] - max(o[-1], c[-1])) / (h[-1] - l[-1] + EPS)
    f["klow"] = (min(o[-1], c[-1]) - l[-1]) / (h[-1] - l[-1] + EPS)
    f["gap_20"] = ts_mean(o / cp - 1, 20)
    f["intraday_20"] = ts_mean(c / (o + EPS) - 1, 20)
    vwap = a / v
    cv = r1 - (vwap / _shift1(vwap) - 1)
    f["cvwap"] = cv[-1]
    f["cvwap_20"] = ts_mean(cv, 20)

    sm = ts_std(mkt, 60)
    f["beta_60"] = ts_corr(r1, mkt, 60) * ts_std(r1, 60) * sm / (sm * sm + EPS)
    f["corr_mkt_60"] = ts_corr(r1, mkt, 60)
    f["ivol_60"] = ts_std(r1 - mkt, 60)

    for k, val in f.items():
        if val is None or (isinstance(val, float) and math.isinf(val)):
            f[k] = np.nan
    return f


def clean_bars(df):
    """去掉停牌日（成交量或收盘价为 0）、按日期排序"""
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    return df.sort_index()


def market_returns(bars):
    """全市场等权日收益：每个交易日对当天有K线的股票的日收益取平均（含 ST，与本地一致）"""
    rets = []
    for df in bars.values():
        c = df["close"].values.astype(float)
        if len(c) < 2:
            continue
        rets.append(pd.Series(c[1:] / c[:-1] - 1, index=df.index[1:]))
    if not rets:
        return pd.Series(dtype=float)
    return pd.concat(rets, axis=1).mean(axis=1)


def compute_factor_table(bars, signal_day):
    """
    signal_day 当天有K线的全部股票的因子表（行：代码，列：因子）

    bars：{代码: DataFrame(index=日期字符串 YYYYMMDD, 列 open/high/low/close/volume/amount)}，
          已经过 clean_bars，且只含 signal_day 及以前的数据。
    """
    mkt = market_returns(bars)
    rows = {}
    for code, df in bars.items():
        if len(df) < 2 or df.index[-1] != signal_day:
            continue
        m = mkt.reindex(df.index).values.astype(float)
        rows[code] = stock_factors(
            df["open"].values.astype(float), df["high"].values.astype(float),
            df["low"].values.astype(float), df["close"].values.astype(float),
            df["volume"].values.astype(float), df["amount"].values.astype(float), m,
        )
    return pd.DataFrame.from_dict(rows, orient="index")


def score_table(factors, weights):
    """
    截面排序归一化到 [-0.5, 0.5]（缺失记 0），按权重合成：Σ w·r / Σ|w|

    factors 应已剔除 ST。返回按得分从高到低排序的 Series。
    """
    names = [n for n in weights if n in factors.columns]
    total = sum(abs(weights[n]) for n in weights)
    score = pd.Series(0.0, index=factors.index)
    for n in names:
        col = factors[n].replace([np.inf, -np.inf], np.nan)
        cnt = col.notna().sum()
        if cnt > 1:
            r = (col.rank(method="average") - 1) / (cnt - 1) - 0.5
            score += r.fillna(0.0) * weights[n]
    return (score / total).sort_values(ascending=False)


def is_st_name(name):
    if not name:
        return False
    return "ST" in name.upper() or "退" in name


def is_excluded_board(code):
    """剔除科创板、北交所"""
    return code.startswith(("688", "689")) or code.endswith(".BJ")


# ======================================================================
# 交易规则（纯函数，可在本地测试）
# ======================================================================
def position_plan(capital):
    """(目标持仓数, 单只金额)"""
    budget = capital * CASH_RATIO
    count = max(1, min(TOP_K, int(budget / MIN_ORDER_VALUE)))
    value = budget / count
    capped = capital * MAX_WEIGHT
    if capped >= MIN_ORDER_VALUE:
        value = min(value, capped)
    return count, value


def plan_sells(holdings, ranks, held_st, rebalance_day):
    """
    本次要卖出的持仓及原因

    holdings：{代码: (可卖数量, 成本价, 最新价)}；ranks：{代码: 名次（0 起）}；held_st：持仓中的 ST 集合
    """
    sells = {}
    for code in held_st:
        sells[code] = "ST"
    for code, (_, cost, price) in holdings.items():
        if code in sells or not cost or not price:
            continue
        if price <= cost * (1 + STOP_LOSS):
            sells[code] = "止损"
        elif TAKE_PROFIT and price >= cost * (1 + TAKE_PROFIT):
            sells[code] = "止盈"
    if rebalance_day:
        for code in holdings:
            if code not in sells and code not in ranks:
                sells[code] = "不在股票池"
        buffer_size = int(TOP_K * BUFFER_RATIO)
        outside = [c for c in holdings if c not in sells and c in ranks and ranks[c] >= buffer_size]
        outside.sort(key=lambda c: ranks[c], reverse=True)
        for code in outside[:N_DROP]:
            sells[code] = "排名掉出前%d" % buffer_size
    return sells


def is_rebalance_day(trading_days, today, anchor=REBALANCE_ANCHOR, period=REBALANCE_DAYS):
    """today 距 anchor 的交易日数是 period 的整数倍"""
    if today not in trading_days or anchor not in trading_days:
        return False
    n = trading_days.index(today) - trading_days.index(anchor)
    return n >= 0 and n % period == 0


def round_price(p):
    return float(int(p * 100 + 0.5)) / 100


# ======================================================================
# QMT 运行时（以下函数只在 QMT 里调用）
# ======================================================================
class G:
    pass


g = G()


def init(ContextInfo):
    ContextInfo.set_account(ACCOUNT)
    g.day = ""
    g.ranks = {}
    g.signal_day = ""
    g.phase = "idle"              # idle -> checked -> bought
    g.sell_sent_at = None
    g.rebalance_today = False
    g.tp_blocked = {}             # {代码: 剩余交易日}
    g.pending_exit = {}           # {代码: 原因}，跌停/停牌没卖掉的，次日继续
    g.planned_sells = set()       # 空跑时当作已卖出，用来算补仓数量
    g.stale = False               # 信号日不是上一个交易日：数据没补全，不调仓
    if not WEIGHTS:
        print("[%s] 没有因子权重：先用本地 export_qmt_weights.py 生成 WEIGHTS 段" % STRATEGY_NAME)
    print("[%s] 启动：资金上限 %.0f，%s" % (STRATEGY_NAME, MAX_CAPITAL, "只打印不下单" if DRY_RUN else "实盘下单"))


def handlebar(ContextInfo):
    if not ContextInfo.is_last_bar():
        return
    now = _dt.datetime.now()
    today = now.strftime("%Y%m%d")
    hhmm = now.strftime("%H%M")

    if today != g.day:
        new_day(ContextInfo, today)

    if not g.ranks and hhmm >= SIGNAL_TIME:
        compute_signal(ContextInfo, today)

    if g.phase == "idle" and hhmm >= CHECK_TIME and g.ranks:
        if hhmm >= CHECK_DEADLINE:
            g.phase = "bought"
            print("[%s] %s 之后才启动，今天不再检查（防止重复调仓）" % (STRATEGY_NAME, CHECK_DEADLINE))
        elif ordered_today():
            g.phase = "bought"
            print("[%s] 今天已经下过单（策略重启），不再重复检查" % STRATEGY_NAME)
        else:
            daily_check(ContextInfo, today)
    elif g.phase == "checked" and g.rebalance_today:
        try_buy(ContextInfo)


def new_day(ContextInfo, today):
    if g.day:
        g.tp_blocked = dict((c, n - 1) for c, n in g.tp_blocked.items() if n > 1)
    g.day = today
    g.ranks = {}
    g.phase = "idle"
    g.sell_sent_at = None
    g.planned_sells = set()
    print("[%s] 新交易日 %s" % (STRATEGY_NAME, today))


def ordered_today():
    """本策略今天是否已经下过单（委托备注为策略名）"""
    for o in get_trade_detail_data(ACCOUNT, "stock", "order"):
        if getattr(o, "m_strRemark", "") == STRATEGY_NAME:
            return True
    return False


def trading_days(ContextInfo, count=400):
    days = ContextInfo.get_trading_dates("SH", "", "", count, "1d")
    return [str(d)[:8] for d in days]


def compute_signal(ContextInfo, today):
    """用前一交易日及以前的日线算全市场得分（09:20 起，每天一次）"""
    if not WEIGHTS:
        return
    codes = [c for c in ContextInfo.get_stock_list_in_sector(MARKET_SECTOR) if not is_excluded_board(c)]
    bars = {}
    for i in range(0, len(codes), 500):
        part = codes[i:i + 500]
        data = ContextInfo.get_market_data_ex(
            ["open", "high", "low", "close", "volume", "amount"], part, period="1d",
            count=HISTORY_DAYS + 5, dividend_type="back_ratio", fill_data=False,
        )
        for code, df in data.items():
            if df is None or len(df) == 0:
                continue
            df.index = [str(x)[:8] for x in df.index]
            df = clean_bars(df[df.index < today])           # 只用今天以前的数据
            if len(df):
                bars[code] = df.tail(HISTORY_DAYS)
    if not bars:
        print("[%s] 取不到日线，请在「数据管理」补充沪深A股日线" % STRATEGY_NAME)
        return

    signal_day = max(df.index[-1] for df in bars.values())
    days = [d for d in trading_days(ContextInfo) if d < today]
    g.stale = not days or signal_day != days[-1]
    if g.stale:
        print("[%s] 警告：最新日线是 %s，不是上一个交易日 %s。请在「数据管理」补充日线；"
              "今天只做 ST、止损、止盈检查，不调仓" % (STRATEGY_NAME, signal_day, days[-1] if days else "?"))
    factors = compute_factor_table(bars, signal_day)
    names = dict((c, ContextInfo.get_stock_name(c)) for c in factors.index)
    factors = factors[[not is_st_name(names[c]) for c in factors.index]]
    scores = score_table(factors, WEIGHTS)
    g.ranks = dict((c, i) for i, c in enumerate(scores.index))
    g.signal_day = signal_day
    print("[%s] 信号日 %s，%d 只（权重年份 %s）。前 20：" % (STRATEGY_NAME, signal_day, len(scores), WEIGHTS_YEAR))
    for i, (c, s) in enumerate(scores.head(20).items()):
        print("  %2d %s %s %.4f" % (i + 1, c, names.get(c, ""), s))


def get_holdings(ContextInfo):
    """{代码: (总数量, 可卖数量, 成本价)}"""
    out = {}
    for p in get_trade_detail_data(ACCOUNT, "stock", "position"):
        if p.m_nVolume <= 0:
            continue
        code = "%s.%s" % (p.m_strInstrumentID, p.m_strExchangeID)
        out[code] = (p.m_nVolume, p.m_nCanUseVolume, p.m_dOpenPrice)
    return out


def get_capital():
    acc = get_trade_detail_data(ACCOUNT, "stock", "account")
    if not acc:
        return 0.0, 0.0
    return min(acc[0].m_dBalance, MAX_CAPITAL), acc[0].m_dAvailable


def ticks(ContextInfo, codes):
    """{代码: (最新价, 今日有成交, 涨停价, 跌停价)}"""
    out = {}
    full = ContextInfo.get_full_tick(list(codes)) if codes else {}
    for code in codes:
        t = full.get(code) or {}
        detail = ContextInfo.get_instrumentdetail(code) or {}
        out[code] = (float(t.get("lastPrice") or 0), float(t.get("volume") or 0) > 0,
                     float(detail.get("UpStopPrice") or 0), float(detail.get("DownStopPrice") or 0))
    return out


def order(ContextInfo, code, side, volume, price, reason):
    print("[%s] %s %s %d 股 @ %.2f（%s）%s" % (STRATEGY_NAME, side, code, volume, price, reason,
                                            "【空跑未下单】" if DRY_RUN else ""))
    if DRY_RUN:
        return
    op = 23 if side == "买" else 24
    passorder(op, 1101, ACCOUNT, code, 11, price, volume, STRATEGY_NAME, 2, STRATEGY_NAME, ContextInfo)


def daily_check(ContextInfo, today):
    """09:31：ST、止损、止盈每天查；调仓日加上淘汰卖出，卖单成交后再买"""
    g.phase = "checked"
    g.rebalance_today = is_rebalance_day(trading_days(ContextInfo), today) and not g.stale
    holdings = get_holdings(ContextInfo)
    names = dict((c, ContextInfo.get_stock_name(c)) for c in holdings)
    held_st = set(c for c in holdings if is_st_name(names[c]))
    q = ticks(ContextInfo, holdings)

    view = dict((c, (h[1], h[2], q[c][0])) for c, h in holdings.items())
    sells = plan_sells(view, g.ranks, held_st, g.rebalance_today or not holdings)
    sells.update(dict((c, r) for c, r in g.pending_exit.items() if c in holdings and c not in sells))
    g.pending_exit = {}

    for code, reason in sells.items():
        _, can_sell, _ = holdings[code]
        price, traded, _, down = q[code]
        if can_sell <= 0 or not traded or not price or (down and price <= down + 0.001):
            g.pending_exit[code] = reason              # 跌停、停牌、T+1：明天再卖
            continue
        order(ContextInfo, code, "卖", can_sell, round_price(max(price * (1 - PRICE_ADD), down or 0)), reason)
        g.planned_sells.add(code)
        if reason == "止盈":
            g.tp_blocked[code] = REENTRY_DAYS

    g.rebalance_today = g.rebalance_today or (not holdings and not g.stale)
    g.sell_sent_at = _dt.datetime.now() if sells else None
    print("[%s] %s：持仓 %d 只，卖出 %d 只%s" % (STRATEGY_NAME, today, len(holdings), len(sells),
                                          "，今天是调仓日" if g.rebalance_today else ""))


def try_buy(ContextInfo):
    """调仓日：卖单处理完（或等满 BUY_WAIT_SECONDS）后补足到 TOP_K 只"""
    if g.sell_sent_at:
        waited = (_dt.datetime.now() - g.sell_sent_at).total_seconds()
        active = [o for o in get_trade_detail_data(ACCOUNT, "stock", "order")
                  if o.m_nOrderStatus in (48, 49, 50, 51, 52, 55)]
        if active and waited < BUY_WAIT_SECONDS:
            return
        if not active and waited < CASH_SETTLE_SECONDS:
            return
    g.phase = "bought"

    capital, available = get_capital()
    if capital <= 0:
        return
    count, value = position_plan(capital)
    holdings = get_holdings(ContextInfo)
    if DRY_RUN:
        holdings = dict((c, h) for c, h in holdings.items() if c not in g.planned_sells)
    need = count - len(holdings)
    if need <= 0:
        return

    candidates = [c for c in sorted(g.ranks, key=lambda c: g.ranks[c])
                  if c not in holdings and g.tp_blocked.get(c, 0) <= 0][: need * 5]
    q = ticks(ContextInfo, candidates)
    bought = 0
    for code in candidates:
        if bought >= need:
            break
        if is_st_name(ContextInfo.get_stock_name(code)):
            continue
        price, traded, up, _ = q[code]
        if not traded or not price or (up and price >= up - 0.001):
            continue
        budget = min(value, available)
        if price * 100 > budget:
            continue
        volume = int(budget / price / 100) * 100
        if volume < 100 or price * volume < MIN_ORDER_VALUE:
            continue
        order(ContextInfo, code, "买", volume, round_price(min(price * (1 + PRICE_ADD), up or 1e9)), "补仓")
        available -= price * volume * 1.0005
        bought += 1
    print("[%s] 计划买入 %d 只，报出 %d 只" % (STRATEGY_NAME, need, bought))
