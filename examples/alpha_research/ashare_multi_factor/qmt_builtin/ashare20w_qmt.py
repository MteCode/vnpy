# coding: utf-8
# ruff: noqa: UP009, UP031, E741, F821, N803, B905  （passorder、get_trade_detail_data 等由 QMT 注入）
"""
ashare20w 多因子策略 —— 大 QMT 内置 Python 版（当前预算 5 万，保留旧策略名兼容委托和净值状态）

选股和交易全部在 QMT 内部完成，运行时不读写任何文件，也不与任何外部进程通信；
日线由 QMT 自己的 download_history_data 在每天收盘后补到当天。

与本地版（run_walkforward.py 生成信号 + live_strategy.py 交易）的对应关系
------------------------------------------------------------------
信号：43 个日线量价因子（ashare_dataset.py）在剔除 ST 后的截面上排序归一化到 [-0.5, 0.5]，
      按当年因子权重（训练期 RankIC，写死在 WEIGHTS 里）加权，得分 = Σ w·r / Σ|w|。
      行情用 QMT 等比后复权日线（back_ratio），停牌日（成交量为 0）不计入，与实验室数据一致。
      TWO_STAGE = True 时两段式选股：上面的得分只用来排雷（取前 60%、当天成交额够的），
      池子里按 Amihud 非流动性和 20 日成交额（小的在前）选，对应本地 two_stage_signal.py --source lab。
交易：每天 09:31 检查一次（与本地实盘相同）：
      - 持仓 ST：当天卖出
      - 止损：最新价 ≤ 成本 × (1 + STOP_LOSS) 卖出
      - 止盈：最新价 ≥ 成本 × (1 + TAKE_PROFIT) 卖出
      - 补仓：非调仓日 09:31 持仓不足目标只数的，按排名补满（止损止盈卖掉的第二天补上；当天新卖出的再过一天补）。
        止损止盈卖掉的当天和第二天都不买（排名往下顺延），第三天起可以再买
      - 调仓日（每 REBALANCE_DAYS 个交易日）：卖出已不在股票池的、排名掉出前 15 的最多 N_DROP 只，
        逐笔核对卖单成交后按排名补足到 TOP_K 只，未确认不补买，
        单只 = min(资金 × 95% / 10, 资金 × 15%)；FULL_SWITCH_DAY 当天不限 N_DROP（2026-11-13 一次换成两段式选股）
      - 委托价是保护限价（买 = 卖一 × 1.01 向下取整到分、卖 = 买一 × 0.99 向上取整到分，在交易所 ±2% 价格笼子的中间），
        交易所按盘口价成交，实际成交价看 QMT「成交」
      - 调仓日启动后在首个可交易回调执行，已有委托须逐笔确认后只补买；非调仓日 10:00 后启动只检查风险
      - 策略资金 = min(管理股票市值 + 账户可用现金, MAX_CAPITAL)，当前上限 5 万
      - 组合回撤：每个交易日收盘后算一次策略净值，从最高点回撤 DD_LIMIT 的，下一个交易日 09:31 全部卖出，
        空仓 DD_COOLDOWN_DAYS 个交易日，之后按当时的净值重算最高点、按排名买回（与回测 RiskManager 逐日一致）
预览：每天收盘后补完日线、以及调仓日 09:20，打印预计卖出、买入哪些股票（只打印，不下单）
数据：交易日 15:35 后强制下载近 15 天，08:00 独立复核上个交易日及之前的日线，缺失则补；
      每次按沪深分别检查最近 5 个交易日。盘中仅在调仓日缺信号时分批补历史，先做风险检查

与本地版的差异（没有文件可存状态）
--------------------------------
- 调仓日按交易日历推算：从 REBALANCE_ANCHOR 起每 REBALANCE_DAYS 个交易日一次
- "已触发待卖"名单只存在内存里，重启 QMT 策略会清空（第二天按价格重新判断）
- "上一交易日止损止盈卖掉的"名单也只存在内存里：卖出当晚或第二天 09:31 前重启的话，第二天排名靠前的可能买回
- 账户里的主板、创业板个股都视为本策略持仓（QMT 持仓不区分策略）；ETF、可转债、科创板等持仓不碰
- 组合净值、最高点、清仓触发日每天收盘用 QMT 自带的 save_py_key 存到 QMT 服务器，启动时用 get_py_key 读回来接着算（2026-11-10 实测重启后还在），
  不读写本地文件。读不到记录、账户又空仓的，不知道是否在清仓期，先等 DD_COOLDOWN_DAYS 个交易日再买

使用
----
1. 首次运行前在 QMT「数据管理」里补充板块数据、沪深 A 股日线（一年以上）。之后策略每天收盘后自动补，
   QMT 和策略要开着；收盘后没开着的，次日 08:30 前启动也会补，否则在「数据管理」手动补
2. 新建 Python 策略，粘贴本文件；主图选 000300.SH、周期日线即可（实时运行时 QMT 随每个 tick 约 3 秒调用一次 handlebar，与周期无关）
3. 一律实盘：在「模型交易」里运行，选资金账号（ACCOUNT 留空即用界面选的），运行模式选「实盘」，只留这一个实例。
   不用模拟模式、不在编辑器里点「运行」：这两种 passorder 都只出信号、不报单（2026-11-05 实测）；
   下单后查不到委托时日志报警，当天不再下单
4. 每年 1 月用本地 export_qmt_weights.py 生成当年权重，替换 WEIGHTS 段

运行环境：QMT 官方 Python 3.12（自带 pandas，get_market_data_ex 需要它）。不支持 Python 3.6。
因子计算只用标准库 math，与本地 vnpy 表达式逐个核对过。
"""

import datetime as _dt
import json
import math
import sys

# ======================================================================
# 参数
# ======================================================================
ACCOUNT = ""                       # 留空：用「模型交易」里选的资金账号（QMT 注入的 account）；在策略编辑器里点「运行」时必须填
STRATEGY_NAME = "ashare20w"
DRY_RUN = False                    # 一律实盘下单。True 只打印不下单，仅供排查，不要用来"先空跑"
# 核对用：填一个交易日（如 "20261023"），启动时用该日及以前的日线算一次信号并打印前 20，与本地信号对比。
# 只打印，不影响交易；核对完改回 ""
VERIFY_SIGNAL_DAY = ""

MAX_CAPITAL = 50000.0              # 用户资金预算 5 万；限制新增买入，不自动卖出旧持仓
TOP_K = 10                         # 持仓数
N_DROP = 2                         # 每次调仓最多淘汰数
FULL_SWITCH_DAY = "20261113"       # 只在这一天调仓时不限淘汰只数：排名前 15 以外的全卖、补满 10 只（一次换成两段式选股）；其余调仓日照常
BUFFER_RATIO = 1.5                 # 排名缓冲：掉出前 TOP_K × 1.5 才淘汰
REBALANCE_DAYS = 5                 # 调仓周期（交易日）
REBALANCE_ANCHOR = "20261106"      # 调仓锚点，此后每 5 个交易日一次（原 20261022；11-05 运行模式选错没报单，改 11-06 补调）
CASH_RATIO = 0.95
MAX_WEIGHT = 0.15
MIN_ORDER_VALUE = 2000.0            # 5 万/10 只时每只约 4750；最低委托须低于单票预算
BUY_FEE_RATE = 0.0005              # 仅作买单预算预留，非已核实客户费率
BUY_MIN_FEE = 5.0
BUY_TRANSFER_RATE = 0.00001
STOP_LOSS = -0.08
TAKE_PROFIT = 0.25
DD_LIMIT = -0.15                   # 组合回撤清仓线：策略净值从最高点回撤这么多，下一个交易日 09:31 全部卖出
DD_COOLDOWN_DAYS = 10              # 清仓后空仓多少个交易日，之后按当时的净值重算最高点、买回
DD_SNAPSHOT_TIME = "1505"          # 每个交易日收盘后从这个时点起记一次策略净值（只看收盘价判断，与回测一致）
DD_MAX_DAY_MOVE = 0.25             # 日收益异常则保留上次有效断点
DD_SELL_REASON = "组合回撤清仓"
DD_STATE_KEY = "ashare20w_dd_state"   # 组合回撤的状态用 QMT 自带的 save_py_key 存到 QMT 服务器，重启后读回来接着算（QMT 策略不能读写本地文件）
DD_REPAIR = None                 # 仅由本地核账工具在单独的 NEW 副本注入
PERF_HISTORY = None              # 仅用于收益展示，NEW 副本由本地归档注入已核对的收盘基准
DD_STATE_IGNORE_UP_TO = ""         # 要清掉存的状态时填一个日期（如 "20261120"）：这天及以前存的不用，之后存的照常用，不用改回来
DD_EMPTY_START_BUILD = False       # 读不到存的状态、账户又空仓时：False 先等 DD_COOLDOWN_DAYS 个交易日再买（可能正在清仓期），True 当天建仓
PRICE_ADD = 0.01                   # 保护限价：买 = 卖一 +1%、卖 = 买一 -1%。价格笼子是 ±2%，取中间：报单到达时盘口上下变动 1% 以内都在笼子里且能成交。交易所按盘口价成交，不是按限价
CHECK_TIME = "0931"                # 每天检查时点
CHECK_DEADLINE = "1000"            # 仅限制非调仓日的晚启动
CATCHUP_DEADLINE = "1457"          # 与策略连续交易时段结束一致，午休和收盘集合竞价不报单
STARTUP_HISTORY_BATCH = 20         # 每次行情回调最多下载的股票数
SIGNAL_TIME = "0920"               # 每天开盘前算信号的时点（用到前一交易日收盘）
UPDATE_TIME = "1535"               # 收盘后从这个时点起自动补日线（交易日 08:30 到这个时点之间不补）
UPDATE_RECHECK_TIME = "0800"       # 独立复核，不沿用昨晚的成功标记
UPDATE_CHECK_SESSIONS = 5          # 按交易日历逐日核对两市覆盖率
UPDATE_DAYS_BACK = 15              # 补最近多少个自然日（覆盖长假和漏补的几天）
UPDATE_RETRY_MINUTES = 10          # 补完还不全时，隔多久再试
UPDATE_MAX_TRIES = 6               # 每个补数窗口的尝试上限
BUY_WAIT_SECONDS = 600             # 卖单最长等多久再买（2026-11-06 柜台 2.5 分钟才报出、3 分钟才成交）
CASH_SETTLE_SECONDS = 30           # 卖单全部完结后再等这么久，让资金和持仓回报到位
ACTIVE_ORDER_STATUS = (48, 49, 50, 51, 52, 55)   # 委托未完结：未报、待报、已报、已报待撤、部成待撤、部成
ORDER_FILLED = 56                  # 委托状态：已成
ORDER_CHECK_SECONDS = 10           # 下单后隔多久核对委托是否报到了账户
# 两段式选股（2026-11-06 研究，见 STRATEGY.md）：现行得分排名前 POOL_KEEP、当天成交额够的股票进池子，
# 池子里按 Amihud 非流动性（大的在前）和 20 日成交额（小的在前）的平均排名选。False 时按现行得分选（11-13 以前的选股方式）
TWO_STAGE = True                   # 2026-11-09 用户决定切换，11-13 调仓日起生效
POOL_KEEP = 0.6
POOL_MIN_AMOUNT = 5000000.0        # 进池子的当天成交额下限（元），与回测 min_turnover 一致
POOL_FACTORS = (("amihud_20", 1.0), ("amount_20", -1.0))
POOL_TIE = 1e-6                    # 池内得分相同时按现行得分排（与本地 two_stage_signal.py 一致）
HISTORY_DAYS = 260                 # 取多少个交易日的日线（最长窗口 120 日 + 余量）
MIN_COVERAGE = 0.9                 # 有日线的股票不到股票池的这个比例（如深市没下载）：不调仓
MARKET_SECTOR = "沪深A股"
BENCHMARK = "000300.SH"

# ======================================================================
# 当年因子权重（训练期 RankIC）。由本地 export_qmt_weights.py 生成，勿手改
# ======================================================================
# WEIGHTS-BEGIN
WEIGHTS_YEAR = 2026
WEIGHTS = {
    "ivol_60": -0.08072736097258199,
    "amp_20": -0.07632213042103636,
    "ln_amount_20": -0.07610919074591328,
    "vol_20": -0.07542816983457346,
    "max_ret_20": -0.07302988138821472,
    "vol_60": -0.06908981772875535,
    "klen": -0.06849854585028002,
    "vol_5": -0.06753438181079853,
    "intraday_20": -0.06307094927768983,
    "bias_60": -0.05939023407003891,
    "corr_mkt_60": 0.059012026973211736,
    "corr_pv_20": -0.056936437709623956,
    "ret_20": -0.05575199484075594,
    "corr_rv_20": -0.05077757089612378,
    "ret_60": -0.048839176029959686,
    "bias_20": -0.04753012683583526,
    "vstd_20": -0.04686120892362496,
    "slope_20": -0.046756081458148586,
    "updown_vol_20": -0.046511053023093045,
    "sharpe_mom_20": -0.045262567204778455,
    "illiq_20": 0.042260110233089405,
    "min_ret_20": 0.041466165225442074,
    "ret_10": -0.04119722017427868,
    "ret_120": -0.039427347814571266,
    "rsi_14": -0.034607961755408666,
    "ret_5": -0.033769366171732505,
    "amount_ratio_5": -0.03251965559584968,
    "volume_ratio": -0.029153795310048764,
    "bias_5": -0.0264874673984566,
    "rsv_20": -0.02368904742012476,
    "gap_20": 0.02140436833867528,
    "cvwap_20": -0.021009708317078112,
    "up_ratio_20": -0.020242113524037375,
    "kmid": -0.018815447836227336,
    "wvma_20": -0.018320735337321724,
    "resi_20": -0.01455020054738373,
    "mom_120_20": -0.010503471033170885,
    "ret_1": -0.010484099772779736,
    "beta_60": -0.0077104182384748095,
    "cvwap": -0.007162157713115052,
    "kup": -0.005344197615655539,
}
# WEIGHTS-END


# ======================================================================
# 因子计算（纯 Python，可在本地导入测试）
# ======================================================================
EPS = 1e-12
NAN = float("nan")
INF = float("inf")
TAIL = 125                       # 最长回看：ret_120/mom_120_20 要 121 个收盘价


def _nan(x):
    return x != x


def _bad(x):
    return x != x or x == INF or x == -INF


def _valid(t):
    return [v for v in t if not _bad(v)]


def _mean(t):
    return sum(t) / len(t) if t else NAN


def _pstd(t):
    if not t:
        return NAN
    m = sum(t) / len(t)
    return math.sqrt(sum((v - m) * (v - m) for v in t) / len(t))      # 总体标准差（ddof=0）


def ts_mean(x, w):
    return _mean(_valid(x[-w:]))


def ts_std(x, w):
    return _pstd(_valid(x[-w:]))


def ts_max(x, w):
    t = _valid(x[-w:])
    return max(t) if t else NAN


def ts_min(x, w):
    t = _valid(x[-w:])
    return min(t) if t else NAN


def ts_sum(x, w):
    """窗口内必须有 w 个有效值，否则为空（与 polars rolling_sum 默认一致）"""
    if len(x) < w:
        return NAN
    t = x[-w:]
    if any(_nan(v) for v in t):
        return NAN
    return sum(t)


def ts_corr(x, y, w):
    pairs = [(a, b) for a, b in zip(x[-w:], y[-w:]) if not (_bad(a) or _bad(b))]
    if len(pairs) < 2:
        return NAN
    n = float(len(pairs))
    ma = sum(a for a, _ in pairs) / n
    mb = sum(b for _, b in pairs) / n
    va = sum((a - ma) ** 2 for a, _ in pairs) / n
    vb = sum((b - mb) ** 2 for _, b in pairs) / n
    if va <= 0 or vb <= 0:
        return NAN
    cov = sum((a - ma) * (b - mb) for a, b in pairs) / n
    return cov / math.sqrt(va * vb)


def _regression(y, w):
    """最近 w 个值对 x = 0..w-1 回归：(slope, intercept, r2)；不足 w 个有效值为空"""
    if len(y) < w:
        return NAN, NAN, NAN
    t = y[-w:]
    if any(_nan(v) for v in t):
        return NAN, NAN, NAN
    n = float(w)
    sum_x = n * (n - 1) / 2
    sum_x2 = (n - 1) * n * (2 * n - 1) / 6
    sum_y = sum(t)
    sum_xy = sum(i * v for i, v in enumerate(t))
    slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x)
    mean_x = (n - 1) / 2
    mean_y = sum_y / n
    intercept = mean_y - slope * mean_x
    var_x = sum_x2 / n - mean_x * mean_x
    var_y = sum((v - mean_y) ** 2 for v in t) / n
    cov = sum_xy / n - mean_x * mean_y
    r2 = cov * cov / (var_x * var_y) if var_y > 0 else NAN
    return slope, intercept, r2


def _div(a, b):
    if _nan(a) or _nan(b) or b == 0:
        return NAN
    return a / b


def _ret(c, w):
    return c[-1] / c[-1 - w] - 1 if len(c) > w else NAN


def stock_factors(o, h, l, c, v, a, mkt):
    """
    一只股票最后一个交易日的 43 个因子值，外加两段式选股用的 amount_1、amount_20、amihud_20

    o/h/l/c：等比后复权价；v：成交量；a：成交额（元）；mkt：同一批交易日的全市场等权日收益。
    均为按交易日先后排列、已去掉停牌日的列表。定义与 ashare_dataset.py 一一对应。
    """
    o, h, l, c, v, a, mkt = o[-TAIL:], h[-TAIL:], l[-TAIL:], c[-TAIL:], v[-TAIL:], a[-TAIL:], mkt[-TAIL:]
    n = len(c)
    cp = [NAN] + c[:-1]
    r1 = [_div(c[i], cp[i]) - 1 for i in range(n)]
    abs_r1 = [abs(x) for x in r1]
    f = {}

    for w in (1, 5, 10, 20, 60, 120):
        f["ret_%d" % w] = _ret(c, w)
    f["mom_120_20"] = c[-21] / c[-121] - 1 if n > 120 else NAN
    f["sharpe_mom_20"] = _ret(c, 20) / (ts_std(r1, 20) + EPS)

    for w in (5, 20, 60):
        f["vol_%d" % w] = ts_std(r1, w)
    f["amp_20"] = ts_mean([_div(h[i] - l[i], cp[i]) for i in range(n)], 20)
    f["max_ret_20"] = ts_max(r1, 20)
    f["min_ret_20"] = ts_min(r1, 20)
    pos_r1 = [0.0 if _nan(x) else max(x, 0.0) for x in r1]           # 与 ts_greater(x, 0) 一致：缺失记 0
    f["updown_vol_20"] = ts_sum(pos_r1, 20) / (ts_sum(abs_r1, 20) + EPS)

    f["ln_amount_20"] = math.log(ts_mean(a, 20) + 1)
    f["amount_ratio_5"] = ts_mean(a, 5) / (ts_mean(a, 20) + EPS)
    f["volume_ratio"] = v[-1] / (ts_mean(v, 20) + EPS)
    f["illiq_20"] = ts_mean([abs_r1[i] / (a[i] + 1) for i in range(n)], 20) * 1e8
    f["vstd_20"] = ts_std(v, 20) / (ts_mean(v, 20) + EPS)

    f["corr_pv_20"] = ts_corr(c, v, 20)
    vp = [NAN] + v[:-1]
    f["corr_rv_20"] = ts_corr(r1, [_div(v[i], vp[i]) for i in range(n)], 20)
    rv = [abs_r1[i] * v[i] for i in range(n)]
    f["wvma_20"] = ts_std(rv, 20) / (ts_mean(rv, 20) + EPS)

    for w in (5, 20, 60):
        f["bias_%d" % w] = c[-1] / (ts_mean(c, w) + EPS) - 1
    lo, hi = ts_min(l, 20), ts_max(h, 20)
    f["rsv_20"] = (c[-1] - lo) / (hi - lo + EPS)
    slope, intercept, r2 = _regression(c, 20)
    f["slope_20"] = slope / c[-1]
    f["rsqr_20"] = r2
    f["resi_20"] = (c[-1] - (slope * 19 + intercept)) / c[-1]
    d = [c[i] - cp[i] for i in range(n)]
    pos_d = [0.0 if _nan(x) else max(x, 0.0) for x in d]
    f["rsi_14"] = ts_sum(pos_d, 14) / (ts_sum([abs(x) for x in d], 14) + EPS)
    # 平盘日复权价末位可能有浮点误差（如 26.134228967887164 -> ...168），会被算成上涨。
    # 本地版在归一化后的价格上比较，约 1% 的股票在这一项上与本地差一天；权重很小，对排名影响可忽略
    f["up_ratio_20"] = ts_mean([NAN if _nan(cp[i]) else (1.0 if c[i] > cp[i] else 0.0) for i in range(n)], 20)

    f["kmid"] = (c[-1] - o[-1]) / (o[-1] + EPS)
    f["klen"] = (h[-1] - l[-1]) / (o[-1] + EPS)
    f["kup"] = (h[-1] - max(o[-1], c[-1])) / (h[-1] - l[-1] + EPS)
    f["klow"] = (min(o[-1], c[-1]) - l[-1]) / (h[-1] - l[-1] + EPS)
    f["gap_20"] = ts_mean([_div(o[i], cp[i]) - 1 for i in range(n)], 20)
    f["intraday_20"] = ts_mean([c[i] / (o[i] + EPS) - 1 for i in range(n)], 20)
    vwap = [_div(a[i], v[i]) for i in range(n)]
    vwp = [NAN] + vwap[:-1]
    cv = [r1[i] - (_div(vwap[i], vwp[i]) - 1) for i in range(n)]
    f["cvwap"] = cv[-1]
    f["cvwap_20"] = ts_mean(cv, 20)

    sm = ts_std(mkt, 60)
    f["beta_60"] = ts_corr(r1, mkt, 60) * ts_std(r1, 60) * sm / (sm * sm + EPS)
    f["corr_mkt_60"] = ts_corr(r1, mkt, 60)
    f["ivol_60"] = ts_std([r1[i] - mkt[i] for i in range(n)], 60)

    # 两段式选股用（不进 WEIGHTS）：当天成交额、20 日成交额、Amihud 非流动性（20 日 |日收益| 之和 / 成交额之和）
    f["amount_1"] = a[-1]
    f["amount_20"] = ts_sum(a, 20)
    f["amihud_20"] = _div(ts_sum(abs_r1, 20), f["amount_20"])

    for k in f:
        if _bad(f[k]):
            f[k] = NAN
    return f


def clean_bars(bar):
    """去掉停牌日（成交量或收盘价为 0）。bar：{"dates", "open", "high", "low", "close", "volume", "amount"} 各为列表"""
    keep = [i for i in range(len(bar["dates"])) if bar["close"][i] > 0 and bar["volume"][i] > 0]
    return dict((k, [bar[k][i] for i in keep]) for k in bar)


def market_returns(bars):
    """全市场等权日收益：每个交易日对当天有K线的股票的日收益取平均（含 ST，与本地一致）"""
    total, count = {}, {}
    for bar in bars.values():
        c, dates = bar["close"], bar["dates"]
        for i in range(1, len(c)):
            total[dates[i]] = total.get(dates[i], 0.0) + c[i] / c[i - 1] - 1
            count[dates[i]] = count.get(dates[i], 0) + 1
    return dict((d, total[d] / count[d]) for d in total)


def compute_factor_table(bars, signal_day):
    """signal_day 当天有K线的全部股票的因子：{代码: {因子: 值}}。bars 已经过 clean_bars，只含 signal_day 及以前"""
    mkt = market_returns(bars)
    out = {}
    for code, bar in bars.items():
        if len(bar["dates"]) < 2 or bar["dates"][-1] != signal_day:
            continue
        m = [mkt.get(d, NAN) for d in bar["dates"]]
        out[code] = stock_factors(bar["open"], bar["high"], bar["low"], bar["close"],
                                  bar["volume"], bar["amount"], m)
    return out


def _avg_rank(values):
    """平均名次（1 起，与 pandas/polars rank(method="average") 一致）：{键: 名次}"""
    items = sorted(values.items(), key=lambda kv: kv[1])
    ranks = {}
    i = 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and items[j + 1][1] == items[i][1]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[items[k][0]] = avg
        i = j + 1
    return ranks


def score_table(factors, weights):
    """
    截面排序归一化到 [-0.5, 0.5]（缺失记 0），按权重合成：Σ w·r / Σ|w|

    factors：{代码: {因子: 值}}，应已剔除 ST。返回按得分从高到低排列的 [(代码, 得分)]。
    """
    total = sum(abs(w) for w in weights.values())
    score = dict.fromkeys(factors, 0.0)
    for name, w in weights.items():
        vals = dict((code, f[name]) for code, f in factors.items() if name in f and not _nan(f[name]))
        cnt = len(vals)
        if cnt <= 1:
            continue
        for code, r in _avg_rank(vals).items():
            score[code] += ((r - 1) / (cnt - 1) - 0.5) * w
    return sorted(((c, s / total) for c, s in score.items()), key=lambda x: -x[1])


def _pct_ranks(values):
    """{键: 截面排名归一到 0~1}（平均名次；与本地 cs_rank 一致，只有 1 个时为 0）"""
    d = float(max(len(values) - 1, 1))
    return dict((k, (r - 1) / d) for k, r in _avg_rank(values).items())


def two_stage_scores(scores, factors, keep=POOL_KEEP, min_amount=POOL_MIN_AMOUNT, pool_factors=POOL_FACTORS):
    """
    两段式得分，与本地 two_stage_signal.two_stage 逐只一致

    scores：score_table 的结果 [(代码, 现行得分)]；factors：{代码: {因子: 值}}（含 amount_1 当天成交额）。
    池子 = 当天成交额 >= min_amount 的股票里现行得分排名前 keep 的。
    池内得分 = 1 + 各因子（乘方向）池内排名的平均 + POOL_TIE × 池内现行得分排名（因子全缺的为 0.5）；
    池外得分 = 现行得分在全部股票里的排名 - 1。返回按得分从高到低排列的 [(代码, 得分)]
    """
    comp = dict(scores)
    liquid = dict((c, s) for c, s in comp.items() if factors[c].get("amount_1", 0) >= min_amount)
    pool = set(c for c, r in _pct_ranks(liquid).items() if r >= 1 - keep)
    total, count = dict.fromkeys(pool, 0.0), dict.fromkeys(pool, 0)
    for name, sign in pool_factors:
        vals = dict((c, factors[c][name] * sign) for c in pool if not _bad(factors[c].get(name, NAN)))
        for c, r in _pct_ranks(vals).items():
            total[c] += r
            count[c] += 1
    pool_comp = _pct_ranks(dict((c, comp[c]) for c in pool))
    every = _pct_ranks(comp)
    out = {}
    for c in comp:
        if c in pool:
            inner = total[c] / count[c] if count[c] else -0.5
            out[c] = 1 + (inner + POOL_TIE * pool_comp[c])
        else:
            out[c] = every[c] - 1
    return sorted(out.items(), key=lambda x: -x[1])


def is_st_name(name):
    if not name:
        return False
    return "ST" in name.upper() or "退" in name


def is_excluded_board(code):
    """剔除科创板、北交所"""
    return code.startswith(("688", "689")) or code.endswith(".BJ")


def is_strategy_stock(code):
    """本策略管理的品种：沪市主板 60xxxx、深市主板 00xxxx、创业板 30xxxx。ETF、可转债、科创板等持仓不碰"""
    return (code.endswith(".SH") and code.startswith("60")) or (code.endswith(".SZ") and code.startswith(("00", "30")))


# ======================================================================
# 交易规则（纯函数，可在本地测试）
# ======================================================================
def position_plan(capital):
    """(目标持仓数, 含费用的单只买入预算)；不为最低委托突破单股上限"""
    if _bad(capital) or capital <= 0:
        return 0, 0.0
    capital = min(capital, MAX_CAPITAL)
    budget = capital * CASH_RATIO
    count = max(1, min(TOP_K, int(budget / MIN_ORDER_VALUE)))
    value = min(budget / count, capital * MAX_WEIGHT)
    if value < MIN_ORDER_VALUE:
        return 0, 0.0
    return count, value


def buy_cash_needed(price, volume):
    """按保护限价预留成交金额及估算买入费用"""
    amount = price * volume
    return amount + max(amount * BUY_FEE_RATE, BUY_MIN_FEE) + amount * BUY_TRANSFER_RATE


def buy_volume(price, budget):
    """按申报限价和费用算 100 股整数手；买不起则顺延，不强行突破预算"""
    if _bad(price) or _bad(budget) or price <= 0 or budget <= 0:
        return 0
    volume = int(budget / price / 100) * 100
    while volume > 0 and buy_cash_needed(price, volume) > budget:
        volume -= 100
    return volume if volume >= 100 and price * volume >= MIN_ORDER_VALUE else 0


def pending_buy_reserve(orders, holdings):
    """未完结买单及已成交但持仓未到的买单，保守预留整笔金额；字段不足返回 None"""
    reserve = 0.0
    for item in orders:
        if getattr(item, "m_nOffsetFlag", None) != 48:
            continue
        code = "%s.%s" % (item.m_strInstrumentID, item.m_strExchangeID)
        status = item.m_nOrderStatus
        if status == ORDER_FILLED and code in holdings:
            continue
        active = status in ACTIVE_ORDER_STATUS or status == ORDER_FILLED
        traded = getattr(item, "m_nVolumeTraded", None)
        if not active and (code in holdings or traded == 0 or status == 57):
            continue
        volume = getattr(item, "m_nVolumeTotalOriginal", None) if active else traded
        price = getattr(item, "m_dLimitPrice", None)
        if volume is None or price is None or _bad(float(price)) or volume <= 0 or price <= 0:
            return None
        reserve += buy_cash_needed(price, volume)
    return reserve


def buy_count(count, holdings, selling, buying):
    """
    还要买几只：目标只数 -（持仓里不在卖的 + 还没进持仓的买单）

    selling：今天已全部成交的卖单代码（持仓回报可能比委托回报晚几秒，还在持仓里的也按卖掉算）；buying：未完结买单的代码
    """
    kept = [c for c in holdings if c not in selling]
    pending = [c for c in buying if c not in holdings]
    return max(0, count - len(kept) - len(pending))


def refill_count(capital, held):
    """非调仓日要补几只：开盘时持仓比目标只数少几只。今天新卖出的不算（第二天再补，与回测一致）"""
    return max(0, position_plan(capital)[0] - held) if capital > 0 else 0


def just_exited(exited, signal_day):
    """上一个交易日（信号日）止损止盈卖掉的股票，今天买入时跳过。exited：{代码: 卖出日期}"""
    return set(c for c, d in exited.items() if d == signal_day)


def halt_elapsed(trading_days, today, fire_day):
    """today 是组合回撤清仓触发日之后第几个交易日；没有触发或日期不在日历里返回 None"""
    if not fire_day or fire_day not in trading_days or today not in trading_days:
        return None
    return trading_days.index(today) - trading_days.index(fire_day)


def in_drawdown_halt(trading_days, today, fire_day):
    """今天开盘是否在清仓期：触发日之后第 1 ~ DD_COOLDOWN_DAYS 个交易日全部卖出、不买入"""
    elapsed = halt_elapsed(trading_days, today, fire_day)
    return elapsed is not None and 0 < elapsed <= DD_COOLDOWN_DAYS


def encode_dd_state(index, peak, fire_day, last):
    """存到 QMT 服务器的文本：版本|净值|最高点|清仓触发日|上次收盘日期|持仓市值|策略资金|代码:数量,代码:数量"""
    day, value, capital, volumes = last
    return "1|%.10f|%.10f|%s|%s|%.2f|%.2f|%s" % (index, peak, fire_day, day, value, capital,
                                                  ",".join("%s:%d" % (c, volumes[c]) for c in sorted(volumes)))


def decode_dd_state(text):
    """encode_dd_state 的反函数：(净值, 最高点, 清仓触发日, (日期, 持仓市值, 策略资金, {代码: 数量}))；格式不对返回 None"""
    try:
        version, index, peak, fire_day, day, value, capital, items = text.split("|")
        index, peak, value, capital = float(index), float(peak), float(value), float(capital)
        volumes = dict((c, int(v)) for c, v in (x.split(":") for x in items.split(",") if x))
    except ValueError:
        return None
    if not all(math.isfinite(x) for x in (index, peak, value, capital)) or value < 0 or capital <= 0 or peak < index:
        return None
    if version != "1" or index <= 0 or peak <= 0 or len(day) != 8 or not day.isdigit() or (fire_day and not fire_day.isdigit()):
        return None
    return index, peak, fire_day, (day, value, capital, volumes)


def update_drawdown(index, peak, fire_day, day, rate, elapsed):
    """
    收盘后更新策略净值：(净值, 最高点, 清仓触发日)。与回测 RiskManager.update 同一规则

    elapsed：halt_elapsed 的结果。清仓期内不判断回撤；清仓期最后一天收盘按当时净值重算最高点
    """
    index *= 1 + rate
    if fire_day and elapsed is not None and elapsed < DD_COOLDOWN_DAYS:
        return index, peak, fire_day
    if fire_day:
        peak, fire_day = index, ""
    peak = max(peak, index)
    if index / peak - 1 <= DD_LIMIT:
        fire_day = day
    return index, peak, fire_day


def deals_net_cash(deals):
    """今天成交的现金净流入：卖出额 - 买入额 - 手续费。deals：[(代码, 是否卖出, 数量, 成交额, 手续费)]"""
    return sum((amount if sell else -amount) - fee for _, sell, _, amount, fee in deals)


def day_return(last_value, last_capital, value, net_cash):
    """当天策略收益率：(今天收盘市值 + 今天成交净流入 - 昨天收盘市值) / 昨天的策略资金"""
    return (value + net_cash - last_value) / last_capital


def volumes_match(last_volumes, deals, volumes):
    """昨天的持仓数量加减今天的成交，是否等于今天的持仓数量。对不上时当天盈亏算不准（送转股、手工划转、回报没到）"""
    expected = dict(last_volumes)
    for code, sell, volume, _, _ in deals:
        expected[code] = expected.get(code, 0) + (-volume if sell else volume)
    return all(expected.get(c, 0) == volumes.get(c, 0) for c in set(expected) | set(volumes))


def drop_limit(day):
    """day 这天调仓最多淘汰几只：FULL_SWITCH_DAY 当天不限（None），其余 N_DROP"""
    return None if day and day == FULL_SWITCH_DAY else N_DROP


def plan_sells(holdings, ranks, held_st, rebalance_day, n_drop=N_DROP):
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
        for code in outside[:n_drop]:
            sells[code] = "排名掉出前%d" % buffer_size
    return sells


def is_rebalance_day(trading_days, today, anchor=REBALANCE_ANCHOR, period=REBALANCE_DAYS):
    """today 距 anchor 的交易日数是 period 的整数倍"""
    if today not in trading_days or anchor not in trading_days:
        return False
    n = trading_days.index(today) - trading_days.index(anchor)
    return n >= 0 and n % period == 0


def next_rebalance(trading_days, today, anchor=REBALANCE_ANCHOR, period=REBALANCE_DAYS):
    """
    下一个调仓日（今天是调仓日就是今天）：(还差几个交易日, 日期)；锚点不在日历里返回 None

    QMT 交易日历只到今天，之后的日期按工作日推算，遇节假日顺延（差几个交易日不受影响）。
    锚点在今天以后时，下一个调仓日就是锚点
    """
    if anchor > today:
        return weekdays_between(today, anchor), anchor
    past = [d for d in trading_days if d <= today]
    if anchor not in past:
        return None
    n = len(past) - 1 - past.index(anchor)         # 最近一个交易日距锚点的交易日数
    if past[-1] == today:
        k = -n % period
    else:
        k = -(n + 1) % period + 1                  # 今天不是交易日：下一个交易日算第 1 天
    return k, add_weekdays(today, k)


def add_weekdays(day, k):
    """day 之后第 k 个工作日（k = 0 就是 day）"""
    d = _dt.datetime.strptime(day, "%Y%m%d")
    while k:
        d += _dt.timedelta(days=1)
        if d.weekday() < 5:
            k -= 1
    return d.strftime("%Y%m%d")


def rebalance_after(trading_days, day, anchor=REBALANCE_ANCHOR, period=REBALANCE_DAYS):
    """day 收盘之后的下一个调仓日：(day 之后第几个交易日, 日期)；推算不出返回 None"""
    nxt = next_rebalance(trading_days, day, anchor, period)
    if nxt and nxt[0] == 0:
        return period, add_weekdays(day, period)
    return nxt


def weekdays_between(start, end):
    """start 之后到 end（含）的工作日数"""
    d = _dt.datetime.strptime(start, "%Y%m%d")
    stop = _dt.datetime.strptime(end, "%Y%m%d")
    n = 0
    while d < stop:
        d += _dt.timedelta(days=1)
        if d.weekday() < 5:
            n += 1
    return n


def rebalance_note(trading_days, today, anchor=REBALANCE_ANCHOR):
    nxt = next_rebalance(trading_days, today, anchor)
    if nxt is None:
        return "锚点 %s 不在交易日历里，推算不出调仓日" % anchor
    if nxt[0] == 0:
        return "今天是调仓日"
    return "下次调仓 %s（再过 %d 个交易日，按工作日推算，遇节假日顺延）" % (nxt[1], nxt[0])


def bars_target_day(trading_days, today, hhmm, update_time=UPDATE_TIME):
    """现在应把日线补到哪天；交易日 08:30 到 update_time 之间返回空，不补（非交易日随时可补）"""
    if today in trading_days:
        if "0830" <= hhmm < update_time:
            return ""
        if hhmm >= update_time:
            return today
    past = [d for d in trading_days if d < today]
    return past[-1] if past else ""


def buy_limit(last, ask, up):
    """
    买单保护价：卖一 × (1 + PRICE_ADD) 向下取整到分，不超过涨停价；没有卖一时用最新价

    交易所价格笼子：连续竞价的买入价不得高于卖一的 102%（或卖一以上 10 个价位，取高的）。
    按最新价算的话，卖一低于最新价时会超出笼子，委托成交不了（被拒或挂着不动）
    """
    base = ask if ask > 0 else last
    limit = math.floor(base * (1 + PRICE_ADD) * 100 + 1e-6) / 100
    return min(limit, up) if up else limit


def sell_limit(last, bid, down):
    """卖单保护价：买一 × (1 - PRICE_ADD) 向上取整到分，不低于跌停价；没有买一时用最新价。原因同 buy_limit"""
    base = bid if bid > 0 else last
    limit = math.ceil(base * (1 - PRICE_ADD) * 100 - 1e-6) / 100
    return max(limit, down) if down else limit


# ======================================================================
# QMT 运行时（以下函数只在 QMT 里调用）
# ======================================================================
class G:
    pass


g = G()
g.dd_fire_day = ""                # 组合回撤清仓触发日；空 = 不在清仓期
g.dd_empty_wait = ""              # 重启时账户空仓、状态不明：从这天之后等 DD_COOLDOWN_DAYS 个交易日再买（只不买，不卖）
g.dd_state_known = True           # 重启前的状态是否已知（读到存的状态，或第一次检查之后为真）
g.dd_loaded = True                # 是否已成功读过 QMT 服务器（init 里置假）；读成功之前不保存，免得盖掉原来的记录


def injected_account():
    """QMT 在「模型交易」里按运行界面选的账号注入的变量 account（可能在模块全局，也可能在 builtins）；编辑器里「运行」时没有"""
    try:
        return str(account or "")
    except NameError:
        return ""


def init(ContextInfo):
    global ACCOUNT
    ACCOUNT = ACCOUNT or injected_account()
    g.disabled = not ACCOUNT
    if DD_REPAIR and ACCOUNT != DD_REPAIR["account"]:
        g.disabled = True
        print("[%s] 修复包账户不一致，策略不运行" % STRATEGY_NAME)
        return
    if g.disabled:
        print("[%s] 没有资金账号：在运行界面选择账号，或在 ACCOUNT 里填写。策略不运行" % STRATEGY_NAME)
        return
    print("[%s] 资金账号 ****%s" % (STRATEGY_NAME, ACCOUNT[-4:]))
    ContextInfo.set_account(ACCOUNT)
    g.dd_dirty = False
    g.perf = None
    g.perf_dirty = False
    g.repair_done = False
    g.account_check = None
    g.last_heartbeat = None
    g.day = ""
    g.ranks = {}
    g.signal_day = ""
    g.phase = "idle"              # idle -> checked -> bought
    g.sell_sent_at = None
    g.sells_done_at = None        # 第一次看到卖单全部完结的时刻
    g.rebalance_today = False
    g.refill_limit = None         # 非调仓日补仓最多买几只；None = 不限（调仓日、空仓建仓）
    g.exited = {}                 # {代码: 止损止盈卖出的日期}
    g.pending_exit = {}           # {代码: 原因}，跌停/停牌没卖掉的，次日继续
    g.planned_sells = set()       # 空跑时当作已卖出，用来算补仓数量
    g.stale = False               # 信号日不是上一个交易日：数据没补全，不调仓
    g.signal_tried = ""           # 上次尝试算信号的时分：失败时每 5 分钟重试一次
    g.bars_day = ""               # 日线已补到哪天
    g.bars_target = None          # (目标日, 核对窗口)，盘前不能复用盘后结果
    g.bars_tries = 0
    g.bars_tried_at = None
    g.order_check_at = None       # 到这个时刻核对委托是否报到了账户
    g.preview_day = ""            # 收盘后调仓预览已按哪天的日线打过
    g.dd_index = 1.0              # 策略净值：起点 1，按"当天盈亏 / 策略资金"累乘
    g.dd_peak = 1.0               # 净值最高点
    g.dd_fire_day = ""
    g.dd_empty_wait = ""
    g.dd_state_known = False
    g.dd_loaded = False
    g.dd_day = ""                 # 净值已记到哪天
    g.dd_last = None              # 上次收盘：(日期, 持仓市值, 策略资金, {代码: 数量})
    if sys.version_info < (3, 12):
        print("[%s] 当前是 Python %s，本策略需要 QMT 的 Python 3.12 环境" % (STRATEGY_NAME, sys.version.split()[0]))
    if not WEIGHTS:
        print("[%s] 没有因子权重：先用本地 export_qmt_weights.py 生成 WEIGHTS 段" % STRATEGY_NAME)
    print("[%s] 启动：资金上限 %.0f，%s" % (STRATEGY_NAME, MAX_CAPITAL, "只打印不下单" if DRY_RUN else "实盘下单"))
    try:
        ContextInfo.schedule_run(update_bars, _dt.datetime.now(), -1, _dt.timedelta(minutes=1), STRATEGY_NAME)
        print("[%s] 日线补数 V2：15:35 强制下载，08:00 独立复核，逐日核对最近 %d 个交易日"
              % (STRATEGY_NAME, UPDATE_CHECK_SESSIONS))
    except Exception as e:
        print("[%s] 注册定时器失败（%s: %s），日线要在「数据管理」手动补" % (STRATEGY_NAME, type(e).__name__, e))
    days = trading_days(ContextInfo)
    print("[%s] 组合回撤清仓：回撤 %.0f%% 全部卖出、空仓 %d 个交易日" % (STRATEGY_NAME, DD_LIMIT * 100, DD_COOLDOWN_DAYS))
    load_dd_state()
    print_performance(_dt.datetime.now(), days, "启动", True)
    today = _dt.datetime.now().strftime("%Y%m%d")
    print("[%s] 启动调仓 V3：从 %s 起每 %d 个交易日一次，%s" %
          (STRATEGY_NAME, REBALANCE_ANCHOR, REBALANCE_DAYS, rebalance_note(days, today)))
    if is_rebalance_day(days, today):
        print("[%s] 等待可交易回调，核对账户、日线、持仓和当日委托后执行" % STRATEGY_NAME)
    if VERIFY_SIGNAL_DAY:
        later = [d for d in days if d > VERIFY_SIGNAL_DAY]
        print("[%s] 核对：用 %s 及以前的日线算信号" % (STRATEGY_NAME, VERIFY_SIGNAL_DAY))
        signal_for(ContextInfo, later[0] if later else "99999999")      # 核对结果不用于交易


LOGIN_OK = ("正常", "登录成功", "已登录", "连接正常", "已连接", "OK", "NORMAL")


def account_ready(today):
    """只放行本账户当日的有效资金记录。状态必须整串匹配，避免把未登录判为已登录。"""
    status = date = ""
    try:
        rows = get_trade_detail_data(ACCOUNT, "stock", "account")
        a = rows[0] if len(rows) == 1 else None
        status = str(getattr(a, "m_strStatus", "")).strip()
        date = str(getattr(a, "m_strTradingDate", "") or getattr(a, "m_strTradingDay", "")).strip().replace("-", "")
        if a is None:
            reason = "资金记录为空或不唯一"
        elif not ACCOUNT or str(getattr(a, "m_strAccountID", "")).strip() != ACCOUNT:
            reason = "资金账号不匹配"
        elif status not in LOGIN_OK:
            reason = "登录状态未通过"
        elif date != today:
            reason = "柜台交易日不匹配"
        elif not math.isfinite(a.m_dBalance) or a.m_dBalance <= 0 or not math.isfinite(a.m_dAvailable):
            reason = "资金数据异常"
        else:
            reason = ""
    except Exception as exc:
        reason = "资金查询失败 " + type(exc).__name__
    check = (today, status, date, reason)
    if check != getattr(g, "account_check", None):
        print("[%s] %s 状态=%s 交易日=%s 本地=%s" %
              (STRATEGY_NAME, "暂停交易 " + reason if reason else "账户检查通过",
               status or "未知", date or "未知", today))
    g.account_check = check
    g.blocked = reason
    return not reason


def heartbeat(now, ready, days=None):
    """交易日每十分钟输出一次状态。定时器运行不等于允许报单。"""
    slot = now.strftime("%Y%m%d%H%M")[:-1]
    state = (slot, ready, getattr(g, "stopped", False), getattr(g, "dd_day", ""),
             getattr(g, "dd_dirty", False))
    if state == getattr(g, "last_heartbeat", None):
        return
    g.last_heartbeat = state
    print("[%s] HEARTBEAT account=%s stopped=%d nav_day=%s unsaved=%d phase=%s ranks=%d" %
          (STRATEGY_NAME, "OK" if ready else "BLOCKED", state[2], state[3] or "-", state[4],
           getattr(g, "phase", "-"), len(getattr(g, "ranks", {}))))
    if ready and days and now.strftime("%H%M") < DD_SNAPSHOT_TIME:
        print_performance(now, days, "盘中", True)


def during_session(hhmm):
    return CHECK_TIME <= hhmm < "1130" or "1300" <= hhmm < CATCHUP_DEADLINE


def checked_write(key, value):
    err, _ = save_py_key(key, value)
    if err:
        return False
    text, err, _ = get_py_key(key)
    return not err and text == value


def journal_key():
    return STRATEGY_NAME + "_orders_" + ACCOUNT


def load_journal():
    if g.journal is None:
        text, err, _ = get_py_key(journal_key())
        if err:
            raise ValueError("委托记录不可用")
        day, orders = json.loads(text) if text else ("", {})
        if day > g.day or not isinstance(orders, dict):
            raise ValueError("委托记录异常")
        g.journal = orders if day == g.day else {}


def prepare_order(code, side, qty, price, retry):
    now = _dt.datetime.now()
    hhmm = now.strftime("%H%M")
    if (g.stopped or now.strftime("%Y%m%d") != g.day or not during_session(hhmm)
            or not account_ready(g.day) or not math.isfinite(price) or price <= 0 or qty <= 0
            or (side == "买" and (hhmm >= CATCHUP_DEADLINE or not g.nav_ok))):
        return False
    load_journal()
    prev = g.journal.get(code)
    if bool(prev) != retry or (prev and (prev[4] or prev[:2] != [side, qty])):
        return False
    # 在调用 passorder 前落盘。不确定是否送达时宁可停单，也不在重启后重新发送。
    g.journal[code] = [side, qty, price, now.timestamp(), int(retry)]
    if not checked_write(journal_key(), json.dumps([g.day, g.journal], separators=(",", ":"))):
        raise ValueError("委托记录未确认")
    return True


def retry_reject(ctx, code, item, rejected, now, orders):
    side, qty, limit, sent, attempt = item
    hhmm = now.strftime("%H%M")
    reason = str(getattr(rejected, "m_strCancelInfo", "")) + str(getattr(rejected, "m_strErrorMsg", ""))
    if (attempt or rejected.m_nVolumeTraded != 0 or not during_session(hhmm)
            or not 15 <= now.timestamp()-sent <= 180 or hhmm >= CHECK_DEADLINE
            or not any(x in reason for x in ("120141", "证券交易未初始化", "柜台繁忙", "系统繁忙"))):
        return False
    price, traded, up, down, ask, bid = ticks(ctx, [code])[code]
    holdings = get_holdings(ctx)
    if not traded or not price:
        return False
    if side == "卖":
        if code not in holdings or holdings[code][1] < qty or (down and price <= down + 0.001):
            return False
        price = max(limit, sell_limit(price, bid, down))
    else:
        if code in holdings or is_st_name(ctx.get_stock_name(code)) or (up and price >= up - 0.001):
            return False
        capital, cash = get_capital()
        reserved = pending_buy_reserve(orders, holdings)
        used = sum(p.m_dMarketValue for _, p in own_positions())
        price = min(limit, buy_limit(price, ask, up))
        if reserved is None or buy_cash_needed(price, qty) > min(cash, capital*CASH_RATIO-used-reserved):
            return False
    return order(ctx, code, side, qty, price, "临时废单重试一次", retry=True)


def record_code(row):
    return "%s.%s" % (row.m_strInstrumentID, row.m_strExchangeID)


def audit_orders(ctx, now):
    load_journal()
    if not g.journal:
        return True
    orders = own_orders()
    deals = dated_details("deal", "m_strTradeDate", g.day)
    ready = True
    rejected = []
    for code, item in list(g.journal.items()):
        side, qty, price, sent, attempt = item
        flag = 49 if side == "卖" else 48
        matching = [o for o in orders if record_code(o) == code and o.m_nOffsetFlag == flag]
        elapsed = now.timestamp()-sent
        if len(matching) != attempt+1:
            if elapsed >= ORDER_CHECK_SECONDS or len(matching) > attempt+1:
                print("[%s] %s 委托数量不符，暂停当天报单" % (STRATEGY_NAME, code))
                g.stopped = True
                warn_not_routed()
            ready = False
            continue
        current = [o for o in matching if o.m_nOrderStatus != 57]
        if (len(current)>1 or any(o.m_nVolumeTotalOriginal != qty for o in matching)
                or any(o.m_nVolumeTraded for o in matching if o.m_nOrderStatus == 57)):
            raise ValueError("委托回报不一致")
        o = current[0] if current else matching[-1]
        status = o.m_nOrderStatus
        fills = {}
        related = [d for d in deals if record_code(d) == code and d.m_nOffsetFlag == flag]
        for d in related:
            if d.m_strOrderSysID and d.m_strOrderSysID == o.m_strOrderSysID and d.m_strTradeID:
                fills[d.m_strTradeID] = d.m_nVolume
        filled = sum(fills.values())
        state = (status, filled, attempt)
        if g.audit.get(code) != state:
            g.audit[code] = state
            print("[%s] %s %s 状态=%s 成交核对=%d/%d 重试=%d" % (STRATEGY_NAME, code, side, status, filled, qty, attempt))
        if status != ORDER_FILLED or filled != qty or o.m_nVolumeTraded != qty:
            ready = False
            if status == 57 and not related:
                rejected.append((code, item, o))
    expected_orders = sum(item[4]+1 for item in g.journal.values())
    if len(orders) > expected_orders:
        print("[%s] 当日策略委托多于本地记录，停止自动续单" % STRATEGY_NAME)
        g.stopped = True
        return False
    if not g.stopped and g.nav_ok and len(orders) == expected_orders:
        for code, item, o in rejected:
            if retry_reject(ctx, code, item, o, now, orders):
                break   # 先等这笔在途资金回报
    return ready


def dated_details(kind, field, day):
    rows = get_trade_detail_data(ACCOUNT, "stock", kind)
    result = []
    for row in rows:
        if str(getattr(row, "m_strAccountID", ACCOUNT)) != ACCOUNT:
            continue
        date = str(getattr(row, field, "")).replace("-", "")
        if not date:
            raise ValueError("缺少柜台日期 " + field)
        if date == day:
            result.append(row)
    return result


def handlebar(ContextInfo):
    if g.disabled or not ContextInfo.is_last_bar():
        return
    now = _dt.datetime.now()
    if now.weekday() >= 5:             # QMT 周末也可能推行情触发 handlebar（2026-11-08 周日 22:00 实测）：不算信号、不检查、不下单
        return
    today = now.strftime("%Y%m%d")
    hhmm = now.strftime("%H%M")

    if today != g.day:
        new_day(ContextInfo, today)
    if (not g.ranks and hhmm >= SIGNAL_TIME and g.phase == "idle"
            and (not g.signal_tried or minutes_between(g.signal_tried, hhmm) >= 5)):
        g.signal_tried = hhmm
        try:
            compute_signal(ContextInfo, today)
        except Exception as exc:
            print("[%s] 信号计算异常 %s" % (STRATEGY_NAME, type(exc).__name__))
    if hhmm < CHECK_TIME or g.stopped:
        return
    try:
        if g.phase in ("idle", "history"):
            days = trading_days(ContextInfo)
            if today not in days:
                g.phase = "bought"
                print("[%s] QMT 交易日历里没有今天 %s，按非交易日处理，今天不检查、不下单" % (STRATEGY_NAME, today))
                return
        if not account_ready(today):
            return
        if g.phase == "idle" and during_session(hhmm):
            g.nav_ok = recover_gap(ContextInfo, today, days)
        confirmed = audit_orders(ContextInfo, now)
        if g.stopped or not during_session(hhmm):
            return
        if g.phase == "history":
            if confirmed and not g.journal and is_rebalance_day(days, today):
                startup_history(ContextInfo, now, days)
            return
        if g.phase == "idle":
            scheduled = is_rebalance_day(days, today)
            if not g.nav_ok:
                print("[%s] 净值断点待核，禁止新增买入" % STRATEGY_NAME)
            if not g.nav_ok or (not scheduled and hhmm >= CHECK_DEADLINE):
                daily_check(ContextInfo, today, risk_only=True)
            elif ordered_today() or g.journal:
                if confirmed and g.journal:
                    resume_today(ContextInfo, today, hhmm)
                elif not g.journal:
                    daily_check(ContextInfo, today, risk_only=True)
            elif scheduled and (g.stale or not g.ranks):
                # 先检查风险，不在有未决卖单或回撤限制时重新发起一轮调仓。
                daily_check(ContextInfo, today, risk_only=True)
                if (not g.journal and not g.planned_sells and not g.pending_exit
                        and not in_drawdown_halt(days, today, g.dd_fire_day)
                        and not in_drawdown_halt(days, today, g.dd_empty_wait)):
                    g.phase = "history"
                    print("[%s] 调仓日缺日线，分批补历史，复核通过后重算，暂不调仓" % STRATEGY_NAME)
            else:
                if scheduled:
                    print("[%s] %s 调仓日，未发现当日策略委托，执行调仓检查" % (STRATEGY_NAME, today))
                daily_check(ContextInfo, today)
        elif g.phase == "checked" and g.rebalance_today and confirmed and hhmm < CATCHUP_DEADLINE:
            try_buy(ContextInfo)
    except Exception as exc:
        g.stopped = True
        print("[%s] 交易或回报异常，停止当日报单 %s" % (STRATEGY_NAME, type(exc).__name__))


def new_day(ContextInfo, today):
    g.stopped = False
    g.checkpoint = ""
    g.journal = None
    g.audit = {}
    g.nav_ok = False
    g.day = today
    g.ranks = {}
    g.signal_day = ""
    g.stale = False
    g.phase = "idle"
    g.rebalance_today = False
    g.startup_batch = None
    g.startup_tries = 0
    g.startup_retry_at = None
    g.sell_sent_at = None
    g.sells_done_at = None
    g.refill_limit = None
    g.planned_sells = set()
    g.signal_tried = ""
    g.order_check_at = None
    print("[%s] 新交易日 %s" % (STRATEGY_NAME, today))


def minutes_between(a, b):
    """两个 HHMM 之间的分钟数"""
    return (int(b[:2]) * 60 + int(b[2:])) - (int(a[:2]) * 60 + int(a[2:]))


def warn_not_routed():
    """委托没有报到账户：今天不再下单"""
    g.phase = "bought"
    print("[%s] 警告：委托没有报到账户（账户里查不到备注 %s 的委托）。在策略编辑器里「运行」、或在「模型交易」里选「模拟」，"
          "passorder 都只出信号、不下单；请停掉这些，在「模型交易」里用「实盘」模式运行。今天不再下单" % (STRATEGY_NAME, STRATEGY_NAME))


def own_orders():
    """本策略今天的委托（备注为策略名）"""
    return [o for o in dated_details("order", "m_strInsertDate", g.day)
            if getattr(o, "m_strRemark", "") == STRATEGY_NAME]


def ordered_today():
    """本策略今天是否已经下过单"""
    return bool(own_orders())


def open_orders():
    """本策略还没完结的委托 [(代码, 是否卖单)]。m_nOffsetFlag：48 买、49 卖"""
    return [("%s.%s" % (o.m_strInstrumentID, o.m_strExchangeID), getattr(o, "m_nOffsetFlag", None) == 49)
            for o in own_orders() if o.m_nOrderStatus in ACTIVE_ORDER_STATUS]


def orders_today(sell):
    """本策略今天卖单（sell 为真）或买单的 {代码: 委托状态}。m_nOffsetFlag：48 买、49 卖"""
    flag = 49 if sell else 48
    return dict(("%s.%s" % (o.m_strInstrumentID, o.m_strExchangeID), o.m_nOrderStatus) for o in own_orders()
                if getattr(o, "m_nOffsetFlag", None) == flag)


def resume_today(ContextInfo, today, hhmm):
    """策略重启时今天已经下过单：不再卖出；调仓日在 CATCHUP_DEADLINE 前把没买够的补上"""
    g.phase = "bought"
    check_empty_restart(ContextInfo, today)
    if in_drawdown_halt(trading_days(ContextInfo), today, g.dd_fire_day) or in_drawdown_halt(trading_days(ContextInfo), today, g.dd_empty_wait):
        print("[%s] 今天已经下过单（策略重启），组合回撤清仓期或空仓等待期不买入" % STRATEGY_NAME)
    elif not is_rebalance_day(trading_days(ContextInfo), today):
        print("[%s] 今天已经下过单（策略重启），不再重复检查" % STRATEGY_NAME)
    elif not g.ranks or g.stale:
        print("[%s] 今天是调仓日，已经下过单（策略重启）；信号没准备好，不补仓" % STRATEGY_NAME)
    elif hhmm >= CATCHUP_DEADLINE:
        print("[%s] 今天是调仓日，已经下过单（策略重启）；%s 之后不再补仓" % (STRATEGY_NAME, CATCHUP_DEADLINE))
    else:
        waiting = any(sell for _, sell in open_orders())           # 重启前的卖单还没完结：和正常调仓一样等它
        g.phase, g.rebalance_today, g.sell_sent_at = "checked", True, _dt.datetime.now() if waiting else None
        g.sells_done_at = None
        print("[%s] 今天是调仓日，已经下过单（策略重启）：不再卖出，只把持仓补到目标只数" % STRATEGY_NAME)


def trading_days(ContextInfo, count=400):
    days = ContextInfo.get_trading_dates("SH", "", "", count, "1d")
    return [str(d)[:8] for d in days]


def stock_pool(ContextInfo):
    return [c for c in ContextInfo.get_stock_list_in_sector(MARKET_SECTOR) if not is_excluded_board(c)]


def recent_sessions(days, target):
    return sorted({d for d in days if d <= target})[-UPDATE_CHECK_SESSIONS:]


def missing_sessions(codes, bars, expected):
    """按股票池内的不同代码计数，任一市场任一天缺失都不通过。"""
    short = ["%s %s %d/%d" % (day, ex, k, n)
             for day in expected for ex, n, k in coverage_shortfall(codes, bars, day)]
    for ex in (".SH", ".SZ"):
        if not any(c.endswith(ex) for c in codes):
            short.append(ex + " 股票池为空")
    return short


def bars_shortfall(ContextInfo, codes, expected):
    """按目标日截断查询。盘后可能读到当日临时行情，所以仍须强制下载、隔日复核。"""
    try:
        data = ContextInfo.get_market_data_ex(["close", "volume"], codes, period="1d",
                                              end_time=expected[-1] + "235959", count=len(expected),
                                              dividend_type="none", fill_data=False, subscribe=False)
        bars = {}
        for c, df in data.items():
            if df is not None and len(df):
                bars[c] = {"dates": [str(d).replace("-", "")[:8]
                                     for d, p, v in zip(df.index, df["close"], df["volume"])
                                     if float(p) > 0 and float(v) > 0]}
        return missing_sessions(codes, bars, expected)
    except Exception as e:
        return ["回读失败 %s: %s" % (type(e).__name__, e)]


def update_bars(ContextInfo):
    """定时器（每分钟）：收盘后把股票池日线补到当天；不全时隔 UPDATE_RETRY_MINUTES 分钟再试"""
    if g.disabled:
        return
    now = _dt.datetime.now()
    days = []
    monitor = ready = False
    try:
        day = now.strftime("%Y%m%d")
        hhmm = now.strftime("%H%M")
        days = trading_days(ContextInfo)
        monitor = hhmm >= CHECK_TIME and day in days
        ready = monitor and account_ready(day)
        if ready:
            if getattr(g, "dd_dirty", False):
                save_dd_state()
            if hhmm < DD_SNAPSHOT_TIME and day == g.day:
                checkpoint(day)
            elif hhmm >= DD_SNAPSHOT_TIME:
                if recover_gap(ContextInfo, day, days):
                    drawdown_close(ContextInfo, now)
                else:
                    print("[%s] 净值断点未核对，保留上次记录" % STRATEGY_NAME)
    except Exception as e:
        print("[%s] 警告：记录组合净值出错（%s: %s），下次重试" % (STRATEGY_NAME, type(e).__name__, e))
    if monitor:
        heartbeat(now, ready, days)
    if getattr(g, "perf_dirty", False) and not getattr(g, "dd_dirty", False):
        save_performance()
    try:
        refresh_daily_history(ContextInfo, now, days)
    except Exception as exc:
        print("[%s] 日线补数异常 %s: %s" % (STRATEGY_NAME, type(exc).__name__, exc))


def startup_history(ctx, now, days):
    """仅调仓日、风险检查后分批追补前一交易日及以前的缺口。本回调不报单。"""
    if g.startup_retry_at and now < g.startup_retry_at:
        return
    if g.startup_batch is None:
        if g.startup_tries >= UPDATE_MAX_TRIES:
            g.phase = "bought"
            print("[%s] 盘中补数已达上限，信号未通过，今天不再调仓" % STRATEGY_NAME)
            return
        past = [d for d in days if d < g.day]
        codes = stock_pool(ctx)
        if len(past) < UPDATE_CHECK_SESSIONS or not codes or ordered_today():
            g.phase = "bought"
            print("[%s] 盘中补数取消，检查交易日历、股票池及今日委托" % STRATEGY_NAME)
            return
        g.startup_tries += 1
        start = min(past[-UPDATE_CHECK_SESSIONS], (now - _dt.timedelta(days=UPDATE_DAYS_BACK)).strftime("%Y%m%d"))
        g.startup_batch = dict(codes=codes, start=start, target=past[-1], index=0, failed=0)
        print("[%s] 调仓前补日线到 %s，共 %d 只，第 %d 次" % (STRATEGY_NAME, past[-1], len(codes), g.startup_tries))
    batch = g.startup_batch
    codes = batch["codes"]
    for _ in range(STARTUP_HISTORY_BATCH):
        current = _dt.datetime.now()
        if current.date() != now.date() or not during_session(current.strftime("%H%M")):
            return
        code = codes[batch["index"]]
        try:
            if download_history_data(code, "1d", batch["start"], batch["target"] + "235959") is False:
                batch["failed"] += 1
        except Exception as exc:
            if not batch["failed"]:
                print("[%s] 盘中补数异常 %s %s" % (STRATEGY_NAME, code, type(exc).__name__))
            batch["failed"] += 1
        batch["index"] += 1
        if batch["index"] == len(codes):
            break
        if batch["index"] % 500 == 0:
            print("[%s] 调仓前补数进度 %d/%d" % (STRATEGY_NAME, batch["index"], len(codes)))
        if (_dt.datetime.now() - now).total_seconds() >= 2:
            return
    if batch["index"] < len(codes):
        return
    g.startup_batch = None
    print("[%s] 盘中补数请求 %d，失败 %d，重新核对因子日线" % (STRATEGY_NAME, len(codes), batch["failed"]))
    g.ranks, g.signal_day, g.stale = {}, "", True
    try:
        compute_signal(ctx, g.day)
    except Exception as exc:
        print("[%s] 盘中复核失败 %s" % (STRATEGY_NAME, type(exc).__name__))
    if not batch["failed"] and g.ranks and not g.stale and g.signal_day == batch["target"]:
        # 下一次实时回调重新核对交易时段、账户、净值、当日委托和持仓。
        g.phase = "idle"
        print("[%s] 盘中复核通过，信号日 %s，等待下一次交易检查" % (STRATEGY_NAME, g.signal_day))
    else:
        g.ranks, g.stale = {}, True
        g.startup_retry_at = _dt.datetime.now() + _dt.timedelta(minutes=UPDATE_RETRY_MINUTES)
        print("[%s] 信号仍不完整，暂停调仓，%d 分钟后重试" % (STRATEGY_NAME, UPDATE_RETRY_MINUTES))


def refresh_daily_history(ContextInfo, now, days):
    day, hhmm = now.strftime("%Y%m%d"), now.strftime("%H%M")
    # 交易日历延迟更新时，也不能在工作日开盘前后启动全市场阻塞下载。
    if now.weekday() < 5 and "0830" <= hhmm < UPDATE_TIME:
        return
    target = bars_target_day(days, day, hhmm)
    if not target:
        return
    close = target == day
    # 同一进程跨夜时，08:00 开始新的检查窗口，即使此前已读到目标日。
    window = (target, "close" if close else day + ("_am" if hhmm >= UPDATE_RECHECK_TIME else "_early"))
    if window != g.bars_target:
        g.bars_target, g.bars_tries, g.bars_tried_at = window, 0, None
        g.bars_day = ""
    if g.bars_day == target or g.bars_tries >= UPDATE_MAX_TRIES:
        return
    if g.bars_tried_at and (now - g.bars_tried_at).total_seconds() < UPDATE_RETRY_MINUTES * 60:
        return
    g.bars_tried_at = now
    codes = stock_pool(ContextInfo)
    if not codes:
        print("[%s] 日线核对失败：股票池为空，稍后重试" % STRATEGY_NAME)
        return
    expected = recent_sessions(days, target)
    if not close:
        short = bars_shortfall(ContextInfo, codes, expected)
        if not short:
            g.bars_day = target
            print("[%s] 跨日复核通过 %s..%s，共 %d 个交易日" %
                  (STRATEGY_NAME, expected[0], target, len(expected)))
            return
        print("[%s] 跨日复核未通过 %s" % (STRATEGY_NAME, "，".join(short)))
    g.bars_tries += 1
    start = min(expected[0], (now - _dt.timedelta(days=UPDATE_DAYS_BACK)).strftime("%Y%m%d"))
    print("[%s] 开始补日线到 %s（%s，股票池 %d 只，从 %s 起，第 %d 次）" %
          (STRATEGY_NAME, target, "盘后强制" if close else "跨日补缺", len(codes), start, g.bars_tries))
    failed = 0
    for i, code in enumerate(codes):
        current = _dt.datetime.now()
        if (current.date() != now.date() or
                (current.weekday() < 5 and "0830" <= current.strftime("%H%M") < UPDATE_TIME)):
            print("[%s] 日线下载窗口结束，已请求 %d/%d，未标记完成" % (STRATEGY_NAME, i, len(codes)))
            return
        try:
            if download_history_data(code, "1d", start, "") is False:
                failed += 1
        except Exception as exc:
            if failed < 3:
                print("[%s] 下载异常 %s %s: %s" % (STRATEGY_NAME, code, type(exc).__name__, exc))
            failed += 1
    short = bars_shortfall(ContextInfo, codes, expected)
    g.bars_tried_at = _dt.datetime.now()
    cost = (g.bars_tried_at - now).total_seconds()
    print("[%s] 日线请求 %d，调用正常 %d，失败 %d，用时 %.0f 秒；回读 %s..%s %s" %
          (STRATEGY_NAME, len(codes), len(codes) - failed, failed, cost, expected[0], target,
           "缺失 " + "，".join(short) if short else "逐日覆盖通过"))
    if not short and not failed:
        g.bars_day = target
        if close:
            evening_preview(ContextInfo, target)
    elif g.bars_tries < UPDATE_MAX_TRIES:
        print("[%s] 补日线未完成，%d 分钟后在允许窗口重试" % (STRATEGY_NAME, UPDATE_RETRY_MINUTES))
    else:
        print("[%s] 警告：补了 %d 次日线还不全，请在「数据管理」核对沪深A股日线"
              % (STRATEGY_NAME, UPDATE_MAX_TRIES))


def load_daily_bars(ContextInfo, codes, today):
    """
    全市场日线：{代码: {"dates", "open", ..., "amount"}}，只含今天以前、已去掉停牌日。
    get_market_data_ex 等比后复权、不填充停牌日，与本地实验室数据口径相同；出错返回空（5 分钟后重试）
    """
    fields = ["open", "high", "low", "close", "volume", "amount"]
    try:
        data = ContextInfo.get_market_data_ex(fields, codes, period="1d", count=HISTORY_DAYS + 1,
                                              dividend_type="back_ratio", fill_data=False, subscribe=False)
    except Exception as e:
        print("[%s] get_market_data_ex 出错（%s: %s）" % (STRATEGY_NAME, type(e).__name__, e))
        return {}
    bars = {}
    for code, df in data.items():
        if df is None or not len(df):
            continue
        bar = {"dates": [str(x).replace("-", "")[:8] for x in df.index]}
        for field in fields:
            bar[field] = [float(x) for x in df[field].tolist()]
        bar["volume"] = [x * 100 for x in bar["volume"]]   # QMT 成交量单位是手，实验室是股
        keep = [i for i, d in enumerate(bar["dates"]) if d < today]
        bar = dict((k, [v[i] for i in keep]) for k, v in bar.items())
        bar = clean_bars(bar)
        if bar["dates"]:
            bars[code] = bar
    return bars


def coverage_shortfall(codes, bars, signal_day):
    """沪、深分别统计信号日有日线的股票，不到股票池 MIN_COVERAGE 的返回 [(交易所, 股票池只数, 有日线只数)]"""
    out = []
    for ex in (".SH", ".SZ"):
        pool = {c for c in codes if c.endswith(ex)}
        n = len(pool)
        k = sum(1 for c in pool if c in bars and signal_day in bars[c]["dates"])
        if n and k < n * MIN_COVERAGE:
            out.append((ex[1:], n, k))
    return out


def factor_keys(factors):
    # 也保留未进入当年权重的因子和二阶段筛选变量。
    return sorted(set(WEIGHTS).union(*(set(f) for f in factors.values())))


def factor_rows(factors, base, scores):
    """截面分位，缺失和中性分开保存。二阶段两个因子也按全市场计量暴露。"""
    names = factor_keys(factors)
    rows = {c: {} for c in factors}
    for name in names:
        vals = {c: f[name] for c, f in factors.items() if name in f and not _bad(f[name])}
        if len(vals) > 1:
            for c, r in _pct_ranks(vals).items():
                rows[c][name] = round(r - 0.5, 4)
    return [(c[:6], s, base[c], rows[c]) for c, s in scores]


def score_frame(payload):
    # ASCII 长度和 Adler-32，供归档端定位 QMT 输出重复段。内置环境不额外导入模块。
    a, b = 1, 0
    for char in payload:
        a += ord(char)
        b += a
    checksum = ((b % 65521) << 16) | (a % 65521)
    return "MF2|%s#%d:%08x!" % (payload, len(payload), checksum)


def emit_scores(today, signal_day, factors, base, scores):
    keys = factor_keys(factors)
    print(score_frame("BEGIN|%s|%s|%d|%s" % (today, signal_day, len(scores), ",".join(keys))))
    block = []
    for i, (c, score, raw, f) in enumerate(factor_rows(factors, base, scores), 1):
        packed = "".join("%04x" % (5000 + round(f[k]*10000)) if k in f else "ffff" for k in keys)
        block.append(score_frame("%d|%s|%.10g|%.10g|%s" % (i, c, score, raw, packed)))
        if len(block) == 4:
            print("".join(block))
            block = []
    print("".join(block) + score_frame("END|%s|%s" % (today, signal_day)))


def compute_signal(ContextInfo, today):
    """用前一交易日及以前的日线算全市场得分（09:20 起，每天一次）；今天是调仓日时打印调仓预览"""
    result = signal_for(ContextInfo, today, record=True)
    if not result:
        return
    g.ranks, g.signal_day, g.stale = result
    if (is_rebalance_day(trading_days(ContextInfo), today) and not g.stale
            and _dt.datetime.now().strftime("%H%M") < CHECK_TIME and not ordered_today()):
        preview_rebalance(ContextInfo, g.ranks, g.signal_day, "今天调仓预览（%s:%s 执行）" % (CHECK_TIME[:2], CHECK_TIME[2:]),
                          drop_limit(today))


def signal_for(ContextInfo, today, record=False):
    """用 today 以前的日线算全市场排名：({代码: 名次（0 起）}, 信号日, 数据是否不全)；取不到返回 None"""
    if not WEIGHTS:
        return None
    codes = stock_pool(ContextInfo)
    if not codes:
        print("[%s] 股票池为空，请在「数据管理」补充板块数据" % STRATEGY_NAME)
        return None
    bars = load_daily_bars(ContextInfo, codes, today)
    sample = bars.get("600000.SH")
    if sample:
        print("[%s] 核对日期：浦发银行 %s" % (STRATEGY_NAME, list(zip(sample["dates"][-3:], sample["close"][-3:]))))
    if not bars:
        print("[%s] 取不到日线，请在「数据管理」补充沪深A股日线" % STRATEGY_NAME)
        return {}, "", True

    days = [d for d in trading_days(ContextInfo) if d < today]
    signal_day = max(bar["dates"][-1] for bar in bars.values())
    stale = not days or signal_day != days[-1]
    if stale:
        print("[%s] 警告：最新日线是 %s，不是上一个交易日 %s。策略收盘后会自动补，也可以在「数据管理」手动补；"
              "今天只做 ST、止损、止盈检查，不调仓" % (STRATEGY_NAME, signal_day, days[-1] if days else "?"))
    short = missing_sessions(codes, bars, recent_sessions(days, days[-1])) if days else []
    if len(days) < UPDATE_CHECK_SESSIONS:
        short.append("交易日历不足 %d 天" % UPDATE_CHECK_SESSIONS)
    if short:
        stale = True
        print("[%s] 警告：日线缺失 %s，暂停排名、调仓和补仓，保留风险检查" % (STRATEGY_NAME, "，".join(short)))
    if stale:
        return {}, signal_day, True
    factors = compute_factor_table(bars, signal_day)
    names = dict((c, ContextInfo.get_stock_name(c)) for c in factors)
    factors = dict((c, f) for c, f in factors.items() if not is_st_name(names[c]))
    scores = score_table(factors, WEIGHTS)
    base = dict(scores)
    if TWO_STAGE:
        scores = two_stage_scores(scores, factors)
        print("[%s] 两段式选股：现行得分前 %d%%、成交额 >= %.0f 万的股票里按非流动性选" % (
            STRATEGY_NAME, int(POOL_KEEP * 100), POOL_MIN_AMOUNT / 1e4))
    if record:
        try:
            emit_scores(today, signal_day, factors, base, scores)
        except Exception as exc:
            print("[MF1] 评分导出失败", type(exc).__name__)
    print("[%s] 信号日 %s，%d 只（权重年份 %s）。前 20：" % (STRATEGY_NAME, signal_day, len(scores), WEIGHTS_YEAR))
    for i, (c, s) in enumerate(scores[:20]):
        print("  %2d %s %s %.4f" % (i + 1, c, names.get(c, ""), s))
    return dict((c, i) for i, (c, _) in enumerate(scores)), signal_day, stale


def own_positions():
    """账户持仓中属于本策略管理品种的（主板、创业板个股）"""
    out = []
    for p in get_trade_detail_data(ACCOUNT, "stock", "position"):
        if str(getattr(p, "m_strAccountID", ACCOUNT)) != ACCOUNT:
            raise ValueError("持仓账户不一致")
        code = "%s.%s" % (p.m_strInstrumentID, p.m_strExchangeID)
        if p.m_nVolume > 0 and is_strategy_stock(code):
            out.append((code, p))
    return out


def get_holdings(ContextInfo):
    """{代码: (总数量, 可卖数量, 成本价)}"""
    return dict((code, (p.m_nVolume, p.m_nCanUseVolume, p.m_dOpenPrice)) for code, p in own_positions())


def get_capital():
    """(策略资金, 可用现金)。策略资金 = 本策略管理品种的持仓市值 + 可用现金，不超过 MAX_CAPITAL"""
    acc = get_trade_detail_data(ACCOUNT, "stock", "account")
    if not acc:
        return 0.0, 0.0
    available = acc[0].m_dAvailable
    value = sum(p.m_dMarketValue for _, p in own_positions())
    return min(value + available, MAX_CAPITAL), available


def performance_key():
    return STRATEGY_NAME + "_performance_v1_" + ACCOUNT


def performance_base(last):
    day, value, _, volumes = last
    return dict(start=day, day=day, capital=MAX_CAPITAL, pnl=0.0, last_pnl=None,
                high=0.0, worst=0.0, value=round(value, 2), volumes=volumes)


def advance_performance(book, last, pnl):
    """独立账本，金额按分累加，收益相对期初预算。只在已核对的收盘点更新峰值。"""
    day, value, _, volumes = last
    if day <= book["day"] or not math.isfinite(pnl):
        raise ValueError("收益日期或金额异常")
    total = round(book["pnl"] + round(pnl, 2), 2)
    gain = total / book["capital"]
    high = max(book["high"], gain)
    worst = min(book["worst"], (gain - high) / (1 + high))
    return dict(book, day=day, pnl=total, last_pnl=round(pnl, 2), high=high, worst=worst,
                value=round(value, 2), volumes=volumes)


def performance_matches(book, last):
    if not book or not last:
        return False
    day, value, _, volumes = last
    return (book["day"] == day and book["start"] <= day and book["capital"] == MAX_CAPITAL
            and book["volumes"] == volumes and abs(book["value"] - value) < 0.01
            and all(math.isfinite(book[k]) for k in ("pnl", "high", "worst"))
            and book["high"] >= max(0, book["pnl"] / MAX_CAPITAL) - 1e-10
            and book["worst"] <= 0)


def restore_performance():
    """收益统计读写不影响风控及下单。换版后若正好跨一个断点，可用已核对的成交补齐。"""
    try:
        text, err, _ = get_py_key(performance_key())
        if err:
            raise ValueError("收益记录暂不可读")
        book = json.loads(text) if text else None
        seed = PERF_HISTORY if PERF_HISTORY and PERF_HISTORY["account"] == ACCOUNT else None
        if seed and (not book or book["day"] < seed["day"] <= g.dd_day):
            book = seed["book"]
        if book and book["day"] < g.dd_day and book["capital"] == MAX_CAPITAL:
            raw, err, _ = get_py_key(checkpoint_key(g.dd_day))
            if raw and not err:
                anchor, volumes, deals, _ = json.loads(raw)
                if (anchor == book["day"] and volumes == g.dd_last[3]
                        and volumes_match(book["volumes"], deals, volumes)):
                    pnl = g.dd_last[1] - book["value"] + deals_net_cash(deals)
                    if abs(pnl) <= MAX_CAPITAL * DD_MAX_DAY_MOVE:
                        book = advance_performance(book, g.dd_last, pnl)
        if performance_matches(book, g.dd_last):
            g.perf = book
            return
        print("[%s] 缺少匹配的历史盈亏账本，按 %s 收盘重新建立金额基准，原风控净值保留"
              % (STRATEGY_NAME, g.dd_day))
    except Exception as exc:
        print("[%s] 收益账本读取异常，历史金额待核 %s" % (STRATEGY_NAME, type(exc).__name__))
        return
    g.perf = performance_base(g.dd_last)


def record_performance(last, rate):
    try:
        if not g.dd_last:
            g.perf = performance_base(last)
        else:
            book = getattr(g, "perf", None)
            if not performance_matches(book, g.dd_last):
                if book is None:
                    restore_performance()
                    book = g.perf
                if not performance_matches(book, g.dd_last):
                    raise ValueError("收益基准不匹配")
            g.perf = advance_performance(book, last, rate * g.dd_last[2])
        g.perf_dirty = True
    except Exception as exc:
        g.perf, g.perf_dirty = None, False
        print("[%s] 统计未更新，累计盈亏待核 %s" % (STRATEGY_NAME, type(exc).__name__))


def save_performance():
    try:
        if not performance_matches(g.perf, g.dd_last):
            raise ValueError("收盘点不匹配")
        payload = json.dumps(g.perf, separators=(",", ":"), sort_keys=True, allow_nan=False)
        if not checked_write(performance_key(), payload):
            raise ValueError("收益账本未确认")
        g.perf_dirty = False
    except Exception as exc:
        print("[%s] 收益统计未保存，将重试 %s" % (STRATEGY_NAME, type(exc).__name__))


def intraday_pnl(now, days):
    today = now.strftime("%Y%m%d")
    prev = [d for d in days if d < today]
    if (today not in days or not prev or prev[-1] != g.dd_day or now.strftime("%H%M") < "0930"
            or not account_ready(today)):
        return None
    positions = own_positions()
    volumes = {c: p.m_nVolume for c, p in positions}
    deals = today_deals(today)
    if (len(volumes) != len(positions) or not volumes_match(g.dd_last[3], deals, volumes)
            or any(not math.isfinite(p.m_dMarketValue) or p.m_dMarketValue <= 0 for _, p in positions)):
        return None
    pnl = sum(p.m_dMarketValue for _, p in positions) + deals_net_cash(deals) - g.dd_last[1]
    if not math.isfinite(pnl) or abs(pnl) > g.dd_last[2] * DD_MAX_DAY_MOVE:
        return None
    return round(pnl, 2)


def print_performance(now, days, label, live):
    """打印已结算的收益和独立盘中估算，绝不把盘中数写回账本。"""
    try:
        prefix = "[%s] 绩效%s" % (STRATEGY_NAME, label)
        if not g.dd_loaded or not g.dd_last:
            print("%s 尚无可核对的收盘基准，收益待核" % prefix)
            return
        today = now.strftime("%Y%m%d")
        book = getattr(g, "perf", None)
        if not performance_matches(book, g.dd_last):
            book = None
        base = PERF_HISTORY if PERF_HISTORY and PERF_HISTORY["account"] == ACCOUNT else None
        nav = g.dd_index
        asof = g.dd_day + "收盘"
        delta = 0.0
        daily = book["last_pnl"] if book and g.dd_day == today else None
        if live and g.dd_day < today:
            try:
                daily = intraday_pnl(now, days)
            except Exception as exc:
                print("%s 盘中回报待核 %s，保留收盘统计" % (prefix, type(exc).__name__))
            if daily is not None:
                delta = daily
                nav *= 1 + daily / g.dd_last[2]
                asof = now.strftime("%Y%m%d %H:%M:%S") + "盘中估算"
        print("%s 截至%s，当日盈亏 %s" %
              (prefix, asof, "%+.2f 元" % daily if daily is not None else "待核（无当日有效估值）"))
        print("%s 策略净值 %.6f，累计收益率 %+.3f%%，风控当前回撤 %.3f%%" %
              (prefix, nav, (nav - 1) * 100, min(0, nav / g.dd_peak - 1) * 100))
        print("%s 风控收盘高点 %.6f，对应收益率 %+.3f%%（清仓期结束后重置）" %
              (prefix, g.dd_peak, (g.dd_peak - 1) * 100))
        if book:
            if daily is None and book["last_pnl"] is not None and book["day"] < today:
                print("%s 最近已核对日 %s 盈亏 %+.2f 元" % (prefix, book["day"], book["last_pnl"]))
            total = book["pnl"] + delta
            print("%s 自%s收盘，累计盈亏 %+.2f 元，累计收益率 %+.3f%%（基准 %.0f 元）" %
                  (prefix, book["start"], total, total / book["capital"] * 100, book["capital"]))
            print("%s 自%s至%s收盘，历史最高收益率 %+.3f%%，历史最大回撤 %.3f%%" %
                  (prefix, book["start"], book["day"], 100 * book["high"], 100 * book["worst"]))
            if base and book["start"] == base["book"]["start"] and base.get("bridge"):
                print("%s 估算自%s起（含首日）累计收益率 %+.3f%%，净值记录始于%s收盘，早期费用估算" %
                      (prefix, base["from_day"], (base["bridge"] * nav - 1) * 100, base["nav_day"]))
        else:
            print("%s 累计盈亏、历史最高收益率及最大回撤待核" % prefix)
    except Exception as exc:
        print("[%s] 绩效%s 估值待核 %s" % (STRATEGY_NAME, label, type(exc).__name__))


def load_dd_state():
    """
    读回 QMT 服务器上存的组合回撤状态，读成功一次就不再读

    读失败的（比如 QMT 还没连上服务器）下次检查、收盘时再试；读成功之前不保存，免得盖掉原来的记录
    """
    if g.dd_loaded:
        return
    try:
        text, errid, errmsg = get_py_key(DD_STATE_KEY)
    except Exception as e:
        text, errid, errmsg = "", -1, "%s: %s" % (type(e).__name__, e)
    if errid:
        print("[%s] 警告：读 QMT 里存的组合回撤状态失败（%s），稍后再试" % (STRATEGY_NAME, errmsg or errid))
        return
    g.dd_loaded = True
    g.perf, g.perf_dirty = None, False
    state = decode_dd_state(text) if text else None
    if text and not state:
        g.dd_loaded = False
        print("[%s] 警告：组合回撤状态格式不对，拒绝覆盖" % STRATEGY_NAME)
        return
    elif state and state[3][0] <= DD_STATE_IGNORE_UP_TO:
        print("[%s] QMT 里存的组合回撤状态是 %s 的，按 DD_STATE_IGNORE_UP_TO 不用，从头算" % (STRATEGY_NAME, state[3][0]))
        state = None
    if not state:
        print("[%s] QMT 里没有可用的组合回撤状态，回撤从今天收盘开始算" % STRATEGY_NAME)
        return
    g.dd_index, g.dd_peak, g.dd_fire_day, g.dd_last = state
    g.dd_day, g.dd_empty_wait, g.dd_state_known = g.dd_last[0], "", True
    restore_performance()
    print("[%s] 接着 %s 收盘的组合回撤算：净值 %.4f，最高 %.4f，回撤 %.2f%%%s"
          % (STRATEGY_NAME, g.dd_day, g.dd_index, g.dd_peak, (g.dd_index / g.dd_peak - 1) * 100,
             "，清仓触发日 %s" % g.dd_fire_day if g.dd_fire_day else ""))


def save_dd_state():
    """收盘后把组合回撤的状态存到 QMT 服务器，存完读回来核对。返回写进日志的说明；存不上只报警，内存里照常算"""
    if not g.dd_loaded:
        return "还没读到 QMT 里存的状态，今天不保存，免得盖掉原来的记录"
    g.dd_dirty = True
    text = encode_dd_state(g.dd_index, g.dd_peak, g.dd_fire_day, g.dd_last)
    try:
        errid, errmsg = save_py_key(DD_STATE_KEY, text)
        if errid:
            return "警告：状态没存上（%s %s），重启会丢" % (errid, errmsg)
        echo, err, _ = get_py_key(DD_STATE_KEY)
        if err or echo != text:
            return "警告：状态存上后读回来不一样，重启会丢"
    except Exception as e:
        return "警告：状态没存上（%s: %s），重启会丢" % (type(e).__name__, e)
    g.dd_dirty = False
    if getattr(g, "perf_dirty", False):
        save_performance()
    return "状态已存"


def check_empty_restart(ContextInfo, today):
    """
    重启后第一次检查：读不到存的状态、账户又空仓，可能正在清仓期，先等 DD_COOLDOWN_DAYS 个交易日再买

    只是不买，不会卖出：持仓查询偶尔返回空时，第二天看到持仓就取消等待
    """
    load_dd_state()
    if g.dd_state_known:
        return
    g.dd_state_known = True
    if DD_EMPTY_START_BUILD or g.dd_fire_day or get_holdings(ContextInfo):
        return
    earlier = [d for d in trading_days(ContextInfo) if d < today]
    if earlier:
        g.dd_empty_wait = earlier[-1]
        print("[%s] 警告：账户空仓，又读不到 QMT 里存的组合回撤状态，不知道是否在清仓期，%d 个交易日内不买入。确认要马上建仓的，把 DD_EMPTY_START_BUILD 改成 True 重新粘贴"
              % (STRATEGY_NAME, DD_COOLDOWN_DAYS))


def checkpoint_key(day):
    return STRATEGY_NAME + "_close_" + ACCOUNT + "_" + day


def checkpoint(today):
    """只存已对账的日内持仓与成交。估值要等收盘，不能把盘中价当收盘价。"""
    if not g.dd_last or g.dd_day >= today or open_orders():
        return
    positions = own_positions()
    volumes = {c:p.m_nVolume for c,p in positions}
    deals = today_deals(today)
    if not volumes_match(g.dd_last[3], deals, volumes):
        return
    cash = get_capital()[1]
    text = json.dumps([g.dd_day, volumes, deals, cash], sort_keys=True, separators=(",", ":"))
    if getattr(g, "checkpoint", "") != text and checked_write(checkpoint_key(today), text):
        g.checkpoint = text


def close_value(ctx, day, volumes):
    if not volumes:
        return 0.0
    data = ctx.get_market_data_ex(["close"], list(volumes), period="1d", start_time=day,
                                  end_time=day, dividend_type="none", fill_data=False, subscribe=False)
    value = 0.0
    for code, qty in volumes.items():
        df = data.get(code)
        if df is None or len(df) != 1 or str(df.index[0]).replace("-", "")[:8] != day:
            return None
        price = float(df["close"].tolist()[0])
        if not math.isfinite(price) or price <= 0:
            return None
        value += price * qty
    return round(value, 2)


def repair_legacy(days):
    """一次性恢复旧版误记的零收益。仅在旧记录指纹、账户、持仓、日历全部一致时应用。"""
    p = DD_REPAIR
    if not p or getattr(g, "repair_done", False):
        return True
    if ACCOUNT != p["account"] or MAX_CAPITAL != p["capital"] or not g.dd_last:
        print("[%s] 历史修复待核：账户、预算或原始净值不可用" % STRATEGY_NAME)
        return False
    if g.dd_day > p["day"]:
        print("[%s] 已读到 %s 净值，历史修复锚点已过，跳过" % (STRATEGY_NAME, g.dd_day))
        g.repair_done = True
        return True
    if (g.dd_day != p["day"] or g.dd_last[3] != p["volumes"] or g.dd_fire_day
            or abs(g.dd_last[1]-p["value"]) > 0.01 or g.dd_last[2] != p["capital"]
            or round(g.dd_peak,4) != p["peak"]
            or [d for d in days if p["start"] < d <= p["day"]] != [d for d,_ in p["rates"]]):
        return False
    multiplier = math.prod(1+r for d,r in p["rates"])
    if round(g.dd_index,4) != p["index"]:
        g.repair_done = round(g.dd_index/multiplier,4) == p["index"]
        return g.repair_done
    value = g.dd_index
    for _d, rate in p["rates"]:
        if not math.isfinite(rate) or abs(rate)>DD_MAX_DAY_MOVE:
            return False
        value *= 1+rate
        if not g.dd_peak*(1+DD_LIMIT) < value <= g.dd_peak:
            return False
    backup = encode_dd_state(g.dd_index,g.dd_peak,g.dd_fire_day,g.dd_last)
    if not checked_write(checkpoint_key("backup_"+p["day"]),backup):
        return False
    g.dd_index, g.repair_done = value, True
    print("[%s] 已校正历史漏记 %s 至 %s，净值 %.6f，%s" %
          (STRATEGY_NAME,p["start"],p["day"],value,save_dd_state()))
    return not g.dd_dirty


def recover_gap(ctx, today, days):
    """各断点和最新持仓全部对上，才按交易日逐日恢复。没有断点的日期不猜测交易。"""
    load_dd_state()
    if not g.dd_loaded or g.dd_day > today:
        return False
    if getattr(g, "dd_dirty", False):
        save_dd_state()
        if g.dd_dirty:
            return False
    if not repair_legacy(days):
        return False
    if not g.dd_last or g.dd_day == today:
        return True
    if g.dd_day not in days:
        return False
    gap = [d for d in days if g.dd_day < d < today]
    if not gap:
        return True
    prev, last_value, capital, before = g.dd_last
    recovered = []
    for d in gap:
        text, err, _ = get_py_key(checkpoint_key(d))
        if err:
            return False
        if text:
            anchor, volumes, deals, cash = json.loads(text)
            if anchor != prev or not volumes_match(before, deals, volumes):
                return False
            value = close_value(ctx, d, volumes)
            if value is None:
                return False
        else:
            # 仅修复包允许用已核对的无交易日收盘快照补一个缺失断点。
            # 服务器已有断点或读取失败时，绝不以本地快照替代。
            p = DD_REPAIR
            close = p.get("missed_close") if p else None
            if (not close or d != close["day"] or prev != p["day"] or ACCOUNT != p["account"]
                    or before != p["volumes"] or abs(last_value-p["value"]) > 0.01
                    or capital != p["capital"] or MAX_CAPITAL != capital):
                print("[%s] 缺少可验证的净值断点 %s" % (STRATEGY_NAME, d))
                return False
            volumes = before
            value = close_value(ctx, d, volumes)
            if value is None or abs(value-close["value"]) > 0.01:
                print("[%s] %s 收盘日线未就绪或与归档不符" % (STRATEGY_NAME, d))
                return False
            deals, cash = [], MAX_CAPITAL  # 归档已核对可用现金足以覆盖整个预算，不保存账户余额
        rate = day_return(last_value, capital, value, deals_net_cash(deals))
        capital = max(value, min(value+cash, MAX_CAPITAL))
        if not math.isfinite(rate) or abs(rate)>DD_MAX_DAY_MOVE or capital <= 0:
            return False
        recovered.append((d, rate, (d, value, capital, volumes)))
        prev, last_value, before = d, value, volumes
    current = {c:p.m_nVolume for c,p in own_positions()}
    if not volumes_match(before, today_deals(today), current):
        return False
    for d, rate, last in recovered:
        record_performance(last, rate)
        g.dd_index, g.dd_peak, g.dd_fire_day = update_drawdown(
            g.dd_index, g.dd_peak, g.dd_fire_day, d, rate, halt_elapsed(days,d,g.dd_fire_day))
        g.dd_day, g.dd_last = d, last
        print("[%s] 恢复净值 %s %+.4f%% %.6f" % (STRATEGY_NAME,d,rate*100,g.dd_index))
    save_dd_state()
    print_performance(_dt.datetime.now(), days, "断点恢复", False)
    return not g.dd_dirty


def today_deals(today):
    """今天本策略品种的成交 [(代码, 是否卖出, 数量, 成交额, 手续费)]。m_nOffsetFlag：48 买、49 卖"""
    out = []
    seen = set()
    for d in dated_details("deal", "m_strTradeDate", today):
        key = (d.m_strOrderSysID, d.m_strTradeID)
        if not all(key):
            raise ValueError("成交编号缺失")
        if key in seen:
            continue
        seen.add(key)
        code = "%s.%s" % (d.m_strInstrumentID, d.m_strExchangeID)
        if is_strategy_stock(code):
            amount = float(getattr(d, "m_dTradeAmount", 0) or 0) or d.m_dPrice * d.m_nVolume
            out.append((code, d.m_nOffsetFlag == 49, d.m_nVolume, amount, float(getattr(d, "m_dComssion", 0) or 0)))
    return out


def drawdown_close(ContextInfo, now):
    """
    每个交易日收盘后记一次策略净值，判断组合回撤清仓。只改内存里的状态，不下单（清仓在下一个交易日的 daily_check 里做）

    净值按"当天盈亏 / 策略资金"累乘，只看本策略品种的持仓和成交：闲置资金、出入金、其他品种不算。
    缩减预算而旧仓尚未减下来的过渡期，策略资金至少按实际管理股票市值计算。
    未对账时保留上次有效断点，不写零收益。
    """
    today, hhmm = now.strftime("%Y%m%d"), now.strftime("%H%M")
    if hhmm < DD_SNAPSHOT_TIME or g.dd_day == today:
        return
    load_dd_state()
    if not g.dd_loaded:
        print("[%s] 未读到净值，今天不保存" % STRATEGY_NAME)
        return
    if g.dd_day == today:
        return
    days = trading_days(ContextInfo)
    if today not in days:
        return
    capital, _ = get_capital()
    positions = own_positions()
    if capital <= 0 or any(p.m_dMarketValue <= 0 for _, p in positions):
        return                                     # 资金或市值还没回报：下一分钟再试
    value = sum(p.m_dMarketValue for _, p in positions)
    volumes = dict((c, p.m_nVolume) for c, p in positions)

    rate, note = 0.0, ""
    earlier = [d for d in days if d < today]
    if g.dd_last is None:
        note = "（开始记录）"
    elif not earlier or g.dd_last[0] != earlier[-1]:
        print("[%s] 净值待核：缺少交易日，保留 %s" % (STRATEGY_NAME, g.dd_day))
        return
    else:
        deals = today_deals(today)
        if not volumes_match(g.dd_last[3], deals, volumes):
            print("[%s] 净值待核：成交和持仓不符" % STRATEGY_NAME)
            return
        rate = day_return(g.dd_last[1], g.dd_last[2], value, deals_net_cash(deals))
        if not math.isfinite(rate) or abs(rate) > DD_MAX_DAY_MOVE:
            print("[%s] 净值待核：日收益异常" % STRATEGY_NAME)
            return
    last = (today, value, max(capital, value), volumes)
    record_performance(last, rate)
    g.dd_day = today
    was_halted = g.dd_fire_day
    g.dd_index, g.dd_peak, g.dd_fire_day = update_drawdown(g.dd_index, g.dd_peak, g.dd_fire_day, today, rate,
                                                           halt_elapsed(days, today, g.dd_fire_day))
    # 缩减预算不会自动卖出旧仓。过渡期分母至少覆盖仍在管理的股票市值，
    # 不能把 20 万旧仓的盈亏当成只投入 5 万的收益率。
    g.dd_last = last
    drawdown = g.dd_index / g.dd_peak - 1
    print("[%s] 组合净值 %s：今天 %+.2f%%，净值 %.4f，最高 %.4f，回撤 %.2f%%（清仓线 %.0f%%）%s，%s"
          % (STRATEGY_NAME, today, rate * 100, g.dd_index, g.dd_peak, drawdown * 100, DD_LIMIT * 100, note, save_dd_state()))
    print_performance(now, days, "收盘", False)
    if g.dd_fire_day == today:
        print("[%s] 警告：组合回撤 %.2f%%，触发清仓：下一个交易日 %s:%s 全部卖出，之后空仓 %d 个交易日"
              % (STRATEGY_NAME, drawdown * 100, CHECK_TIME[:2], CHECK_TIME[2:], DD_COOLDOWN_DAYS))
    elif was_halted and not g.dd_fire_day:
        print("[%s] 组合回撤清仓期结束：最高点按今天净值重算，下一个交易日 %s:%s 按排名买回" % (STRATEGY_NAME, CHECK_TIME[:2], CHECK_TIME[2:]))


def _first_level(levels):
    """五档行情的第一档；没有挂单或取不到时为 0"""
    try:
        return float(levels[0] or 0)
    except (TypeError, IndexError, KeyError, ValueError):
        return 0.0


def ticks(ContextInfo, codes):
    """{代码: (最新价, 今日有成交, 涨停价, 跌停价, 卖一, 买一)}；取不到卖一、买一时为 0"""
    out = {}
    full = ContextInfo.get_full_tick(list(codes)) if codes else {}
    for code in codes:
        t = full.get(code) or {}
        detail = ContextInfo.get_instrumentdetail(code) or {}
        out[code] = (float(t.get("lastPrice") or 0), float(t.get("volume") or 0) > 0,
                     float(detail.get("UpStopPrice") or 0), float(detail.get("DownStopPrice") or 0),
                     _first_level(t.get("askPrice")), _first_level(t.get("bidPrice")))
    return out


def preview_rebalance(ContextInfo, ranks, signal_day, title, n_drop=N_DROP):
    """按 ranks 调仓预计卖出、买入哪些股票。只打印，不下单、不改策略状态"""
    if g.dd_fire_day or g.dd_empty_wait:
        print("[%s] %s：%s，不调仓、不买入" % (STRATEGY_NAME, title, "组合回撤清仓期（%s 触发）" % g.dd_fire_day if g.dd_fire_day else "重启时账户空仓，等待中"))
        return
    holdings = get_holdings(ContextInfo)
    names = dict((c, ContextInfo.get_stock_name(c)) for c in holdings)
    q = ticks(ContextInfo, holdings)
    held_st = set(c for c in holdings if is_st_name(names[c]))
    sells = plan_sells(dict((c, (h[1], h[2], q[c][0])) for c, h in holdings.items()), ranks, held_st, True, n_drop)
    skip = just_exited(g.exited, signal_day)
    print("[%s] %s：信号日 %s，价格用最新价（盘后即收盘价），实际在 09:31 按实时价重算" % (STRATEGY_NAME, title, signal_day))
    print("  持仓 %d 只：" % len(holdings))
    for c in sorted(holdings, key=lambda c: ranks.get(c, len(ranks))):
        cost, price = holdings[c][2], q[c][0]
        print("    %s %s  名次 %s  成本 %.2f  现价 %.2f  %s  止损线 %.2f%s"
              % (c, names[c], ranks[c] + 1 if c in ranks else "不在股票池", cost, price,
                 "%+.1f%%" % ((price / cost - 1) * 100) if cost and price else "盈亏未知",
                 cost * (1 + STOP_LOSS), "  → 卖（%s）" % sells[c] if c in sells else ""))
    capital, _ = get_capital()
    count = position_plan(capital)[0] if capital > 0 else TOP_K
    need = count - (len(holdings) - len(sells))
    buys = []
    for c in sorted(ranks, key=lambda c: ranks[c]):
        if len(buys) >= need:
            break
        if c not in holdings and c not in skip and not is_st_name(ContextInfo.get_stock_name(c)):
            buys.append(c)
    print("  预计卖出 %d 只，买入 %d 只（停牌、涨停、买不起一手的顺延下一名）：" % (len(sells), len(buys)))
    for c in buys:
        print("    买 %s %s  第 %d 名" % (c, ContextInfo.get_stock_name(c), ranks[c] + 1))


def evening_preview(ContextInfo, day):
    """日线到 day 后，用 day 及以前的日线预览下次调仓（每天一次）"""
    if g.preview_day == day:
        return
    g.preview_day = day
    after = (_dt.datetime.strptime(day, "%Y%m%d") + _dt.timedelta(days=1)).strftime("%Y%m%d")
    result = signal_for(ContextInfo, after)
    if not result or result[2]:
        return
    nxt = rebalance_after(trading_days(ContextInfo), day)
    title = "下次调仓 %s（%s 之后第 %d 个交易日）预览" % (nxt[1], day, nxt[0]) if nxt else "调仓预览"
    preview_rebalance(ContextInfo, result[0], result[1], title, drop_limit(nxt[1] if nxt else ""))


def decision_event(code, action, reason, quantity=0, limit=0, last=0):
    """只记录决策。ASCII 校验帧避免中文日志截断，记录失败不干扰交易。"""
    try:
        rank = (getattr(g, "ranks", None) or {}).get(code)
        fields = (STRATEGY_NAME, _dt.datetime.now().strftime("%Y%m%d%H%M%S%f"),
                  getattr(g, "signal_day", "") or "-", code, action,
                  str(reason).encode("utf8").hex(), str(rank + 1 if rank is not None else 0),
                  str(quantity), "%.2f" % limit, "%.2f" % last)
        print("DA1|" + score_frame("|".join(fields))[4:])
    except Exception:
        print("[ashare20w] AUDIT_WRITE_FAILED")


def order(ContextInfo, code, side, volume, price, reason, last=0.0, retry=False):
    """price 是保护限价（最新价 ±PRICE_ADD），交易所按盘口价成交"""
    quote = "最新价 %.2f，" % last if last else ""
    print("[%s] %s %s %d 股，%s限价 %.2f（%s）%s" % (STRATEGY_NAME, side, code, volume, quote, price, reason,
                                                 "【空跑未下单】" if DRY_RUN else ""))
    if DRY_RUN:
        return
    decision_event(code, "BUY" if side == "买" else "SELL", reason, volume, price, last)
    if not prepare_order(code, side, volume, price, retry):
        decision_event(code, "BLOCK", "下单检查未通过", volume, price, last)
        print("[%s] %s 下单检查未通过" % (STRATEGY_NAME, code))
        return False
    op = 23 if side == "买" else 24
    passorder(op, 1101, ACCOUNT, code, 11, price, volume, STRATEGY_NAME, 2, STRATEGY_NAME, ContextInfo)
    if not g.order_check_at:
        g.order_check_at = _dt.datetime.now() + _dt.timedelta(seconds=ORDER_CHECK_SECONDS)
    return True


def daily_check(ContextInfo, today, risk_only=False):
    """09:31：ST、止损、止盈每天查；调仓日加上淘汰卖出，卖单成交后再买；其余日子持仓不足目标只数时按排名补满"""
    g.phase = "checked"
    g.refill_limit = None
    if not g.ranks:
        g.stale = True
        print("[%s] 警告：到 %s 还没算出信号，今天只做 ST、止损、止盈检查，不调仓" % (STRATEGY_NAME, CHECK_TIME))
    days = trading_days(ContextInfo)
    holdings = get_holdings(ContextInfo)
    check_empty_restart(ContextInfo, today)
    halted = in_drawdown_halt(days, today, g.dd_fire_day)
    waiting = not holdings and in_drawdown_halt(days, today, g.dd_empty_wait)
    if not waiting:
        g.dd_empty_wait = ""
    scheduled = is_rebalance_day(days, today)
    g.rebalance_today = not risk_only and scheduled and not g.stale and not halted and not waiting
    names = dict((c, ContextInfo.get_stock_name(c)) for c in holdings)
    held_st = set(c for c in holdings if is_st_name(names[c]))
    q = ticks(ContextInfo, holdings)

    view = dict((c, (h[1], h[2], q[c][0])) for c, h in holdings.items())
    sells = plan_sells(view, g.ranks, held_st, g.rebalance_today or not holdings, drop_limit(today))
    if not risk_only:
        sells.update(dict((c, r) for c, r in g.pending_exit.items() if c in holdings and c not in sells))
    g.pending_exit = {}
    if halted:
        for code in holdings:
            sells.setdefault(code, DD_SELL_REASON)

    if risk_only:
        already = set(orders_today(True)) | set(orders_today(False)) | set(g.journal or {})
        sells = {c:r for c,r in sells.items() if c not in already}
    for code, reason in sells.items():
        _, can_sell, _ = holdings[code]
        price, traded, _, down, _, bid = q[code]
        if can_sell <= 0 or not traded or not price or (down and price <= down + 0.001):
            decision_event(code, "WAIT", reason + "/" + ("不可卖" if can_sell <= 0 else "行情无效" if not traded or not price else "跌停"), can_sell, 0, price or 0)
            g.pending_exit[code] = reason              # 跌停、停牌、T+1：明天再卖
            continue
        if order(ContextInfo, code, "卖", can_sell, sell_limit(price, bid, down), reason, price) is False:
            continue
        g.planned_sells.add(code)
        if reason in ("止损", "止盈"):
            g.exited[code] = today

    for code in holdings:
        if code not in sells:
            decision_event(code, "HOLD", "本轮未安排卖出", 0, 0, q[code][0] or 0)
    g.sell_sent_at = _dt.datetime.now() if g.planned_sells else None   # 跌停、停牌的没发单，不用等，也不算"没报到账户"
    if risk_only:
        g.phase, g.refill_limit, g.rebalance_today = "bought", 0, False
        note = "仅检查 ST、止损止盈、回撤清仓，不调仓不补仓"
    elif halted:
        g.refill_limit = 0
        note = "组合回撤清仓期（%s 触发，第 %d / %d 个交易日），全部卖出、不买入" % (g.dd_fire_day, halt_elapsed(days, today, g.dd_fire_day), DD_COOLDOWN_DAYS)
    elif waiting:
        g.refill_limit = 0
        note = "重启时账户空仓，等待第 %d / %d 个交易日，不买入" % (halt_elapsed(days, today, g.dd_empty_wait), DD_COOLDOWN_DAYS)
    elif g.rebalance_today:
        note = "今天是调仓日" + ("（一次换仓：不限淘汰只数）" if drop_limit(today) is None else "")
    elif scheduled:
        note = "今天是调仓日，但信号没准备好（见上面的警告），不调仓"
    elif not holdings and not g.stale:
        g.rebalance_today = True
        note = "空仓，今天建仓"
    else:
        g.refill_limit = 0 if g.stale else refill_count(get_capital()[0], len(holdings))
        if g.refill_limit:
            g.rebalance_today = True
            note = "今天不调仓，开盘持仓不足，按排名补 %d 只" % g.refill_limit
        else:
            note = "今天不调仓，" + rebalance_note(days, today)
    print("[%s] %s：持仓 %d 只，卖出 %d 只。%s" % (STRATEGY_NAME, today, len(holdings), len(sells), note))


def try_buy(ContextInfo):
    """
    调仓日、非调仓日补仓：本策略的卖单完结（或等满 BUY_WAIT_SECONDS）后补足到 TOP_K 只（非调仓日最多 g.refill_limit 只）

    等满还没成交的卖单仍算持仓：那只股票还在账户里，再买就超过 TOP_K 只和资金上限
    （账户可用资金远大于策略资金时，光靠可用资金拦不住）。今天卖过的、上一交易日止损止盈卖掉的不买，今天下过买单的（含废单）不重复下
    """
    opened = open_orders()
    if g.sell_sent_at:
        now = _dt.datetime.now()
        if opened and (now - g.sell_sent_at).total_seconds() < BUY_WAIT_SECONDS:
            g.sells_done_at = None
            return
        if not opened:
            g.sells_done_at = g.sells_done_at or now
            if (now - g.sells_done_at).total_seconds() < CASH_SETTLE_SECONDS:
                return
        if not DRY_RUN and not ordered_today():
            g.order_check_at = None
            warn_not_routed()
            return
    g.phase = "bought"

    capital, available = get_capital()
    if capital <= 0:
        return
    count, value = position_plan(capital)
    holdings = get_holdings(ContextInfo)
    sells_today, buys_today = orders_today(True), orders_today(False)
    selling = set(c for c, status in sells_today.items() if status == ORDER_FILLED)
    if DRY_RUN:
        selling |= g.planned_sells                                 # 空跑没有委托，当作已卖出
    # 已成交的买单持仓回报可能还没到，也占名额：否则重启落在这几秒内会把同一批再买一遍
    buying = set(c for c, sell in opened if not sell) | set(c for c, status in buys_today.items() if status == ORDER_FILLED)
    stuck = sorted(c for c, sell in opened if sell and c in holdings)
    if stuck:
        print("[%s] 卖单等到现在还没成交：%s，仍算持仓（持仓不超过 %d 只）" % (STRATEGY_NAME, " ".join(stuck), count))
    need = buy_count(count, holdings, selling, buying)
    if g.refill_limit is not None:
        need = min(need, g.refill_limit)                           # 今天新卖出的第二天再补
    if need <= 0:
        return

    reserved = pending_buy_reserve(own_orders(), holdings)
    if reserved is None:
        g.phase = "checked"
        if not getattr(g, "budget_waiting", False):
            print("[%s] 买单或成交持仓回报未齐，暂不新增买单，避免超出 %.0f 元预算" % (STRATEGY_NAME, MAX_CAPITAL))
        g.budget_waiting = True
        return
    g.budget_waiting = False
    held_value = sum(p.m_dMarketValue for code, p in own_positions() if code not in selling)
    remaining = max(0.0, capital * CASH_RATIO - held_value - reserved)
    if remaining < MIN_ORDER_VALUE:
        print("[%s] 新买预算不足：资金 %.0f，持仓市值 %.0f，在途买单预留 %.0f，剩余 %.0f；不新增买单"
              % (STRATEGY_NAME, capital, held_value, reserved, remaining))
        return

    skip = just_exited(g.exited, g.signal_day)
    if skip:
        print("[%s] 上一交易日止损止盈卖掉的今天不买，排名往下顺延：%s" % (STRATEGY_NAME, " ".join(sorted(skip))))
    candidates = [c for c in sorted(g.ranks, key=lambda c: g.ranks[c])
                  if c not in holdings and c not in buys_today and c not in sells_today and c not in g.planned_sells
                  and c not in skip][: need * 5]
    q = ticks(ContextInfo, candidates)
    bought = 0
    for code in candidates:
        if bought >= need:
            break
        if is_st_name(ContextInfo.get_stock_name(code)):
            decision_event(code, "SKIP", "ST")
            continue
        price, traded, up, _, ask, _ = q[code]
        if not traded or not price or (up and price >= up - 0.001):
            decision_event(code, "SKIP", "行情无效" if not traded or not price else "涨停", 0, 0, price or 0)
            continue
        limit_price = buy_limit(price, ask, up)
        budget = min(value, available, remaining)
        volume = buy_volume(limit_price, budget)
        if not volume:
            decision_event(code, "SKIP", "预算不足 %.2f" % budget, 0, limit_price, price)
            continue
        if order(ContextInfo, code, "买", volume, limit_price, "补仓", price) is False:
            break
        used = buy_cash_needed(limit_price, volume)
        available -= used
        remaining -= used
        bought += 1
    print("[%s] 计划买入 %d 只，报出 %d 只" % (STRATEGY_NAME, need, bought))
