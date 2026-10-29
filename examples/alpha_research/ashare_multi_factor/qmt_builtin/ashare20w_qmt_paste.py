# coding: gbk
# 【复制粘贴用】打开本文件全选复制，粘贴进 QMT 策略编辑器；不要用 QMT「导入」导入本文件
# ruff: noqa: UP009, UP031, E741, F821, N803, B905  （passorder、get_trade_detail_data 等由 QMT 注入）
"""
ashare20w 多因子策略 —— 大 QMT 内置 Python 版

运行时不读写任何文件、不连接任何网络。下单只在 QMT 内部完成。
信号：优先用本机外部进程（qmt_signal_bridge.py）经 Windows 共享内存送来的信号（券商 2026-10-29 书面同意），
与本策略自己算的交叉核对；外部信号没有或不合格时用自己算的。收盘后本策略把当天全市场日线经共享内存送给外部进程。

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
- 账户里的主板、创业板个股都视为本策略持仓（QMT 持仓不区分策略）；ETF、可转债、科创板等持仓不碰

使用
----
1. QMT「数据管理」里补充沪深 A 股、沪深300 的日线数据（之后每天收盘后补一次）
2. 新建 Python 策略，粘贴本文件；主图选 000300.SH、周期 1 分钟；运行模式选「模拟」
3. 在 QMT 运行界面选择资金账号（ACCOUNT 留空即用界面选的）；DRY_RUN = True 时只打印、不下单。先空跑几天，核对打印的
   前 20 名与本地信号一致、拟下单合理，再改为 False
4. 每年 1 月用本地 export_qmt_weights.py 生成当年权重，替换 WEIGHTS 段
5. 外部信号：本地前台运行 python qmt_builtin/qmt_signal_bridge.py（一直开着）。不用外部信号时 EXTERNAL_SIGNAL = False

运行环境：QMT 官方 Python 3.12（自带 pandas，get_market_data_ex 需要它）。不支持 Python 3.6。
因子计算只用标准库 math，与本地 vnpy 表达式逐个核对过。
"""

import datetime as _dt
import math
import sys
import time

# 共享内存通道：由 make_qmt_copies.py 从 shm_channel.py 同步，勿手改
# SHM-BEGIN
import json
import struct
import zlib

try:
    import mmap
except Exception:                    # QMT 的导入钩子可能不放行；不影响引用本段的策略加载，打开通道时才报错
    mmap = None

SHM_MAGIC = b"AS20"
SHM_VERSION = 1
SHM_HEADER = struct.Struct("<4sHHQIId")
SHM_SIZE = 32 * 1024 * 1024          # 每个通道 32MB（全市场 10 天日线约 5MB）
SHM_Q2X = "Local\\ashare20w_q2x"     # 探测用：QMT -> 外部
SHM_X2Q = "Local\\ashare20w_x2q"     # 探测用：外部 -> QMT
SHM_BARS = "Local\\ashare20w_bars"   # QMT 写：收盘后的全市场日线、交易日历、证券简称
SHM_SIGNAL = "Local\\ashare20w_signal"   # 外部写：全市场信号得分
SHM_SMALL = 4 * 1024 * 1024          # 下面三个通道的大小（两边必须一致）
SHM_CONTRACTS = "Local\\ashare20w_contracts"   # QMT 中转写：合约（名称、最小价位、涨跌停价）
SHM_STATE = "Local\\ashare20w_state"   # QMT 中转写：每秒一份资金、持仓、委托、成交、行情、命令回执
SHM_CMD = "Local\\ashare20w_cmd"       # vnpy 写：订阅列表和待执行的下单、撤单命令


class ShmChannel:
    """命名共享内存通道：write() 只能由一个进程调用；read() 返回 (序号, 写入时间, 内容) 或 None"""

    def __init__(self, name, size=SHM_SIZE):
        self.name = name
        self.size = size
        if mmap is None:
            raise RuntimeError("mmap 模块不可用")
        self.mm = mmap.mmap(-1, size, tagname=name)
        self.last_seq = 0

    def close(self):
        self.mm.close()

    def _seq(self):
        return SHM_HEADER.unpack_from(self.mm, 0)[3]

    def write(self, obj):
        payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if SHM_HEADER.size + len(payload) > self.size:
            raise ValueError("消息 %d 字节，超过通道容量 %d" % (len(payload), self.size - SHM_HEADER.size))
        seq = self._seq()
        seq += 1 if seq % 2 == 0 else 0          # 上一个写者中途退出留下的奇数，直接接着用
        SHM_HEADER.pack_into(self.mm, 0, SHM_MAGIC, SHM_VERSION, 0, seq, 0, 0, 0.0)
        self.mm[SHM_HEADER.size:SHM_HEADER.size + len(payload)] = payload
        SHM_HEADER.pack_into(self.mm, 0, SHM_MAGIC, SHM_VERSION, 0, seq + 1, len(payload),
                             zlib.crc32(payload), time.time())
        return (seq + 1) // 2

    def read(self, retries=5):
        for _ in range(retries):
            magic, version, _, seq1, length, crc, ts = SHM_HEADER.unpack_from(self.mm, 0)
            if magic != SHM_MAGIC or seq1 == 0:
                return None                          # 还没人写过
            if seq1 % 2 or version != SHM_VERSION or length > self.size - SHM_HEADER.size:
                time.sleep(0.001)
                continue
            payload = bytes(self.mm[SHM_HEADER.size:SHM_HEADER.size + length])
            if self._seq() != seq1 or zlib.crc32(payload) != crc:
                time.sleep(0.001)
                continue
            return seq1 // 2, ts, json.loads(payload.decode("utf-8"))
        return None

    def read_new(self):
        """有比上次更新的消息才返回，否则 None"""
        msg = self.read()
        if msg is None or msg[0] == self.last_seq:
            return None
        self.last_seq = msg[0]
        return msg
# SHM-END

# ======================================================================
# 参数
# ======================================================================
ACCOUNT = ""                       # 留空：用 QMT 运行界面里选的资金账号（QMT 注入的全局变量 account）
STRATEGY_NAME = "ashare20w"
DRY_RUN = True                     # True：只打印拟下单，不真的下单
# 核对用：填一个交易日（如 "20261023"），启动时用该日及以前的日线算一次信号并打印前 20，与本地信号对比。
# 只打印，不影响交易；核对完改回 ""
VERIFY_SIGNAL_DAY = ""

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
MIN_COVERAGE = 0.9                 # 有日线的股票不到股票池的这个比例（如深市没下载）：不调仓
MARKET_SECTOR = "沪深A股"
BENCHMARK = "000300.SH"

# 外部信号（共享内存，见 shm_channel.py、qmt_signal_bridge.py）：
# 收盘后把当天全市场日线送给外部进程，外部更新实验室、重算信号后送回；09:20 优先用外部信号，
# 与本策略自己算的交叉核对，排名相关系数低于 MIN_SIGNAL_CORR 当天不调仓；没有外部信号或不合格时用自己算的
EXTERNAL_SIGNAL = False            # True：启用（需先跑通 qmt_shm_probe、本地运行 qmt_signal_bridge.py）
BARS_PUSH_TIME = "1540"            # 收盘后送日线的时点（外部要 15:30 后才收）
BARS_PUSH_DAYS = 10                # 送最近多少个交易日（外部漏收几天也能补上）
MIN_SIGNAL_CORR = 0.95             # 外部信号与本策略信号的排名相关系数下限
MIN_EXTERNAL_COUNT = 3000          # 外部信号股票数下限
TIMER = "60nSecond"                # 定时器：收盘后、开盘前没有 K 线推送，靠它触发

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
    一只股票最后一个交易日的 43 个因子值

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
# 外部信号（纯函数，可在本地测试）
# ======================================================================
def spearman(order_a, order_b):
    """两个按得分从高到低排列的代码列表，在共同代码上的排名相关系数：(rho, 共同只数)"""
    common = set(order_a) & set(order_b)
    n = len(common)
    if n < 3:
        return NAN, n
    ra = dict((c, i) for i, c in enumerate(c for c in order_a if c in common))
    rb = dict((c, i) for i, c in enumerate(c for c in order_b if c in common))
    d2 = sum((ra[c] - rb[c]) ** 2 for c in common)
    return 1 - 6.0 * d2 / (n * (n * n - 1)), n


def check_external_signal(msg, prev_day, own_scores, own_stale):
    """
    外部信号是否可用：(得分列表或 None, 说明, 是否当天不调仓)

    msg：外部写入的内容（{"type": "signal", "signal_day", "scores": [[代码, 得分], ...]}）或 None；
    own_scores：本策略自己算的 [(代码, 得分)]；own_stale：本策略的日线是否不全（不全就没法交叉核对）
    """
    if not msg:
        return None, "没有外部信号（外部进程没运行或还没算完）", False
    if msg.get("type") != "signal":
        return None, "外部信号格式不对：%s" % msg.get("type"), False
    day = str(msg.get("signal_day", ""))
    if day != prev_day:
        return None, "外部信号日 %s 不是上一个交易日 %s" % (day, prev_day), False
    scores = [(str(c), float(s)) for c, s in msg.get("scores") or [] if not is_excluded_board(str(c))]
    if len(scores) < MIN_EXTERNAL_COUNT:
        return None, "外部信号只有 %d 只，少于 %d" % (len(scores), MIN_EXTERNAL_COUNT), False
    if own_stale or not own_scores:
        return scores, "外部信号 %s，%d 只（本策略日线不全，无法交叉核对）" % (day, len(scores)), False
    rho, n = spearman([c for c, _ in scores], [c for c, _ in own_scores])
    top = len(set(c for c, _ in scores[:TOP_K]) & set(c for c, _ in own_scores[:TOP_K]))
    note = "外部信号 %s，%d 只；与本策略信号共同 %d 只，排名相关 %.4f，前 %d 重合 %d 只" % (
        day, len(scores), n, rho, TOP_K, top)
    if _nan(rho) or rho < MIN_SIGNAL_CORR:
        return None, note + "。相关系数低于 %.2f，两边数据可能有一边不对，今天不调仓" % MIN_SIGNAL_CORR, True
    return scores, note, False


# ======================================================================
# QMT 运行时（以下函数只在 QMT 里调用）
# ======================================================================
class G:
    pass


g = G()


def init(ContextInfo):
    global ACCOUNT
    ACCOUNT = ACCOUNT or str(globals().get("account") or "")
    g.disabled = not ACCOUNT
    if g.disabled:
        print("[%s] 没有资金账号：在运行界面选择账号，或在 ACCOUNT 里填写。策略不运行" % STRATEGY_NAME)
        return
    print("[%s] 资金账号 ****%s" % (STRATEGY_NAME, ACCOUNT[-4:]))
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
    g.signal_tried = ""           # 上次尝试算信号的时分：失败时每 5 分钟重试一次
    g.trading_day = False
    g.pushed_day = ""             # 已把哪天的收盘日线送给外部
    g.push_tried = ""
    g.bars_ch = g.signal_ch = None
    if EXTERNAL_SIGNAL:
        open_channels(ContextInfo)
    if sys.version_info < (3, 12):
        print("[%s] 当前是 Python %s，本策略需要 QMT 的 Python 3.12 环境" % (STRATEGY_NAME, sys.version.split()[0]))
    if not WEIGHTS:
        print("[%s] 没有因子权重：先用本地 export_qmt_weights.py 生成 WEIGHTS 段" % STRATEGY_NAME)
    print("[%s] 启动：资金上限 %.0f，%s" % (STRATEGY_NAME, MAX_CAPITAL, "只打印不下单" if DRY_RUN else "实盘下单"))
    if VERIFY_SIGNAL_DAY:
        days = trading_days(ContextInfo)
        later = [d for d in days if d > VERIFY_SIGNAL_DAY]
        print("[%s] 核对：用 %s 及以前的日线算信号" % (STRATEGY_NAME, VERIFY_SIGNAL_DAY))
        compute_signal(ContextInfo, later[0] if later else "99999999")
        g.ranks = {}                  # 核对结果不用于交易


def open_channels(ContextInfo):
    """打开共享内存通道并注册定时器；失败只打印，策略照常用自己算的信号"""
    try:
        g.bars_ch = ShmChannel(SHM_BARS)
        g.signal_ch = ShmChannel(SHM_SIGNAL)
        print("[%s] 共享内存已打开：%s（送日线）、%s（收信号）" % (STRATEGY_NAME, SHM_BARS, SHM_SIGNAL))
    except Exception as e:
        g.bars_ch = g.signal_ch = None
        print("[%s] 共享内存打不开（%s: %s），只用本策略自己算的信号" % (STRATEGY_NAME, type(e).__name__, e))
        return
    try:
        ContextInfo.run_time("on_timer", TIMER, "2019-01-01 00:00:00", "SH")
        print("[%s] 定时器 %s 已注册" % (STRATEGY_NAME, TIMER))
    except Exception as e:
        print("[%s] 定时器注册失败（%s: %s）：收盘后送不了日线，开盘前要等第一根 K 线才算信号"
              % (STRATEGY_NAME, type(e).__name__, e))


def handlebar(ContextInfo):
    if g.disabled or not ContextInfo.is_last_bar():
        return
    tick(ContextInfo)


def on_timer(ContextInfo):
    if not g.disabled:
        tick(ContextInfo)


def tick(ContextInfo):
    now = _dt.datetime.now()
    today = now.strftime("%Y%m%d")
    hhmm = now.strftime("%H%M")

    if today != g.day:
        new_day(ContextInfo, today)
    if not g.trading_day:
        return

    if (g.bars_ch is not None and hhmm >= BARS_PUSH_TIME and g.pushed_day != today
            and (not g.push_tried or minutes_between(g.push_tried, hhmm) >= 5)):
        g.push_tried = hhmm
        push_bars(ContextInfo, today)

    if not g.ranks and hhmm >= SIGNAL_TIME and (not g.signal_tried or minutes_between(g.signal_tried, hhmm) >= 5):
        g.signal_tried = hhmm
        compute_signal(ContextInfo, today)

    if g.phase == "idle" and hhmm >= CHECK_TIME:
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
    g.signal_tried = ""
    g.push_tried = ""
    g.trading_day = today in trading_days(ContextInfo, 30)
    print("[%s] 新的一天 %s%s" % (STRATEGY_NAME, today, "" if g.trading_day else "（非交易日，不做任何事）"))


def minutes_between(a, b):
    """两个 HHMM 之间的分钟数"""
    return (int(b[:2]) * 60 + int(b[2:])) - (int(a[:2]) * 60 + int(a[2:]))


def ordered_today():
    """本策略今天是否已经下过单（委托备注为策略名）"""
    for o in get_trade_detail_data(ACCOUNT, "stock", "order"):
        if getattr(o, "m_strRemark", "") == STRATEGY_NAME:
            return True
    return False


# 收盘日线送给外部进程：由 make_qmt_copies.py 同步到 qmt_vnpy_agent.py，两边共用
# BARS-BEGIN
BAR_FIELDS = ["open", "high", "low", "close", "volume", "amount"]


def trading_days(ContextInfo, count=400):
    days = ContextInfo.get_trading_dates("SH", "", "", count, "1d")
    return [str(d)[:8] for d in days]


def build_bars_message(day, calendar, names, bars, raw_close, index_bars):
    """
    送给外部进程的收盘日线

    bars：{代码: {"dates": [...], "open": [...], ...}}（等比后复权，成交量单位手）；raw_close：{代码: {日期: 不复权收盘价}}
    每只股票一行一天：[日期, 开, 高, 低, 收, 量, 额, 不复权收盘]
    """
    def rows(bar, raw):
        out = []
        for i, d in enumerate(bar["dates"]):
            out.append([d] + [bar[f][i] for f in BAR_FIELDS] + [raw.get(d)])
        return out
    return {
        "type": "bars",
        "day": day,
        "fields": ["date"] + BAR_FIELDS + ["raw_close"],
        "volume_unit": "lot",
        "calendar": calendar,
        "names": names,
        "bars": dict((c, rows(b, raw_close.get(c, {}))) for c, b in bars.items()),
        "index": dict((c, rows(b, {})) for c, b in index_bars.items()),
    }


def fetch_lists(ContextInfo, fields, codes, count, dividend_type):
    """get_market_data_ex 转成 {代码: {"dates": [...], 字段: [...]}}（含今天、含停牌日的原样数据）"""
    data = ContextInfo.get_market_data_ex(fields, codes, period="1d", count=count, dividend_type=dividend_type,
                                          fill_data=False, subscribe=False)
    out = {}
    for code, df in data.items():
        if df is None or not len(df):
            continue
        bar = {"dates": [str(x).replace("-", "")[:8] for x in df.index]}
        for field in fields:
            bar[field] = [float(x) for x in df[field].tolist()]
        out[code] = bar
    return out


def push_bars(ContextInfo, today):
    """收盘后把最近 BARS_PUSH_DAYS 天的全市场日线、交易日历、证券简称送给外部进程；当天日线不全就 5 分钟后再试"""
    t0 = time.time()
    codes = ContextInfo.get_stock_list_in_sector(MARKET_SECTOR)
    try:
        bars = fetch_lists(ContextInfo, BAR_FIELDS, codes, BARS_PUSH_DAYS, "back_ratio")
        fresh = [c for c in codes if c in bars and bars[c]["dates"][-1] == today]
        missing = [c for c in codes if c not in fresh]
        if len(fresh) < len(codes) * MIN_COVERAGE and "download_history_data" in globals():
            print("[%s] %s 日线只有 %d/%d 只，补充下载缺的 %d 只……" % (STRATEGY_NAME, today, len(fresh), len(codes),
                                                                 len(missing)))
            for code in missing:
                download_history_data(code, "1d", today, today)
            bars = fetch_lists(ContextInfo, BAR_FIELDS, codes, BARS_PUSH_DAYS, "back_ratio")
            fresh = [c for c in codes if c in bars and bars[c]["dates"][-1] == today]
        if len(fresh) < len(codes) * MIN_COVERAGE:
            print("[%s] %s 日线只有 %d/%d 只，没有送出；请在「数据管理」补充今天的沪深A股日线，5 分钟后再试"
                  % (STRATEGY_NAME, today, len(fresh), len(codes)))
            return
        raw = fetch_lists(ContextInfo, ["close"], list(bars), BARS_PUSH_DAYS, "none")
        raw_close = dict((c, dict(zip(b["dates"], b["close"]))) for c, b in raw.items())
        index_bars = fetch_lists(ContextInfo, BAR_FIELDS, [BENCHMARK], BARS_PUSH_DAYS, "none")
        names = dict((c, ContextInfo.get_stock_name(c)) for c in codes)
        calendar = trading_days(ContextInfo, 300)
        msg = build_bars_message(today, calendar, names, bars, raw_close, index_bars)
        seq = g.bars_ch.write(msg)
    except Exception as e:
        print("[%s] 送日线出错（%s: %s），5 分钟后再试" % (STRATEGY_NAME, type(e).__name__, e))
        return
    g.pushed_day = today
    print("[%s] 已把 %s 收盘日线送给外部：%d 只（当天有日线 %d 只），第 %d 条，用时 %.1f 秒"
          % (STRATEGY_NAME, today, len(bars), len(fresh), seq, time.time() - t0))
# BARS-END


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
        n = sum(1 for c in codes if c.endswith(ex))
        k = sum(1 for c, bar in bars.items() if c.endswith(ex) and bar["dates"][-1] == signal_day)
        if n and k < n * MIN_COVERAGE:
            out.append((ex[1:], n, k))
    return out


def use_external_signal(ContextInfo, prev_day, scores, names):
    """有合格的外部信号就换成外部的（再剔除 ST），返回 (得分列表, 来源)；相关性太低时置 g.stale"""
    if g.signal_ch is None:
        return scores, "本策略"
    try:
        msg = g.signal_ch.read()
    except Exception as e:
        print("[%s] 读外部信号出错（%s: %s），用本策略自己算的" % (STRATEGY_NAME, type(e).__name__, e))
        return scores, "本策略"
    ext, note, block = check_external_signal(msg[2] if msg else None, prev_day, scores, g.stale)
    print("[%s] %s" % (STRATEGY_NAME, note))
    if block:
        g.stale = True
        return scores, "本策略"
    if ext is None:
        return scores, "本策略"
    for c, _ in ext:
        if c not in names:
            names[c] = ContextInfo.get_stock_name(c)
    g.stale = False
    return [(c, s) for c, s in ext if not is_st_name(names[c])], "外部"


def fill_missing_bars(ContextInfo, codes, bars, day, today):
    """上一交易日的日线不全（「数据管理」没补）：用 QMT 的 download_history_data 补缺的股票再重取"""
    if "download_history_data" not in globals():
        return bars
    missing = [c for c in codes if c not in bars or bars[c]["dates"][-1] != day]
    print("[%s] %s 日线缺 %d 只，自动补充下载……" % (STRATEGY_NAME, day, len(missing)))
    t0 = time.time()
    failed = 0
    for code in missing:
        try:
            download_history_data(code, "1d", day, day)
        except Exception:
            failed += 1
    reloaded = load_daily_bars(ContextInfo, codes, today)
    print("[%s] 补充下载用时 %.0f 秒（出错 %d 只），现在有 %s 日线的 %d 只" % (
        STRATEGY_NAME, time.time() - t0, failed, day,
        sum(1 for b in reloaded.values() if b["dates"][-1] == day)))
    return reloaded or bars


def compute_signal(ContextInfo, today):
    """用前一交易日及以前的日线算全市场得分（09:20 起，每天一次）"""
    if not WEIGHTS:
        return
    codes = [c for c in ContextInfo.get_stock_list_in_sector(MARKET_SECTOR) if not is_excluded_board(c)]
    if not codes:
        print("[%s] 股票池为空，请在「数据管理」补充板块数据" % STRATEGY_NAME)
        return
    bars = load_daily_bars(ContextInfo, codes, today)
    sample = bars.get("600000.SH")
    if sample:
        print("[%s] 核对日期：浦发银行 %s" % (STRATEGY_NAME, list(zip(sample["dates"][-3:], sample["close"][-3:]))))
    if not bars:
        print("[%s] 取不到日线，请在「数据管理」补充沪深A股日线" % STRATEGY_NAME)
        return

    days = [d for d in trading_days(ContextInfo) if d < today]
    if days and coverage_shortfall(codes, bars, days[-1]):
        bars = fill_missing_bars(ContextInfo, codes, bars, days[-1], today)

    signal_day = max(bar["dates"][-1] for bar in bars.values())
    g.stale = not days or signal_day != days[-1]
    if g.stale:
        print("[%s] 警告：最新日线是 %s，不是上一个交易日 %s。请在「数据管理」补充日线；"
              "没有合格的外部信号时，今天只做 ST、止损、止盈检查，不调仓" % (STRATEGY_NAME, signal_day, days[-1] if days else "?"))
    short = coverage_shortfall(codes, bars, signal_day)
    if short:
        g.stale = True
        print("[%s] 警告：%s 日线不全（%s）。请在「数据管理」补充沪深A股日线；没有合格的外部信号时，今天只做 ST、止损、止盈检查，不调仓"
              % (STRATEGY_NAME, signal_day, "，".join("%s 股票池 %d 只、有 %s 日线的 %d 只" % (ex, n, signal_day, k)
                                                     for ex, n, k in short)))
    factors = compute_factor_table(bars, signal_day)
    names = dict((c, ContextInfo.get_stock_name(c)) for c in factors)
    factors = dict((c, f) for c, f in factors.items() if not is_st_name(names[c]))
    scores = score_table(factors, WEIGHTS)
    scores, source = use_external_signal(ContextInfo, days[-1] if days else "", scores, names)
    g.ranks = dict((c, i) for i, (c, _) in enumerate(scores))
    g.signal_day = days[-1] if source == "外部" else signal_day
    print("[%s] 信号来源：%s。信号日 %s，%d 只（本策略权重年份 %s）。前 20：" % (STRATEGY_NAME, source, g.signal_day, len(scores),
                                                                    WEIGHTS_YEAR))
    for i, (c, s) in enumerate(scores[:20]):
        print("  %2d %s %s %.4f" % (i + 1, c, names.get(c, ""), s))


def own_positions():
    """账户持仓中属于本策略管理品种的（主板、创业板个股）"""
    out = []
    for p in get_trade_detail_data(ACCOUNT, "stock", "position"):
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
    if not g.ranks:
        g.stale = True
        print("[%s] 警告：到 %s 还没算出信号，今天只做 ST、止损、止盈检查，不调仓" % (STRATEGY_NAME, CHECK_TIME))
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
