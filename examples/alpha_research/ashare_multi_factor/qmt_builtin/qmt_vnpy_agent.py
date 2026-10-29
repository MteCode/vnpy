# coding: utf-8
# ruff: noqa: UP009, UP031, F821, N803, B905  （passorder、cancel、get_trade_detail_data 等由 QMT 注入）
"""
QMT 中转：替代 miniQMT，本机 vnpy（run_live.py + live_strategy.py）经共享内存通过 QMT 收行情、下单

策略逻辑（信号、止损止盈、调仓）全在 vnpy 里，本程序只做中转，不做任何交易决定。券商 2026-10-29 书面同意。

    vnpy QmtShmGateway ──SHM_CMD（订阅列表 + 待执行的下单/撤单命令）──> 本程序 passorder / cancel
    vnpy QmtShmGateway <──SHM_STATE（每秒：资金、持仓、当日委托、成交、订阅行情、命令回执）── 本程序
    vnpy QmtShmGateway <──SHM_CONTRACTS（每天：名称、最小价位、涨跌停价）── 本程序
    qmt_signal_bridge.py <──SHM_BARS（15:40：最近 10 天全市场日线）── 本程序（实验室更新、信号重算）

命令是"状态"而不是"消息"：vnpy 每次写入全部未确认的命令（带递增编号），本程序执行编号大于回执的，
在 SHM_STATE 里回执已处理到的编号，vnpy 收到回执才删。所以漏读、重读都不会多下单：
- 下单前查当日委托里是否已有同一备注（vnpy 的委托号），有就不再下（本程序重启后不会重复下单）
- 命令写入超过 CMD_TTL 秒才收到的不执行（QMT 卡住或重启后，不补发过时的单）
- 只接受主板、创业板个股；买入数量须为 100 的整数倍；当天经本中转买入金额合计不超过 MAX_DAILY_BUY

ALLOW_TRADING = False 时只读：行情、资金、持仓照常推送，下单命令只记录并回执"只读模式，未下单"。
先这样跑通，确认 vnpy 界面里资金、持仓、行情都对，再改 True。

使用
----
1. 先跑通 qmt_shm_probe（确认 QMT 里 mmap、run_time 可用）
2. QMT 新建 Python 策略，粘贴 qmt_vnpy_agent_paste.py；主图 000300.SH、周期 1 分钟；在策略编辑器里点「运行」
   （不要从「模型交易」以外部程序方式运行）。资金账号：运行界面选的，或填 ACCOUNT
3. 本地：python run_live.py（界面「系统」->「连接QMT」，不用填任何参数）
4. 收盘后的日线送给 qmt_signal_bridge.py（本地前台运行），更新实验室并重算信号，vnpy 次日照常读信号文件

运行环境：QMT 官方 Python 3.12。
"""

import datetime as _dt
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
ALLOW_TRADING = False              # False：只读，不下单、不撤单
MAX_DAILY_BUY = 200000.0           # 当天经本中转买入（委托金额，废单不计）合计上限：硬约束 20 万
CMD_TTL = 30                       # 命令写入后超过这么多秒才收到的，不执行
STRATEGY_NAME = "vnpy"             # passorder 的策略名、日志前缀
TIMER = "1nSecond"                 # 定时器：每秒处理命令、推送状态
MARKET_SECTOR = "沪深A股"
BENCHMARK = "000300.SH"
MIN_COVERAGE = 0.9                 # 收盘日线当天有数据的股票不到这个比例，不送
BARS_PUSH_TIME = "1540"            # 收盘后把当天日线送给 qmt_signal_bridge.py
BARS_PUSH_DAYS = 10
RESULT_KEEP = 200                  # 回执里保留最近多少条命令结果

ACTIVE_STATUS = (48, 49, 50, 51, 52, 55)   # 未报、待报、已报、已报待撤、部成待撤、部成
JUNK_STATUS = 57                           # 废单


# ======================================================================
# 纯函数（可在本地测试）
# ======================================================================
def is_strategy_stock(code):
    """主板 60xxxx / 00xxxx、创业板 30xxxx。ETF、可转债、科创板、北交所不接受"""
    return (code.endswith(".SH") and code.startswith("60")) or (code.endswith(".SZ") and code.startswith(("00", "30")))


def order_side(obj):
    """委托、成交的买卖方向：先看操作名（"买入"/"卖出"），再看开平标志（48 买、49 卖）"""
    name = str(getattr(obj, "m_strOptName", "") or "")
    if "买" in name:
        return "buy"
    if "卖" in name:
        return "sell"
    flag = getattr(obj, "m_nOffsetFlag", None)
    return {48: "buy", 49: "sell"}.get(flag, "")


def code_of(obj):
    return "%s.%s" % (getattr(obj, "m_strInstrumentID", ""), getattr(obj, "m_strExchangeID", ""))


def account_row(a):
    return {"balance": float(getattr(a, "m_dBalance", 0) or 0), "available": float(getattr(a, "m_dAvailable", 0) or 0),
            "stock_value": float(getattr(a, "m_dStockValue", 0) or 0)}


def position_row(p):
    """[代码, 数量, 可卖, 成本价, 市值, 昨仓]"""
    volume = int(getattr(p, "m_nVolume", 0) or 0)
    can_use = int(getattr(p, "m_nCanUseVolume", 0) or 0)
    return [code_of(p), volume, can_use, float(getattr(p, "m_dOpenPrice", 0) or 0),
            float(getattr(p, "m_dMarketValue", 0) or 0), int(getattr(p, "m_nYesterdayVolume", can_use) or 0)]


def order_row(o):
    """[备注(vnpy 委托号), 系统委托号, 代码, 方向, 价格, 数量, 已成交, 状态码, 委托时间, 说明]"""
    return [str(getattr(o, "m_strRemark", "") or ""), str(getattr(o, "m_strOrderSysID", "") or ""), code_of(o),
            order_side(o), float(getattr(o, "m_dLimitPrice", 0) or 0),
            int(getattr(o, "m_nVolumeTotalOriginal", 0) or 0), int(getattr(o, "m_nVolumeTraded", 0) or 0),
            int(getattr(o, "m_nOrderStatus", 255) or 255), str(getattr(o, "m_strInsertTime", "") or ""),
            str(getattr(o, "m_strCancelInfo", "") or "")]


def deal_row(d):
    """[成交号, 备注, 系统委托号, 代码, 方向, 价格, 数量, 成交时间]"""
    return [str(getattr(d, "m_strTradeID", "") or ""), str(getattr(d, "m_strRemark", "") or ""),
            str(getattr(d, "m_strOrderSysID", "") or ""), code_of(d), order_side(d),
            float(getattr(d, "m_dPrice", 0) or 0), int(getattr(d, "m_nVolume", 0) or 0),
            str(getattr(d, "m_strTradeTime", "") or "")]


def tick_row(t):
    """get_full_tick 的一只：[时间, 最新, 开, 高, 低, 昨收, 量, 额, 买价5, 买量5, 卖价5, 卖量5]"""
    def five(key):
        v = list(t.get(key) or [])
        return [float(x or 0) for x in (v + [0] * 5)[:5]]
    return [str(t.get("timetag", "")), float(t.get("lastPrice") or 0), float(t.get("open") or 0),
            float(t.get("high") or 0), float(t.get("low") or 0), float(t.get("lastClose") or 0),
            float(t.get("volume") or 0), float(t.get("amount") or 0),
            five("bidPrice"), five("bidVol"), five("askPrice"), five("askVol")]


def bought_today(orders):
    """当天经本中转（备注以 vn 开头）买入的委托金额合计，废单不计"""
    return sum(r[4] * r[5] for r in orders if r[0].startswith("vn") and r[3] == "buy" and r[7] != JUNK_STATUS)


def check_order(cmd, now_ts, orders):
    """下单命令能否执行：("place" | "skip" | "reject", 说明)"""
    remark = str(cmd.get("orderid", ""))
    if any(r[0] == remark for r in orders):
        return "skip", "当日委托里已有 %s，不重复下单" % remark
    if now_ts - float(cmd.get("ts", 0)) > CMD_TTL:
        return "reject", "命令已过时（%.0f 秒前），不执行" % (now_ts - float(cmd.get("ts", 0)))
    code, side = str(cmd.get("code", "")), cmd.get("side")
    price, volume = float(cmd.get("price") or 0), int(cmd.get("volume") or 0)
    if not is_strategy_stock(code):
        return "reject", "%s 不是主板、创业板个股" % code
    if side not in ("buy", "sell"):
        return "reject", "方向不对：%s" % side
    if price <= 0 or volume <= 0:
        return "reject", "价格或数量不对：%s × %s" % (price, volume)
    if side == "buy":
        if volume % 100:
            return "reject", "买入数量 %d 不是 100 的整数倍" % volume
        spent = bought_today(orders)
        if spent + price * volume > MAX_DAILY_BUY:
            return "reject", "当天已买 %.0f，加上这笔 %.0f 超过上限 %.0f" % (spent, price * volume, MAX_DAILY_BUY)
    if not ALLOW_TRADING:
        return "reject", "只读模式（ALLOW_TRADING = False），未下单"
    return "place", ""


def find_order(orders, orderid):
    """按 vnpy 委托号（备注）或系统委托号找当日委托"""
    for r in orders:
        if orderid and orderid in (r[0], r[1]):
            return r
    return None


# ======================================================================
# QMT 运行时
# ======================================================================
class G:
    pass


g = G()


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
    if g.disabled:
        print("[%s] 没有资金账号：在运行界面选择账号，或在 ACCOUNT 里填写。中转不运行" % STRATEGY_NAME)
        return
    ContextInfo.set_account(ACCOUNT)
    g.day = ""
    g.session = ""
    g.ack = 0
    g.results = {}                 # {命令编号: [结果, 说明]}
    g.subscribed = []
    g.pushed_day = ""
    g.push_tried = ""
    g.dumped = False
    g.last_error = ""
    g.contracts_ch = ShmChannel(SHM_CONTRACTS, SHM_SMALL)
    g.state_ch = ShmChannel(SHM_STATE, SHM_SMALL)
    g.cmd_ch = ShmChannel(SHM_CMD, SHM_SMALL)
    g.bars_ch = ShmChannel(SHM_BARS)
    print("[%s] 中转启动：资金账号 ****%s，%s，当天买入上限 %.0f" % (
        STRATEGY_NAME, ACCOUNT[-4:], "可以下单" if ALLOW_TRADING else "只读（不下单）", MAX_DAILY_BUY))
    if sys.version_info < (3, 12):
        print("[%s] 当前是 Python %s，需要 QMT 的 Python 3.12 环境" % (STRATEGY_NAME, sys.version.split()[0]))
    try:
        ContextInfo.run_time("on_timer", TIMER, "2019-01-01 00:00:00", "SH")
        print("[%s] 定时器 %s 已注册" % (STRATEGY_NAME, TIMER))
    except Exception as e:
        print("[%s] 定时器注册失败（%s: %s）：只能每根 K 线处理一次命令，开盘前、收盘后不工作"
              % (STRATEGY_NAME, type(e).__name__, e))
    step(ContextInfo)


def handlebar(ContextInfo):
    if not g.disabled and ContextInfo.is_last_bar():
        step(ContextInfo)


def on_timer(ContextInfo):
    if not g.disabled:
        step(ContextInfo)


def step(ContextInfo):
    now = _dt.datetime.now()
    today = now.strftime("%Y%m%d")
    try:
        if today != g.day:
            g.day = today
            g.push_tried = ""
            publish_contracts(ContextInfo, today)
        orders = [order_row(o) for o in get_trade_detail_data(ACCOUNT, "stock", "order")]
        if run_commands(ContextInfo, orders):
            orders = [order_row(o) for o in get_trade_detail_data(ACCOUNT, "stock", "order")]
        publish_state(ContextInfo, orders)
        if (now.strftime("%H%M") >= BARS_PUSH_TIME and g.pushed_day != today and today in trading_days(ContextInfo, 30)
                and (not g.push_tried or minutes_between(g.push_tried, now.strftime("%H%M")) >= 5)):
            g.push_tried = now.strftime("%H%M")
            push_bars(ContextInfo, today)
        g.last_error = ""
    except Exception as e:
        msg = "%s: %s" % (type(e).__name__, e)
        if msg != g.last_error:                     # 同一个错误只打一次，不刷屏
            print("[%s] 出错：%s" % (STRATEGY_NAME, msg))
        g.last_error = msg


def minutes_between(a, b):
    return (int(b[:2]) * 60 + int(b[2:])) - (int(a[:2]) * 60 + int(a[2:]))


def publish_contracts(ContextInfo, today):
    """沪深A股 + 基准指数的名称、最小价位、当天涨跌停价"""
    t0 = time.time()
    rows = []
    for code in list(ContextInfo.get_stock_list_in_sector(MARKET_SECTOR)) + [BENCHMARK]:
        d = ContextInfo.get_instrumentdetail(code) or {}
        rows.append([code, str(d.get("InstrumentName", "")), float(d.get("PriceTick") or 0.01),
                     float(d.get("UpStopPrice") or 0), float(d.get("DownStopPrice") or 0)])
    seq = g.contracts_ch.write({"type": "contracts", "day": today, "contracts": rows})
    print("[%s] 已推送 %s 合约 %d 个（第 %d 条，用时 %.1f 秒）" % (STRATEGY_NAME, today, len(rows), seq, time.time() - t0))


def run_commands(ContextInfo, orders):
    """执行编号大于回执的命令，返回是否下过单或撤过单"""
    msg = g.cmd_ch.read()
    if not msg:
        return False
    cmd_state = msg[2]
    session = str(cmd_state.get("session", ""))
    if session != g.session:
        print("[%s] vnpy 连接（会话 %s）" % (STRATEGY_NAME, session))
        g.session, g.ack, g.results = session, 0, {}
    g.subscribed = [c for c in cmd_state.get("subscribe") or [] if isinstance(c, str)]
    acted = False
    now_ts = time.time()
    for cmd in sorted(cmd_state.get("cmds") or [], key=lambda c: c.get("id", 0)):
        cid = int(cmd.get("id", 0))
        if cid <= g.ack:
            continue
        if cmd.get("op") == "order":
            action, note = check_order(cmd, now_ts, orders)
            if action == "place":
                op = 23 if cmd["side"] == "buy" else 24
                passorder(op, 1101, ACCOUNT, cmd["code"], 11, float(cmd["price"]), int(cmd["volume"]),
                          STRATEGY_NAME, 2, str(cmd["orderid"]), ContextInfo)
                note = "已下单"
                acted = True
                # 本轮后面的命令要看到这一笔（同一备注不重下、买入金额累计）
                orders.append([str(cmd["orderid"]), "", cmd["code"], cmd["side"], float(cmd["price"]),
                               int(cmd["volume"]), 0, 49, "", ""])
            print("[%s] 命令 %d %s %s %s %s 股 @ %s：%s" % (STRATEGY_NAME, cid, cmd.get("orderid"), cmd.get("side"),
                                                        cmd.get("code"), cmd.get("volume"), cmd.get("price"), note))
            g.results[cid] = ["error" if action == "reject" else "ok", note]
        elif cmd.get("op") == "cancel":
            r = find_order(orders, str(cmd.get("orderid", "")))
            if r is None:
                g.results[cid] = ["error", "找不到委托 %s" % cmd.get("orderid")]
            elif r[7] not in ACTIVE_STATUS:
                g.results[cid] = ["ok", "委托 %s 已结束（状态 %d），不用撤" % (cmd.get("orderid"), r[7])]
            elif not ALLOW_TRADING:
                g.results[cid] = ["error", "只读模式，未撤单"]
            else:
                cancel(r[1], ACCOUNT, "stock", ContextInfo)
                g.results[cid] = ["ok", "已撤单"]
                acted = True
            print("[%s] 命令 %d 撤单 %s：%s" % (STRATEGY_NAME, cid, cmd.get("orderid"), g.results[cid][1]))
        else:
            g.results[cid] = ["error", "未知命令 %s" % cmd.get("op")]
        g.ack = cid
    if len(g.results) > RESULT_KEEP:
        for cid in sorted(g.results)[:-RESULT_KEEP]:
            del g.results[cid]
    return acted


def publish_state(ContextInfo, orders):
    accounts = get_trade_detail_data(ACCOUNT, "stock", "account")
    positions = get_trade_detail_data(ACCOUNT, "stock", "position")
    deals = get_trade_detail_data(ACCOUNT, "stock", "deal")
    if not g.dumped:
        g.dumped = True
        for name, objs in (("资金", accounts), ("持仓", positions), ("委托", get_trade_detail_data(ACCOUNT, "stock", "order")),
                           ("成交", deals)):
            if objs:
                print("[%s] %s字段：%s" % (STRATEGY_NAME, name, sorted(a for a in dir(objs[0]) if a.startswith("m_"))))
    full = ContextInfo.get_full_tick(g.subscribed) if g.subscribed else {}
    g.state_ch.write({
        "type": "state",
        "ts": time.time(),
        "account_tail": ACCOUNT[-4:],
        "allow_trading": ALLOW_TRADING,
        "session": g.session,
        "ack": g.ack,
        "results": dict((str(k), v) for k, v in g.results.items()),
        "account": account_row(accounts[0]) if accounts else None,
        "positions": [position_row(p) for p in positions if int(getattr(p, "m_nVolume", 0) or 0) > 0],
        "orders": orders,
        "trades": [deal_row(d) for d in deals],
        "ticks": dict((c, tick_row(t)) for c, t in full.items() if t),
    })


# 收盘日线送给外部进程：由 make_qmt_copies.py 从 ashare20w_qmt.py 同步，勿手改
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
