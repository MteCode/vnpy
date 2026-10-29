# coding: gbk
# 【复制粘贴用】打开本文件全选复制，粘贴进 QMT 策略编辑器；不要用 QMT「导入」导入本文件
# ruff: noqa: UP009, UP031, F821, E402  （ContextInfo 的方法由 QMT 注入）
"""
大 QMT 共享内存探测：内置 Python 3.12 能否与本机外部进程通过命名共享内存互通

只打印，不下单、不查询账户。步骤：
1. 本地先在前台运行外部端：python qmt_builtin/shm_channel.py（每秒写一次心跳，打印收到的 QMT 消息）
2. QMT 新建 Python 策略，粘贴 qmt_shm_probe_paste.py，主图 000300.SH、周期 1 分钟，点「运行」
3. 两边日志都发回来：QMT 侧应打印"收到外部第 N 条"，外部端应打印"收到 QMT 第 N 条"
"""

import sys
import time

ROUNDS = 20                         # QMT 侧检查次数，之后停止
POLL = "3nSecond"                   # 定时器间隔（run_time 不可用时改为每根 K 线检查一次）

for _name in ("mmap", "json", "struct", "zlib", "ctypes", "_winapi", "multiprocessing.shared_memory"):
    try:
        __import__(_name)
        print("[共享内存探测] import %-30s 可用" % _name)
    except Exception as _e:
        print("[共享内存探测] import %-30s 不可用：%s: %s" % (_name, type(_e).__name__, _e))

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


class G:
    pass


g = G()


def init(ContextInfo):
    print("=== 共享内存探测 === %s Python %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), sys.version.split()[0]))
    g.n = 0
    g.q2x = g.x2q = None
    try:
        g.q2x = ShmChannel(SHM_Q2X)
        g.x2q = ShmChannel(SHM_X2Q)
        print("打开命名共享内存 %s、%s：成功" % (SHM_Q2X, SHM_X2Q))
    except Exception as e:
        print("打开命名共享内存：失败 %s: %s" % (type(e).__name__, e))
        return
    try:
        print("写入 QMT->外部 第 %d 条：成功" % g.q2x.write({"type": "hello", "text": "QMT 内置策略已连接",
                                                        "python": sys.version.split()[0]}))
    except Exception as e:
        print("写入共享内存：失败 %s: %s" % (type(e).__name__, e))
        return
    poll(ContextInfo)
    try:
        ContextInfo.run_time("poll", POLL, "2019-01-01 00:00:00", "SH")
        print("定时器 run_time(%s)：已注册" % POLL)
    except Exception as e:
        print("定时器 run_time 不可用（%s: %s）：改为每根 K 线检查一次" % (type(e).__name__, e))


def poll(ContextInfo):
    if g.x2q is None or g.n >= ROUNDS:
        return
    g.n += 1
    try:
        msg = g.x2q.read_new()
        if msg:
            print("[QMT] 第 %d 次检查：收到外部第 %d 条（%.3f 秒前写入）：%s" % (g.n, msg[0], time.time() - msg[1], msg[2]))
        else:
            print("[QMT] 第 %d 次检查：外部暂无新消息" % g.n)
        g.q2x.write({"type": "pong", "n": g.n, "got": msg[2].get("n") if msg else None,
                     "sent": time.strftime("%H:%M:%S")})
    except Exception as e:
        print("[QMT] 第 %d 次检查出错：%s: %s" % (g.n, type(e).__name__, e))
    if g.n == ROUNDS:
        print("=== 探测结束（%d 次），可以停止策略 ===" % ROUNDS)


def handlebar(ContextInfo):
    if ContextInfo.is_last_bar():
        poll(ContextInfo)
