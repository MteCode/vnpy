# coding: utf-8
# ruff: noqa: UP009, UP031  （SHM 段要原样嵌入 QMT 侧文件，与 QMT 侧代码风格一致）
"""
QMT 内置策略与本机外部进程之间的共享内存通道（Windows 命名内存映射，只用标准库）

每个通道是一块固定大小的命名内存（mmap(-1, size, tagname=...)，由系统分页文件支撑，不落盘），
单写者、多读者，"最新值信箱"：写者每次写入完整状态（JSON），读者只取最新一份，不是消息队列。
所以每条消息都要自带完整内容（如完整目标持仓、信号日），漏掉中间版本不影响结果。

内存布局（小端）：
    0   4s  magic  b"AS20"
    4   H   version
    6   H   保留
    8   Q   seq    偶数 = 稳定，奇数 = 写入中；每写一次 +2
    16  I   payload 字节数
    20  I   payload 的 crc32
    24  d   写入时间（time.time()）
    32  ... payload（UTF-8 JSON）

读者用 seqlock 读：前后两次读到相同的偶数 seq 且 crc 校验通过才算有效。

SHM-BEGIN 与 SHM-END 之间的代码会由 make_qmt_copies.py 原样嵌入 QMT 侧文件（QMT 内置策略不能 import 本地模块），
这一段只能用 QMT 3.12 里有的标准库（mmap、json、struct、zlib、time）。

单独运行本文件：外部进程端的探测程序，配合 QMT 里的 qmt_shm_probe.py 使用（前台运行，Ctrl+C 退出）
    python qmt_builtin/shm_channel.py
"""

import sys
import time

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


def main() -> int:
    """外部端探测：每秒写一次心跳到 x2q，读到 QMT 写的 q2x 新消息就打印"""
    sys.stdout.reconfigure(encoding="utf-8")
    x2q = ShmChannel(SHM_X2Q)
    q2x = ShmChannel(SHM_Q2X)
    print(f"[外部] 已打开 {SHM_X2Q}（写）、{SHM_Q2X}（读），每秒写一次心跳。Ctrl+C 退出", flush=True)
    n = 0
    try:
        while True:
            n += 1
            seq = x2q.write({"type": "ping", "n": n, "text": "外部进程心跳", "sent": time.strftime("%H:%M:%S")})
            msg = q2x.read_new()
            if msg:
                seq_in, ts, obj = msg
                print(f"[外部] 收到 QMT 第 {seq_in} 条（{time.time() - ts:.3f} 秒前写入）：{obj}", flush=True)
            elif n % 10 == 0:
                print(f"[外部] 已写 {seq} 条心跳，QMT 侧暂无新消息", flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        print("[外部] 退出", flush=True)
    finally:
        x2q.close()
        q2x.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
