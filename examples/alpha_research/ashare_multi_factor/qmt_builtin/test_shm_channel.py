"""
共享内存通道：读写往返、seqlock、跨进程、QMT 侧嵌入代码与 shm_channel.py 一致

运行：
    pytest qmt_builtin/test_shm_channel.py -q
"""

import subprocess
import sys
import uuid
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import shm_channel as s   # noqa: E402
from make_qmt_copies import block_pattern   # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="命名共享内存（tagname）只在 Windows 上可用")


def unique_name() -> str:
    return "Local\\ashare20w_test_" + uuid.uuid4().hex


def test_round_trip_and_read_new() -> None:
    name = unique_name()
    w, r = s.ShmChannel(name, 4096), s.ShmChannel(name, 4096)
    assert r.read() is None, "没写过时返回 None"
    assert w.write({"type": "x", "codes": ["600000.SH"], "text": "中文"}) == 1
    seq, _, obj = r.read_new()
    assert seq == 1 and obj == {"type": "x", "codes": ["600000.SH"], "text": "中文"}
    assert r.read_new() is None, "没有新消息"
    assert w.write({"n": 2}) == 2
    assert r.read_new()[2] == {"n": 2}
    w.close()
    r.close()


def test_half_written_message_is_not_read() -> None:
    name = unique_name()
    w, r = s.ShmChannel(name, 4096), s.ShmChannel(name, 4096)
    w.write({"n": 1})
    # 模拟写者写到一半退出：seq 为奇数
    s.SHM_HEADER.pack_into(w.mm, 0, s.SHM_MAGIC, s.SHM_VERSION, 0, 3, 0, 0, 0.0)
    assert r.read() is None
    assert w.write({"n": 2}) == 2, "下一个写者接着奇数 seq 写，序号连续"
    assert r.read()[2] == {"n": 2}


def test_corrupted_payload_is_rejected() -> None:
    name = unique_name()
    w, r = s.ShmChannel(name, 4096), s.ShmChannel(name, 4096)
    w.write({"n": 1})
    w.mm[s.SHM_HEADER.size] = ord("X")
    assert r.read() is None


def test_message_too_large() -> None:
    w = s.ShmChannel(unique_name(), 128)
    with pytest.raises(ValueError):
        w.write({"data": "x" * 200})


def test_cross_process() -> None:
    name = unique_name()
    r = s.ShmChannel(name, 4096)
    code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import shm_channel as s; "
            f"c = s.ShmChannel({name!r}, 4096); c.write({{'from': 'child', 'n': 7}})")
    subprocess.run([sys.executable, "-c", code], check=True)
    assert r.read()[2] == {"from": "child", "n": 7}, "子进程退出后，本进程仍持有映射，内容还在"


def test_qmt_probe_embeds_same_channel_code() -> None:
    block = block_pattern("SHM").search((HERE / "shm_channel.py").read_text(encoding="utf-8")).group(0)
    for name in ("qmt_shm_probe.py", "qmt_shm_probe_paste.py"):
        assert block in (HERE / name).read_text(encoding="utf-8"), f"{name} 的 SHM 段与 shm_channel.py 不一致"
