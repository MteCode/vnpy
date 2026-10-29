"""
由 UTF-8 源文件生成给 QMT 用的两种副本

- <名>_gbk.py：GBK 编码，用 QMT 的「导入」功能导入
- <名>_paste.py：UTF-8 编码（在任何编辑器里打开都不乱码），首行声明 gbk，打开后全选复制、粘贴进 QMT 策略编辑器。
  QMT 编辑器按 GBK 保存，首行声明与之一致。不要用「导入」导入这个文件

源文件里有 SHM-BEGIN/SHM-END 段的，先用 shm_channel.py 里的同名段覆盖（QMT 内置策略不能 import 本地模块）。

运行：
    python qmt_builtin/make_qmt_copies.py
"""

import re
from pathlib import Path

HERE = Path(__file__).parent
SOURCES = ["ashare20w_qmt.py", "qmt_env_check2.py", "qmt_shm_probe.py"]
PASTE_NOTE = "# 【复制粘贴用】打开本文件全选复制，粘贴进 QMT 策略编辑器；不要用 QMT「导入」导入本文件\n"
SHM_SOURCE = HERE / "shm_channel.py"
SHM_BLOCK = re.compile(r"# SHM-BEGIN\n.*?# SHM-END\n", re.S)


def sync_shm_block(text: str) -> str:
    block = SHM_BLOCK.search(SHM_SOURCE.read_text(encoding="utf-8")).group(0)
    return SHM_BLOCK.sub(lambda _: block, text)


def make_copies(name: str) -> None:
    src = HERE / name
    text = src.read_text(encoding="utf-8")
    assert text.startswith("# coding: utf-8\n"), f"{name} 首行应为 # coding: utf-8"
    synced = sync_shm_block(text)
    if synced != text:
        src.write_text(synced, encoding="utf-8")
        text = synced
    gbk_text = text.replace("# coding: utf-8", "# coding: gbk", 1)
    (HERE / f"{src.stem}_gbk.py").write_bytes(gbk_text.encode("gbk"))
    first, rest = gbk_text.split("\n", 1)
    (HERE / f"{src.stem}_paste.py").write_text(first + "\n" + PASTE_NOTE + rest, encoding="utf-8")


def main() -> None:
    for name in SOURCES:
        make_copies(name)
        print(f"已生成 {name} 的 _gbk.py（导入用）与 _paste.py（复制粘贴用）")


if __name__ == "__main__":
    main()
