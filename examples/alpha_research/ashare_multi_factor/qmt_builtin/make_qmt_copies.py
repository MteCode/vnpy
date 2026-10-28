"""
由 UTF-8 源文件生成给 QMT 用的两种副本

- <名>_gbk.py：GBK 编码，用 QMT 的「导入」功能导入
- <名>_paste.py：UTF-8 编码（在任何编辑器里打开都不乱码），首行声明 gbk，打开后全选复制、粘贴进 QMT 策略编辑器。
  QMT 编辑器按 GBK 保存，首行声明与之一致。不要用「导入」导入这个文件

运行：
    python qmt_builtin/make_qmt_copies.py
"""

from pathlib import Path

HERE = Path(__file__).parent
SOURCES = ["ashare20w_qmt.py", "qmt_env_check2.py"]
PASTE_NOTE = "# 【复制粘贴用】打开本文件全选复制，粘贴进 QMT 策略编辑器；不要用 QMT「导入」导入本文件\n"


def make_copies(name: str) -> None:
    src = HERE / name
    text = src.read_text(encoding="utf-8")
    assert text.startswith("# coding: utf-8\n"), f"{name} 首行应为 # coding: utf-8"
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
