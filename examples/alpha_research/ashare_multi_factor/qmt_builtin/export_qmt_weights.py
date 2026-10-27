"""
把当年因子权重写进 QMT 内置版策略文件，并生成 GBK 编码的副本供 QMT 策略编辑器使用

权重来自每晚 run_walkforward.py 保存的 <lab>/mining/walkforward_weights.parquet（逐年 IC，全精度）。
QMT 内置策略运行时不能读文件，所以权重只能写死在代码里；每年 1 月第一个交易日的信号生成后运行一次。

    python qmt_builtin/export_qmt_weights.py              # 取最新年份
    python qmt_builtin/export_qmt_weights.py --year 2026
"""

import argparse
import re
import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).parent
STRATEGY = HERE / "ashare20w_qmt.py"
GBK_COPY = HERE / "ashare20w_qmt_gbk.py"


def render(year: int, weights: dict[str, float]) -> str:
    lines = ["# WEIGHTS-BEGIN", f"WEIGHTS_YEAR = {year}", "WEIGHTS = {"]
    for name, w in sorted(weights.items(), key=lambda x: -abs(x[1])):
        lines.append(f'    "{name}": {w!r},')
    lines += ["}", "# WEIGHTS-END"]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    p.add_argument("--signal", default="walkforward")
    p.add_argument("--year", type=int, default=0)
    a = p.parse_args()

    path = Path(a.lab) / "mining" / f"{a.signal}_weights.parquet"
    if not path.exists():
        print(f"找不到 {path}：等每晚信号任务（run_walkforward.py）跑过一次再执行")
        return 1
    df = pl.read_parquet(path)
    year = a.year or int(df["year"].max())
    rows = df.filter(pl.col("year") == year)
    if rows.is_empty():
        print(f"{path} 里没有 {year} 年的权重")
        return 1
    weights = dict(zip(rows["factor"].to_list(), rows["ic"].to_list(), strict=True))

    text = STRATEGY.read_text(encoding="utf-8")
    new, n = re.subn(r"# WEIGHTS-BEGIN.*?# WEIGHTS-END", lambda _: render(year, weights), text, flags=re.S)
    if n != 1:
        print("策略文件里找不到 WEIGHTS-BEGIN/END 标记")
        return 1
    STRATEGY.write_text(new, encoding="utf-8")

    # QMT 策略编辑器按 GBK 读文件
    gbk = new.replace("# coding: utf-8", "# coding: gbk", 1)
    GBK_COPY.write_bytes(gbk.encode("gbk"))
    print(f"已写入 {year} 年 {len(weights)} 个因子权重：{STRATEGY}")
    print(f"QMT 用的 GBK 副本：{GBK_COPY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
