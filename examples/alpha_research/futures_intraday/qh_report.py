"""Local, self-contained factor results. Rows are independent experiments."""

from datetime import date

import pandas as pd

NAMES = {
    "F001": ("早盘动量", "按 09:05 首根开盘价到 09:30 收盘价的涨跌方向交易。"),
    "F002": ("早盘反转", "取 F001 的反方向。"),
    "F003": (
        "放量动量",
        "前半小时成交量至少为前 10 个交易日同时段中位数的 1.5 倍，才跟随动量。",
    ),
    "F004": (
        "持仓量变化",
        "09:05 至 09:30 持仓量上升做多，下降做空。仅检验这一方向假设。",
    ),
    "F005": (
        "价仓背离",
        "09:05 至 09:30 减仓时反向交易早盘涨跌，检验减仓行情能否反转。",
    ),
    "F006": ("VWAP 偏离回归", "09:30 收盘价低于前半小时成交均价做多，高于均价做空。"),
    "F007": (
        "波动率收缩突破",
        "前 20 分钟相对振幅低于过去 10 天中位数，在 09:30 收盘突破这段高低点时顺势交易。",
    ),
    "F008": (
        "夜盘与日盘反转",
        "用前一交易日期间 21:05 至 23:00 的完整 24 根夜盘线，次日日盘反向交易。缺失或成交量为零则跳过。",
    ),
    "F009": ("多周期趋势一致", "截至 09:30 的 5、15、30 分钟涨跌方向一致时顺势交易。"),
    "F010": (
        "跨品种相对强弱",
        "四品种均通过早盘过滤时，按前半小时收益率做多最强、做空最弱。极值并列跳过，分腿计费。",
    ),
}
PRODUCT_NAMES = {"rb": "螺纹钢", "hc": "热轧卷板", "bu": "沥青", "fu": "燃料油"}


def scorecard(result, out, data, signals):
    idx = pd.MultiIndex.from_product(
        [NAMES, PRODUCT_NAMES], names=["factor", "product"]
    )
    table = result.pivot(
        index=["factor", "product"],
        columns="sample",
        values=["net30", "net50", "trades"],
    ).reindex(idx)
    table = table.reindex(
        columns=pd.MultiIndex.from_product(
            [["net30", "net50", "trades"], ["early", "late", "forward"]]
        )
    )
    table.columns = ["_".join(pair) for pair in table.columns]
    table["screen"] = (
        (table.net50_early > 0)
        & (table.net50_late > 0)
        & (table.trades_early >= 30)
        & (table.trades_late >= 30)
    )
    table.to_csv(out / "scorecard.csv")
    paired = (
        data.loc[data.factor == "F010"]
        .groupby(["sample", "day"])
        .agg(
            legs=("direction", "size"),
            side=("direction", "sum"),
            net30=("net30", "sum"),
            net50=("net50", "sum"),
        )
    )
    if ((paired.legs != 2) | (paired.side != 0)).any():
        raise ValueError("F010 incomplete hedge pair, review skipped sessions")
    paired.to_csv(out / "pairs.csv")
    stress = data.groupby(["factor", "product", "sample", "contract"]).agg(
        days=("day", "size"),
        net30=("net30", "sum"),
        net50=("net50", "sum"),
        best=("net30", "max"),
    )
    stress["ex_best"] = stress.net30 - stress.best
    stress.to_csv(out / "contract_stress.csv")
    latest = signals.index.max().date()
    count = table.screen.sum()
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>QH 期货因子研究</title>
    <style>body{background:#f4f7f9;color:#13344a;max-width:1060px;margin:36px auto;font:15px/1.7 'Microsoft YaHei',sans-serif;padding:12px}
    table{border-collapse:collapse;width:100%;background:white;margin-bottom:24px}th,td{padding:7px;text-align:right;border-bottom:1px solid #dbe5ed;font-variant-numeric:tabular-nums}
    th{background:#18364a;color:white}td:first-child,th:first-child{text-align:left}.up{color:#047458}.down{color:#bd402c}summary{cursor:pointer}small{color:#506271}</style>
    <h1>QH 期货因子研究 · vn.py 回放</h1>"""
    html += f"<p>生成于 {date.today()}　最近入选交易日 {latest}　初筛通过 {count}/40　仅研究</p>"
    html += "<p>早段截至 2026-09-30，后段从 2026-10-01 至 2026-12-10。此前已看过部分后段表现，后段用于探索。新增段从 2026-12-11 起单列，暂不参与初筛。</p>"
    html += "<p>独立计算每个品种一手盈亏，单位为元。30 和 50 表示每手往返成本假设。无成交显示 —。初筛要求两段各至少 30 笔且按 50 元成本仍盈利。初筛不代表通过独立样本外验证。</p>"
    html += "<p>前一日按日盘成交量在缓存可见合约内选择，剔除交割月。缺少已退市合约，存在幸存者偏差。按 09:30 信号，09:35、14:50 发模拟单，下一根开盘撮合。未核实保证金、限价排队或实际费率。</p>"
    for factor, (name, desc) in NAMES.items():
        html += (
            f"<h3>{factor}　{name}</h3><p>{desc}</p><table><tr>"
            + "".join(
                f"<th>{k}</th>"
                for k in "品种 早段笔数 早段净30 早段净50 后段笔数 后段净30 后段净50 新增笔数 新增净30 初筛".split()
            )
            + "</tr>"
        )
        for product, label in PRODUCT_NAMES.items():
            r = table.loc[(factor, product)]
            html += f"<tr><td>{label}</td>"
            for col in "trades_early net30_early net50_early trades_late net30_late net50_late trades_forward net30_forward".split():
                n = r[col]
                color = "" if col.startswith("trades") else ("up" if n > 0 else "down")
                html += (
                    "<td>—</td>" if pd.isna(n) else f"<td class='{color}'>{n:,.0f}</td>"
                )
            html += ("<td>通过</td>" if r.screen else "<td>未通过</td>") + "</tr>"
        html += "</table>"
        if factor == "F010":
            html += "<h4>多空配对合计 · 每腿一手，未做风险等权</h4>"
            for part, group in paired.groupby(level=0):
                label = {"early": "早段", "late": "后段", "forward": "新增段"}[part]
                html += f"<p>{label} {len(group)} 对　每腿成本 30 元时合计 {group.net30.sum():+,.0f} 元，50 元时合计 {group.net50.sum():+,.0f} 元。</p>"
    (out / "factors.html").write_text(html + "</html>", encoding="utf8")
