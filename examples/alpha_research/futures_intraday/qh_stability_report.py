"""Reconcile the three offline research runs and render their joint review."""

import pandas as pd
import numpy as np
from qh_ml_report import chart, table
from qh_selective_report import interval
from qh_universe import BASE

ROOT = BASE / "output"
OUT = ROOT / "robust"
RULES = dict(
    baseline="基础模型",
    limit="品种限频",
    stop="波动止损",
    trail="移动止损",
    combined="限频与移动止损",
    state="市场状态",
    state_combined="状态、限频与移动止损",
    delayed="延后一根入场",
    transfer="留出交易所",
    agree="双模型同向",
    risk="同向加风险限制",
    risk_late="风险限制加延迟",
    risk_stop="风险限制加止损",
)


def load(folder, file):
    return pd.read_csv(ROOT / folder / (file + ".csv"))


def reconcile(folder, keys, order_file):
    p = load(folder, "performance").set_index(keys)
    e = load(folder, "equity")
    t = load(folder, order_file)
    if not p.index.is_unique or e.duplicated(keys + ["day"]).any():
        raise ValueError(folder)
    totals = t.groupby(keys).net.sum().reindex(p.index, fill_value=0)
    np.testing.assert_allclose(totals, p.net, atol=1e-6)
    np.testing.assert_allclose(
        e.groupby(keys).net.sum().reindex(p.index), p.net, atol=1e-6
    )
    np.testing.assert_allclose(
        e.groupby(keys).net.cumsum() + e.capital, e.equity, atol=1e-6
    )
    np.testing.assert_allclose(
        e.groupby(keys).dd.min().reindex(p.index) * 100, p.dd, atol=1e-6
    )
    return p.reset_index(), e, t


def main():
    perf, e, t = reconcile(
        "robust", ["period", "model", "capital", "no_pg", "mult"], "trades"
    )
    win, _, _ = reconcile(
        "windows", ["period", "method", "minute", "capital", "delay", "mult"], "trades"
    )
    spread, _, _ = reconcile(
        "spread", ["period", "rule", "capital", "delay", "mult"], "legs"
    )
    expected = (
        load("selective", "performance")
        .query("model=='core'")
        .sort_values(["capital", "mult"])
    )
    check = perf.query("period=='main' and model=='baseline' and no_pg==0").sort_values(
        ["capital", "mult"]
    )
    np.testing.assert_allclose(expected.net, check.net, atol=1e-6)
    summary = (
        perf.query("period=='full' and no_pg==0 and mult==1")
        .set_index(["model", "capital"])
        .copy()
    )

    def value(period, mult, no_pg):
        q = perf[(perf.period == period) & (perf.mult == mult) & (perf.no_pg == no_pg)]
        return q.set_index(["model", "capital"]).ret

    for key, phase, mult, no_pg in [
        ("early", "early", 1, 0),
        ("main", "main", 1, 0),
        ("twice", "full", 2, 0),
        ("triple", "full", 3, 0),
        ("removed", "full", 1, 1),
    ]:
        summary[key] = value(phase, mult, no_pg)
    summary = summary.reset_index()
    summary["name"] = summary.model.map(RULES)
    summary["screen"] = (summary[["ret", "early", "main", "twice", "removed"]] > 0).all(
        axis=1
    ) & (summary.dd >= -10)
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    daily = e.query("period=='full' and no_pg==0 and mult==1")
    base = daily.query("model=='baseline'")
    five = base[base.capital == 50000]
    lo, hi = interval(five.net, 50000)
    month = (
        daily[daily.capital == 50000]
        .groupby([daily.day.str[:7].rename("month"), "model"])
        .net.sum()
        .unstack()
    )
    month.to_csv(OUT / "monthly.csv", encoding="utf-8-sig")
    trades = t.query("period=='full' and no_pg==0 and mult==1 and capital==50000")
    by = trades.groupby(["model", "product"]).net.agg(["sum", "size"]).reset_index()
    by.to_csv(OUT / "by_product.csv", index=False, encoding="utf-8-sig")
    pg = by.query("model=='baseline' and product=='pg'")["sum"].sum()
    g = load("windows", "gates")
    initial = load("windows", "initial_gate")
    pd.testing.assert_frame_equal(
        initial, g[g.period == "validation"].reset_index(drop=True)
    )
    f = load("windows", "screen")
    grid = g[g.method == "tree"].copy()
    grid["clock"] = grid.minute.map(lambda m: f"{m // 60:02}:{m % 60:02}")
    grid["phase"] = grid.period.map(
        {"validation": "9–10 月", "test": "11–12 月", "all": "连续"}
    )
    pairs = spread.query(
        "period=='all' and mult==1 and not delay and capital==50000"
    ).copy()
    pairs["label"] = pairs.rule.map(
        dict(converge="价差收敛", extend="价差延续", model="价差树模型")
    )
    pairs["gross"] = pairs.net + pairs.cost
    date = f"{five.day.min()} 至 {five.day.max()}"
    links = "　".join(
        f'<a href="{key}.csv">{label}</a>'
        for key, label in {
            "summary": "主策略汇总",
            "monthly": "月度损益",
            "trades": "逐笔记录",
            "exclude_one": "逐品种剔除",
            "../windows/screen": "因子检验",
            "../windows/gates": "新时段筛选",
            "../spread/legs": "价差双腿明细",
        }.items()
    )
    headings = "策略 往返 胜率% 收益% 日终回撤% 双倍成本% 三倍成本% 去PG重训%"
    tabs = ""
    for cap in (50000, 100000, 150000):
        b = summary[summary.capital == cap]
        tabs += (
            f'<section id="c{cap}">'
            + table(b, "name trades win ret dd twice triple removed", headings)
            + "</section>"
        )
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>期货日内策略稳定性复核</title>
 <style>body{{background:#f4f7fa;color:#183046;font:16px/1.7 'Microsoft YaHei',sans-serif;max-width:1130px;margin:auto;padding:24px 16px}}
 div{{overflow:auto}}h1,h2{{line-height:1.35}}h2{{margin-top:32px}}a{{color:#03685f}}strong{{color:#964019}}
 svg,table{{background:white;width:100%;border-collapse:collapse;font-size:14px}}th,td{{white-space:nowrap;text-align:right;border-bottom:1px solid #dee8ee;padding:7px 10px}}
 td:first-child{{text-align:left}}th{{background:#193f56;color:white}}tr:hover{{background:#eaf6f6}}select{{font:inherit;padding:5px 14px;margin-bottom:12px}}</style>
 <h1>期货日内策略稳定性复核</h1><p>{date}，共 {len(five)} 个交易日。<strong>当前没有足够证据确认稳定盈利。</strong></p>
 <p>{links}</p>
 <h2>基础模型累计净收益</h2>{chart(base)}
 <p>5 万元组净利润 {five.net.sum():,.2f} 元，液化石油气 PG 贡献 {pg:,.2f} 元。按每日损益进行五日区块重采样，5,000 次模拟的累计收益率 95% 区间为 {lo:.2f}% 至 {hi:.2f}%。该区间未计入模型选择和重复调参带来的不确定性。</p>
 <h2>13 组规则的连续回测</h2>
 <label>初始资金　<select id="capital"><option value="50000">5 万元</option><option value="100000">10 万元</option><option value="150000">15 万元</option></select></label>{tabs}
 <script>const c=document.getElementById('capital');function show(){{document.querySelectorAll('section').forEach(s=>s.hidden=s.id!='c'+c.value)}}c.onchange=show;show()</script>
 <p>复核标准为 5–7 月、8 月至 12 月 15 日、连续全期、双倍成本及去 PG 重训均盈利，全期日终回撤不超过 10%。满足全部条件的模型与资金组合有 {summary.screen.sum()} 组。此标准用于描述历史表现。各分段从初始资金起算，连续回测保留盈亏和限频记录，因而结果无法直接相加。留出交易所方案只用其他交易所样本训练，未另做去 PG 重训。</p>
 <h2>5 万元组合月度损益（元）</h2>{table(month.reset_index(), "month baseline stop trail state agree risk", "月份 基础 波动止损 移动止损 市场状态 双模型 风险限制")}
 <h2>不同入场时点的检验</h2>
 <p>在四个时点各检验 37 个特征，共 {len(f)} 项。以 8 月底前数据训练，隔开一个交易日。多重检验校正后 q 值低于 0.05 的有 {(f.q < 0.05).sum()} 项。单因子与五因子组合在 9–10 月的 5 万组未达到交易门槛，下表列出树模型。</p>
 {table(grid, "phase clock n products ret dd double late worst_exclusion", "阶段 时点 笔数 品种 收益% 回撤% 双倍成本% 延迟入场% 最差剔除%")}
 <p>5 万元组每阶段要求至少 15 笔、5 个品种、日终回撤不超过 10%，基础、双倍成本、延迟入场、逐一去掉成交品种均盈利。9–10 月通过 {int(initial.pass_gate.sum())} 组。后段仅供复核，不按后段排名重选。逐一剔除只改变选单，去 PG 重训同时改变训练集。</p>
 <h2>跨期价差（9 月至 12 月 15 日，5 万元）</h2>
 {table(pairs, "label n partial gross cost net ret dd", "方案 交易日 单腿成交 毛收益元 成本元 净收益元 收益% 回撤%")}
 <p>按上一交易日成交量从符合流动性要求的实际交割合约中选两个月份，10:05 每腿一手、方向相反。两腿分别模拟，保证金相加，未假定交易所减免。收敛及延续对照按实际价差变动超过一次估计往返成本入选，模型预测门槛为成本的 2.5 倍。零成交表示无法评估收益稳定性。</p>
 <h2>复现条件</h2><p>基于本机 QH 及螺纹钢、豆粕的补充存档。缺失到期合约会造成选约偏差。主策略月度扩展训练，间隔一个交易日。只使用截至信号时刻的行情。估计保证金率 15%，总占用不超过本金和当日初始权益较低值的一半，每品种一手。5 万组与更高本金共用小资金候选池。单边一个最小跳动、成交额万分之一和与历史振幅及参与率相关的冲击，压力情景会重新计算可用资金。</p>
 <p>vn.py CTA 引擎以 5 分钟收盘判断信号，下一根有成交的行情按限价撮合，未成交的开仓委托一根后取消，平仓在后续重试。止损参考过去十日同一时段收益波动，最少三个跳动，移动止损只更新到已完成的收盘价。限频为每十个交易日最多两次，双模型要求基础和状态预测方向一致，风险限制要求预估单手波动金额不超过资金的 1.5%。实际损失可能超过该数值，未模拟排队、强平与盘中最大回撤。</p>
 <p>三个研究批次共 {len(perf) + len(win) + len(spread)} 个回测情景，含资金、时间和成本的重复对照。只用于历史研究，样本曾多次使用，仍需要独立新数据验证。</p></html>"""
    (OUT / "index.html").write_text(html, encoding="utf8")
    print(len(perf), len(win), len(spread), "checked, passes", summary.screen.sum())


if __name__ == "__main__":
    main()
