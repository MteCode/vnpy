"""Local report for cost-gated portfolio comparisons."""

import numpy as np
import pandas as pd
from qh_ml_report import chart, table

NAMES = {
    "core": "基础模型",
    "extended": "扩展模型",
    "context": "新增特征模型",
    "chem": "大商所化工筛选",
    "turn": "F015 单因子",
}


def interval(net, capital):
    # Moving block resampling of observed portfolio P&L, conditional on fitted models.
    rng = np.random.default_rng(42)
    n = len(net)
    start = rng.integers(0, n, size=(5000, (n + 4) // 5))
    idx = (start[:, :, None] + np.arange(5)) % n
    sample = net.to_numpy()[idx].reshape(5000, -1)[:, :n].sum(axis=1)
    return np.quantile(sample * 100 / capital, [0.025, 0.975])


def report(out):
    def read(name):
        return pd.read_csv(out / (name + ".csv"))

    daily = read("equity")
    trades = read("trades")
    perf = read("performance")
    checks = read("minute_check")
    ic = read("factor_tests")
    estimates = read("predictions")
    core = daily.query("model=='core' and mult==1")
    base = core[core.capital == 50000]
    t = trades.query("model=='core' and capital==50000 and mult==1")
    by = (
        t.groupby("product")
        .net.agg(["size", "sum"])
        .sort_values("sum", ascending=False)
    )
    by.to_csv(out / "attribution.csv", encoding="utf-8-sig")
    months = base.groupby(base.day.str[:7]).net.sum().rename_axis("month").reset_index()
    rows = perf.pivot(index=["model", "capital"], columns="mult", values="ret").rename(
        columns={1: "normal", 2: "twice", 3: "triple"}
    )
    rows = rows.join(
        perf[perf.mult == 1].set_index(["model", "capital"])[["dd", "n", "net", "win"]]
    ).reset_index()
    rows.to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")
    rows["label"] = [
        NAMES[m.removesuffix("_no_pg")] + ("（无 PG）" if m.endswith("_no_pg") else "")
        for m in rows.model
    ]
    lower, upper = interval(base.net, 50000)
    links = "　".join(
        f'<a href="{file}.csv">{label}</a>'
        for file, label in dict(
            comparison="方案对比",
            equity="权益与回撤",
            trades="逐笔盈亏",
            attribution="品种贡献",
            factor_tests="因子检验",
            predictions="逐日预测",
            verified="引擎核对",
            minute_check="分钟交叉核对",
        ).items()
    )
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>期货日内研究 · 小资金组合</title>
    <style>body{{max-width:1120px;padding:24px 16px;margin:auto;color:#183748;background:#f5f8fa;font:16px/1.7 'Microsoft YaHei',sans-serif}}
    h1,h2{{line-height:1.4}}h2{{margin-top:36px}}div{{overflow:auto}}a{{color:#056a66}}strong{{color:#9b4c19}}
    td,th{{white-space:nowrap;padding:8px;text-align:right;border-bottom:1px solid #e2e9ef}}th{{background:#1c4159;color:white}}
    table,svg{{width:100%;border-collapse:collapse;background:white;font-size:14px}}tr:hover{{background:#eef4f7}}</style>
    <h1>小资金日内组合与交易成本</h1>
    <p>{base.day.min()} 至 {base.day.max()}　{len(base)} 个交易日　{estimates["product"].nunique()} 个候选品种　{len(ic)} 个特征</p>
    <p>{links}</p>
    <h2>基础模型累计净收益率</h2>{chart(core)}
    <p>5 万组净损益 {t.net.sum():,.2f} 元，PG 液化石油气贡献 {t.loc[t["product"] == "pg", "net"].sum():,.2f} 元。最后一个交易日贡献 {base.net.iloc[-1]:,.2f} 元。按五日连续区块对每日损益重复抽样 5,000 次，累计收益率的 95% 区间为 {lower:.2f}% 至 {upper:.2f}%。该区间未计入模型选择及重新训练的不确定性。</p>
    <p><strong>历史区间已用于多轮研究，尚无独立前瞻验证。</strong> 基础模型沿用 55 个特征，扩展模型再加入 32 个特征。化工方案使用扩展模型，仅从大商所化工品种中选单。无 PG 组先移除液化石油气再重算截面和训练。F015 测试是在查看因子排名后添加的探索项，直接以两个 15 分钟时段的价格变化之差除以 10 点价格作为信号。</p>
    <h2>5 万元各方案</h2>
    {table(rows[rows.capital == 50000], "label n win net normal dd twice triple", "策略 次数 胜率% 净损益元 收益% 日终回撤% 双倍成本% 三倍成本%")}
    <h2>基础模型的资金敏感性</h2>{table(rows[rows.model == "core"], "capital n win net normal dd twice triple", "本金 次数 胜率% 净损益元 收益% 日终回撤% 双倍成本% 三倍成本%")}
    <h2>5 万元基础模型归因</h2>{table(months, "month net", "月份 净损益元")}
    {table(by.reset_index(), "product size sum", "品种 交易次数 净损益元")}
    <h2>验证范围与假设</h2>
    <p>滚动训练，每月初使用截至前月倒数第二个交易日的历史标签。按 10 点价格限制单手估算保证金在 25,000 元以内，发单前用 10:05 价格复核组合预算。估算保证金率 15%，合计上限为本金与日初权益较低值的 50%。最多两手，同一研究分组最多一手。选单信号幅度至少为预估成本的 2.5 倍。研究分组由项目定义。</p>
    <p>每边估计一个最小跳动和成交额万分之一，另按昨日价格振幅的 10% 乘以一手占近期日均成交量比例的平方根估计冲击。过去五日两成交时段的成交量中位数均须达到 20 手。成本压力测试保留原信号门槛，按压力后的权益逐日重算可用预算，可能改变后续成交。未模拟排队、封板、强平或盘中回撤。</p>
    <p>10:05 和 14:50 产生模拟委托，按下一根五分钟线开盘价核对。vn.py CTA 引擎核验 {len(checks) // 2} 组去重往返。{len(checks)} 个价格中有 {checks.one.notna().sum()} 个可由同源 1 分钟数据复核，其中 {(checks.one == checks.five).sum()} 个吻合。费用及组合资金在引擎外计算。</p>
    <p>本机 QH 历史交割合约不完整，螺纹钢和豆粕部分合约由本地分钟档案补充。最近一个交易日由本地日盘核对。训练未使用当日收益。日均截面秩相关经五阶自相关调整和多重检验校正后，q 值低于 0.05 的因子数为 {int((ic.q < 0.05).sum())}。未连接交易账户。</p></html>"""
    (out / "index.html").write_text(html, encoding="utf-8")
    print(
        "5w block interval",
        lower,
        upper,
        "minute prices",
        checks.one.notna().sum(),
        (checks.one == checks.five).sum(),
    )
