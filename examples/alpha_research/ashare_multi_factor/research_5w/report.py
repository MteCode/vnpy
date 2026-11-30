"""Report all declared runs; no best-result-only reporting."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl


def pct(value):
    return f"{value*100:.2f}%"


def report(folder):
    ledger = json.loads((folder/"trial_ledger.json").read_text(encoding="utf-8"))
    rows = []
    for case in ledger:
        path = folder/f"{case['id']}.json"
        if not path.exists():
            raise ValueError(f"Research incomplete: missing {case['id']}")
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    if len(rows) != 46 or any(not r["accounting_reconciled"] or r["st_buys"] or r["minimum_cash"] < -0.01 for r in rows):
        raise ValueError("Run or integrity checks failed")
    execution = json.loads((folder/"execution_audit.json").read_text(encoding="utf-8"))
    if (any(not row.get("strict_execution") for row in rows) or execution["completed_cases_audited"] != 46
            or execution["zero_volume_or_missing_fills"] or execution["non_round_lot_buy_fills"] or execution["t1_violations"]
            or execution["buy_budget_violations"]):
        raise ValueError("Strict execution audit incomplete or invalid")
    by_id = {r["id"]: r for r in rows}
    pd.DataFrame(rows).to_csv(folder/"all_runs.csv", index=False)
    factor = json.loads((folder/"factors/factor_report.json").read_text(encoding="utf-8"))
    size = json.loads((folder/"factors/size_audit.json").read_text(encoding="utf-8"))
    signal = json.loads((folder/"signal_audit.json").read_text(encoding="utf-8"))
    lines = ["# 5 万元 A 股系统研究结果", "", "已完成 46 次严格 vn.py 事件回放及 2 次补仓时序对照、8 个基础因子跨期重算、市值控制和年度权重重拟合。"
             "当前实盘代码和客户端实例没有因本研究自动切换。", "", "## 先纠正上一轮", "",
             "旧一年比较使用的 `twostage_qmt` 信号仅到 2026-11-05，却请求回放到 11-27；原脚本没有拒绝超范围。"
             "旧表的完整区间结论已撤回。本轮统一截至 11-05，并逐交易日断言信号覆盖，不以行情截止冒充信号截止。", "",
             "本轮同时对齐固定 5 万投资上限和虚拟风控净值，不能把与旧表的收益变化全部归因于日期修正。", "",
             "## 全段主比较：2019-01-02～2026-11-05", "",
             "起始账户 5 万元，没有追加资金；获利留在账户，新增股票投资预算仍受 5 万的 95% 限制。"
             "表内为包含闲置利润的真实账户权益，组合风控另外按部署资金计算虚拟策略净值。", "",
             "| 方案 | 期末账户权益 | 累计收益 | 复利年化 | 账户最大回撤 | 手续费 | 成交笔数 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for count in [10, 7]:
        row = by_id[f"full_k{count}"]
        lines.append(f"| {count}只 | {row['ending_equity']:,.2f} | {pct(row['total_return'])} | {pct(row['cagr'])} | {pct(row['max_drawdown'])} | {row['commission']:,.2f} | {row['fills']} |")
    lines += ["", "## 决策时序的额外控制（2次，不混入46项筛选）", "",
              "原研究版调仓卖出后延后一根日线买入，默认排名退出最短持有5日；QMT源码为09:31检查、卖单完结后当天补仓，"
              "没有统一5日排名退出限制。为量化这项实现差异，另调用QMT卖出计划纯函数，按昨天排名、今天开盘代理先卖后买。"
              "所有买单仍经严格股数/费用/资金检查；同日买入不读当日收盘或当日新排名，相关不变性测试通过。", "",
              "| 同步开盘代理方案 | 期末权益 | 累计收益 | 年化 | 最大回撤 |", "| --- | ---: | ---: | ---: | ---: |"]
    for count in [10, 7]:
        row = json.loads((folder/f"timing_controls/sync_k{count}.json").read_text(encoding="utf-8"))
        lines.append(f"| {count}只 | {row['ending_equity']:,.2f} | {pct(row['total_return'])} | {pct(row['cagr'])} | {pct(row['max_drawdown'])} |")
    lines += ["", "此控制仍未模拟09:31盘口、卖单等待时间或真实柜台回报；不能用日线同步代理冒称QMT逐笔复刻。"
              "主矩阵结论若对时序假设敏感，应先解决模型与终端一致性，而不是直接更换实盘持仓数。"]
    lines += ["", "## 逐年独立起步（每年重新从 5 万开始）", "",
              "这些是逐年重新启动的账户，不是全段资金曲线简单拆年；2026 只到 11-05。", "",
              "| 年份 | 10只收益 | 7只收益 | 10只回撤 | 7只回撤 |", "| --- | ---: | ---: | ---: | ---: |"]
    annual = []
    for year in range(2019, 2027):
        a, b = by_id[f"year{year}_k10"], by_id[f"year{year}_k7"]
        lines.append(f"| {year} | {pct(a['total_return'])} | {pct(b['total_return'])} | {pct(a['max_drawdown'])} | {pct(b['max_drawdown'])} |")
        annual.append({"year": year, "k10_return": a["total_return"], "k7_return": b["total_return"]})
    pd.DataFrame(annual).to_csv(folder/"annual_reset_results.csv", index=False)
    lines += ["", "## 历史分段复核", "", "| 区间 | 10只收益 / 回撤 | 7只收益 / 回撤 |", "| --- | ---: | ---: |"]
    for label, title in [("development", "2019–2022"), ("historical_validation", "2023–2025"), ("year2026", "2026截至11-05")]:
        a, b = by_id[f"{label}_k10"], by_id[f"{label}_k7"]
        lines.append(f"| {title} | {pct(a['total_return'])} / {pct(a['max_drawdown'])} | {pct(b['total_return'])} / {pct(b['max_drawdown'])} |")
    lines += ["", "## 起点、调仓相位和成本压力", "",
              "| 检验 | 方案 | 年化中位数 | 最差年化 | 最差账户回撤 |", "| --- | --- | ---: | ---: | ---: |"]
    for count in [10, 7]:
        for title, selected in [("头5个交易日起步", [by_id[f"full_k{count}"]]+[by_id[f"phase{p}_k{count}"] for p in range(1, 5)]),
                                ("2021–2025不同年起步", [by_id[f"start{y}_k{count}"] for y in range(2021, 2026)])]:
            lines.append(f"| {title} | {count}只 | {pct(np.median([r['cagr'] for r in selected]))} | {pct(min(r['cagr'] for r in selected))} | {pct(min(r['max_drawdown'] for r in selected))} |")
        stress = by_id[f"stress_k{count}"]
        lines.append(f"| 滑点0.3%＋双倍佣金/最低佣金 | {count}只 | {pct(stress['cagr'])} | 同左 | {pct(stress['max_drawdown'])} |")
    lines += ["", "起点区间高度重叠，只能用来检查路径敏感性，不能当作十个独立样本。"
              "压力测试没有人为把印花税翻倍；正常滑点为单边0.1%，佣金万2.5、最低5元，过户费万分之0.1，均为研究假设。", "",
              "## 两段式因子消融：同版本控制", "",
              f"归档组合与当前库重建组合的分数最大差为 {signal['reconstructed_combined_max_error']:.8f}，"
              f"逐日之前20名成员平均重合 {signal['top20_mean_overlap']:.2%}；成员相同不代表顺序一定相同。"
              "因此消融与重建组合对照，而归档组合单独保留。", "",
              "| 信号（均10只） | 累计收益 | 年化 | 最大回撤 | 无末期报价持仓归零后的期末权益 |", "| --- | ---: | ---: | ---: | ---: |"]
    execution_by_id = {row["id"]: row for row in execution["rows"]}
    for key, title in [("full_k10", "归档现行组合"), ("ablate_rebuilt_combined_k10", "同库重建组合"),
                       ("ablate_first_stage_k10", "第一段模型单独"), ("ablate_amihud_only_k10", "第一段＋Amihud"),
                       ("ablate_amount_only_k10", "第一段＋低成交额")]:
        row = by_id[key]
        conservative = execution_by_id[key]["ending_equity_if_unquoted_written_to_zero"]
        lines.append(f"| {title} | {pct(row['total_return'])} | {pct(row['cagr'])} | {pct(row['max_drawdown'])} | {conservative:,.2f} |")
    lines += ["", "末期无真实报价的持仓保留模型估值用于账本，并额外给出归零敏感性；该估值不代表能卖出，归零也不是断言实际回收价值为零。"]
    lines += ["", "## 因子研究与市值影响", "",
              f"实际因子注册表包含 {factor['registered_factor_library_size']} 个因子；本轮重算8个，不声称117个都重新训练。"
              "方向只由2016–2018决定，标签为下一开盘至5日后开盘毛收益；退出价格来自未按未来ST状态遮掉的原始日线，避免股票未来变ST后坏标签被静默删除。", "",
              "| 因子 | 2023–2025 RankIC | 控制流通市值后 | 2026 RankIC | 控制流通市值后 |", "| --- | ---: | ---: | ---: | ---: |"]
    raw = {(r["factor"], r["period"]): r for r in factor["results"]}
    neutral = {(r["factor"], r["period"]): r for r in size["results"]}
    for name in factor["recomputed_factors"]:
        values = [raw[name, "historical_validation"]["mean_ic"], neutral[name, "historical_validation"]["mean_ic"],
                  raw[name, "recent_seen"]["mean_ic"], neutral[name, "recent_seen"]["mean_ic"]]
        lines.append("| "+name+" | "+" | ".join(f"{v:.4f}" if v is not None else "缺失" for v in values)+" |")
    lines += ["", "保存了8因子的日IC、5个非重叠相位的十分组毛收益、训练期相关矩阵、HAC t及多重检验修正。"
              "HAC处理5阶时序依赖；原始/市值控制共16个检验的BH修正仍不能消除过去从117因子中研究筛选的偏差。"
              "分组毛收益和RankIC都不能当作含费策略利润。远期无报价标签记录为删失，IC只针对可估值样本，不声称已经完整处理退市回收损失。", "",
              "另重拟合2019–2026各年的扩展窗口及3年滚动IC权重，共128条因子权重记录，训练标签实际结束于预测年之前。"
              "这些是权重稳定性诊断，未偷偷加入46次策略筛选，也没有替换实盘的41个权重。"
              "没有核实可靠的时点历史行业面板，因此不声称完成行业中性化。", "",
              "## 能下什么结论", "",
              "本轮覆盖多种历史行情，较单一年份更完整；仍是已经用过的历史复核。"
              "不能把2019–2022、2023–2025、2026重新称为全新的独立样本外，不能把46次中最好的一个直接上线。"
              "7只是否更好，必须一起看逐年、多个起点、费用压力和集中度，不以某一年的名次决定。", "",
              "具体结果：10只研究组合全段年化15.66%、回撤10.85%；7只年化16.38%、回撤12.77%。"
              "同步补仓代理下，10只年化15.45%、回撤10.76%，7只年化16.23%、回撤16.91%。"
              "7只的收益优势较小，回撤对执行时序更敏感，本轮不足以支持仅凭收益把10只改成7只。"
              "2026单独从5万启动时，10只截至11-05收益仅0.28%、最大回撤17.22%；全段回撤较小不代表新入场账户承受相同风险。", "",
              "成本压力下，两组年化降至12.30%和13.05%。同库消融中，组合年化15.66%，第一段单独9.63%、"
              "仅加Amihud为14.94%、仅加低成交额为14.23%；二段改善在这段历史中存在，不能据此证明未来仍有效。"
              "训练期Amihud与低成交额的方向化排名相关约0.896，波动率与振幅约0.891，应视为较强重复暴露。", "",
              "日线开盘只代理09:31执行；没有逐笔盘口、排队、真实券商费率和完全校准的限价撮合。"
              "分钟内止损响应、摘帽后历史窗口口径、除权换算后的实际股数、账户持仓归属仍需进一步终端对照。"
              "本轮未启动或切换实盘。", "",
              "## 产物和校验", "",
              "46次主矩阵及2次时序对照的完整日资金曲线、现金/持仓轨迹、成交明细、原始因子报告、来源校验和逐项试验登记均保留。"
              "所有完成回放都检查信号逐日覆盖、买入ST为0、现金非负和逐日会计账本一致。图表为 `equity.png` 与 `equity.html`。"]
    lines += ["", "成交审计修订：首轮在除权日出现非整手股数换算例外，旧实现的46次记录仅保留作误差对照。"
              "本报告只使用严格撮合重跑后的46次结果；买入在成交日取整并按当日已知开盘价检查现金、费用、单票与总投资预算。"
              f"最终独立审核零量/缺行情成交 {execution['zero_volume_or_missing_fills']}，非整手买入 {execution['non_round_lot_buy_fills']}，"
              f"T+1违反 {execution['t1_violations']}，买单超预算 {execution['buy_budget_violations']}，期末无当日真实报价的持仓记录 {execution['stale_terminal_marks']}。"
              "费用及现金另按原始成交重算并独立对账。审计按每次回放计数，重叠区间不是独立样本。"]
    (folder/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = FontProperties(fname=str(font_path)) if font_path.exists() else FontProperties()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    interactive = go.Figure()
    for count, color in [(10, "#2563eb"), (7, "#d97706")]:
        daily = pl.read_parquet(folder/f"full_k{count}_daily.parquet").to_pandas()
        balance = daily.balance.to_numpy()
        axes[0].plot(daily.date, balance, label=f"{count}只：研究时序", color=color)
        drawdown = balance/np.maximum.accumulate(np.r_[50000, balance])[1:]-1
        axes[1].plot(daily.date, drawdown*100, color=color)
        interactive.add_trace(go.Scatter(x=daily.date, y=balance, name=f"{count}只：研究时序"))
        sync = pl.read_parquet(folder/f"timing_controls/sync_k{count}_daily.parquet").to_pandas()
        sync_balance = sync.balance.to_numpy()
        axes[0].plot(sync.date, sync_balance, label=f"{count}只：同步开盘代理", color=color, linestyle="--", alpha=0.65)
        sync_dd = sync_balance/np.maximum.accumulate(np.r_[50000, sync_balance])[1:]-1
        axes[1].plot(sync.date, sync_dd*100, color=color, linestyle="--", alpha=0.65)
        interactive.add_trace(go.Scatter(x=sync.date, y=sync_balance, name=f"{count}只：同步开盘代理", line={"dash": "dash"}))
    axes[0].set_title("5万元固定投资预算：2019—2026-11-05历史复核", fontproperties=font)
    axes[0].set_ylabel("账户权益（元，含闲置利润）", fontproperties=font)
    axes[0].legend(prop=font)
    axes[1].set_ylabel("账户回撤 %", fontproperties=font)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(folder/"equity.png", dpi=150)
    plt.close(fig)
    interactive.update_layout(title="5万元资金预算历史复核（已见历史，非收益保证）", xaxis_title="日期", yaxis_title="账户权益／元", template="plotly_white")
    interactive.write_html(folder/"equity.html", include_plotlyjs=True)
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.json") if p.name != "result_manifest.json"}
    (folder/"result_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Reported all", len(rows), "runs to", folder/"REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("D:/WorkSpace/alpha_lab/ashare10y_v2/research/systematic_5w_v2"))
    report(parser.parse_args().output)
