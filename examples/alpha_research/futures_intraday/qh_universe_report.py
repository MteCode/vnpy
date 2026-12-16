"""Render out-of-sample results and multiple-testing diagnostics locally."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from qh_ml_report import chart, table
from qh_universe import OUT, save


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def adjusted(ic):
    # Approximate two-sided HAC test for the daily rank IC series, lag 5.
    z = ic - ic.mean()
    var = (z * z).sum()
    for lag in range(1, 6):
        var += 2 * (1 - lag / 6) * (z * z.shift(lag)).sum()
    stat = ic.sum() / np.sqrt(var.where(var > 0))
    p = pd.Series(2 * norm.sf(abs(stat)), index=ic.columns).fillna(1).sort_values()
    q = (p * len(p) / np.arange(1, len(p) + 1))[::-1].cummin()[::-1].clip(upper=1)
    return q


def report():
    perf = read("performance")
    names = dict(
        tree="全品种树模型",
        ridge="岭回归",
        small="小资金树模型",
        without_sn="全品种剔除沪锡",
        small_no_pg="小资金剔除液化气",
        ic_pool="八因子组合",
        reversal="早盘反转",
    )
    perf.model = perf.model.map(names)
    perf.win_rate *= 100
    daily = read("equity")
    folds = read("folds")
    samples = read("samples")
    cov = read("coverage")
    f = read("factor_scores")
    ic = read("daily_ic").set_index("day").loc[daily.day.min() :]
    f["q"] = f.factor.map(adjusted(ic))
    save(f, "factor_tests")
    n = (f.q < 0.05).sum()
    t = (
        read("by_product")
        .query("model=='small' and capital==50000")
        .sort_values("net", ascending=False)
    )
    monthly = read("monthly").query("model=='small' and capital==50000")
    sn = t.loc[t["product"] == "pg", "net"].sum()
    links = "　".join(
        f'<a href="{k}.csv">{v}</a>'
        for k, v in dict(
            coverage="品种覆盖",
            factor_tests="因子检验",
            selected="各月入选因子",
            predictions="预测",
            trades="交易明细",
            equity="每日权益",
            vnpy_verified="撮合核对",
            diagnostics="模型诊断",
        ).items()
    )
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>四市场期货日内研究</title>
 <style>body{{max-width:1100px;margin:32px auto;padding:0 16px;background:#f5f7fb;color:#16344d;font:16px/1.75 'Microsoft YaHei',sans-serif}}h2{{margin-top:32px}}strong{{color:#a14616}}a{{color:#007064}}table,svg{{width:100%;border-collapse:collapse;background:white;font-size:14px}}td,th{{padding:7px 10px;border-bottom:1px solid #e0e9f1;white-space:nowrap;text-align:right}}th{{background:#183f59;color:white}}div{{overflow:auto}}tr:hover{{background:#edf5fc}}</style>
 <h1>四市场期货日内研究</h1><p>{daily.day.min()} 至 {daily.day.max()}　样本外 {daily.day.nunique()} 个交易日　<strong>尚未通过稳定性验证</strong></p>
 <p>{links}</p>
 <h2>小资金模型累计净收益率</h2>{chart(daily[daily.model == "small"])}
 <p>小资金模型在训练和预测时都限制单手估算保证金不超过 25,000 元。5 万组净损益 {t.net.sum():,.2f} 元，其中液化石油气贡献 {sn:,.2f} 元，剩余合计 {t.net.sum() - sn:,.2f} 元。剔除液化气重训是查看结果后的敏感性分析。</p>
 <h2>各方案与本金对比</h2>{table(perf, "model capital trades win_rate gross cost net return_pct dd_pct stress_pct", "方案 本金 往返 胜率% 毛损益 成本 净损益 收益% 日终回撤% 双倍成本收益%")}
 <p>10 点截止特征，10:05 检查成交并发模拟委托，14:50 发平仓委托。按下一根 5 分钟开盘价核对，共 {len(read("vnpy_verified"))} 笔去重往返通过 vn.py CTA 引擎核验。预估净优势为正的候选中最多选两个品种，每个一手。名义金额的 15% 估算保证金，总占用上限取本金与日初权益较低值的 50%。每边一个最小跳动加成交额万分之一，双倍成本沿用原交易。乘数与跳动按缓存估计，费用和资金在引擎外计算。未模拟封板、排队、盘中强平或实际账户费率。</p>
 <h2>5 万元小资金模型归因</h2>{table(monthly, "month trades net", "月份 往返次数 净损益元")}{table(t, "product trades cost net", "品种 往返次数 成本元 净损益元")}
 <h2>因子筛选</h2><p>共 {len(f)} 个候选特征。按首折训练期方向调整样本外日均截面秩相关，展示前十项。每折只按训练数据选出八个因子，按截面排序组合。下表用于事后诊断。用五阶 Newey-West 方差估计和正态近似计算双侧检验，再用 Benjamini-Hochberg 校正，q 值低于 0.05 的有 {n} 项。短样本下检验结果仅供探索。</p>
 {table(f.head(10), "factor days initial_ic mean_ic selected_folds q", "特征 样本外天数 首折训练IC 样本外IC 入选月份数 校正q值")}
 <h2>时间切分与数据边界</h2>{table(folds, "month train_start train_end train_n test_start test_end test_n", "月份 训练开始 训练截止 训练样本 验证开始 验证截止 验证样本")}
 <p>四个市场共 {len(cov)} 个品种，{(cov.used > 0).sum()} 个符合条件，{samples.filled.sum()} 个合约日有可验证标签。螺纹钢和豆粕用项目存档补缺。螺纹钢、热卷、沥青、燃料油按日线档案选约，豆粕在存档期按历史标记选约，其余仅按缓存前一日盘成交量选约。缺少历史退市合约会影响结果。上一月末隔开一个交易日，每月重新拟合。检查零成交问题后添加流动性条件，要求过去五个交易日两个成交时段每根至少十手。历史区间已用于研究，需用新增数据复核。</p></html>"""
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print("BH discoveries", n, "min q", f.q.min())


if __name__ == "__main__":
    report()
