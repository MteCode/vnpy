"""Generate a portable offline research report from qh_ml outputs."""

import pandas as pd

from qh_ml_data import OUT, save
from qh_panel import read_contract


def load(name):
    return pd.read_csv(OUT / (name + ".csv"))


def check_minutes(root):
    rows = []
    for symbol, g in load("vnpy_verified").groupby("symbol"):
        p = root / g.market.iloc[0] / "60" / (symbol + ".DAT")
        one = read_contract(p) if p.exists() else None
        for t in g.itertuples():
            for field, minute in [("entry", 606), ("exit", 891)]:
                start = pd.Timestamp(t.day) + pd.Timedelta(minutes=minute)
                price = None
                if one is not None:
                    window = one.reindex(pd.date_range(start, periods=5, freq="min"))
                    if window.volume.notna().all() and window.volume.sum() > 0:
                        price = window.loc[window.volume > 0, "open"].iloc[0]
                rows.append(
                    dict(
                        day=t.day,
                        symbol=symbol,
                        side=t.side,
                        field=field,
                        five=getattr(t, field),
                        one=price,
                    )
                )
    c = pd.DataFrame(rows)
    save(c, "minute_check")
    return len(c), c.one.notna().sum(), (c.one == c.five).sum()


def chart(daily):
    series = [
        (c, [0] + list((g.equity / c - 1) * 100)) for c, g in daily.groupby("capital")
    ]
    lower = min(min(v) for _, v in series) - 1
    upper = max(max(v) for _, v in series) + 1

    def y(val):
        return 20 + (upper - val) / (upper - lower) * 230

    svg = '<svg viewBox="0 0 960 295" role="img" aria-label="各资金组累计净收益率">'
    for level in range(int(lower // 10) * 10, int(upper) + 1, 10):
        if level >= lower:
            svg += f'<path d="M64 {y(level)} H945" stroke="#c6d4dd"/><text x="8" y="{y(level) + 4}">{level}%</text>'
    for i, ((c, vals), color) in enumerate(
        zip(series, ["#c56521", "#3463c0", "#00836b"], strict=True)
    ):
        line = " ".join(
            f"{64 + j * 880 / (len(vals) - 1):.1f},{y(v):.1f}"
            for j, v in enumerate(vals)
        )
        svg += f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.6"/>'
        svg += (
            f'<text x="{370 + i * 100}" y="285" fill="{color}">{c // 10000} 万</text>'
        )
    return (
        svg
        + f'<text x="64" y="285">{daily.day.min()}</text><text x="835" y="285">{daily.day.max()}</text></svg>'
    )


def table(frame, cols, names):
    d = frame[cols.split()].copy()
    d.columns = names.split()
    return (
        "<div>"
        + d.to_html(index=False, border=0, float_format=lambda a: f"{a:,.2f}")
        + "</div>"
    )


def report(root):
    total, checked, matched = check_minutes(root)
    perf = load("performance")
    perf.model = perf.model.replace(
        {
            "lgb": "LightGBM",
            "ridge": "岭回归",
            "reversal": "早盘反转",
            "without_sn": "去沪锡重训",
        }
    )
    daily = load("equity").query("model == 'lgb'")
    prod = (
        load("by_product")
        .query("model == 'lgb'")
        .pivot(index="product", columns="capital", values="net")
    )
    prod = (
        prod.reindex(columns=[50000, 100000, 150000])
        .fillna(0)
        .sort_values(150000, ascending=False)
    )
    monthly = (
        load("monthly")
        .query("model == 'lgb'")
        .pivot(index="month", columns="capital", values="net")
    )
    sn = prod[150000].get("sn", 0)
    other = prod[150000].sum() - sn
    control = perf[
        (perf.model == "去沪锡重训") & (perf.capital == 150000)
    ].return_pct.iloc[0]
    ref = load("leader_calendar")
    ref["year"] = ref.cal_date // 10000
    leaders = ref.groupby(["year", "product"]).agg(
        days=("cal_date", "size"),
        five=("qh_5m", "sum"),
        one=("qh_1m", "sum"),
    )
    n = load("samples")
    f = load("folds")
    scores = load("diagnostics").query("model == 'lgb' and group == 'all'").iloc[0]
    inv = load("inventory")
    inv["group"] = inv["group"].replace(
        {"SF": "上期所", "IF": "股指", "ZF": "郑商所", "bond": "国债"}
    )
    inv.period = inv.period.replace({60: "1 分钟", 300: "5 分钟", 86400: "日线"})
    links = "　".join(
        f'<a href="{file}.csv">{label}</a>'
        for file, label in [
            ("files", "逐合约清单"),
            ("download_ranges", "补数区间汇总"),
            ("missing_leaders_5m", "待补合约与日期"),
            ("coverage", "选约覆盖"),
            ("predictions", "逐日预测"),
            ("trades", "逐笔损益"),
            ("equity", "每日净值"),
            ("vnpy_verified", "撮合核对"),
            ("minute_check", "分钟交叉检查"),
            ("diagnostics", "模型诊断"),
            ("importance", "特征重要性"),
        ]
    )
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>QH 期货日内研究</title><style>
    body{{margin:36px auto;padding:0 16px;max-width:1050px;color:#17334b;background:#f5f8fa;font:16px/1.7 'Microsoft YaHei',sans-serif}}
    h2{{margin-top:32px}} a{{color:#026362}} div{{overflow:auto}} table,svg{{background:white;width:100%;border-collapse:collapse;font-size:14px}}
    th,td{{padding:7px 11px;white-space:nowrap;text-align:right;border-bottom:1px solid #e2e9ee}}
    th{{color:white;background:#1b435d}} tr:nth-child(even){{background:#edf3f6}} strong{{color:#994100}}
    </style><h1>QH 期货日内策略研究</h1>
    <p>样本外区间 {daily.day.min()} 至 {daily.day.max()}，共 {daily.day.nunique()} 个交易日。
    <strong>研究版本，尚未通过稳定性验证。</strong> 数据来自本机缓存，全程离线。{links}</p>
    <h2>LightGBM 累计收益率</h2>{chart(daily)}
    <p><strong>15 万组合的收益来源</strong>　沪锡净损益 {sn:,.2f} 元，其他品种合计 {other:,.2f} 元。移除沪锡后重新训练并选约，区间收益率为 {control:.2f}%。</p>
    <h2>样本外表现</h2>
    {table(perf, "model capital trades win_rate net return_pct dd_pct stress_pct", "模型 本金 往返次数 胜率 净损益元 收益% 日终最大回撤% 双倍成本收益%")}
    <p>每日按预测涨跌幅的绝对值扣除预计成本后排序，只取正值。每品种一手，最多两个品种。以 10 点价格估算保证金，按名义金额的 15% 计算，总上限为本金与当时权益较小值的 50%。每边按一个最小跳动和成交额万分之一计费，双倍成本沿用相同成交。合约单位及成本是研究假设。未模拟排队、封板、追加保证金或盘中强平。</p>
    <h2>月度净损益（元）</h2>{table(monthly.reset_index().rename(columns=str), "month 50000 100000 150000", "月份 5万 10万 15万")}
    <h2>品种净损益（元）</h2>{table(prod.reset_index().rename(columns=str), "product 50000 100000 150000", "品种 5万 10万 15万")}
    <p>sn 为沪锡。去沪锡组从每折训练集及候选池同时移除 sn，重新拟合并排序。此项是查看原结果后的敏感性检查。股指参与预测，资金约束下的实际模拟成交以逐笔表为准。</p>
    <h2>训练与撮合</h2><p>共 {len(n)} 个合约日样本，覆盖 {n["product"].nunique()} 个品种，样本外 {int(scores.n)} 条预测。全池日均截面秩相关 {scores.rank_ic:.4f}，方向命中率 {100 * scores.direction_hit:.2f}%。按月扩展训练窗口，各折隔开一个交易日。历史区间曾用于因子探索，仍需新增数据验证。</p>
    {table(f, "month train_start train_end train_n test_start test_end test_n", "月份 训练开始 训练结束 训练样本 验证开始 验证结束 验证样本")}
    <p>使用 10 点及此前的特征。10:05 检查流动性后发模拟委托，14:50 发平仓委托，按结束于 10:10、14:55 的下一根 5 分钟线开盘价核对。vn.py CTA 引擎复核 {total // 2} 组去重往返。{total} 个成交价中有 {checked} 个可与完整的 1 分钟区间交叉核对，其中 {matched} 个与首个非零成交分钟开盘价一致。两种周期均来自 QH。</p>
    <h2>实际交割合约缓存</h2>{table(inv, "group period files bars first last zero_volume invalid unordered", "市场 周期 文件数 总条数 最早 最晚 零量 异常价格 时间异常")}
    <p>排除期权和连续合约。零成交量可能反映不活跃，起止时间仅代表文件范围。国债只盘点。数据共同截止日取两市场最后可用日盘的较早者。</p>
    <h2>按前日成交量选约后的日盘完整天数</h2>
    <p>对照项目日线档案至 {ref.cal_date.max()}。排除交割月。每个完整日盘按 45 根五分钟线或 225 根一分钟线统计。其他品种按本机前一完整日盘的成交量选约，历史退市合约缺失可能导致幸存者偏差。</p>
    {table(leaders.reset_index(), "year product days five one", "年份 品种 交易日 完整5分钟 完整1分钟")}
    </html>"""
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print("Minute price checks (total, available, matched)", total, checked, matched)
