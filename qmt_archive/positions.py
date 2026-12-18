"""NEW 个股成本收益与归档期间损益分账。只读归档，不接触交易接口。"""

import csv
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from html import escape

CENT = Decimal("0.01")
ZERO = Decimal(0)
ADJUST = "费用及核对差额"


def num(x):
    return Decimal(str(x)) if x not in (None, "") else None


def money(x):
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def ratio(x, y):
    return f"{x / y:+.2%}" if x is not None and y and y > 0 else "—"


def basis(p):
    value = num(p.get("持仓成本"))
    if value is None and p.get("成本价"):
        value = money(num(p["成本价"]) * int(p["当前拥股"]))
    return value


def code_label(code):
    if len(code) == 6 and code.isdigit():
        return code + (".SH" if code.startswith("6") else ".SZ")
    return code


def total(items, field):
    return (
        sum((num(t[field]) for t in items), ZERO)
        if all(t.get(field) not in ("", None) for t in items)
        else None
    )


def sold_row(day, code, tickets, old, current, start, clean):
    qty = sum(int(t["成交数量"]) for t in tickets)
    gross = total(tickets, "成交金额")
    fee = total(tickets, "手续费")
    left = int(current.get("当前拥股", 0))
    prior = int(old.get("当前拥股", 0))
    cost = basis(old)
    valid = clean and prior == left + qty and qty > 0 and cost is not None and cost > 0
    allocated = money(cost * qty / prior) if valid else None
    net = money(gross - fee - allocated) if valid and fee is not None else None
    # 股数为零的记录仍有 QMT 盈亏，清仓时的盈亏比例字段可能为 -100%，不可直接沿用。
    reported = num(current.get("盈亏")) if not left else None
    return {
        "卖出日": day,
        "代码": code_label(code),
        "名称": tickets[0].get("证券名称", old.get("证券名称", "")),
        "状态": ("部分卖出" if left else "清仓") if valid else "待核",
        "卖出股数": qty,
        "卖出均价": round(gross / qty, 4) if qty else None,
        "卖出金额": gross,
        "卖出费用": fee,
        "分摊成本": allocated,
        "复算盈亏": net,
        "复算收益率": ratio(net, allocated),
        "QMT盈亏": reported,
        "QMT减复算": reported - net
        if reported is not None and net is not None
        else None,
        "成交笔数": len(tickets),
        "剩余股数": left,
        "持仓起点": start,
        "卖前成本价": old.get("成本价"),
        "成交时间": " / ".join(t.get("成交时间", "") for t in tickets),
    }


def ledger(rows, snaps, deals, attrs):
    sold = []
    held = []
    series = defaultdict(list)
    previous = {}
    starts = {}
    pnl_sum = defaultdict(Decimal)
    by_day = defaultdict(dict)
    for d, c, v in attrs:
        by_day[d][c] = num(v)
    for i, (day, stamp, _, _, _, _, _, _, note) in enumerate(rows):
        snapshot = snaps[day][0][2]
        positions = snapshot["positions"]
        trades = defaultdict(list)
        for _, _, t in deals.get(day, []):
            trades[t["证券代码"]].append(t)
        for code in sorted(set(positions) | set(trades) | set(by_day[day])):
            if code == ADJUST:
                continue
            p = positions.get(code, {})
            old = previous.get(code, {})
            qty = int(p.get("当前拥股", 0))
            items = sorted(trades[code], key=lambda t: t.get("成交时间", ""))
            buys = [t for t in items if t["操作"] == "买入"]
            sales = [t for t in items if t["操作"] == "卖出"]
            if sales:
                sold.append(
                    sold_row(
                        day,
                        code,
                        sales,
                        old,
                        p,
                        starts.get(code, "未知"),
                        not buys
                        and len(sales) == len(items)
                        and "持仓不符" not in note,
                    )
                )
            if qty and not int(old.get("当前拥股", 0)):
                starts[code] = day if buys and i else day + " 或更早"
            value = num(p.get("市值"))
            cost = basis(p)
            floating = num(p.get("盈亏"))
            if floating is None and value is not None and cost is not None:
                floating = money(value - cost)
            daily = by_day[day].get(code, ZERO)
            pnl_sum[code] += daily
            if sales:
                sold[-1]["截至卖出日贡献"] = pnl_sum[code]
            if qty or items or code in by_day[day]:
                series[code].append(
                    {
                        "日期": day,
                        "代码": code_label(code),
                        "名称": p.get("证券名称") or old.get("证券名称") or code,
                        "快照股数": qty,
                        "快照市值": value,
                        "快照成本价": p.get("成本价"),
                        "买入金额": total(buys, "成交金额"),
                        "卖出金额": total(sales, "成交金额"),
                        "费用": total(items, "手续费"),
                        "当日贡献": daily,
                        "累计贡献": pnl_sum[code],
                        "估值口径": note,
                        "快照时间": stamp[8:],
                    }
                )
            if i == len(rows) - 1 and qty:
                held.append(
                    {
                        "代码": code_label(code),
                        "名称": p.get("证券名称", code),
                        "股数": qty,
                        "成本价": p.get("成本价"),
                        "最新价": p.get("最新价"),
                        "持仓成本": cost,
                        "市值": value,
                        "持仓盈亏": floating,
                        "持仓收益率": ratio(floating, cost),
                        "当日盈亏": num(p.get("当日盈亏")),
                        "归档贡献": pnl_sum[code],
                        "股票市值占比": ratio(value, num(snapshot["总市值"])).lstrip(
                            "+"
                        ),
                        "持仓起点": starts[code],
                    }
                )
        previous = positions
    held.sort(key=lambda r: (r["持仓盈亏"] is None, -(r["持仓盈亏"] or ZERO)))
    return held, sold[::-1], series


def write_csv(home, filename, records):
    target = home / filename
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            for rec in records:
                writer.writerow(
                    {
                        k: (
                            "'" + v
                            if isinstance(v, str)
                            and v.startswith(("=", "@", "-", "+"))
                            and not v.endswith("%")
                            else v
                        )
                        for k, v in rec.items()
                    }
                )
        else:
            stream.write("暂无记录\n")
    try:
        tmp.replace(target)
    except PermissionError:
        return "文件被占用，下载版尚未刷新"
    return f'<a download href="{filename}">下载 CSV ↓</a>'


def grid(rows):
    if not rows:
        return "<p>本期无记录</p>"
    out = (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{k}</th>" for k in rows[0])
        + "</tr></thead><tbody>"
    )
    for row in rows:
        out += "<tr>"
        for k, v in row.items():
            suffix = ""
            if v is None:
                txt = "—"
            elif isinstance(v, Decimal):
                signed = "盈亏" in k or "贡献" in k or k == "QMT减复算"
                txt = (
                    f"{v:,.4f}"
                    if k == "卖出均价"
                    else f"{v:+,.2f}"
                    if signed
                    else f"{v:,.2f}"
                )
                if signed and v:
                    suffix = ' class="gain"' if v > 0 else ' class="loss"'
            else:
                txt = escape(str(v))
            out += "<td" + suffix + ">" + txt + "</td>"
        out += "</tr>"
    return out + "</tbody></table></div>"


def curve(days, values, unit, live=False):
    """本地 SVG 折线，日末为实点、盘中为虚线。"""
    pct = unit == "%"
    values = [float(x) for x in values]
    lo, hi = min([0, *values]), max([0, *values])
    span = hi - lo or 1
    lo -= span * 0.09
    hi += span * 0.09

    def x(i):
        return 94 + 908 * i / max(1, len(days) - 1)

    def y(v):
        return 214 - 192 * (v - lo) / (hi - lo)

    def fmt(v):
        return f"{v:+.2f}%" if pct else f"{v:+,.2f}"

    color = "#b56022" if unit == "回撤" else "#12699d" if not pct else "#008675"
    out = '<svg role="img" aria-label="逐日曲线" viewBox="0 0 1060 258" class="curve">'
    for v in sorted({min(values), max(values), 0}):
        if v and abs(y(v) - y(0)) < 17:
            continue
        out += f'<path d="M94 {y(v)}H1016" stroke="#c6d5de" stroke-dasharray="4 4"/><text x="84" y="{y(v) + 5}" text-anchor="end">{fmt(v)}</text>'
    labels = ""
    for i, (d, v) in enumerate(zip(days, values, strict=True)):
        last = live and i == len(values) - 1
        if i:
            dash = 'stroke-dasharray="6 5"' if last else ""
            out += f'<path d="M{x(i - 1)} {y(values[i - 1])} L{x(i)} {y(v)}" stroke="{color}" stroke-width="3" {dash}/>'
        r = 5 if len(days) <= 36 else 2
        out += f'<circle cx="{x(i)}" cy="{y(v)}" r="{r}" stroke="{color}" stroke-width="2" fill="{"white" if last else color}"><title>{d}　{fmt(v)}</title></circle>'
        if (
            len(days) <= 9
            or (i % (max(1, len(days) // 7)) == 0 and len(days) - i > len(days) // 10)
            or i == len(days) - 1
        ):
            label = (
                d[4:6] + "/" + d[6:8]
                if days[0][:4] == days[-1][:4]
                else d[2:4] + "." + d[4:6] + "." + d[6:8]
            )
            out += f'<text x="{x(i)}" y="246" text-anchor="middle">{label}</text>'
        if len(days) <= 9:
            offset = 22 if v < 0 and (not i or values[i - 1] >= v) else -12
            labels += f'<text style="paint-order:stroke;stroke:white;stroke-width:4px" x="{x(i)}" y="{y(v) + offset}" text-anchor="middle" fill="{color}">{fmt(v)}</text>'
    return out + labels + "</svg>"


STYLE = """<style>
body{max-width:1320px;background:#f2f5f8;color:#18324b;font-family:"Microsoft YaHei",sans-serif}
h1{margin-bottom:4px;font-size:29px}h2{font-size:21px;margin:0 0 12px}
section{border:1px solid #dbe4eb;margin:16px 0;padding:22px}
nav{display:flex;gap:20px;flex-wrap:wrap;margin-top:16px}
a{color:#066d81;text-underline-offset:4px}p{margin:8px 0}summary{padding:9px 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin:18px 0}
.cards div{padding:14px 16px;background:#eef5f8;border-radius:8px;color:#496477}
.cards strong{display:block;font:600 23px/1.6 'Segoe UI',sans-serif;color:#11394d}
.scroll{overflow:auto;margin-top:14px}td,th{white-space:nowrap;padding:8px 10px}
tr:hover td{background:#f1f7f8}.gain{color:#b34036;font-weight:600}.loss{color:#007668;font-weight:600}
.curve{display:block;font:14px 'Segoe UI',sans-serif;fill:#466275;min-width:700px}
.tabs input{position:absolute;opacity:0}.tabs label{display:inline-block;padding:6px 14px;color:#426173;background:#edf3f6;cursor:pointer;border-radius:6px}
.tabs input:checked+label{background:#183e55;color:white}.tabs input:focus-visible+label{outline:2px solid orange}
.tabs .view{display:none;overflow:auto;margin-top:10px}
#inc:checked~.inc,#money:checked~.money,#r:checked~.r,#p:checked~.p,#dd:checked~.dd{display:block}
@media print{.tabs .view{display:block}body{padding:0}section{break-inside:avoid}.scroll{font-size:10px}td,th{padding:3px}}
</style>"""


def cards(items):
    return (
        '<div class="cards">'
        + "".join(f"<div>{k}<strong>{v}</strong></div>" for k, v in items)
        + "</div>"
    )


def opening_gain(snapshot):
    positions = [p for p in snapshot["positions"].values() if int(p["当前拥股"])]
    costs = [basis(p) for p in positions]
    mv = total(positions, "市值") if positions else ZERO
    if mv is None or mv != num(snapshot.get("总市值")) or any(c is None for c in costs):
        return None
    return money(mv - sum(costs, ZERO))


def dashboard(db, home, rows, snaps, deals, capital, account):
    attrs = db.execute(
        "select day,code,pnl from attribution order by day,code"
    ).fetchall()
    held, sold, series = ledger(rows, snaps, deals, attrs)
    date, stamp, equity, pnl, ret, nav, dd, _, note = rows[-1]
    intraday = note.startswith("盘中")
    days = [r[0] for r in rows]
    opening = opening_gain(snaps[days[0]][0][2])
    curves = [
        {
            "日期": r[0],
            "快照时间": r[1][8:],
            "权益": round(r[2], 2),
            "每日盈亏": r[3],
            "日收益率": f"{r[4]:.4%}",
            "期初持仓浮盈": opening,
            "含期初盈亏": money(opening + num(r[2]) - capital)
            if opening is not None
            else None,
            "含期初预算收益率": ratio(opening + num(r[2]) - capital, capital)
            if opening is not None
            else None,
            "累计盈亏": round(r[2] - capital, 2),
            "累计收益率": f"{r[5] - 1:.4%}",
            "净值": round(r[5], 7),
            "回撤": f"{r[6]:.4%}",
            "口径": r[8],
        }
        for r in rows
    ]
    charts = write_csv(home, "equity.csv", curves)
    holdings = write_csv(home, "holdings.csv", held)
    sales = write_csv(home, "sold.csv", sold)
    daily = write_csv(
        home, "stock_daily.csv", [r for group in series.values() for r in group]
    )
    out = (
        STYLE
        + """<nav><a href="#curve">组合曲线</a><a href="#holdings">持仓收益</a><a href="#sold">卖出收益</a>
    <a href="#decisions">决策审计</a><a href="#bridge">盈亏核对</a><a href="#stocks">个股曲线</a><a href="#index">基准与归因</a><a href="#daily">每日账本与成交</a></nav>"""
    )
    out += f'<section id="curve"><h2>组合收益曲线　<small>ashare20w · ****{escape(account)}</small></h2>'
    out += f"{days[0]} — {date}　{stamp[8:10]}:{stamp[10:12]}:{stamp[12:]}　{escape(note)}　·　策略预算 {capital:,.0f} 元　·　{charts}"
    if opening is not None:
        out += cards(
            [
                ("含期初预算收益率", curves[-1]["含期初预算收益率"]),
                ("含期初盈亏 · 元", f"{curves[-1]['含期初盈亏']:+,.2f}"),
                ("首日持仓浮盈 · 元", f"{opening:+,.2f}"),
            ]
        )
        out += "<p>含期初盈亏 = 首日持仓市值减持仓成本 + 首日快照之后的区间盈亏。收益率以策略预算为分母。未包括首日之前已清仓股票的损益，无法代表完整成立以来业绩。</p>"
    out += cards(
        [
            ("区间模拟权益 · 元", f"{equity:,.2f}"),
            ("区间收益率", f"{nav - 1:+.2%}"),
            ("区间新增盈亏 · 元", f"{equity - capital:+,.2f}"),
            ("最新日盈亏 · 元", f"{pnl:+,.2f}"),
            ("区间最大回撤", f"{min(r[6] for r in rows):.2%}"),
        ]
    )
    views = [
        ("r", "区间收益率", [100 * (r[5] - 1) for r in rows], "%"),
        ("p", "区间盈亏（元）", [r[2] - capital for r in rows], "元"),
        ("dd", "回撤", [100 * r[6] for r in rows], "回撤"),
    ]
    if opening is not None:
        vals = [float(c["含期初盈亏"]) for c in curves]
        views[:0] = [
            ("inc", "含期初预算收益率", [v * 100 / capital for v in vals], "%"),
            ("money", "含期初盈亏（元）", vals, "元"),
        ]
    out += '<div class="tabs">'
    for k, label, _, _ in views:
        out += f'<input type="radio" name="series" id="{k}" {"checked" if k == views[0][0] else ""}><label for="{k}">{label}</label> '
    for k, _, vals, unit in views:
        out += f'<div class="view {k}">' + curve(days, vals, unit, intraday) + "</div>"
    out += "</div><p>以首日快照为起点，按持仓市值变化和成交现金流计算。假定全部股票由本策略管理，未单列分红、送转和资金划转。</p>"
    if intraday:
        out += "<p>虚线为盘中估值。"
        closed = [r for r in rows if not r[-1].startswith("盘中")]
        if closed:
            r = closed[-1]
            out += f"截至 {r[0]} 收盘，区间新增盈亏 <b>{r[2] - capital:+,.2f} 元</b>，收益率 <b>{r[5] - 1:+.2%}</b>。"
            if opening is not None:
                carried = money(opening + num(r[2]) - capital)
                out += f" 含期初盈亏 <b>{carried:+,.2f} 元</b>，占预算 <b>{ratio(carried, capital)}</b>。"
        out += "</p>"
    warnings = [
        r[0] + " " + r[-1] for r in rows if "不符" in r[-1] or "非策略" in r[-1]
    ]
    if warnings:
        out += (
            "<p>以下日期影响策略归属或数量核对，请检查原始记录。"
            + escape(" / ".join(warnings))
            + "</p>"
        )
    out += f'</section><section id="holdings"><h2>当前持仓收益　{len(held)} 只</h2>'
    cost = total(held, "持仓成本")
    unreal = total(held, "持仓盈亏")
    mv = total(held, "市值")
    out += cards(
        [
            ("持仓市值 · 元", f"{mv:,.2f}" if mv is not None else "—"),
            ("QMT 持仓成本 · 元", f"{cost:,.2f}" if cost is not None else "—"),
            ("持仓盈亏 · 元", f"{unreal:+,.2f}" if unreal is not None else "—"),
            ("持仓收益率", ratio(unreal, cost)),
        ]
    )
    out += (
        "持仓盈亏取 QMT 快照，缺失时按市值减持仓成本估算。收益率分母为持仓成本。持仓起点是本次连续持仓首次可见的日期。　"
        + holdings
        + grid(held)
    )
    out += f'</section><section id="sold"><h2>已卖出股票收益　{len(sold)} 组</h2>'
    out += (
        "同日同股票合并，卖出均价按成交股数加权。复算盈亏 = 卖出金额 − 卖出费用 − 卖前持仓成本按股数分摊额。复算收益率以分摊成本为分母。　"
        + sales
    )
    if sold:
        verified = [r for r in sold if r["复算盈亏"] is not None]
        amount = total(verified, "复算盈亏")
        reported = total(sold, "QMT盈亏")
        out += cards(
            [
                ("卖出成交额 · 元", f"{total(sold, '卖出金额'):,.2f}"),
                (
                    "QMT 清仓盈亏 · 元",
                    f"{reported:+,.2f}" if reported is not None else "—",
                ),
                (
                    f"复算盈亏 · {len(verified)} 组",
                    f"{amount:+,.2f}" if verified else "—",
                ),
                ("复算收益率", ratio(amount, total(verified, "分摊成本"))),
            ]
        )
    main_columns = "卖出日 代码 名称 状态 卖出股数 卖出均价 分摊成本 卖出费用 复算盈亏 复算收益率 QMT盈亏 QMT减复算 截至卖出日贡献".split()
    out += grid([{k: r[k] for k in main_columns} for r in sold])
    if sold:
        out += (
            "<details><summary>查看卖前成本价、成交时间、分笔数量和剩余股数</summary>"
            + grid(sold)
            + "</details>"
        )
        out += "<p>QMT 盈亏取清仓日零股记录。QMT 减复算列展示差异，不把差异自动当作费用。部分卖出只展示分摊估算，缺成本、数量不符或同日又买入时不推算。清仓后的盈亏比例字段不参与计算。</p>"
    out += '</section><section id="bridge"><h2>个股盈亏如何与曲线核对</h2>'
    out += "每只股票的归档贡献 = 最新市值 − 起点市值 + 区间卖出额 − 区间买入额 − 逐笔费用。首日持有的股票从首日快照市值算起，已清仓的最新市值为零。"
    if opening is not None and unreal is not None:
        realized = total(sold, "复算盈亏") if sold else ZERO
        if realized is not None:
            residual = curves[-1]["含期初盈亏"] - unreal - realized
            out += f"<p>按成本核对，当前持仓盈亏 {unreal:+,.2f} 元，卖出复算盈亏 {realized:+,.2f} 元，两者合计 {unreal + realized:+,.2f} 元。含期初曲线减此合计为 {residual:+,.2f} 元，持仓成本与成交金额、费用口径需单独核对。</p>"
            differences = []
            fee_gap = ZERO
            for prev, day in zip(days[:-1], days[1:], strict=True):
                tickets = [t for _, _, t in deals.get(day, [])]
                if not tickets or total(tickets, "手续费") is None:
                    continue
                snapshot = snaps[day][0][2]
                fee_gap += num(snapshot["手续费"]) - total(tickets, "手续费")
                for code in sorted(
                    {t["证券代码"] for t in tickets if t["操作"] == "买入"}
                ):
                    group = [t for t in tickets if t["证券代码"] == code]
                    if any(t["操作"] != "买入" for t in group) or int(
                        snaps[prev][0][2]["positions"].get(code, {}).get("当前拥股", 0)
                    ):
                        continue
                    cur = snapshot["positions"].get(code, {})
                    if basis(cur) is None or int(cur.get("当前拥股", 0)) != sum(
                        int(t["成交数量"]) for t in group
                    ):
                        continue
                    original = basis(cur)
                    asof = day
                    for later in days[days.index(day) + 1 :]:
                        if any(
                            t["证券代码"] == code for _, _, t in deals.get(later, [])
                        ):
                            break
                        mark = snaps[later][0][2]["positions"].get(code, {})
                        if (
                            mark.get("当前拥股") != cur["当前拥股"]
                            or basis(mark) is None
                        ):
                            break
                        cur, asof = mark, later
                    paid = total(group, "成交金额") + total(group, "手续费")
                    differences.append(
                        {
                            "买入日": day,
                            "代码": code_label(code),
                            "名称": cur.get("证券名称", ""),
                            "买入日成本": original,
                            "成本日期": asof,
                            "最新持仓或卖前成本": basis(cur),
                            "成交额加费用": paid,
                            "差额": basis(cur) - paid,
                        }
                    )
            if differences:
                extra = total(differences, "差额")
                out += (
                    f"<details><summary>新开仓成本差额 {extra:+,.2f} 元，减账户与逐笔费用差额 {fee_gap:+,.2f} 元，仍待核对 {residual - extra + fee_gap:+,.2f} 元</summary>仅统计上日无持仓、当日纯买入且数量相符的记录。成本差额的性质尚未核实。"
                    + grid(differences)
                    + "</details>"
                )
    active = {r["代码"] for r in held}
    h = sum(
        (g[-1]["累计贡献"] for g in series.values() if g[-1]["代码"] in active), ZERO
    )
    s = sum(
        (g[-1]["累计贡献"] for g in series.values() if g[-1]["代码"] not in active),
        ZERO,
    )
    diff = sum((num(v) for d, c, v in attrs if c == ADJUST), ZERO)
    gap = money(num(equity) - capital - h - s - diff)
    out += cards(
        [
            ("在持证券贡献", f"{h:+,.2f}"),
            ("不再持有的证券贡献", f"{s:+,.2f}"),
            ("费用及核对差额", f"{diff:+,.2f}"),
            ("合计 · 元", f"{h + s + diff:+,.2f}"),
            ("与组合曲线之差", f"{gap:+,.2f}"),
        ]
    )
    out += "<p>持仓成本收益和卖出成本收益包含归档开始前的涨跌，不能直接相加作为归档收益。同一股票卖出后再买入，历史贡献均归入该代码。费用差额单列，股票贡献不重复扣除账户费用。</p>"
    out += (
        '</section><section id="stocks"><h2>每只股票的累计贡献曲线</h2>按贡献从高到低排列，展开可查看逐日损益和交易金额。曲线单位为元，按组合账本估值。日线复核日的盘中快照市值仅作参考。　'
        + daily
    )
    for group in sorted(series.values(), key=lambda g: -g[-1]["累计贡献"]):
        end = group[-1]
        status = "在持" if end["代码"] in active else "已退出"
        out += f"<details><summary>{escape(end['代码'])}　{escape(end['名称'])}　{status}　<b>{end['累计贡献']:+,.2f} 元</b>　{group[0]['日期']} — {end['日期']}</summary>"
        out += (
            curve(
                [r["日期"] for r in group],
                [r["累计贡献"] for r in group],
                "元",
                intraday and end["日期"] == date,
            )
            + grid(group)
            + "</details>"
        )
    return out + "</section>"
