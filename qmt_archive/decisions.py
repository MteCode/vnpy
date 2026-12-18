"""Read-only reconstruction of NEW strategy decisions and execution outcomes."""

import csv
import json
import re
import zlib
from collections import defaultdict
from decimal import Decimal as D

if __package__:
    from . import positions as pos, research
else:
    import positions as pos
    import research

LEGACY = re.compile(
    r"\[ashare20w\]\s*([买卖?])\s*(\d{6})\.(?:SH|SZ)\s+(\d+) 股，最新价 ([\d.]+)，限[价?]\s*([\d.]+)（(排名掉出前\d+|补仓|止损|止盈|ST|不在股票池)[）?]"
)


def events(day, text):
    for frame in re.findall(r"DA1\|([ -~]{1,500}?)!", text):
        try:
            name, stamp, sig, code, act, reason, rank, qty, price, last = (
                research._verified_frame(frame).split("|")
            )
            if (
                name != "ashare20w"
                or stamp[:8] != day
                or act not in ("BUY", "SELL", "WAIT", "HOLD", "SKIP", "BLOCK")
            ):
                continue
            yield (
                day,
                stamp,
                code[:6],
                act,
                bytes.fromhex(reason).decode(),
                int(qty),
                str(D(price)),
                last,
                sig,
                int(rank),
                "校验帧",
            )
        except (ValueError, ArithmeticError):
            continue
    for side, code, qty, last, price, reason in LEGACY.findall(text):
        act = "BUY" if reason == "补仓" else "SELL"
        if side == ("卖" if act == "BUY" else "买"):
            continue
        yield (day, "", code, act, reason, int(qty), price, last, "", 0, "日志匹配")


def collect(db):
    db.execute("""create table if not exists decisions(day,stamp,code,action,reason,qty,price,last,signal,rank,source,
        primary key(day,stamp,code,action,reason,qty,price,last))""")
    db.execute("create table if not exists parsed_decisions(hash text primary key)")
    for (
        day,
        digest,
        blob,
    ) in db.execute("""select day,hash,compressed from observations join evidence using(hash)
       where name like 'XtClient_FormulaOutput_%' and hash not in (select hash from parsed_decisions)""").fetchall():
        db.executemany(
            "insert or ignore into decisions values(?,?,?,?,?,?,?,?,?,?,?)",
            events(day, zlib.decompress(blob).decode("utf8", "ignore")),
        )
        db.execute("insert into parsed_decisions values(?)", (digest,))


def write(home, name, columns, rows):
    tmp = home / (name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)
    tmp.replace(home / (name + ".csv"))


def outcome(f, old, new, group):
    # Allocate opening cost only when the whole share movement reconciles.
    side = f["操作"]
    qty = int(f["成交数量"])
    before = int(old.get("当前拥股", 0))
    after = int(new.get("当前拥股", 0))
    fee = pos.num(f.get("手续费"))
    if fee is None or any(t["操作"] != side for t in group):
        return "待核", None
    total = sum(int(t["成交数量"]) for t in group)
    gross = D(f["成交金额"])
    if side == "卖出" and before - after == total and before > 0:
        cost = pos.basis(old)
        if cost and cost > 0:
            return "已实现", pos.money(gross - fee - cost * qty / before)
    if side == "买入" and after - before == total and after > 0 and new.get("市值"):
        return "买入当日估值", pos.money(D(new["市值"]) * qty / after - gross - fee)
    return "待核", None


def match(order, ev):
    side = "BUY" if "买" in order["买卖标记"] else "SELL"
    found = [
        e
        for e in ev
        if e[2] == order["证券代码"]
        and e[3] == side
        and e[5] == int(order["委托量"])
        and D(e[6]) == D(order["委托价格"])
    ]
    confirmed = [e for e in found if e[-1] == "校验帧"]
    selected = confirmed or found
    return selected[0] if len(selected) == 1 else None


def panel(db, home, snaps, orders, deals, days):
    with db:
        collect(db)
    by_day = defaultdict(list)
    for e in db.execute("select * from decisions order by day desc,stamp desc,code"):
        by_day[e[0]].append(e)
    write(
        home,
        "decision_events",
        "日期 时间戳 代码 动作 原因 股数 限价 最新价 信号日 名次 来源",
        [e for batch in by_day.values() for e in batch],
    )
    previous = dict(zip(days[1:], days[:-1], strict=True))
    rows = []
    details = []
    sums = defaultdict(lambda: [0, D(0), D(0)])
    for day in sorted(set(orders) | set(deals), reverse=True):
        old = snaps[previous[day]][0][2]["positions"] if day in previous else {}
        new = snaps[day][0][2]["positions"] if snaps.get(day) and day in days else {}
        fills = [f for _, _, f in deals.get(day, [])]
        for _, _, o in orders.get(day, []):
            if o.get("投资备注") != "ashare20w":
                continue
            code = o["证券代码"]
            action = "买" if "买" in o["买卖标记"] else "卖"
            event = match(o, by_day[day])
            reason, source = (event[4], event[-1]) if event else ("未知", "未匹配")
            group = [f for f in fills if f["证券代码"] == code]
            tickets = [
                f
                for f in group
                if f["合同编号"] == o["合同编号"]
                and f.get("投资备注") == "ashare20w"
                and f["操作"].startswith(action)
            ]
            score = db.execute(
                "select signal,rank,score,base,factors,source from scores where day=? and code=?",
                (day, code),
            ).fetchone()
            sig, rank, value, base, factors, origin = score or (
                "",
                None,
                None,
                None,
                "{}",
                "缺失",
            )
            if event and event[9] and (event[9] != rank or event[8] != sig):
                sig, rank, value, base, factors, origin = (
                    event[8],
                    event[9],
                    None,
                    None,
                    "{}",
                    "决策帧，评分不一致",
                )
            fac = json.loads(factors)

            def pct(key, sign, fac=fac):
                return (
                    f"{0.5 + sign * fac[key]:.2%}" if fac.get(key) is not None else "—"
                )

            evidence = [
                sig,
                origin,
                rank or "—",
                round(base, 5) if base is not None else "—",
                round(value, 5) if value is not None else "—",
                pct("amihud_20", 1),
                pct("amount_20", -1),
            ]
            for f in tickets or [None]:
                label, pnl = (
                    outcome(f, old.get(code, {}), new.get(code, {}), group)
                    if f
                    else ("未成交" if not int(o["成交数量"]) else "缺成交", None)
                )
                diff = None
                if f and event and D(event[7]) > 0:
                    diff = pos.money(
                        (D(f["成交金额"]) - D(event[7]) * int(f["成交数量"]))
                        * (1 if action == "买" else -1)
                    )
                if pnl is not None:
                    agg = sums[reason, label]
                    agg[0] += 1
                    agg[1] += pnl
                    agg[2] += D(f["成交金额"])
                t = f or {}
                line = [
                    day,
                    pos.code_label(code),
                    o["证券名称"],
                    action,
                    reason,
                    source,
                    o["合同编号"],
                    o["委托状态"],
                    t.get("成交编号", ""),
                    t.get("成交时间", ""),
                    t.get("成交数量", ""),
                    t.get("成交价格", ""),
                    t.get("手续费", ""),
                    diff,
                    label,
                    pnl,
                    *evidence,
                    o.get("废单原因", ""),
                ]
                details.append(line)
                rows.append(
                    [
                        day,
                        o["证券名称"],
                        action,
                        reason,
                        source,
                        origin,
                        rank or "—",
                        evidence[-2],
                        evidence[-1],
                        t.get("成交数量", o["委托状态"]),
                        diff if diff is not None else "—",
                        label,
                        pnl if pnl is not None else "—",
                    ]
                )
    write(
        home,
        "execution_audit",
        "交易日 代码 名称 方向 原因 原因来源 合同编号 委托状态 成交编号 成交时间 股数 成交价 手续费 价差成本 口径 盈亏 信号日 评分来源 名次 初筛分 最终分 非流动性分位 低成交额分位 废单原因",
        details,
    )
    html = '<section id="decisions"><h2>交易决策与绩效归因</h2><a href="execution_audit.csv">逐笔明细</a> · <a href="decision_events.csv">决策事件</a>'
    html += research.table(
        "原因 口径 成交笔数 成交额 盈亏", [[*k, *v] for k, v in sums.items()]
    )
    html += "<p>卖出按上日持仓成本比例分摊，买入按当日最后快照估值，均扣逐笔费用。两种口径不能相加。价差成本按决策最新价比较，正值表示不利，已体现在成交价中。仅展示有策略备注的委托，未匹配委托的成交见归档核查。</p>"
    html += research.table(
        "日期 股票 方向 原因 依据 评分 名次 非流动性 低成交额 股数或状态 价差成本 口径 盈亏",
        rows,
    )
    return (
        html
        + "<p>日志匹配按交易日、证券、方向、数量和限价关联，方向字符损坏时由明确原因辅助识别。分位为全市场方向调整值，越高越符合第二阶段偏好。日线回放仅供参考，分位不代表该因子赚取的金额。</p></section>"
    ) + exposure_panel(db, home, days)


def exposure_panel(db, home, days):
    # Same security-day belongs to one bucket per factor. Never add across factors.
    measures = [
        ("非流动性", "amihud_20", 1),
        ("低成交额", "amount_20", -1),
        ("综合排名", None, 1),
    ]
    entries = []
    totals = defaultdict(lambda: [0, D(0)])
    periods = defaultdict(lambda: [0, D(0), D(1)])
    for day, pnl, ret in db.execute(
        "select day,pnl,ret from daily where market='stock' and account='1162' order by day"
    ):
        if day == days[0]:
            continue
        for key in (day[:6], day[:4] + "Q" + str((int(day[4:6]) - 1) // 3 + 1)):
            row = periods[key]
            row[0] += 1
            row[1] += D(str(pnl))
            row[2] *= 1 + D(str(ret))
    for (
        day,
        code,
        pnl,
        signal,
        rank,
        source,
        raw,
    ) in db.execute("""select a.day,a.code,a.pnl,s.signal,s.rank,s.source,s.factors
       from attribution a left join scores s on a.day=s.day and a.code=s.code order by a.day,a.code"""):
        if day == days[0]:
            continue
        fac = json.loads(raw or "{}")
        for label, key, sign in measures:
            if code == pos.ADJUST:
                bucket = "核对差额"
            elif key is None:
                bucket = "未评分" if not rank else "前15" if rank <= 15 else "15名外"
            elif fac.get(key) is None:
                bucket = "未评分"
            else:
                pct = 0.5 + sign * fac[key]
                bucket = "前10%" if pct >= 0.9 else "其余90%"
            val = D(str(pnl))
            item = totals[label, source or "无", bucket]
            item[0] += 1
            item[1] += val
            entries.append([day, signal, code, label, bucket, source, rank, val])
    write(
        home,
        "exposure_pnl",
        "交易日 信号日 证券代码 维度 分组 评分来源 排名 当日贡献",
        entries,
    )
    html = '<section><h2>按当日因子暴露拆分盈亏</h2><a href="exposure_pnl.csv">逐日个股归因</a><p>每个维度单独拆分同一份组合盈亏，不能跨维度相加。包括原有持仓、当天换仓及费用。回放和过期信号仅供描述，组间资金规模可能不同，不能据此判断因子有效性。</p>'
    html += research.table(
        "维度 评分来源 组别 股票日数 贡献金额",
        [[*k, v[0], pos.money(v[1])] for k, v in sorted(totals.items())],
    )
    html += "<h2>月度与季度表现</h2>仅覆盖首个基准快照之后的归档区间，含当日最新估值。"
    return (
        html
        + research.table(
            "期间 收益日数 盈亏 区间收益率",
            [
                [k, v[0], pos.money(v[1]), f"{v[2] - 1:+.2%}"]
                for k, v in sorted(periods.items(), reverse=True)
            ],
        )
        + "</section>"
    )
