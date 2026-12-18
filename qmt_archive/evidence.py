"""NEW stock evidence and reconciliation. No trading API."""

import hashlib
import json
import logging
import zlib
from datetime import datetime
from decimal import Decimal
from html import escape


ACCOUNT_HASH = "d2571b3a9ae378dd"


def schema(db):
    db.executescript("""
    create table if not exists evidence(hash text primary key, compressed blob);
    create table if not exists observations(day text, name text, stamp text, hash text,
        primary key(day,name,hash));
    create table if not exists trade_events(kind text, day text, identity text, stamp text, payload text,
        primary key(kind,day,identity,stamp,payload));
    """)


def preserve(db, day, name, stamp, raw):
    digest = hashlib.sha256(raw).hexdigest()
    if not db.execute("select 1 from evidence where hash=?", (digest,)).fetchone():
        db.execute(
            "insert or ignore into evidence values(?,?)", (digest, zlib.compress(raw))
        )
    db.execute(
        "insert or ignore into observations values(?,?,?,?)", (day, name, stamp, digest)
    )


def capture(db, client, today):
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    for pattern in (
        "XtClient_FormulaOutput_????????.log",
        "XtClient_Formula_????????.log",
    ):
        for path in (client / "userdata/log").glob(pattern):
            raw = path.read_bytes()
            if raw:
                preserve(db, path.stem[-8:], path.name, stamp, raw)
    path = client / "python/衡序量化精选.py"
    if path.is_file():
        preserve(db, today, path.name, stamp, path.read_bytes())


def record(db, save, kind, row, stamp):
    if hashlib.sha256(row["资金账号"].encode()).hexdigest()[:16] != ACCOUNT_HASH:
        return
    deal = kind == "Deal"
    day = row["成交日期" if deal else "委托日期"]
    datetime.strptime(day, "%Y%m%d")
    parts = [row["证券代码"], row["合同编号"], row["成交编号" if deal else "委托时间"]]
    if not all(parts) or None in row or None in row.values():
        raise ValueError("incomplete trade row")
    key = "|".join(parts)
    keep = "证券代码 证券名称 合同编号 投资备注 成交编号 成交时间 成交价格 成交数量 成交金额 手续费 操作 委托时间 委托价格 委托量 委托状态 废单原因 买卖标记 已撤数量 成交均价 委托剩余量 委托来源 任务编号 报单来源 下单方式"
    data = {k: row[k] for k in keep.split() if k in row}
    if deal:
        if data["操作"] not in ("买入", "卖出"):
            raise ValueError("unsupported operation")
        int(data["成交数量"])
        for field in ("成交金额", "成交价格", "手续费"):
            if not Decimal(data[field]).is_finite():
                raise ValueError(field)
    old = db.execute(
        "select stamp,payload from records where market='stock' and account='1162' and kind=? and day=? and identity=?",
        (kind, day, key),
    ).fetchone()
    if old:
        prior = json.loads(old[1])
        if deal:
            if prior["操作"] != data["操作"] or any(
                Decimal(prior[f]) != Decimal(data[f])
                for f in ("成交金额", "成交价格", "成交数量")
            ):
                raise ValueError("conflicting fill " + day + " " + key)
            if stamp < old[0]:
                data = {**data, **prior}
                stamp = old[0]
        if data == prior:
            return
        db.execute(
            "insert or ignore into trade_events values(?,?,?,?,?)",
            (kind, day, key, *old),
        )
    db.execute(
        "insert or ignore into trade_events values(?,?,?,?,?)",
        (kind, day, key, stamp, json.dumps(data, ensure_ascii=False)),
    )
    save(db, "stock", "1162", kind, day, key, stamp, data)


def fixed(db, root, parse, save):
    errors = []
    for kind in ("Order", "Deal"):
        path = root / (kind + ".csv")
        if not path.exists():
            continue
        try:
            info = path.stat()
            raw = path.read_bytes()
            if not raw.endswith(b"\n") or info.st_mtime_ns != path.stat().st_mtime_ns:
                raise ValueError("unstable CSV")
            stamp = datetime.fromtimestamp(info.st_mtime).strftime("%Y%m%d%H%M%S")
            with db:
                for row in parse(raw):
                    record(db, save, kind, row, stamp)
        except Exception:
            logging.exception("fixed %s", kind)
            errors.append(kind + ".csv")
    return errors


def audit(db, home, days, errors, today):
    issues = list(errors)
    rows = []
    logs = {
        d
        for (d,) in db.execute(
            "select distinct day from observations where name like 'XtClient_FormulaOutput_%'"
        )
    }
    versions = {
        d
        for (d,) in db.execute(
            "select distinct day from observations where name like '%.py'"
        )
    }
    daily = dict(
        db.execute("select day,note from daily where market='stock' and account='1162'")
    )
    trades = {}
    for d, k, p in db.execute(
        "select day,kind,payload from records where account='1162' and market='stock'"
    ):
        trades.setdefault(d, {}).setdefault(k, []).append(json.loads(p))
    for day in sorted(
        set(days)
        | set(daily)
        | {d for d, v in trades.items() if "Deal" in v or "Order" in v},
        reverse=True,
    ):
        v = trades.get(day, {})
        orders = v.get("Order", [])
        fills = v.get("Deal", [])
        flags = []
        note = daily.get(day, "缺账户快照")
        if note != "收盘":
            flags.append(note)
        if day not in logs:
            flags.append("缺策略输出文件")
        if day not in versions:
            flags.append("缺代码快照")
        count = db.execute(
            "select count(*) from scores where day=? and source='QMT'", (day,)
        ).fetchone()[0]
        if not count:
            flags.append("缺原始评分")
        if (
            db.execute("select count(*) from benchmark where day=?", (day,)).fetchone()[
                0
            ]
            != 2
        ):
            flags.append("基准不全")
        qty = {}
        for f in fills:
            k = (f["证券代码"], f.get("合同编号", ""))
            qty[k] = qty.get(k, 0) + int(f["成交数量"])
        for o in orders:
            if qty.pop((o["证券代码"], o["合同编号"]), 0) != int(o["成交数量"]):
                flags.append("委托与成交量不符")
            if o["委托状态"] == "废单":
                flags.append("有废单")
        if qty:
            flags.append("成交缺委托")
        if any(not f.get("手续费") for f in fills):
            flags.append("缺逐笔费用")
        elif day in daily:
            diff = Decimal(v["Snapshot"][0]["手续费"]) - sum(
                Decimal(f["手续费"]) for f in fills
            )
            if diff:
                flags.append(f"账户减逐笔费用 {diff:+.2f} 元")
        msg = "、".join(dict.fromkeys(flags))
        if msg:
            issues.append(day + " " + msg)
        rows.append(
            f"<tr><td>{day}</td><td>{len(orders)}</td><td>{len(fills)}</td><td>{count}</td><td>{escape(msg or '已核对')}</td></tr>"
        )
    if today not in daily and datetime.strptime(today, "%Y%m%d").weekday() < 5:
        issues.append(today + " 未见当日账户快照，需核对是否休市")
    tmp = home / "alerts.tmp"
    tmp.write_text("\n".join(issues), encoding="utf8")
    tmp.replace(home / "alerts.txt")
    for issue in issues:
        logging.warning("%s", issue)
    return (
        '<section><h2>每日归档核查</h2><a href="alerts.txt">查看告警清单</a> · 0 表示未采集到记录。代码为采集时磁盘版本。未接入券商交割单。<table><tr><th>日期</th><th>委托</th><th>成交</th><th>原始评分</th><th>待核对</th></tr>'
        + "".join(rows)
        + "</table></section>"
    )
