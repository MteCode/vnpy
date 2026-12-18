import csv
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
from collections import defaultdict
from datetime import datetime
from html import escape
from pathlib import Path

if __package__:
    from . import positions as stock_report, research, evidence, decisions, retention
else:
    import positions as stock_report
    import research
    import evidence
    import decisions
    import retention

STOCK = Path("D:/NEW-QMT/Logs/Stock")
CAPITAL = 200000
HOME = Path(__file__).resolve().parent / "data"


def connect(home=HOME):
    home.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(home / "history.sqlite3", timeout=60)
    db.execute("pragma journal_mode=wal")
    db.executescript("""
    create table if not exists records(
        market text, account text, kind text, day text, identity text, stamp text, payload text,
        primary key(market,account,kind,day,identity)) without rowid;
    create table if not exists progress(path text primary key, cursor integer);
    create table if not exists daily(
        market text, account text, day text, stamp text, equity real, pnl real,
        ret real, nav real, drawdown real, changes text, note text,
        primary key(market,account,day));
    """)
    research.schema(db)
    evidence.schema(db)
    return db


def save(db, market, account, kind, day, key, stamp, row):
    db.execute(
        """insert into records values(?,?,?,?,?,?,?)
        on conflict do update set stamp=excluded.stamp,payload=excluded.payload
        where excluded.stamp>=records.stamp and (excluded.payload<>records.payload or (excluded.kind='Snapshot' and excluded.stamp>records.stamp))""",
        (market, account, kind, day, key, stamp, json.dumps(row, ensure_ascii=False)),
    )


def parse(raw):
    return list(
        csv.DictReader(io.StringIO(raw.decode("gb18030").replace("\r\r\n", "\n")))
    )


def stock(db, root=STOCK):
    errors = evidence.fixed(db, root, parse, save)
    groups = {}
    with os.scandir(root) as entries:
        for e in entries:
            m = re.fullmatch(
                r"(Account|PositionStatics|Deal|Order)-(\d{8})_(\d{6})\.csv", e.name
            )
            if m:
                groups.setdefault(m[2], {}).setdefault(m[1], []).append(m[3])
    if not groups:
        raise ValueError("No NEW stock exports")
    for day, data in sorted(groups.items()):
        for kind in ("Deal", "Order"):
            source = kind + day
            cursor = db.execute(
                "select cursor from progress where path=?", (source,)
            ).fetchone()
            previous = None
            latest = 0
            for tm in sorted(data.get(kind, [])):
                if cursor and int(tm) < cursor[0]:
                    continue
                raw = (root / f"{kind}-{day}_{tm}.csv").read_bytes()
                if not raw or not raw.endswith(b"\n"):
                    continue
                if previous != raw:
                    try:
                        for r in parse(raw):
                            evidence.record(db, save, kind, r, day + tm)
                    except (ValueError, KeyError, ArithmeticError, TypeError):
                        logging.exception("Invalid %s %s %s", kind, day, tm)
                        errors.append(kind + day + "_" + tm)
                        break
                    previous = raw
                latest = int(tm)
            if latest:
                db.execute(
                    "insert or replace into progress values(?,?)", (source, latest)
                )
            db.commit()
        times = set(data.get("Account", [])) & set(data.get("PositionStatics", []))
        for tm in sorted(times, reverse=True):

            def read(kind, day=day, tm=tm):
                return [
                    r
                    for r in parse((root / f"{kind}-{day}_{tm}.csv").read_bytes())
                    if hashlib.sha256(r["资金账号"].encode()).hexdigest()[:16]
                    == evidence.ACCOUNT_HASH
                ]

            accounts, positions = read("Account"), read("PositionStatics")
            if not accounts or float(accounts[0]["总资产"]) <= 0:
                continue
            a = accounts[0]
            if (
                abs(sum(float(r["市值"]) for r in positions) - float(a["总市值"]))
                > 0.02
            ):
                continue
            row = {
                k: a[k] for k in "总资产 总市值 今日盈亏 手续费 交易日 可用金额".split()
            }
            row["positions"] = {
                r["证券代码"]: {
                    k: r[k]
                    for k in "证券名称 当前拥股 市值 最新价 当日盈亏 成本价 持仓成本 盈亏 盈亏比例".split()
                    if k in r
                }
                for r in positions
            }
            save(db, "stock", "1162", "Snapshot", day, "", day + tm, row)
            db.commit()
            logging.info("Matched snapshot %s %s", day, tm)
            break
    return errors


def load(db, market, account, kind):
    rows = defaultdict(list)
    for day, key, stamp, payload in db.execute(
        "select day,identity,stamp,payload from records where market=? and account=? and kind=? order by day",
        (market, account, kind),
    ):
        rows[day].append((key, stamp, json.loads(payload)))
    return rows


def delta(old, new):
    return {
        k: new.get(k, 0) - old.get(k, 0)
        for k in sorted(old.keys() | new.keys())
        if new.get(k, 0) != old.get(k, 0)
    }


def calculate(db, market, account):
    snaps = load(db, market, account, "Snapshot")
    deals = load(db, market, account, "Deal")
    days = [d for d, v in snaps.items() if v[0][2]["交易日"] == d]
    db.execute("delete from daily where market=? and account=?", (market, account))
    peak = nav = 1.0
    equity = CAPITAL
    before = {}
    prev_mv = 0
    previous = {}
    db.execute("delete from attribution")
    for i, day in enumerate(days):
        _, stamp, r = snaps[day][0]
        nxt = snaps[days[i + 1]][0][2] if i + 1 < len(days) else None
        holdings = {
            k: int(v["当前拥股"])
            for k, v in r["positions"].items()
            if int(v["当前拥股"])
        }
        values = {
            k: float(r["positions"][k].get("市值", r["总市值"])) for k in holdings
        }
        mv = float(r["总市值"])
        note = "收盘" if stamp[8:] >= "150000" else "盘中"
        if (
            note == "盘中"
            and nxt
            and not deals.get(days[i + 1])
            and holdings
            == {
                k: int(v["当前拥股"])
                for k, v in nxt["positions"].items()
                if int(v["当前拥股"])
            }
        ):
            mv = float(nxt["总市值"]) - float(nxt["今日盈亏"])
            values = {
                k: float(nxt["positions"][k].get("市值", nxt["总市值"]))
                - float(nxt["positions"][k].get("当日盈亏", nxt["今日盈亏"]))
                for k in holdings
            }
            note = "次日反推"
        if stamp[8:] < "150000" and nxt:
            closing = research.close_positions(day, holdings)
            if (
                closing
                and note == "次日反推"
                and abs(sum(closing.values()) - mv) <= 0.02
            ):
                values = closing
                note = "日线复核"
        cash = 0
        expected = before.copy()
        for _, _, trade in deals[day]:
            sign = 1 if trade["操作"] == "买入" else -1
            cash -= sign * float(trade["成交金额"])
            code = trade["证券代码"]
            expected[code] = expected.get(code, 0) + sign * int(trade["成交数量"])
            if trade["投资备注"] != "ashare20w":
                note += " 非策略成交"
        if i and delta(expected, holdings):
            note += " 持仓不符"
        pnl = (
            round(mv - prev_mv + cash - (float(r["手续费"]) if deals[day] else 0), 2)
            if i
            else 0
        )
        research.attribute(
            db, day, previous if i else values, values, deals[day] if i else [], pnl
        )
        previous = values
        prev_mv = mv
        ret = pnl / equity
        equity += pnl
        nav = equity / CAPITAL
        peak = max(peak, nav)
        changes = delta(before, holdings) if i else {}
        before = holdings
        db.execute(
            "insert or replace into daily values(?,?,?,?,?,?,?,?,?,?,?)",
            (
                market,
                account,
                day,
                stamp,
                equity,
                pnl,
                ret,
                nav,
                nav / peak - 1,
                json.dumps(changes),
                note,
            ),
        )


def report(db, home=HOME, errors=()):
    research.export_scores(db, home)
    text = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NEW 股票收益报告</title>
    <style>body{max-width:1150px;margin:auto;padding:30px;font:15px/1.7 'Microsoft YaHei',sans-serif;color:#183850;background:#eff4f6}
    section{background:white;padding:24px;margin:24px 0;border-radius:14px;overflow:auto}
    table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
    td,th{padding:7px;border-bottom:1px solid #dde7ea}th{background:#e6f1ef}
    b{color:#00746c}small{color:#567}summary{cursor:pointer}svg{width:100%}</style>
    <h1>NEW · 股票收益报告</h1>"""
    text += (
        '<p><a href="history/index.html">历史日报、周报、月报、整体报告与日志</a></p>'
    )
    text += datetime.now().strftime("生成于 %Y-%m-%d %H:%M · 请核对各账户最后日期")
    text += "".join("<p>更新失败 " + escape(e) + "</p>" for e in errors)
    for market, account in db.execute(
        "select distinct market,account from daily order by market desc,account desc"
    ):
        rows = db.execute(
            "select day,stamp,equity,pnl,ret,nav,drawdown,changes,note from daily where market=? and account=? order by day",
            (market, account),
        ).fetchall()
        text += stock_report.dashboard(
            db,
            home,
            rows,
            load(db, market, account, "Snapshot"),
            load(db, market, account, "Deal"),
            CAPITAL,
            account,
        )
        text += decisions.panel(
            db,
            home,
            load(db, market, account, "Snapshot"),
            load(db, market, account, "Order"),
            load(db, market, account, "Deal"),
            [r[0] for r in rows],
        )
        text += (
            research.panels(db, rows) + '<section id="daily"><h2>每日账本与成交</h2>'
        )
        text += (
            "<table><tr>"
            + "".join(
                f"<th>{k}</th>"
                for k in "交易日 快照时间 权益 盈亏 收益率 净值 回撤 持仓变化 口径".split()
            )
            + "</tr>"
        )
        for day, stamp, equity, pnl, ret, nav, dd, changes, note in reversed(rows):
            detail = (
                "<br>".join(
                    f"{escape(k)} {v:+}" for k, v in json.loads(changes).items()
                )
                or "—"
            )
            text += f"<tr><td>{day}</td><td>{stamp[4:8]} {stamp[8:10]}:{stamp[10:12]}</td><td>{equity:,.2f}</td><td>{pnl:+,.2f}</td><td>{ret:+.2%}</td><td>{nav:.5f}</td><td>{dd:.2%}</td><td>{detail}</td><td>{escape(note)}</td></tr>"
        text += "</table>"
        for kind, label in [
            ("Deal", "成交"),
            ("Order", "委托"),
            ("Snapshot", "账户与持仓"),
        ]:
            data = db.execute(
                "select day,payload from records where market=? and account=? and kind=? order by day desc",
                (market, account, kind),
            ).fetchall()
            if data:
                text += f"<details><summary>{label} · {len(data)}</summary>"
                flat = []
                for day, payload in data:
                    row = json.loads(payload)
                    if kind == "Snapshot":
                        positions = row.pop("positions")
                        flat.extend(
                            {"日期": day, "证券代码": code, **v, **row}
                            for code, v in positions.items()
                        )
                        if not positions:
                            flat.append({"日期": day, **row})
                    else:
                        flat.append({"日期": day, **row})
                cols = list(dict.fromkeys(k for v in flat for k in v))
                text += (
                    '<div style="overflow:auto;max-height:450px"><table style="white-space:nowrap"><tr>'
                    + "".join(f"<th>{escape(k)}</th>" for k in cols)
                    + "</tr>"
                )
                for v in flat:
                    text += (
                        "<tr>"
                        + "".join(
                            "<td>" + escape(str(v.get(k, ""))) + "</td>" for k in cols
                        )
                        + "</tr>"
                    )
                text += "</table></div>"
                text += "</details>"
        text += "</section>"
    today = datetime.now().strftime("%Y%m%d")
    path = next(research.ROOT.glob("*/datadir/SH/86400/600000.DAT"), None)
    calendar = (
        [day for day in research.daily_prices(path, 0) if "20261106" <= day <= today]
        if path
        else []
    )
    text += evidence.audit(db, home, calendar, errors, today)
    tmp = home / "latest.tmp"
    tmp.write_text(text + "</html>", encoding="utf8")
    tmp.replace(home / "latest.html")


def main():
    db = connect()
    logging.basicConfig(
        filename=HOME / "archive.log",
        level=logging.INFO,
        format="%(asctime)s %(message)s",
    )
    errors = []
    try:
        errors.extend(stock(db))
    except Exception:
        db.rollback()
        logging.exception("NEW stock import")
        errors.append("NEW")
    try:
        with db:
            client = next(research.ROOT.glob("*/userdata/log")).parent.parent
            evidence.capture(db, client, datetime.now().strftime("%Y%m%d"))
    except Exception:
        db.rollback()
        logging.exception("log capture")
        errors.append("运行日志")
    try:
        days = [
            d
            for d, v in load(db, "stock", "1162", "Snapshot").items()
            if v[0][2]["交易日"] == d
        ]
        with db:
            research.refresh(db, days)
            research.ingest(db, days)
        missing = [
            d
            for d in days[-10:]
            if not db.execute("select 1 from scores where day=?", (d,)).fetchone()
        ]
        if missing:
            if __package__:
                from .replay import replay
            else:
                from replay import replay
            replay(db, missing)
    except Exception:
        logging.exception("research")
        errors.append("行业、指数或因子")
    with db:
        for market, account in db.execute(
            "select distinct market,account from records where kind='Snapshot'"
        ).fetchall():
            calculate(db, market, account)
    report(db, errors=errors)
    retention.publish(db, HOME, load)
    if db.execute("pragma quick_check").fetchone()[0] != "ok":
        raise RuntimeError("SQLite integrity check failed")
    backups = HOME / "backup"
    backups.mkdir(exist_ok=True)
    tmp = backups / "copy.tmp"
    copy = sqlite3.connect(tmp)
    db.backup(copy)
    copy.close()
    tmp.replace(backups / datetime.now().strftime("%A.sqlite3"))
    logging.info(
        "records %s errors %s",
        db.execute("select market,kind,count(*) from records group by 1,2").fetchall(),
        errors,
    )
    db.close()
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(retention.tracked(HOME, "archive", main))
