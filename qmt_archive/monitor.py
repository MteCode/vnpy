"""Read-only localhost console for the NEW A-share strategy."""

import ast
import hashlib
import json
import logging
import re
import sqlite3
import time
import zlib
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from threading import Lock

from flask import Flask, abort, jsonify, request, send_from_directory
from waitress import serve

from . import archive as a, decisions, evidence, positions, research

PORT = 8765
WEB = Path(__file__).parent / "web"
DB = a.HOME / "history.sqlite3"
CLIENT = next(
    research.ROOT.glob("*/userdata/log"),
    research.ROOT / "国金QMT交易端模拟/userdata/log",
)
ACCOUNT = "1162"
app = Flask(__name__, static_folder=None)
app.json.ensure_ascii = False
app.json.sort_keys = False
lock = Lock()


def readonly():
    con = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True, timeout=5)
    con.execute("pragma query_only=on")
    con.execute("begin")
    return con


def clean(s):
    s = re.sub(r"(?i)(password|passwd|密码|secret|token)\s*[=:： ]\s*\S+", r"\1=***", s)
    s = re.sub(r"(?i)(?:[a-z]:[\\/]|\\\\)\S+", "[本地路径]", s)
    s = re.sub(
        r"(?<![\d.])\d{8,}(?![\d.])",
        lambda m: m[0] if re.fullmatch(r"20\d{2}[01]\d[0-3]\d", m[0]) else "****",
        s,
    )
    return s.strip()[:340]


def log_rows(raw):
    lines = []
    stamp = ""
    for line in raw.splitlines():
        if re.match(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", line):
            stamp = line[:19]
        if not stamp or "[ashare20w]" not in line:
            continue
        for piece in line.split("[ashare20w]")[1:]:
            msg = clean(piece.split("MF2|")[0].split("DA1|")[0])
            if msg and [stamp, msg] not in lines[-3:]:
                lines.append([stamp, msg])
    return lines[::-1]


def heartbeat(rows, now):
    pulse = {"state": "未知", "time": None}
    for ts, msg in rows:
        if not msg.startswith("HEARTBEAT"):
            continue
        fields = dict(
            re.findall(r"(account|stopped|nav_day|unsaved|phase|ranks)=(\w+)", msg)
        )
        if not {"account", "stopped", "phase", "ranks"} <= fields.keys():
            continue
        age = (now - datetime.fromisoformat(ts)).total_seconds()
        state = "心跳正常"
        if age > 900 or age < -5:
            state = "心跳超时"
        elif fields["stopped"] != "0":
            state = "策略已暂停"
        elif fields["account"] != "OK":
            state = "账户待核"
        pulse = {**fields, "time": ts, "state": state}
        break
    pulse["next"] = next(
        (m[1] for _, msg in rows if (m := re.search(r"下次调仓\s*(20\d{6})", msg))),
        None,
    )
    return pulse


@lru_cache(maxsize=3)
def read_client(path, mtime):
    return path.read_text(encoding="utf8", errors="ignore")


def raw_log(db, day):
    path = CLIENT / f"XtClient_FormulaOutput_{day}.log"
    try:
        return read_client(path, path.stat().st_mtime_ns)
    except OSError:
        row = db.execute(
            "select compressed from observations join evidence using(hash) where day=? and name=? order by stamp desc limit 1",
            (day, path.name),
        ).fetchone()
        return zlib.decompress(row[0]).decode("utf8", "ignore") if row else ""


def current_pair(root, now):
    """Probe recent file names directly, never walk the QMT snapshot directory."""
    today = now.strftime("%Y%m%d")
    for lag in range(90):
        tm = (now - timedelta(seconds=lag)).strftime("%H%M%S")
        paths = [
            root / f"{kind}-{today}_{tm}.csv" for kind in ("Account", "PositionStatics")
        ]
        if not paths[0].is_file() or not paths[1].is_file():
            continue
        try:

            def rows(path):
                raw = path.read_bytes()
                if not raw.endswith(b"\n"):
                    raise ValueError("incomplete CSV")
                return [
                    r
                    for r in a.parse(raw)
                    if hashlib.sha256(r["资金账号"].encode()).hexdigest()[:16]
                    == evidence.ACCOUNT_HASH
                ]

            accounts, held = map(rows, paths)
            if (
                len(accounts) != 1
                or accounts[0]["交易日"] != today
                or float(accounts[0]["总资产"]) <= 0
            ):
                continue
            snap = {k: accounts[0][k] for k in "总市值 今日盈亏 手续费 交易日".split()}
            if abs(sum(float(r["市值"]) for r in held) - float(snap["总市值"])) > 0.02:
                continue
            snap["positions"] = {
                r["证券代码"]: {
                    k: r[k]
                    for k in "证券名称 当前拥股 市值 最新价 当日盈亏 成本价 持仓成本 盈亏 盈亏比例".split()
                    if k in r
                }
                for r in held
            }
            return today + tm, snap
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def overlay(db, mem, pair):
    # All modifications, including CSV reconciliation, stay in a private in-memory DB.
    for name in ("records", "daily", "sector", "attribution", "trade_events"):
        mem.execute(
            db.execute(
                "select sql from sqlite_master where type='table' and name=?", (name,)
            ).fetchone()[0]
        )
    mem.executemany(
        "insert into records values(?,?,?,?,?,?,?)",
        db.execute(
            "select * from records where market='stock' and account=?", (ACCOUNT,)
        ),
    )
    mem.executemany(
        "insert into sector values(?,?,?,?)", db.execute("select * from sector")
    )
    problems = evidence.fixed(mem, a.STOCK, a.parse, a.save)
    if pair:
        ts, snap = pair
        a.save(mem, "stock", ACCOUNT, "Snapshot", ts[:8], "", ts, snap)
    a.calculate(mem, "stock", ACCOUNT)
    return problems


def trades(orders, fills, snaps, days, ev):
    previous = dict(zip(days[1:], days[:-1], strict=True))
    tickets = []
    executions = []
    for day in sorted(set(orders) | set(fills), reverse=True):
        old = snaps[previous[day]][0][2]["positions"] if day in previous else {}
        new = snaps[day][0][2]["positions"] if day in days else {}
        reasons = {}
        for _, _, o in orders.get(day, []):
            match = (
                decisions.match(o, ev[day])
                if o.get("投资备注") == "ashare20w"
                else None
            )
            reason = match[4] if match else "未匹配"
            reasons[o["证券代码"], o["合同编号"]] = reason
            tickets.append(
                {"日期": day, **o, "原因": reason, "依据": match[-1] if match else "—"}
            )
        for _, _, f in fills.get(day, []):
            code = f["证券代码"]
            group = [r for _, _, r in fills[day] if r["证券代码"] == code]
            label, pnl = (
                decisions.outcome(f, old.get(code, {}), new.get(code, {}), group)
                if day in previous
                else ("待核", None)
            )
            executions.append(
                {
                    "日期": day,
                    **f,
                    "原因": reasons.get((code, f["合同编号"]), "未匹配"),
                    "盈亏": pnl,
                    "口径": label,
                }
            )
    for item in tickets + executions:
        for key in ("报单来源", "来源"):
            item.pop(key, None)
        for key in ("投资备注", "废单原因"):
            if key in item:
                item[key] = clean(item[key])
    return tickets, executions


def parameters():
    path = (
        WEB.parents[1]
        / "examples/alpha_research/ashare_multi_factor/qmt_builtin/new_stock_20w_paste.py"
    )
    if not path.exists():
        return {}
    wanted = "MAX_CAPITAL TOP_K N_DROP REBALANCE_ANCHOR REBALANCE_DAYS BUFFER_RATIO STOP_LOSS TAKE_PROFIT DD_LIMIT DD_COOLDOWN_DAYS CASH_RATIO MAX_WEIGHT MIN_ORDER_VALUE SIGNAL_TIME CHECK_TIME CATCHUP_DEADLINE UPDATE_TIME POOL_KEEP POOL_MIN_AMOUNT POOL_FACTORS WEIGHTS_YEAR WEIGHTS".split()
    values = {}
    for n in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if (
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in wanted
        ):
            try:
                values[n.targets[0].id] = ast.literal_eval(n.value)
            except (SyntaxError, ValueError):
                pass
    return values


def task_state():
    history = a.HOME / "history/tasks"
    result = []
    for path in sorted(history.glob("*/*_*.log"), reverse=True):
        if path.name.startswith("legacy_"):
            continue
        lines = path.read_text(encoding="utf8", errors="replace").splitlines()
        if not lines:
            continue
        state = (
            "成功"
            if "exit=0" in lines[-1]
            else "异常"
            if any("FAILED " in line or "exit=" in line for line in lines)
            else "未见结束"
        )
        result.append(
            [
                lines[0][:19],
                "完整归档" if path.name.endswith("_archive.log") else "盘中采集",
                state,
            ]
        )
        if len(result) >= 160:
            break
    return result


@lru_cache(maxsize=1)
def parsed_scores(day, path, mtime):
    # Reuse the archive's checksummed-frame validator before displaying live ranks.
    with closing(sqlite3.connect(":memory:")) as temp:
        research.schema(temp)
        research.import_log(temp, read_client(path, mtime))
        return list(
            temp.execute("select * from scores where day=? and source='QMT'", (day,))
        )


def score_connection(db, day):
    if (
        day != datetime.now().strftime("%Y%m%d")
        or db.execute(
            "select 1 from scores where day=? and source='QMT' limit 1", (day,)
        ).fetchone()
    ):
        return None
    path = CLIENT / f"XtClient_FormulaOutput_{day}.log"
    try:
        scores = parsed_scores(day, path, path.stat().st_mtime_ns)
    except OSError:
        return None
    if not scores:
        return None
    live = sqlite3.connect(":memory:")
    research.schema(live)
    live.executemany("insert into scores values(?,?,?,?,?,?,?,?)", scores)
    live.executemany(
        "insert into sector values(?,?,?,?)", db.execute("select * from sector")
    )
    return live


def breakdown(db, attrs, first, live=None):
    result = defaultdict(lambda: [0, 0])
    for day, code, pnl in attrs:
        if day == first:
            continue
        reader = live if live and day == datetime.now().strftime("%Y%m%d") else db
        row = reader.execute(
            "select rank,source,factors from scores where day=? and code=?", (day, code)
        ).fetchone()
        rank, src, raw = row or (None, "无", "{}")
        factors = json.loads(raw)
        for label, key, sign in (
            ("非流动性", "amihud_20", 1),
            ("低成交额", "amount_20", -1),
            ("综合排名", None, 1),
        ):
            if code == positions.ADJUST:
                group = "核对差额"
            elif key is None:
                group = "未评分" if not rank else "前15" if rank <= 15 else "15名外"
            elif factors.get(key) is None:
                group = "未评分"
            else:
                group = "前10%" if 0.5 + sign * factors[key] >= 0.9 else "其余90%"
            item = result[label, src, group]
            item[0] += 1
            item[1] += pnl
    return [[*k, *v] for k, v in sorted(result.items())]


def overview(db, mem, now):
    scores = score_connection(db, now.strftime("%Y%m%d"))
    try:
        return build_view(db, mem, now, scores)
    finally:
        if scores:
            scores.close()


def build_view(db, mem, now, scores):
    pair = current_pair(a.STOCK, now)
    problems = overlay(db, mem, pair)
    today = now.strftime("%Y%m%d")
    snaps, orders, fills = [
        a.load(mem, "stock", ACCOUNT, k) for k in ("Snapshot", "Order", "Deal")
    ]
    rows = list(
        mem.execute(
            "select day,stamp,equity,pnl,ret,nav,drawdown,changes,note from daily order by day"
        )
    )
    if not rows:
        raise ValueError("No valid snapshots")
    days = [r[0] for r in rows]
    last = days[-1]
    attrs = list(mem.execute("select day,code,pnl from attribution order by day,code"))
    held, sold, series = positions.ledger(rows, snaps, fills, attrs)
    sectors = dict(mem.execute("select code,industry from sector"))
    reader = scores if scores and last == today else db
    ranks = dict(reader.execute("select code,rank from scores where day=?", (last,)))
    for h in held:
        k = h["代码"][:6]
        h["行业"] = sectors.get(k) or "未知"
        h["排名"] = ranks.get(k)
    sources = list(
        db.execute(
            "select day,signal,source,count(*) from scores group by day,signal,source order by day desc"
        )
    )
    if scores:
        sources = list(
            scores.execute(
                "select day,signal,source,count(*) from scores group by day,signal,source"
            )
        ) + [s for s in sources if s[0] != today]
    logdays = {
        d
        for (d,) in db.execute(
            "select distinct day from observations where name like 'XtClient_FormulaOutput_%'"
        )
    }
    logdays.update(
        p.stem[-8:]
        for p in CLIENT.glob("XtClient_FormulaOutput_????????.log")
        if p.stem[-8:].isdigit()
    )
    ev = defaultdict(list)
    for e in db.execute("select * from decisions order by day desc,stamp desc"):
        ev[e[0]].append(e)
    raw = raw_log(db, today)
    for e in decisions.events(today, raw):
        if e not in ev[today]:
            ev[today].append(e)
    logs = log_rows(raw)
    if not logs and logdays:
        logs = log_rows(raw_log(db, max(logdays)))
    tickets, executions = trades(orders, fills, snaps, days, ev)
    pulse = heartbeat(logs, now)
    opening = positions.opening_gain(snaps[days[0]][0][2])
    bench = {
        code: dict(db.execute("select day,close from benchmark where code=?", (code,)))
        for code in research.INDEX
    }
    alert_path = a.HOME / "alerts.txt"
    alerts = (
        alert_path.read_text(encoding="utf8").splitlines()
        if alert_path.exists()
        else []
    )
    return dict(
        now=now.isoformat(timespec="seconds"),
        today=today,
        capital=a.CAPITAL,
        opening=opening,
        rows=rows,
        bench=bench,
        held=held,
        sold=sold,
        series=series,
        attrs=attrs,
        breakdown=breakdown(db, attrs, days[0], scores),
        fees=[
            [
                day,
                snaps[day][0][2]["手续费"],
                sum(float(r.get("手续费") or 0) for _, _, r in fills.get(day, [])),
                len(fills.get(day, [])),
            ]
            for day in reversed(days)
            if fills.get(day) or float(snaps[day][0][2]["手续费"])
        ],
        orders=tickets,
        fills=executions,
        events=[e for day in sorted(ev, reverse=True) for e in ev[day]],
        status=pulse,
        logdays=sorted(logdays, reverse=True),
        logs=logs[:10],
        sources=sources,
        tasks=task_state(),
        alerts=alerts,
        issues=problems,
        params=parameters(),
        live=bool(pair and pair[0] == rows[-1][1]),
        archived=db.execute("select max(stamp) from daily").fetchone()[0],
        fee=snaps[last][0][2]["手续费"],
    )


cache = {}


@app.before_request
def local_only():
    if (
        request.host not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
        or request.remote_addr != "127.0.0.1"
    ):
        abort(403)
    if request.headers.get(
        "Sec-Fetch-Site"
    ) == "cross-site" and request.path.startswith("/api/"):
        abort(403)


@app.after_request
def headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
    )
    return response


@app.get("/")
def home():
    return send_from_directory(WEB, "index.html")


@app.get("/<file>")
def assets(file):
    if file not in ("style.css", "app.js", "mark.svg"):
        abort(404)
    return send_from_directory(WEB, file)


@app.get("/api/overview")
def data():
    with lock:
        if time.monotonic() >= cache.get("until", 0):
            with closing(readonly()) as db, closing(sqlite3.connect(":memory:")) as mem:
                cache["data"] = overview(db, mem, datetime.now())
                cache["until"] = time.monotonic() + 4
        return jsonify(cache["data"])


@app.get("/api/<kind>/<day>")
def dated(kind, day):
    if not re.fullmatch("[0-9]{8}", day):
        abort(404)
    with closing(readonly()) as db:
        if kind == "logs":
            return jsonify(log_rows(raw_log(db, day)))
        if kind == "scores":
            live = score_connection(db, day)
            try:
                return score_page(live or db, day)
            finally:
                if live:
                    live.close()
    abort(404)


def score_page(db, day):
    query = request.args.get("q", "").strip()[:32]
    page = max(1, min(10000, request.args.get("page", 1, type=int)))
    sql = """ from scores s left join sector t on t.code=s.code
     where s.day=? and (instr(s.code,?) or instr(t.name,?) or instr(t.industry,?))"""
    args = (day, query, query, query)
    n = db.execute("select count(*)" + sql, args).fetchone()[0]
    result = db.execute(
        "select s.rank,s.code,t.name,t.industry,s.score,s.base,s.factors"
        + sql
        + " order by s.rank limit 50 offset ?",
        (*args, (page - 1) * 50),
    )
    return jsonify(total=n, items=[[*r[:-1], json.loads(r[-1])] for r in result])


def main():
    logging.basicConfig(
        filename=a.HOME / "monitor.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        encoding="utf8",
    )
    logging.info("Starting NEW monitor on 127.0.0.1:%d", PORT)
    serve(app, host="127.0.0.1", port=PORT, threads=4, expose_tracebacks=False)


if __name__ == "__main__":
    main()
