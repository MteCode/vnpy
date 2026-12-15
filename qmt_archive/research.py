"""NEW 股票归档附表。外部只请求公开行情、全市场行业表，不传账户或持仓。"""

import json
import logging
import math
import zlib
import csv
import re
import struct
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

ROOT = Path("D:/NEW-QMT")
INDEX = {"000300.SH": "沪深300", "000852.SH": "中证1000"}
CN = timezone(timedelta(hours=8))


def schema(db):
    db.executescript("""
    create table if not exists benchmark(code text, day text, close real, source text,
        primary key(code,day));
    create table if not exists sector(code text primary key, name text, industry text, asof text);
    create table if not exists scores(day text,signal text,code text,rank integer,
        score real, base real, factors text, source text, primary key(day,code)) without rowid;
    create table if not exists attribution(day text, code text, pnl real, weight real, industry text,
        primary key(day,code));
    """)


def daily_prices(path, start):
    if not path.is_file():
        return {}
    data = path.read_bytes()[8:]
    result = {}
    for t, p in struct.iter_unpack("<I12xi44x", data[: len(data) // 64 * 64]):
        if p > 0 and t >= start:
            result[datetime.fromtimestamp(t, CN).strftime("%Y%m%d")] = p / 1000
    return result


def close_positions(day, holdings, root=ROOT):
    directory = next(root.glob("*/datadir"), None)
    if not directory or not holdings:
        return None
    values = {}
    for code, qty in holdings.items():
        if not re.fullmatch("(60|00|30)[0-9]{4}", code):
            return None
        path = (
            directory
            / ("SH" if code.startswith("6") else "SZ")
            / "86400"
            / (code + ".DAT")
        )
        close = daily_prices(path, 0).get(day)
        if not close:
            return None
        values[code] = round(qty * close, 2)
    return values


def export_scores(db, home):
    folder = home / "scores"
    folder.mkdir(exist_ok=True)
    for day, source in db.execute("select distinct day,source from scores"):
        if not re.fullmatch(r"[0-9]{8}", day):
            continue
        path = folder / (day + ".csv")
        if (
            path.exists()
            and day != db.execute("select max(day) from scores").fetchone()[0]
        ):
            with path.open(encoding="utf-8-sig") as f:
                if next(csv.reader(f), [None])[0] == source:
                    continue
        rows = db.execute(
            "select signal,code,rank,base,score,factors from scores where day=? order by rank",
            (day,),
        ).fetchall()
        keys = sorted({k for r in rows for k in json.loads(r[-1])})
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    source,
                    "交易日",
                    "信号日",
                    "证券代码",
                    "排名",
                    "一阶段",
                    "最终得分",
                    *keys,
                ]
            )
            for signal, c, i, base, score, factors in rows:
                f = json.loads(factors)
                writer.writerow(
                    [
                        source,
                        day,
                        signal,
                        c + (".SH" if c.startswith("6") else ".SZ"),
                        i,
                        base,
                        score,
                        *[f.get(k, "") for k in keys],
                    ]
                )
        tmp.replace(path)


def refresh(db, days, root=ROOT):
    if not days:
        return
    start = datetime.strptime(days[0], "%Y%m%d").replace(tzinfo=CN).timestamp()
    directory = next(root.glob("*/datadir"), None)
    now = datetime.now(CN)
    today = now.strftime("%Y%m%d")
    closed = [d for d in days if d < today or (d == today and now.hour >= 15)]
    if not closed:
        return
    api = None

    def client():
        nonlocal api
        if api is None:
            import tushare as ts
            from tushare.util.upass import get_token

            token = get_token()
            if not token:
                raise ValueError("no token")
            api = ts.pro_api(token=token, timeout=10)
            api._DataApi__http_url = "https://api.waditu.com/dataapi"
        return api

    for code in INDEX:
        if directory:
            local = daily_prices(
                directory / "SH" / "86400" / (code[:6] + ".DAT"), start
            )
            db.executemany(
                "insert or ignore into benchmark values(?,?,?,'NEW')",
                [(code, d, p) for d, p in local.items() if d <= closed[-1]],
            )
        have = {
            d for (d,) in db.execute("select day from benchmark where code=?", (code,))
        }
        missing = sorted(set(closed) - have)
        if missing:
            try:
                data = client().index_daily(
                    ts_code=code, start_date=missing[0], end_date=closed[-1]
                )
                db.executemany(
                    "insert or replace into benchmark values(?,?,?,'Tushare')",
                    [
                        (code, r.trade_date, float(r.close))
                        for r in data.itertuples()
                        if r.ts_code == code
                        and r.close > 0
                        and r.trade_date <= closed[-1]
                    ],
                )
            except Exception as exc:
                logging.warning("index %s unavailable %s", code, type(exc).__name__)
    if not db.execute("select 1 from sector where asof=? limit 1", (today,)).fetchone():
        try:
            data = client().stock_basic(fields="ts_code,symbol,name,industry")
            db.executemany(
                "insert or replace into sector values(?,?,?,?)",
                [
                    (r.symbol, r.name, r.industry or "未知", today)
                    for r in data.fillna("").itertuples()
                ],
            )
        except Exception as exc:
            logging.warning("sector unavailable %s", type(exc).__name__)


def store_scores(db, day, signal, rows, source):
    if signal >= day or not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError("invalid score batch")
    if (
        source != "QMT"
        and db.execute(
            "select 1 from scores where day=? and source='QMT'", (day,)
        ).fetchone()
    ):
        return
    db.execute("delete from scores where day=?", (day,))
    db.executemany(
        "insert into scores values(?,?,?,?,?,?,?,?)",
        [
            (
                day,
                signal,
                c,
                i,
                score,
                base,
                json.dumps(f, separators=(",", ":"), allow_nan=False),
                source,
            )
            for i, (c, score, base, f) in enumerate(rows, 1)
        ],
    )


def _undouble(text, extra):
    """只尝试删除完全相同的相邻重复段，返回所有不同的还原结果。"""
    if not 1 <= extra <= min(512, len(text) // 2):
        return set()
    return {
        text[:i] + text[i + extra :]
        for i in range(len(text) - extra * 2 + 1)
        if text[i : i + extra] == text[i + extra : i + 2 * extra]
    }


def _verified_frame(frame):
    data, tag = frame.rsplit("#", 1)
    size, checksum = tag.split(":")
    if not size.isdigit() or not re.fullmatch("[0-9a-f]{8}", checksum):
        raise ValueError("bad checksum field")
    extra = len(data) - int(size)
    options = {data} if not extra else _undouble(data, extra)
    matched = [
        s for s in options if zlib.adler32(s.encode("ascii")) == int(checksum, 16)
    ]
    if len(matched) != 1:
        raise ValueError("unverified MF2 frame")
    return matched[0]


def _columns(text, legacy):
    def valid(s):
        names = s.split(",")
        return names == sorted(set(names)) and all(
            re.fullmatch("[a-z0-9_]+", n) for n in names
        )

    if valid(text):
        return text.split(",")
    # MF1 没有校验码。只恢复长段逐字重复且恢复后列名唯一、有序的旧表头。
    if not legacy or len(text) > 2048:
        raise ValueError("bad columns")
    options = {
        s
        for n in range(12, min(128, len(text) // 2) + 1)
        for s in _undouble(text, n)
        if valid(s)
    }
    if len(options) != 1:
        raise ValueError("ambiguous MF1 header")
    return options.pop().split(",")


def _decode_row(fields, names, legacy):
    i, c, score, base, packed = fields
    if not i.isdigit() or not re.fullmatch(r"\d{6}", c):
        raise ValueError("invalid score key")
    extra = len(packed) - 4 * len(names)
    if legacy and extra >= 12:
        options = _undouble(packed, extra)
        if len(options) == 1:
            packed = options.pop()
    if len(packed) != 4 * len(names) or not re.fullmatch("[0-9a-f]+", packed):
        raise ValueError("bad factor length")
    factors = {}
    for j, k in enumerate(names):
        value = int(packed[4 * j : 4 * j + 4], 16)
        if value == 65535:
            continue
        if value > 10000:
            raise ValueError("factor out of range")
        factors[k] = (value - 5000) / 10000
    score, base = float(score), float(base)
    if not math.isfinite(score) or not math.isfinite(base):
        raise ValueError("invalid score")
    return int(i), (c, score, base, factors)


def import_log(db, text):
    """完整批次才写入。坏帧或冲突重复行使当前批次失效，下一批可独立重试。"""
    version = None
    batch = {}
    for m in re.finditer(r"MF([12])\|([0-9A-Za-z._,|:+#\-]+)!", text):
        try:
            legacy = m[1] == "1"
            payload = m[2] if legacy else _verified_frame(m[2])
            fields = payload.split("|")
            if fields[0] == "BEGIN":
                _, day, signal, count, header = fields
                if (
                    not all(re.fullmatch(r"\d{8}", d) for d in [day, signal])
                    or signal >= day
                ):
                    raise ValueError("bad score dates")
                names = _columns(header, legacy)
                count = int(count)
                batch = {}
                version = m[1]
            elif m[1] != version:
                continue
            elif fields[0] == "END":
                if batch and fields[1:] == [day, signal] and len(batch) == count:
                    ordered = [batch[k] for k in range(1, count + 1)]
                    if any(
                        a[1] < b[1] for a, b in zip(ordered, ordered[1:], strict=False)
                    ):
                        raise ValueError("unordered scores")
                    store_scores(db, day, signal, ordered, "QMT")
                version = None
                batch = {}
            else:
                i, row = _decode_row(fields, names, legacy)
                if not 1 <= i <= count or (i in batch and batch[i] != row):
                    raise ValueError("inconsistent rank")
                batch[i] = row
        except (ValueError, KeyError):
            version = None
            batch = {}


def ingest(db, days, root=ROOT):
    for directory in root.glob("*/userdata/log"):
        for day in days:
            path = directory / f"XtClient_FormulaOutput_{day}.log"
            if (
                path.exists()
                and not db.execute(
                    "select 1 from scores where day=? and source='QMT'", (day,)
                ).fetchone()
            ):
                import_log(db, path.read_text(encoding="utf8", errors="ignore"))


def attribute(db, day, old, new, trades, pnl):
    industry = dict(db.execute("select code,industry from sector"))
    net = defaultdict(float)
    for _, _, t in trades:
        sign = -1 if t["操作"] == "买入" else 1
        net[t["证券代码"]] += sign * float(t["成交金额"]) - float(t.get("手续费", 0))
    values = {
        c: round(new.get(c, 0) - old.get(c, 0) + net[c], 2)
        for c in old.keys() | new.keys() | net.keys()
    }
    diff = round(pnl - sum(values.values()), 2)
    if diff:
        values["费用及核对差额"] = diff
    total = sum(new.values())
    db.execute("delete from attribution where day=?", (day,))
    db.executemany(
        "insert into attribution values(?,?,?,?,?)",
        [
            (day, c, v, new.get(c, 0) / total if total else 0, industry.get(c, "未知"))
            for c, v in values.items()
        ],
    )


def table(headers, rows):
    return (
        "<table><tr>"
        + "".join("<th>" + escape(k) + "</th>" for k in headers.split())
        + "</tr>"
        + "".join(
            "<tr>" + "".join("<td>" + escape(str(v)) + "</td>" for v in r) + "</tr>"
            for r in rows
        )
        + "</table>"
    )


def panels(db, rows):
    days = [r[0] for r in rows]
    prices = {
        k: dict(db.execute("select day,close from benchmark where code=?", (k,)))
        for k in INDEX
    }
    html = "<section id='index'><h2>同期表现</h2>以首日收盘归一，超额为累计收益率之差。缺少同日收盘价时留空。"
    chart = []
    data = []
    for d, _, _, _, _ret, nav, *_ in rows:
        row = [d, f"{nav - 1:+.2%}"]
        point = [nav]
        for p in prices.values():
            if d in p and days[0] in p:
                v = p[d] / p[days[0]]
                row.extend([f"{v - 1:+.2%}", f"{(nav - v) * 100:+.2f} pp"])
                point.append(v)
            else:
                row.extend(["—", "—"])
                point.append(None)
        chart.append(point)
        data.append(row)
    values = [v for pt in chart for v in pt if v is not None]
    lo, hi = min(values), max(values)
    colors = ["#00837a", "#476ac7", "#cf842c"]
    html += (
        "<p>"
        + "　".join(
            f'<b style="color:{color}">{name}</b>'
            for color, name in zip(colors, ["组合", *INDEX.values()], strict=False)
        )
        + "</p>"
    )
    html += '<svg viewBox="0 0 900 165">'
    for i, color in enumerate(colors):
        path = ""
        cmd = "M"
        for j, pt in enumerate(chart):
            if pt[i] is None:
                cmd = "M"
                continue
            x = 70 + 815 * j / max(1, len(days) - 1)
            y = 140 - 120 * (pt[i] - lo) / max(hi - lo, 0.00001)
            path += f"{cmd}{x:.1f},{y:.1f}"
            cmd = "L"
        html += f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5"/>'
    html += (
        f'<text x="0" y="23">{hi:.4f}</text><text x="0" y="145">{lo:.4f}</text></svg>'
    )
    html += table("日期 组合 沪深300 超额 中证1000 超额", reversed(data)) + "</section>"
    names = dict(db.execute("select code,name from sector"))
    grouped = defaultdict(list)
    for r in rows:
        if r[-1].startswith("盘中"):
            continue
        d = r[0]
        for period in [
            d[:4] + "-" + d[4:6],
            d[:4] + " Q" + str((int(d[4:6]) - 1) // 3 + 1),
        ]:
            grouped[period].append(r)
    html += "<section><h2>月度和季度归因</h2>按期内市值变化及成交现金流拆分，扣除费用。贡献为个股盈亏除以期初权益，仅覆盖已归档区间，不含盘中快照。"
    for period, series in sorted(grouped.items(), reverse=True):
        start, end = series[0][0], series[-1][0]
        capital = series[0][2] - series[0][3]
        pnl = round(sum(r[3] for r in series), 2)
        items = db.execute(
            "select code,sum(pnl) as p from attribution where day between ? and ? group by code order by p desc",
            (start, end),
        ).fetchall()
        html += f"<details open><summary>{period}　{start} — {end}　<b>{pnl:+,.2f} 元　{pnl / capital:+.2%}</b>　核对差额 {pnl - sum(x[1] for x in items):.2f} 元</summary>"
        html += (
            table(
                "代码 名称 盈亏(元) 贡献(百分点)",
                [
                    (c, names.get(c, ""), f"{v:+,.2f}", f"{v / capital * 100:+.4f}")
                    for c, v in items
                ],
            )
            + "</details>"
        )
    html += "</section><section><h2>持仓排名、行业集中度与因子暴露</h2>按当日股票市值加权。行业采用归档时的行业表。因子值为全市场分位减 0.5，未覆盖的持仓不参与加权。回放使用当前股票名单和本地日线，仅用于分析。"
    for d in reversed(days):
        info = db.execute(
            "select source,signal,count(*) from scores where day=? group by source,signal",
            (d,),
        ).fetchone()
        held = db.execute(
            """select a.code,weight,industry,rank,score,factors from attribution a
            left join scores s using(day,code) where a.day=? and weight>0 order by weight desc""",
            (d,),
        ).fetchall()
        if not held:
            continue
        sectors = defaultdict(float)
        exposure = defaultdict(float)
        coverage = defaultdict(float)
        for _c, w, ind, _rank, _score, f in held:
            sectors[ind] += w
            for k, v in json.loads(f or "{}").items():
                exposure[k] += v * w
                coverage[k] += w
        top = max(sectors, key=sectors.get)
        src = f"{info[0]} · 信号 {info[1]} · {info[2]} 只" if info else "缺少评分"
        html += f"<details {'open' if d == days[-1] else ''}><summary>{d}　{escape(src)}　第一行业 {escape(top)} {sectors[top]:.1%}　行业 HHI {sum(w * w for w in sectors.values()):.3f}</summary>"
        if info:
            html += f'<a href="scores/{d}.csv">全部股票评分 CSV</a>'
        html += table(
            "行业 市值占比",
            [(k, f"{v:.2%}") for k, v in sorted(sectors.items(), key=lambda t: -t[1])],
        )
        html += table(
            "持仓 名称 行业 权重 排名 得分",
            [
                (
                    c,
                    names.get(c, ""),
                    ind,
                    f"{w:.2%}",
                    rank or "—",
                    f"{s:.5f}" if rank else "—",
                )
                for c, w, ind, rank, s, _ in held
            ],
        )
        html += table(
            "因子 暴露 覆盖权重",
            [
                (k, f"{exposure[k] / coverage[k]:+.4f}", f"{coverage[k]:.2%}")
                for k in sorted(exposure, key=lambda k: -abs(exposure[k] / coverage[k]))
            ],
        )
        html += "</details>"
    return html + "</section>"
