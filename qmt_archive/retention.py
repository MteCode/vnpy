"""Local, versioned NEW reports and run evidence. No access to trading APIs."""

import csv
import hashlib
import logging
import os
import re
import subprocess
import zipfile
import zlib
from collections import defaultdict
from datetime import datetime
from html import escape
from pathlib import Path
from uuid import uuid4


def run_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex[:12]


def tracked(home, task, main):
    """One file per invocation, including failures, alongside the existing log."""
    stamp = run_id()
    path = home / "history" / "tasks" / stamp[:8] / (stamp + "_" + task + ".log")
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger()
    level = logger.level
    logger.setLevel(logging.INFO)
    handlers = []
    try:
        for p, mode in ((path, "x"), (home / "archive.log", "a")):
            handler = logging.FileHandler(p, mode=mode, encoding="utf8")
            handler.setFormatter(fmt)
            logger.addHandler(handler)
            handlers.append(handler)
        logging.info("START %s %s", task, stamp)
        result = main()
        logging.info("END %s exit=%s", task, result)
        return result
    except Exception:
        logging.exception("FAILED %s", task)
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(level)


def task_bundle(root, stamp):
    """Retain actual scheduler definitions plus code used for this archive run."""
    folder = root / "tasks" / stamp[:8]
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        folder / (stamp + "_jobs.zip"), "x", compression=zipfile.ZIP_DEFLATED
    ) as out:
        here = Path(__file__).parent
        for name in (
            "archive.py",
            "collect.py",
            "decisions.py",
            "positions.py",
            "research.py",
            "evidence.py",
            "retention.py",
            "replay.py",
            "install.ps1",
        ):
            out.write(here / name, name)
        if os.name == "nt":
            for task in ("vnpy-NEW-Stock-Archive", "vnpy-NEW-Stock-Collect"):
                try:
                    result = subprocess.run(
                        ["schtasks.exe", "/Query", "/TN", task, "/XML"],
                        capture_output=True,
                        timeout=15,
                        check=True,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                    # Redirected schtasks output uses the OEM code page despite
                    # the UTF-16 declaration, and may double carriage returns.
                    raw = result.stdout
                    if raw.startswith(b"<?xml"):
                        raw = (
                            raw.decode("oem").replace("\r\r\n", "\r\n").encode("utf-16")
                        )
                    out.writestr(task + ".xml", raw)
                except (OSError, subprocess.SubprocessError):
                    logging.exception("Could not export task %s", task)


def unique_file(directory, name, data):
    """Publish immutable content once. Existing evidence is never rewritten."""
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / name
    if not target.exists():
        part = directory / (uuid4().hex + ".tmp")
        try:
            part.write_bytes(data)
            if os.name == "nt":
                part.rename(target)
            else:
                os.link(part, target)
        finally:
            part.unlink(missing_ok=True)
    elif target.read_bytes() != data:
        raise ValueError("Archive name collision: " + name)
    return target


def export_logs(db, root):
    for day, name, stamp, digest in db.execute(
        "select day,name,stamp,hash from observations"
    ):
        if not re.fullmatch(r"\d{8}", day) or not re.fullmatch(
            r"XtClient_Formula(?:Output)?_\d{8}\.log|衡序量化精选\.py", name
        ):
            continue
        folder = root / "strategy" / day
        # .txt prevents accidental execution of a preserved strategy.
        target = (
            stamp[8:]
            + "_"
            + digest[:12]
            + "_"
            + name
            + (".txt" if name.endswith(".py") else "")
        )
        if (folder / target).exists():
            continue
        compressed = db.execute(
            "select compressed from evidence where hash=?", (digest,)
        ).fetchone()[0]
        data = zlib.decompress(compressed)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Damaged evidence " + name)
        unique_file(folder, target, data)


def freeze(home, stamp):
    """Freeze the full report and its linked exports before they can change."""
    root = home / "history"
    folder = root / "overall" / stamp[:8] / stamp
    text = (home / "latest.html").read_text(encoding="utf8")
    text = text.replace('href="history/index.html"', 'href="../../../index.html"')
    for rel in set(
        re.findall(r'href="((?:scores/)?[a-zA-Z0-9_]+\.(?:csv|txt))"', text)
    ):
        raw = (home / rel).read_bytes()
        if rel.startswith("scores/"):
            # Multiple overall reports can share immutable copies of large score tables.
            key = hashlib.sha256(raw).hexdigest()[:16]
            dest = unique_file(root / "scores" / Path(rel).stem, key + ".csv", raw)
            text = text.replace(
                'href="' + rel + '"',
                'href="../../../' + dest.relative_to(root).as_posix() + '"',
            )
        else:
            unique_file(folder, rel, raw)
    return unique_file(folder, "report.html", text.encode("utf8"))


STYLE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{max-width:1160px;margin:auto;background:#eff4f6;color:#16354a;font:15px/1.7 "Microsoft YaHei",sans-serif;padding:20px}header,section{background:white;padding:20px;margin:14px 0;border-radius:12px;overflow:auto}header{background:#123649;color:white}h1,h2{margin:0 0 10px}h2{font-size:19px}a{color:#08695f;margin-right:14px}header a{color:#afefdf}table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:7px;text-align:right;border-bottom:1px solid #deeaeb}th{background:#ddecea}td:first-child,th:first-child{text-align:left}summary{cursor:pointer}strong{font-size:21px}</style>"""


def table(cols, rows):
    return (
        "<table><tr>"
        + "".join("<th>" + c + "</th>" for c in cols.split())
        + "</tr>"
        + "".join(
            "<tr>" + "".join("<td>" + escape(str(v)) + "</td>" for v in row) + "</tr>"
            for row in rows
        )
        + "</table>"
    )


def week(day):
    return datetime.strptime(day, "%Y%m%d").strftime("%G-W%V")


def render(title, batch, baseline):
    first, last = batch[0], batch[-1]
    valid = [r for r in batch if r["day"] != baseline]
    pnl = sum(r["pnl"] for r in valid)
    start = first["equity"] - first["pnl"]
    perf = (
        f"{pnl:+,.2f} 元　{pnl / start:+.2%}"
        if valid and start
        else "首日基准，缺前日快照"
    )
    peak = start
    dd = 0
    for r in valid:
        peak = max(peak, r["equity"])
        dd = min(dd, r["equity"] / peak - 1 if peak else 0)
    text = (
        STYLE
        + f"""<title>{title}</title><header><a href="../../index.html">历史目录</a>NEW · 衡序量化精选
    <h1>{title}</h1>{first["day"]} 至 {last["day"]} · {len(batch)} 个快照日 · 截至 {last["stamp"][8:10]}:{last["stamp"][10:12]} {escape(last["note"])}
    <p>区间盈亏与收益率　<strong>{perf}</strong>　区间最大回撤 {dd:.2%}</p></header>
    <section>收益按区间首笔收益前的策略权益计算，包含最新快照。仅统计有记录的日期。首个归档日 {baseline} 收盘为基准，期初浮盈另见整体报告。周一至周日为一周，月报按自然月累计，未结束的周期为阶段快照。</section>"""
    )
    text += (
        "<section><h2>每日表现与日志覆盖</h2>"
        + table(
            "日期 盈亏 收益率 策略权益 委托 成交 持仓 策略输出 评分来源 口径",
            [
                [
                    r["day"],
                    f"{r['pnl']:+,.2f}" if r["day"] != baseline else "基准",
                    f"{r['ret']:+.2%}" if r["day"] != baseline else "—",
                    f"{r['equity']:,.2f}",
                    r["orders"],
                    r["fills"],
                    len(r["held"]),
                    "有" if r["log"] else "缺失",
                    r["source"],
                    r["note"],
                ]
                for r in batch
            ],
        )
        + "</section>"
    )
    text += "<section><h2>策略决策与成交</h2>未采集到的记录无法从本表推断。"
    tickets = [v for r in batch for v in r["tickets"]]
    if tickets:
        text += table(
            "日期 代码 名称 方向 决策原因 委托状态 成交股数 成交金额 手续费 盈亏口径 盈亏",
            tickets,
        )
    else:
        text += "本期未记录策略委托。"
    text += (
        "</section><section><h2>期末快照持仓</h2>"
        + table("证券代码 名称 股数 市值 持仓成本 持仓盈亏", last["held"])
        + "</section>"
    )
    values = {}
    for r in valid:
        for code, value in r["attrs"]:
            values[code] = values.get(code, 0) + value
    if values:
        text += (
            "<section><h2>区间盈亏贡献</h2>"
            + table(
                "证券代码或调整项 贡献金额",
                [
                    (c, f"{v:+,.2f}")
                    for c, v in sorted(values.items(), key=lambda x: -x[1])
                ],
            )
            + "</section>"
        )
    return text + "</html>"


def period_reports(db, home, stamp, load):
    root = home / "history"
    snapshots, orders, deals = (
        load(db, "stock", "1162", kind) for kind in ("Snapshot", "Order", "Deal")
    )
    amounts = {
        (d, t["证券代码"], t.get("合同编号"), t.get("成交编号")): t["成交金额"]
        for d, group in deals.items()
        for _, _, t in group
    }
    tickets = defaultdict(list)
    with (home / "execution_audit.csv").open(encoding="utf-8-sig") as source:
        for t in csv.DictReader(source):
            d = t["交易日"]
            amount = amounts.get((d, t["代码"][:6], t["合同编号"], t["成交编号"]), "—")
            tickets[d].append(
                [
                    d,
                    t["代码"],
                    t["名称"],
                    t["方向"],
                    t["原因"],
                    t["委托状态"],
                    t["股数"],
                    amount,
                    t["手续费"],
                    t["口径"],
                    t["盈亏"],
                ]
            )
    sources = dict(db.execute("select distinct day,source from scores"))
    logged = {
        d
        for (d,) in db.execute(
            "select distinct day from observations where name like 'XtClient_FormulaOutput_%'"
        )
    }
    groups = defaultdict(list)
    days = []
    for d, ts, pnl, ret, equity, note in db.execute(
        "select day,stamp,pnl,ret,equity,note from daily where market='stock' and account='1162' order by day"
    ):
        days.append(d)
        held = [
            [
                code,
                *[
                    p.get(k, "—")
                    for k in ("证券名称", "当前拥股", "市值", "持仓成本", "盈亏")
                ],
            ]
            for code, p in snapshots[d][0][2]["positions"].items()
            if int(p["当前拥股"])
        ]
        row = dict(
            day=d,
            stamp=ts,
            pnl=pnl,
            ret=ret,
            equity=equity,
            note=note,
            orders=len(orders[d]),
            fills=len(deals[d]),
            held=held,
            log=d in logged,
            source=sources.get(d, "缺失"),
            tickets=tickets[d],
            attrs=list(
                db.execute(
                    "select code,pnl from attribution where day=? order by code", (d,)
                )
            ),
        )
        for key in (
            ("daily", d, "日报"),
            ("weekly", week(d), "周报"),
            ("monthly", d[:6], "月报"),
        ):
            groups[key].append(row)
    for (category, period, label), batch in groups.items():
        folder = root / category / period
        content = render(label + " · " + period, batch, days[0])
        digest = hashlib.sha256(content.encode()).hexdigest()[:16]
        if list(folder.glob("*_" + digest + ".html")):
            continue
        mark = "backfill" if batch[-1]["day"] < stamp[:8] else "snapshot"
        name = f"{stamp}_{mark}_{digest}.html"
        unique_file(folder, name, content.encode("utf8"))


def index(root):
    def link(p, title):
        return (
            '<a href="'
            + escape(p.relative_to(root).as_posix())
            + '">'
            + escape(title)
            + "</a>"
        )

    page = (
        STYLE
        + """<title>衡序量化精选 · 历史档案</title><header><h1>衡序量化精选 · 历史档案</h1>
    <a href="../latest.html#curve">最新整体报告</a><a href="../latest.html#decisions">最新交易审计</a><a href="../alerts.txt">归档告警</a>
    <a href="#daily">日报</a><a href="#weekly">周报</a><a href="#monthly">月报</a><a href="#overall">整体快照</a><a href="#strategy">策略日志</a><a href="#tasks">任务记录</a></header>
    <section>时间为本机生成或采集时间。补建报告根据当前归档重算，不代表当时已生成文件。周报、月报以最后一个可用快照日为截止日。同内容不重复生成。每次完整归档均保留整体报告和附件版本。</section>"""
    )
    for category, label in (
        ("daily", "日报"),
        ("weekly", "周报"),
        ("monthly", "月报"),
        ("overall", "整体快照"),
        ("strategy", "策略日志与磁盘代码"),
        ("tasks", "归档任务与配置"),
    ):
        page += f'<section id="{category}"><h2>{label}</h2>'
        base = root / category
        for folder in sorted(base.glob("*"), reverse=True):
            if not folder.is_dir():
                continue
            if category == "overall":
                files = sorted(folder.glob("*/report.html"), reverse=True)
            elif category in ("strategy", "tasks"):
                files = sorted(
                    (p for p in folder.iterdir() if p.is_file() and p.suffix != ".tmp"),
                    reverse=True,
                )
            else:
                files = sorted(folder.glob("*.html"), reverse=True)
            if not files:
                continue

            def entry(p, category=category):
                name = p.parent.name if category == "overall" else p.name
                if category not in ("strategy", "tasks"):
                    label = "补建" if "_backfill_" in name else "留存"
                    name = (
                        f"{label} {name[:8]} {name[9:11]}:{name[11:13]}:{name[13:15]}"
                    )
                return link(p, name)

            if category in ("strategy", "tasks"):
                page += (
                    f"<details><summary>{escape(folder.name)} · {len(files)} 个文件</summary>"
                    + "<br>".join(map(entry, files))
                    + "</details>"
                )
            else:
                page += f"<div>{escape(folder.name)}　{entry(files[0])}</div>"
                if len(files) > 1:
                    page += (
                        f"<details><summary>较早版本 {len(files) - 1} 份</summary>"
                        + "<br>".join(map(entry, files[1:]))
                        + "</details>"
                    )
        page += "</section>"
    tmp = root / "index.tmp"
    tmp.write_text(page + "</html>", encoding="utf8")
    tmp.replace(root / "index.html")


def publish(db, home, load):
    stamp = run_id()
    root = home / "history"
    export_logs(db, root)
    task_bundle(root, stamp)
    path = freeze(home, stamp)
    period_reports(db, home, stamp, load)
    index(root)
    logging.info("Saved report %s", path)
