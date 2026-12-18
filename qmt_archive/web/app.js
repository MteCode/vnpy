"use strict";
const $ = (s) => document.querySelector(s),
  view = $("#view"),
  dialog = $("dialog");
const esc = (x) =>
  String(x ?? "—")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
const pad = (x) => String(x).padStart(2, "0"),
  date = (x) =>
    x ? String(x).replace(/^(\d{4})(\d\d)(\d\d).*$/, "$1-$2-$3") : "—";
const at = (x) =>
  x
    ? date(x) +
      " " +
      x.slice(8, 10) +
      ":" +
      x.slice(10, 12) +
      ":" +
      x.slice(12, 14)
    : "—";
const fmt = (x, n = 2) =>
  x == null || x === "" || !Number.isFinite(+x)
    ? "—"
    : Number(x).toLocaleString("zh-CN", {
        minimumFractionDigits: n,
        maximumFractionDigits: n,
      });
const sign = (x, n = 2) => (x == null ? "—" : (+x > 0 ? "+" : "") + fmt(x, n));
const pc = (x) => (x == null ? "—" : sign(x * 100) + "%");
const tone = (x) =>
  parseFloat(x) > 0 ? "up" : parseFloat(x) < 0 ? "down" : "";
const color = (x, s = sign(x)) => `<span class="${tone(x)}">${esc(s)}</span>`;
const sum = (rows, key) => rows.reduce((a, b) => a + Number(b[key] || 0), 0);
const icons = {
  home: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  stocks: "M11 3a9 9 0 1 0 10 10H11z M15 2v7h7a9 9 0 0 0-7-7Z",
  trades: "M3 7h17l-4-4M21 17H4l4 4",
  ranks: "M4 20v-7h3v7zM11 20V4h3v16zM18 20V9h3v11z",
  stats: "M3 3v18h18M6 15l5-5 4 3 6-8M16 5h5v5",
  logs: "M4 3h16v18H4zM8 8h8M8 12h8M8 16h5",
  tasks: "M21 12a9 9 0 1 1-9-9 9 9 0 0 1 9 9M12 7v5l4 2",
  config:
    "M3 6h4m4 0h10M3 12h10m4 0h4M3 18h5m4 0h9M7 4h4v4H7zM13 10h4v4h-4zM8 16h4v4H8z",
  refresh: "M20 9a8.5 8.5 0 1 0 0 6 M20 3v6h-6",
};
const ico = (k, n = 18) =>
  `<svg class="ic" width="${n}" height="${n}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[k]}"/></svg>`;
const pages = {
  home: "组合总览",
  stocks: "持仓明细",
  trades: "交易流水",
  ranks: "因子排名",
  stats: "绩效归因",
  logs: "策略日志",
  tasks: "归档任务",
  config: "策略参数",
};
$("nav").innerHTML = Object.entries(pages)
  .map(
    ([k, t]) =>
      (k === "logs" ? "<span>运行管理</span>" : "") +
      `<a href="#${k}">${ico(k)}${t}</a>`,
  )
  .join("");
$("#refresh").innerHTML = ico("refresh", 16);
let data,
  cur,
  held,
  last,
  period = "全部",
  mode = "含期初",
  tab = "",
  day = "",
  query = "",
  page = 1,
  sortKey = "",
  desc = true,
  items = [],
  req = 0,
  busy = false,
  paused = false,
  chartData;
const name = () =>
  Object.hasOwn(pages, location.hash.slice(1))
    ? location.hash.slice(1)
    : "home";
const link = (url, label) => `<a class="link" href="#${url}">${label} ›</a>`;
const section = (label, extra, body) =>
  `<section><div class="head"><h2>${label}</h2>${extra}</div>${body}</section>`;
const tabs = (k, values, selected) =>
  `<div class="tabs">${values.map((v) => `<button data-action="${k}" class="${v === selected ? "sel" : ""}">${esc(v)}</button>`).join("")}</div>`;
const note = (t) => `<div class="note">${t}</div>`;
const bits = (arr) =>
  arr
    .map(
      ([k, v]) =>
        `<div class="dataRow"><span>${esc(k)}</span><b>${v}</b></div>`,
    )
    .join("");
const metrics = (arr) =>
  `<section class="metrics">${arr.map(([label, value, more]) => `<div class="metric"><span>${label}</span><strong>${value}</strong><small>${more}</small></div>`).join("")}</section>`;
const badge = () =>
  `<span class="badge ${data.status.state === "心跳正常" ? "" : "warn"}"><i class="dot"></i>${esc(data.status.state)}</span>`;
const sym = (r) =>
  `${esc(r.名称 ?? r.证券名称)}<small>${esc(r.代码 ?? r.证券代码)}</small>`;
const empty = (t = "当前筛选范围内暂无记录") => `<div class="empty">${t}</div>`;
const matches = (r) =>
  !query ||
  Object.values(r).some((v) =>
    String(v).toLowerCase().includes(query.toLowerCase()),
  );
function table(cols, rows, action = "", sortable = false) {
  if (!rows.length) return empty();
  const heads = cols.split(" ");
  if (sortable && heads.includes(sortKey)) {
    const i = heads.indexOf(sortKey);
    const val = (r) =>
      String(r[i])
        .replace(/<[^>]+>/g, "")
        .replaceAll(",", "")
        .replace("%", "");
    rows.sort((a, b) => {
      const x = val(a),
        y = val(b);
      return (
        (desc ? -1 : 1) *
        (isNaN(+x) || isNaN(+y) ? x.localeCompare(y, "zh-CN") : +x - +y)
      );
    });
  }
  return `<div class="wrap"><table><thead><tr>${heads.map((h) => `<th ${sortable ? 'class="sort" data-sort="' + h + '"' : ""}>${h}${sortable && sortKey === h ? (desc ? " ↓" : " ↑") : ""}</th>`).join("")}</tr></thead><tbody>${rows
    .map(
      (r) =>
        `<tr ${action ? 'tabindex="0" data-' + action + '="' + esc(r[heads.length]) + '"' : ""}>${r
          .slice(0, heads.length)
          .map((v) => `<td>${v ?? "—"}</td>`)
          .join("")}</tr>`,
    )
    .join("")}</tbody></table></div>`;
}
function positionTable(list, short = false) {
  return table(
    short
      ? "证券 股数 成本价 最新价 持仓盈亏 持仓收益"
      : "证券 行业 名次 股数 成本价 最新价 市值 权重 当日盈亏 持仓盈亏 持仓收益 归档贡献 持仓起点",
    list.map((h) => [
      sym(h),
      ...(short ? [] : [esc(h.行业), h.排名]),
      fmt(h.股数, 0),
      fmt(h.成本价, 3),
      fmt(h.最新价),
      ...(short ? [] : [fmt(h.市值), esc(h.股票市值占比), color(h.当日盈亏)]),
      color(h.持仓盈亏),
      color(h.持仓收益率, h.持仓收益率),
      ...(short ? [] : [color(h.归档贡献), esc(h.持仓起点)]),
      h.代码.slice(0, 6),
    ]),
    "stock",
    !short,
  );
}
function allocation() {
  const totals = {};
  for (const h of held) totals[h.行业] = (totals[h.行业] || 0) + Number(h.市值);
  let groups = Object.entries(totals).sort((a, b) => b[1] - a[1]);
  if (!groups.length) return empty("目前无持仓");
  const count = groups.length;
  if (count > 8)
    groups = [...groups.slice(0, 7), ["其他", sum(groups.slice(7), 1)]];
  const palette = [
    "#087f78",
    "#5986cf",
    "#64bcb1",
    "#e7af58",
    "#7278b9",
    "#83b4da",
    "#d78377",
    "#a8b8cc",
  ];
  let arc = 0,
    lines = [];
  const stops = groups.map(([k, v], i) => {
    const w = (100 * v) / sum(held, "市值"),
      a = arc;
    arc += w;
    lines.push(
      `<div><span><i class="key" style="background:${palette[i]}"></i>${esc(k)}</span>${fmt(w, 1)}%</div>`,
    );
    return `${palette[i]} ${a}% ${arc}%`;
  });
  return `<div class="donut" style="background:conic-gradient(${stops.join(",")})"><div><b>${count}</b><small>持仓行业</small></div></div><div class="weights">${lines.join("")}</div>`;
}
function graph() {
  let rows = data.rows;
  if (period === "近一周") rows = rows.slice(-5);
  if (period === "近一月") rows = rows.slice(-21);
  const first = rows[0],
    carry = data.opening == null ? null : +data.opening;
  const defs = {
    含期初: (r) => (100 * (carry + r[2] - data.capital)) / data.capital,
    区间对比: (r) => 100 * (r[2] / first[2] - 1),
    回撤: (r) => r[6] * 100,
    盈亏: (r) => r[3],
  };
  if (carry == null && mode === "含期初") mode = "区间对比";
  const lines = [
    {
      c: "#00877d",
      label:
        mode === "含期初"
          ? "含期初预算收益率"
          : mode === "回撤"
            ? "归档回撤"
            : mode === "盈亏"
              ? "每日盈亏（元）"
              : "策略收益率",
      v: rows.map(defs[mode]),
    },
  ];
  if (mode === "区间对比")
    for (const [code, label, c] of [
      ["000300.SH", "沪深 300", "#d99936"],
      ["000852.SH", "中证 1000", "#7288c9"],
    ]) {
      const b = data.bench[code];
      lines.push({
        label,
        c,
        v: rows.map((r) =>
          b[first[0]] && b[r[0]] ? (b[r[0]] / b[first[0]] - 1) * 100 : null,
        ),
      });
    }
  chartData = { rows, lines };
  return section(
    "收益走势",
    tabs(
      "mode",
      carry == null ? Object.keys(defs).slice(1) : Object.keys(defs),
      mode,
    ),
    `<div class="legend">${lines.map((l) => `<span><i class="key" style="background:${l.c}"></i>${l.label}</span>`).join("")}</div><div class="plot" tabindex="0" aria-label="收益走势，左右键查看各日数值"></div><div class="between"><small>${date(first[0])} 至 ${date(last[0])}</small>${tabs("period", ["近一周", "近一月", "全部"], period)}</div>`,
  );
}
function draw() {
  const area = $(".plot");
  if (!area) return;
  const { rows, lines } = chartData,
    w = area.clientWidth,
    h = area.clientHeight,
    n = rows.length;
  const vals = lines.flatMap((l) => l.v).filter((v) => v != null);
  const high = Math.max(...vals, 0),
    low = Math.min(...vals, 0);
  const step = (high - low || 1) / 4;
  const lft = mode === "盈亏" ? 62 : 48;
  const x = (i) => (n === 1 ? w / 2 : lft + (i * (w - lft - 14)) / (n - 1));
  const y = (v) => 14 + ((high - v) * (h - 44)) / (4 * step);
  const unit = mode === "盈亏" ? "" : "%";
  let svg = `<svg viewBox="0 0 ${w} ${h}"><defs><linearGradient id="shade" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#1ea992" stop-opacity=".21"/><stop offset="100%" stop-color="#1ea992" stop-opacity=".015"/></linearGradient></defs>`;
  for (let i = 0; i < 5; i++) {
    const v = high - step * i;
    svg += `<path d="M${lft} ${y(v)}H${w - 14}" stroke="#dfe6ec" stroke-dasharray="3 4"/><text x="${lft - 7}" y="${y(v) + 4}" font-size="11" fill="#77889e" text-anchor="end">${fmt(v, unit ? 1 : 0)}${unit}</text>`;
  }
  if (low < 0 && high > 0)
    svg += `<path d="M${lft} ${y(0)}H${w - 14}" stroke="#b7c5d0"/>`;
  let prev = -99;
  rows.forEach((r, i) => {
    if ((x(i) - prev > 53 && x(n - 1) - x(i) > 49) || i === n - 1) {
      prev = x(i);
      svg += `<text x="${x(i)}" y="${h - 5}" font-size="11" fill="#77889e" text-anchor="middle">${r[0].slice(4, 6)}/${r[0].slice(6)}</text>`;
    }
  });
  for (const l of lines) {
    if (mode === "盈亏") {
      l.v.forEach((v, i) => {
        svg += `<path d="M${x(i)} ${y(0)}V${y(v)}" stroke="${v >= 0 ? "#da6269" : "#139989"}" stroke-width="${Math.min(18, ((w - 64) / n) * 0.55)}"/>`;
      });
      continue;
    }
    const d = l.v
      .map((v, i) =>
        v == null ? "" : (l.v[i - 1] == null ? "M" : "L") + x(i) + " " + y(v),
      )
      .join(" ");
    if (lines.length === 1)
      svg += `<path d="${d}L${x(n - 1)} ${h - 30}H${x(0)}Z" fill="url(#shade)"/>`;
    svg += `<path d="${d}" stroke="${l.c}" fill="none" stroke-linejoin="round" stroke-width="${l === lines[0] ? 2.7 : 1.8}"/>`;
    l.v.forEach((v, i) => {
      if (v != null && (n < 26 || i === n - 1))
        svg += `<circle cx="${x(i)}" cy="${y(v)}" r="${i === n - 1 ? 4 : 2.6}" fill="white" stroke="${l.c}" stroke-width="2"/>`;
    });
  }
  area.innerHTML =
    svg +
    '</svg><div class="guide" hidden></div><div class="pop" hidden></div>';
  let idx = n - 1;
  const show = (i) => {
    idx = Math.max(0, Math.min(i, n - 1));
    const p = $(".pop"),
      g = $(".guide");
    p.hidden = g.hidden = false;
    g.style.left = x(idx) + "px";
    p.innerHTML =
      date(rows[idx][0]) +
      lines
        .map(
          (l) =>
            "<br>" +
            l.label +
            "　" +
            (l.v[idx] == null ? "缺数据" : sign(l.v[idx]) + unit),
        )
        .join("") +
      "<br>日盈亏　" +
      sign(rows[idx][3]) +
      " 元";
    p.style.left =
      Math.max(
        0,
        x(idx) + (x(idx) + p.offsetWidth + 14 > w ? -p.offsetWidth - 9 : 10),
      ) + "px";
  };
  area.onpointermove = (e) =>
    show(
      Math.round(
        ((e.clientX - area.getBoundingClientRect().left - lft) /
          (w - lft - 14)) *
          (n - 1),
      ),
    );
  area.onpointerleave = area.onblur = () => {
    $(".pop").hidden = $(".guide").hidden = true;
  };
  area.onkeydown = (e) => {
    if (e.key.startsWith("Arrow")) {
      e.preventDefault();
      show(idx + (e.key === "ArrowLeft" ? -1 : 1));
    }
  };
}

function runtime() {
  const s = data.status,
    phase = {
      checked: "已检查",
      idle: "等待中",
      bought: "买入检查完成",
      ready: "信号就绪",
    };
  const list = [
    ["最近心跳", s.time ? esc(s.time.slice(5)) : "未检测到"],
    ["账户状态", s.account === "OK" ? "登录正常" : esc(s.account)],
    ["执行阶段", esc(phase[s.phase] || s.phase)],
    ["评分股票", s.ranks ? fmt(s.ranks, 0) + " 只" : "—"],
    ["净值记录日", date(s.nav_day)],
    ["下次调仓预览", date(s.next)],
  ];
  return section(
    "运行状态",
    link("logs", "策略日志"),
    bits(list) +
      note(
        "持仓快照　" +
          at(last[1]) +
          "<br>数据来源　" +
          (data.live ? "QMT 最新配对快照" : "SQLite 归档快照"),
      ),
  );
}
function feed(arr) {
  return arr.length
    ? arr
        .map(
          ([time, msg]) =>
            `<div class="feed"><time>${esc(time)}</time><div>${esc(msg)}</div></div>`,
        )
        .join("")
    : empty("当日未读取到策略输出");
}
function home() {
  const carry =
    data.opening == null ? null : +data.opening + last[2] - data.capital;
  const head = metrics([
    [
      "含期初收益率",
      color(carry, pc(carry == null ? null : carry / data.capital)),
      "预算 ¥" + fmt(data.capital, 0),
    ],
    ["含期初盈亏（元）", color(carry), "期初浮盈 " + sign(data.opening)],
    ["当日盈亏（元）", color(last[3]), "日收益 " + pc(last[4])],
    [
      "持仓市值（元）",
      fmt(sum(held, "市值")),
      "持有 " + held.length + " 只股票",
    ],
    [
      "区间最大回撤",
      pc(Math.min(...data.rows.map((r) => r[6]))),
      "当前回撤 " + pc(last[6]),
    ],
  ]);
  return (
    head +
    `<div class="grid">${graph()}${runtime()}${section("当前持仓 · " + held.length, link("stocks", "全部持仓"), positionTable(held.slice(0, 5), true))}${section("行业分布", "<small>按持仓市值</small>", allocation())}</div>` +
    section("最近动态", link("logs", "更多日志"), feed(data.logs.slice(0, 5))) +
    note(
      "含期初盈亏按首个快照日已有浮盈加区间盈亏计算，未含归档前已清仓股票。区间对比从图中首日归零，基准缺失处留空。最大回撤自 " +
        date(data.rows[0][0]) +
        " 按归档净值计算。",
    )
  );
}
const search = () =>
  `<input id="filter" type="search" placeholder="搜索代码、名称或关键词" aria-label="搜索记录" value="${esc(query)}">`;
function choose(days, all = false) {
  return `<select id="date" aria-label="选择日期">${all ? '<option value="">全部日期</option>' : ""}${days.map((d) => `<option value="${d}" ${day === d ? "selected" : ""}>${date(d)}</option>`).join("")}</select>`;
}
const tools = (choices, days, all) =>
  `<div class="head">${choices ? tabs("tab", choices, tab) : ""}<div class="row">${days ? choose(days, all) : ""}${search()}</div></div>`;
function portfolio() {
  tab = tab || "当前持仓";
  const net = data.sold.filter((r) => r.复算盈亏 != null);
  return (
    metrics([
      ["持仓成本", fmt(sum(held, "持仓成本")), "当前 " + held.length + " 只"],
      ["持仓浮盈", color(sum(held, "持仓盈亏")), "按 QMT 持仓成本"],
      [
        "卖出已实现盈亏",
        color(sum(net, "复算盈亏")),
        net.length + " 组可核对卖出",
      ],
      [
        "区间新增盈亏",
        color(last[2] - data.capital),
        "自 " + date(data.rows[0][0]) + " 快照起",
      ],
    ]) +
    `<section>${tools(["当前持仓", "已卖出", "持仓变化"])}${
      tab === "当前持仓"
        ? positionTable(held.filter(matches))
        : tab === "已卖出"
          ? table(
              "证券 卖出日 状态 股数 均价 卖出金额 分摊成本 费用 复算盈亏 收益率 QMT盈亏 起点",
              data.sold
                .filter(matches)
                .map((r) => [
                  sym(r),
                  date(r.卖出日),
                  esc(r.状态),
                  r.卖出股数,
                  fmt(r.卖出均价, 3),
                  fmt(r.卖出金额),
                  fmt(r.分摊成本),
                  fmt(r.卖出费用),
                  color(r.复算盈亏),
                  color(r.复算收益率, r.复算收益率),
                  color(r.QMT盈亏),
                  esc(r.持仓起点),
                  r.代码.slice(0, 6),
                ]),
              "stock",
              true,
            )
          : table(
              "日期 证券代码 数量变化",
              data.rows
                .slice()
                .reverse()
                .flatMap((r) =>
                  Object.entries(JSON.parse(r[7]))
                    .filter(matches)
                    .map(([c, v]) => [
                      date(r[0]),
                      esc(c),
                      color(v, sign(v, 0)),
                      c,
                    ]),
                ),
              "stock",
            )
    }${note("点击证券查看持仓轨迹。已实现盈亏按卖出金额减费用和卖前分摊成本复算。持仓与卖出盈亏可能包含期初收益。")}</section>`
  );
}
function transactions() {
  tab = tab || "成交";
  const days = [
    ...new Set(
      [...data.orders, ...data.fills]
        .map((r) => r.日期)
        .concat(data.events.map((r) => r[0])),
    ),
  ]
    .sort()
    .reverse();
  const rows = (arr) =>
    arr
      .filter((r) => !day || r.日期 === day)
      .filter(matches)
      .sort((a, b) =>
        (b.日期 + (b.成交时间 || b.委托时间)).localeCompare(
          a.日期 + (a.成交时间 || a.委托时间),
        ),
      );
  const fills = rows(data.fills),
    orders = rows(data.orders);
  const body =
    tab === "费用核对"
      ? table(
          "日期 成交笔数 账户手续费 逐笔费用合计 差额",
          data.fees
            .filter((r) => (!day || r[0] === day) && matches(r))
            .map(([d, fee, total, n]) => [
              date(d),
              n,
              fmt(fee),
              fmt(total),
              sign(fee - total),
            ]),
        )
      : tab === "成交"
        ? table(
            "证券 日期 成交时间 方向 成交价 股数 成交金额 手续费 决策原因 盈亏口径 盈亏 合同号 成交号",
            fills.map((r) => [
              sym(r),
              date(r.日期),
              esc(r.成交时间),
              color(r.操作 === "买入" ? 1 : -1, r.操作),
              fmt(r.成交价格),
              fmt(r.成交数量, 0),
              fmt(r.成交金额),
              fmt(r.手续费),
              esc(r.原因),
              esc(r.口径),
              color(r.盈亏),
              esc(r.合同编号),
              esc(r.成交编号),
              r.证券代码,
            ]),
            "stock",
            true,
          )
        : tab === "委托"
          ? table(
              "证券 日期 时间 方向 限价 委托量 成交量 状态 决策原因 匹配依据 合同号 废单原因",
              orders.map((r) => [
                sym(r),
                date(r.日期),
                esc(r.委托时间),
                esc(r.买卖标记),
                fmt(r.委托价格),
                fmt(r.委托量, 0),
                fmt(r.成交数量, 0),
                esc(r.委托状态),
                esc(r.原因),
                esc(r.依据),
                esc(r.合同编号),
                esc(r.废单原因 || "—"),
                r.证券代码,
              ]),
              "stock",
              true,
            )
          : table(
              "日期 代码 动作 原因 数量 保护限价 最新价 信号日 名次 来源",
              data.events
                .filter((r) => (!day || r[0] === day) && matches(r))
                .map((r) => [
                  date(r[0]),
                  esc(r[2]),
                  esc(
                    {
                      BUY: "买",
                      SELL: "卖",
                      HOLD: "持有",
                      SKIP: "跳过",
                      WAIT: "等待",
                      BLOCK: "拦截",
                    }[r[3]],
                  ),
                  esc(r[4]),
                  r[5],
                  fmt(r[6]),
                  fmt(r[7]),
                  date(r[8] === "-" ? "" : r[8]),
                  r[9] || "—",
                  esc(r[10]),
                ]),
            );
  return `<section>${tools(["成交", "委托", "决策记录", "费用核对"], days, true)}${body}${note(tab === "费用核对" ? "按账户快照和逐笔成交复核，差额可能来自精度或记录缺失。不重复扣费。" : tab === "成交" ? `${fills.length} 笔成交　成交总额 ${fmt(sum(fills, "成交金额"))} 元　已记录逐笔费用 ${fmt(sum(fills, "手续费"))} 元。买入当日估值和卖出已实现盈亏不相加。` : "策略意图按日志识别，未确认的原因标为未匹配。委托与成交以 QMT 导出记录为准。")}</section>`;
}
function performance() {
  tab = tab || "每日账本";
  const bins = {},
    attrs = {};
  const ot = tab === "月度" ? "month" : "week";
  for (const r of data.rows.slice(1)) {
    const d = new Date(date(r[0]) + "T00:00:00Z");
    d.setUTCDate(d.getUTCDate() - (d.getUTCDay() || 7) + 1);
    const key =
      ot === "week" ? d.toISOString().slice(0, 10) : date(r[0]).slice(0, 7);
    const b = (bins[key] ??= { first: r[0], start: r[2] - r[3], pnl: 0, n: 0 });
    b.pnl += r[3];
    b.end = r[0];
    b.n++;
  }
  for (const [d, c, pnl] of data.attrs) {
    if (!day || d === day) attrs[c] = (attrs[c] || 0) + pnl;
  }
  const body =
    tab === "因子分组"
      ? table(
          "维度 评分来源 分组 股票日数 盈亏贡献",
          data.breakdown.map(([factor, src, bucket, n, v]) => [
            esc(factor),
            esc(src),
            esc(bucket),
            n,
            color(v),
          ]),
        ) +
        note(
          "各维度独立拆分同一笔组合盈亏，不能跨维度相加。原始评分和日线回放分列，分组结果不证明因果关系。",
        )
      : tab === "每日账本"
        ? table(
            "日期 估值时刻 日盈亏 日收益率 区间累计盈亏 区间净值 回撤 口径",
            data.rows
              .slice()
              .reverse()
              .map((r) => [
                date(r[0]),
                at(r[1]).slice(11),
                r === data.rows[0] ? "基准" : color(r[3]),
                color(r[4], pc(r[4])),
                color(r[2] - data.capital),
                fmt(r[5], 5),
                pc(r[6]),
                esc(r[8]),
              ]),
          )
        : tab === "个股贡献"
          ? choose(data.rows.map((r) => r[0]).reverse(), true) +
            table(
              "证券代码 名称 贡献金额",
              Object.entries(attrs)
                .sort((a, b) => b[1] - a[1])
                .map(([k, v]) => [
                  esc(k),
                  esc(data.series[k]?.[0].名称),
                  color(v),
                  k,
                ]),
              "stock",
            )
          : table(
              "起始收益日 截止日 收益天数 期初权益 区间盈亏 收益率",
              Object.values(bins)
                .reverse()
                .map((b) => [
                  date(b.first),
                  date(b.end),
                  b.n,
                  fmt(b.start),
                  color(b.pnl),
                  color(b.pnl, pc(b.pnl / b.start)),
                ]),
            );
  return (
    section(
      "组合表现",
      tabs("tab", ["每日账本", "周度", "月度", "个股贡献", "因子分组"], tab),
      body +
        note(
          "区间以首日快照为基准，周一至周日为一周，月度按自然月。个股贡献按持仓市值变化和成交现金流核算，费用核对差额单列。",
        ),
    ) + graph()
  );
}
function settings() {
  const p = data.params;
  const keys = {
    MAX_CAPITAL: "预算上限（元）",
    TOP_K: "目标持仓数",
    N_DROP: "单次淘汰数",
    BUFFER_RATIO: "排名缓冲倍数",
    REBALANCE_ANCHOR: "调仓起算日",
    REBALANCE_DAYS: "调仓间隔（交易日）",
    MIN_ORDER_VALUE: "最低委托金额",
    CASH_RATIO: "资金使用比例",
    MAX_WEIGHT: "单股权重上限",
    STOP_LOSS: "止损",
    TAKE_PROFIT: "止盈",
    DD_LIMIT: "组合回撤阈值",
    DD_COOLDOWN_DAYS: "冷静期（交易日）",
    SIGNAL_TIME: "计算信号",
    CHECK_TIME: "开盘检查",
    CATCHUP_DEADLINE: "补调仓截止",
    UPDATE_TIME: "补日线时间",
    POOL_KEEP: "初筛保留比例",
    POOL_MIN_AMOUNT: "最低成交额",
    WEIGHTS_YEAR: "权重年份",
  };
  if (!Object.keys(p).length) return empty("未找到本机 NEW 策略参数副本");
  const fields = Object.entries(keys).map(([k, t]) => [
    t,
    esc(
      [
        "CASH_RATIO",
        "MAX_WEIGHT",
        "STOP_LOSS",
        "TAKE_PROFIT",
        "DD_LIMIT",
        "POOL_KEEP",
      ].includes(k)
        ? fmt(p[k] * 100, 1) + "%"
        : /TIME|DEADLINE/.test(k)
          ? String(p[k]).replace(/(..)(..)/, "$1:$2")
          : p[k],
    ),
  ]);
  return (
    note(
      "参数取自项目中的 new_stock_20w_paste.py。QMT 客户端文件无法直接解析，当前进程实际加载的版本和参数尚未核实。",
    ) +
    `<div class="grid">${section("策略规则", "", bits(fields))}${section("初筛因子权重", "", bits(Object.entries(p.WEIGHTS || {}).map(([k, v]) => [k, fmt(v, 6)])))}</div>`
  );
}
function tasks() {
  return (
    section(
      "任务执行记录",
      "<small>最近 160 次</small>",
      table(
        "启动时间 任务 结果",
        data.tasks.map((r) => r.map(esc)),
      ) +
        note(
          "工作日每 5 分钟采集交易，15:45 和登录时完整归档。最近入库的持仓快照为 " +
            at(data.archived) +
            "。",
        ),
    ) +
    section(
      "上次完整归档的核查清单",
      "",
      feed(data.alerts.map((v) => [date(v.split(" ")[0]), v.slice(9)])),
    )
  );
}
function detail(title, body) {
  $("article").innerHTML = "<h2>" + esc(title) + "</h2>" + body;
  dialog.showModal();
  dialog.scrollTop = 0;
}
function stock(code) {
  const arr = data.series[code];
  if (!arr) return detail(code, empty("暂无可核对的持仓轨迹"));
  detail(
    arr[0].名称 + "　" + arr[0].代码,
    table(
      "交易日 股数 成本价 市值 当日贡献 累计贡献 买入金额 卖出金额",
      arr
        .slice()
        .reverse()
        .map((r) => [
          date(r.日期),
          r.快照股数,
          fmt(r.快照成本价, 4),
          fmt(r.快照市值),
          color(r.当日贡献),
          color(r.累计贡献),
          fmt(r.买入金额),
          fmt(r.卖出金额),
        ]),
    ) + note("首个归档日按快照市值起算。累计贡献不含首日之前的浮盈。"),
  );
}

async function get(path) {
  const r = await fetch("/api/" + path, { signal: AbortSignal.timeout(12000) });
  if (!r.ok) throw Error("数据读取失败 " + r.status);
  return r.json();
}
function dated() {
  const dates = cur === "logs" ? data.logdays : data.sources.map((r) => r[0]);
  if (!dates.length) return empty("未找到对应日期的数据");
  day = day || dates[0];
  return `<section>${tools(null, dates)}<div id="results">正在读取…</div></section>`;
}
async function fetchPage() {
  const node = $("#results");
  if (!node) return;
  const id = ++req;
  try {
    if (cur === "logs") {
      const lines = await get("logs/" + day);
      if (id !== req) return;
      node.innerHTML =
        feed(lines.filter(matches)) +
        note(
          "按时间倒序展示含 ashare20w 标记的输出。QMT 原始输出存在部分字符损坏，已过滤编码帧及敏感字段。",
        );
    } else {
      const res = await get(
        "scores/" + day + "?q=" + encodeURIComponent(query) + "&page=" + page,
      );
      if (id !== req) return;
      const src = data.sources.find((r) => r[0] === day);
      items = res.items;
      const n = Math.max(1, Math.ceil(res.total / 50));
      node.innerHTML =
        `<p>信号日 ${date(src?.[1])}　${esc(src?.[2])}　共 ${fmt(res.total, 0)} 条　点击行查看全部因子分位</p>` +
        table(
          "名次 股票 代码 行业 初筛得分 最终得分 非流动性分位 低成交额分位",
          items.map(([rank, c, title, industry, score, base, f], i) => [
            rank,
            esc(title),
            esc(c),
            esc(industry),
            fmt(base, 5),
            fmt(score, 5),
            f.amihud_20 == null ? "—" : fmt(50 + 100 * f.amihud_20) + "%",
            f.amount_20 == null ? "—" : fmt(50 - 100 * f.amount_20) + "%",
            i,
          ]),
          "score",
        ) +
        `<div class="pager"><button data-page="-1" ${page <= 1 ? "disabled" : ""}>上一页</button>${page} / ${n}<button data-page="1" ${page >= n ? "disabled" : ""}>下一页</button></div>` +
        note(
          "初筛得分用于入池，池内偏好高非流动性与低成交额。日线回放只供复盘，不能确认当日实际信号。",
        );
    }
  } catch {
    node.innerHTML = empty("读取失败，请重新刷新");
  }
}
function render() {
  if (!data) return;
  const yy = window.scrollY,
    old = $(".wrap"),
    scroll = old ? [old.scrollLeft, old.scrollTop] : null;
  const focus = document.activeElement.id === "filter",
    pos = focus ? document.activeElement.selectionStart : 0;
  cur = name();
  last = data.rows.at(-1);
  held = data.held;
  $("#crumb").innerHTML = "<span>策略监控　/</span>" + pages[cur];
  document
    .querySelectorAll("nav a")
    .forEach((a) => a.classList.toggle("on", a.hash === "#" + cur));
  const ok = data.live ? "QMT 快照" : "归档快照";
  const head = `<div class="between"><div><div class="title"><h1>${cur === "home" ? "衡序量化精选" : pages[cur]}</h1>${badge()}</div><div class="sub">${cur === "home" ? "A 股多因子选股" : "衡序量化精选"}　 /　股票账户 ****1162　 /　${esc(last[8])}</div></div><small>${ok}　${at(last[1])}</small></div>`;
  const issues = [...data.issues.map((v) => v + " 读取失败")];
  if (last[0] !== data.today)
    issues.push("当前展示最近可用交易日，今日尚无匹配快照");
  if (data.today === last[0] && !data.live && last[8].startsWith("盘中"))
    issues.push("近期快照不可用，当前估值来自归档");
  if (data.rows.some((r) => /不符|非策略/.test(r[8])))
    issues.push("存在非策略成交或数量不符，收益待核对");
  if (data.status.unsaved === "1") issues.push("策略净值尚未保存");
  chartData = null;
  view.innerHTML =
    head +
    (issues.length
      ? '<div class="alert">' + esc(issues.join("　")) + "</div>"
      : "") +
    {
      home,
      stocks: portfolio,
      trades: transactions,
      logs: dated,
      ranks: dated,
      stats: performance,
      tasks,
      config: settings,
    }[cur]();
  draw();
  fetchPage().then(() => {
    if (scroll && $(".wrap")) {
      $(".wrap").scrollLeft = scroll[0];
      $(".wrap").scrollTop = scroll[1];
    }
    if (cur === "logs" || cur === "ranks") window.scrollTo(0, yy);
  });
  if (focus && $("#filter")) {
    $("#filter").focus({ preventScroll: true });
    $("#filter").setSelectionRange(pos, pos);
  }
  if (scroll && $(".wrap")) {
    $(".wrap").scrollLeft = scroll[0];
    $(".wrap").scrollTop = scroll[1];
  }
  window.scrollTo(0, yy);
}
function auto() {
  $("#auto").classList.toggle("active", !paused);
  $("#auto").textContent = paused ? "已暂停刷新" : "自动刷新 · 15 秒";
}
async function update() {
  if (busy) return;
  busy = true;
  try {
    data = await get("overview");
    $("#clock").textContent = data.now.slice(11) + " 更新";
    $("#error").hidden = true;
    render();
  } catch (err) {
    console.error(err);
    $("#error").hidden = false;
    $("#error").textContent =
      "无法刷新本机数据，页面保留上次结果。请检查后台服务和归档数据库。";
  } finally {
    busy = false;
  }
}
view.onclick = (e) => {
  const t = e.target.closest("button, [data-stock], [data-score], [data-sort]");
  if (!t) return;
  const d = t.dataset;
  if (d.stock) {
    stock(d.stock);
    return;
  }
  if (d.score != null) {
    const r = items[+d.score];
    detail(
      (r[2] || r[1]) + " · 第 " + r[0] + " 名",
      note(
        "全市场原始分位，50% 表示中位水平。各因子方向由相应权重或二阶段排序决定。",
      ) +
        '<div class="grid2">' +
        bits(
          Object.entries(r[6]).map(([k, v]) => [k, fmt((v + 0.5) * 100) + "%"]),
        ) +
        "</div>",
    );
    return;
  }
  if (d.page) {
    page += Number(d.page);
    fetchPage();
    return;
  }
  if (d.action === "mode") mode = t.textContent;
  if (d.action === "period") period = t.textContent;
  if (d.action === "tab") {
    tab = t.textContent;
    sortKey = "";
    day = "";
    query = "";
  }
  if (d.sort) {
    desc = d.sort === sortKey ? !desc : true;
    sortKey = d.sort;
  }
  render();
};
view.onkeydown = (e) => {
  if (e.key === "Enter" && e.target.matches("tr")) e.target.click();
};
view.onchange = (e) => {
  if (e.target.id === "date") {
    day = e.target.value;
    page = 1;
    render();
  }
};
let timer;
view.oninput = (e) => {
  if (e.target.id === "filter") {
    query = e.target.value;
    page = 1;
    clearTimeout(timer);
    timer = setTimeout(() => ($("#results") ? fetchPage() : render()), 160);
  }
};
window.onhashchange = () => {
  tab = day = query = sortKey = "";
  page = 1;
  req++;
  dialog.close();
  render();
  window.scrollTo(0, 0);
};
window.onresize = () => {
  if (chartData) draw();
};
$("#refresh").onclick = () => update(true);
$("#auto").onclick = () => {
  paused = !paused;
  auto();
  if (!paused) update(true);
};
auto();
update(true);
setInterval(() => {
  if (
    !paused &&
    !document.hidden &&
    !dialog.open &&
    !document.activeElement.matches("input,select")
  )
    update();
}, 15000);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && !paused) update(true);
});
