"""Local, offline browser view for all budget runs."""

import json
from datetime import datetime


def dashboard(x, b, out, factors, count):
    products = {
        "rb": "螺纹钢",
        "ag": "白银",
        "au": "黄金",
        "ru": "橡胶",
        "fu": "燃料油",
        "hc": "热轧卷板",
        "bu": "沥青",
        "cu": "铜",
        "ni": "镍",
        "al": "铝",
        "ao": "氧化铝",
        "zn": "锌",
        "pb": "铅",
        "sn": "锡",
        "ss": "不锈钢",
        "br": "合成橡胶",
        "ad": "铸造铝合金",
        "sp": "纸浆",
        "op": "胶版印刷纸",
        "IC": "中证500",
        "IF": "沪深300",
        "IH": "上证50",
        "IM": "中证1000",
        "T": "10年国债",
        "TF": "5年国债",
        "TL": "30年国债",
        "TS": "2年国债",
    }
    html = """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
    <title>日内因子 · 资金情景</title><style>
    body{margin:auto;padding:30px;max-width:1390px;color:#1b3450;background:#f3f6f9;font:15px/1.7 'Microsoft YaHei',sans-serif}h1{margin:0}p{margin:10px 0}section{background:white;padding:18px;border-radius:14px;margin:18px 0}
    select{border:1px solid #bad0db;border-radius:7px;padding:8px;margin:3px 12px 3px 2px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}td,th{text-align:right;padding:8px;border-bottom:1px solid #e6eef2}td:first-child,th:first-child{text-align:left}
    th{background:#153856;color:white;position:sticky;top:0}b,.up{color:#007361}.down{color:#a43928}small{color:#446077}
    </style><h1>日内因子 · 资金情景</h1>"""
    html += f"<small>QH 五分钟缓存　{x.day.min():%Y-%m-%d} 至 {x.day.max():%Y-%m-%d}　更新于 {datetime.now():%Y-%m-%d %H:%M}　vn.py 核对 {count:,} 笔独立回放，未连接交易账户</small>"
    html += """<section>每次一手，按 10:00 价格估算 15% 保证金，单笔占用不超过初始本金与当前权益较低者的 50%。基准成本为双边各一跳滑点及各万分之一手续费。压力列将两项翻倍并重新判断资金是否足够。<p>按当日 09:35 至 10:00 六根五分钟线计算信号，10:05 和 14:50 发送回测委托，下一根开盘撮合。按上一日成交量选缓存内实际合约，剔除交割月。合约覆盖有限，缺失或无成交的执行窗口已跳过。费率和交易单位仅供研究。</p>
    训练截至 2026-08-31，验证为 9 至 10 月，测试为 11 月 1 日至 12 月 14 日。此后单列为新增。筛选要求三段各至少 30、15、15 笔，基准、双倍成本和基准去掉各段最佳单日后均盈利。历史筛选存在多重比较偏差。</section>
    本金 <select id=capital><option value=50000>5 万</option><option value=100000 selected>10 万</option><option value=150000>15 万</option></select>
    品种 <select id=prod><option value="">全部</option></select> 因子 <select id=fac><option value="">全部</option></select>
    显示 <select id=scope><option value=1>各段样本足够</option><option value=2>全部可交易</option><option value=3>含无成交</option></select>
    <p id=info></p><div style="overflow:auto;max-height:65vh;background:white">
    <table><thead><tr><th>品种</th><th>因子</th><th>训练/验证/测试笔数</th><th>训练</th><th>验证</th><th>测试</th><th>新增</th><th>合计(元)</th><th>去最佳日</th><th>双倍成本</th><th>最大回撤</th><th>初筛</th></tr></thead><tbody id=rows></tbody></table></div>
    <small>各行是独立账户情景，不能相加。默认按训练与验证合计盈亏排序。回撤按日终权益计算。无成交记为零。</small>
    <script>"""
    html += (
        "const data="
        + b.to_json(orient="records", double_precision=5)
        + ",prods="
        + json.dumps(products)
        + ",factors="
        + json.dumps(factors)
        + ";"
    )
    html += """const el=id=>document.getElementById(id);
    for(const [key,dict] of [['prod',prods],['fac',factors]]) for(const [k,v] of Object.entries(dict)) el(key).add(new Option(k+' '+v,k));
    function draw(){
    const all=data.filter(r=>r.capital==el('capital').value),v=all.filter(r=>(!el('prod').value||r.product==el('prod').value)&&(!el('fac').value||r.factor==el('fac').value)&&[false,r.train_n>=30&&r.valid_n>=15&&r.test_n>=15,r.n>0,true][el('scope').value]).sort((a,b)=>(b.train+b.valid)-(a.train+a.valid));
    el('info').textContent='本档可交易品种 '+new Set(all.filter(r=>r.n).map(r=>r.product)).size+'　通过初筛 '+all.filter(r=>r.pass).length+'　当前显示 '+v.length+' 行';
    el('rows').innerHTML=v.map(r=>'<tr><td>'+r.product+' '+prods[r.product]+'</td><td>'+r.factor+' '+factors[r.factor]+'</td><td>'+[r.train_n,r.valid_n,r.test_n].join(' / ')+'</td>'+['train','valid','test','new','net','exbest','stress'].map(k=>'<td class="'+(r[k]>0?'up':r[k]<0?'down':'')+'">'+Math.round(r[k]).toLocaleString()+'</td>').join('')+'<td>'+(100*r.drawdown).toFixed(2)+'%</td><td>'+(r.pass?'通过':'未通过')+'</td></tr>').join('')}
    document.querySelectorAll('select').forEach(s=>s.onchange=draw);draw()</script></html>"""
    (out / "index.html").write_text(html, encoding="utf8")
