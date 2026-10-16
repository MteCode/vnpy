"""
财务因子：成长 15 个、质量 59 个、价值 11 个（共 85 个），注册进 factor_library

时点（最要紧）
--------------
财务数据最容易出未来函数，这里的处理：

1. 每个报告期只用**首次公告**的那一版（同一公告日有原始与更正两条时取原始），
   后来更正过的数值一律不在当时使用
2. 公告日当天可能是盘后才发布，从**下一个交易日**起才可用
3. 单季 = 本期累计 − 同年上期累计（一季度即本身）；
   TTM = 本期累计 + 上年年报 − 上年同期累计（年报即本身）。
   派生值的可用日取所有用到的报告中最晚的公告日
4. 每天取"已公告的报告里报告期最新"的那一份。不能按公告日取最后一个：
   年报常比次年一季报晚公告，按公告日会退回到旧的报告期

口径
----
tushare 合并报表（report_type=1）。定义里的"预计算字段"（lake.financial_derivative.*）
用原始科目按定义自己算；"_y" 取最近一期年报，"_q" 取最近单季，"_ttm" 为滚动四季。
"t-252 / t-63" 按交易日在日频序列上滞后；"t-1 / t-4" 按报告期滞后（上一季 / 去年同季）。
预收款项在新收入准则下拆进了合同负债，ar_ap_to_revenue 用二者之和。

用法：
    python factor_library.py --fin              # 量价 + 财务全部评估
    python factor_library.py --fin --only roe_ttm peg_252d
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from factor_library import FACTORS, Panel, cs_rank, safe_div, shift, ts_mean, ts_sum

R = cs_rank

# 字段：表 -> {简称: tushare 列名}；flow 为年初累计的流量（利润表、现金流量表、扣非净利润）
FLOW: dict[str, dict[str, str]] = {
    "income": {
        "rev": "revenue", "trev": "total_revenue", "cost": "oper_cost", "op": "operate_profit",
        "tp": "total_profit", "tax": "income_tax", "np": "n_income", "npp": "n_income_attr_p",
        "bts": "biz_tax_surchg", "sell": "sell_exp", "admin": "admin_exp", "fin": "fin_exp",
        "int": "fin_exp_int_exp", "ebit": "ebit", "ebitda": "ebitda", "eps": "basic_eps",
    },
    "cashflow": {
        "ocf": "n_cashflow_act", "icf": "n_cashflow_inv_act", "fcf_fin": "n_cash_flows_fnc_act",
        "ocf_in": "c_inf_fr_operate_a", "inv_in": "stot_inflows_inv_act", "inv_out": "stot_out_inv_act",
        "staff": "c_paid_to_for_empl",
    },
    "fina_indicator": {"np_dedt": "profit_dedt"},
}
STOCK: dict[str, dict[str, str]] = {
    "balancesheet": {
        "ta": "total_assets", "tl": "total_liab", "se": "total_hldr_eqy_exc_min_int",
        "te": "total_hldr_eqy_inc_min_int", "ca": "total_cur_assets", "cl": "total_cur_liab",
        "inv": "inventories", "ar": "accounts_receiv", "adv": "adv_receipts", "contract": "contract_liab",
        "pre": "prepayment", "fa": "fix_assets", "dta": "defer_tax_assets", "ltr": "lt_rec",
        "cash": "money_cap", "trad": "trad_asset", "ncl": "total_ncl",
    },
}


def _first_version(df: pl.DataFrame) -> pl.DataFrame:
    """每个报告期只留首次公告的一版"""
    order: list[str] = ["ts_code", "end_date", "ann_date"] + (["update_flag"] if "update_flag" in df.columns else [])
    return df.sort(order).unique(["ts_code", "end_date"], keep="first", maintain_order=True)


def _load_table(base: Path, table: str, cols: dict[str, str]) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    want: list[str] = ["ts_code", "ann_date", "end_date", "update_flag", *cols.values()]
    for p in (base / table).glob("*.parquet"):
        d: pl.DataFrame = pl.read_parquet(p)
        if d.height:
            frames.append(d.select([c for c in want if c in d.columns]))
    df: pl.DataFrame = pl.concat(frames, how="diagonal_relaxed").filter(
        pl.col("ann_date").is_not_null() & pl.col("end_date").str.slice(4).is_in(["0331", "0630", "0930", "1231"]))
    df = _first_version(df).rename({v: k for k, v in cols.items()})
    return df.select(["ts_code", "end_date", pl.col("ann_date").cast(pl.Int64).alias(f"ann_{table}"),
                      *[pl.col(k).cast(pl.Float64) for k in cols]])


def build_quarterly(base: Path) -> pl.DataFrame:
    """合并各表，派生单季、TTM、年报值，以及每行的可用日"""
    tables: dict[str, dict[str, str]] = {**FLOW, **STOCK}
    q: pl.DataFrame | None = None
    for table, cols in tables.items():
        t: pl.DataFrame = _load_table(base, table, cols)
        q = t if q is None else q.join(t, on=["ts_code", "end_date"], how="full", coalesce=True)

    ann_cols: list[str] = [f"ann_{t}" for t in tables]
    q = q.with_columns(
        pl.max_horizontal(ann_cols).alias("ann"),
        pl.col("end_date").str.to_date("%Y%m%d").alias("end"),
    ).drop(ann_cols).sort(["ts_code", "end"])
    q = q.with_columns(pl.col("end").dt.month().alias("m"), pl.col("end").dt.year().alias("y"))

    flows: list[str] = [k for cols in FLOW.values() for k in cols]
    # 同年上一季（单季用）、上年同季、上年年报（TTM 用），按报告期关联
    key = ["ts_code", "y", "m"]
    base_cols = q.select([*key, "ann", *flows])
    prev_q = base_cols.with_columns(pl.col("m") + 3).rename({c: f"{c}__pq" for c in ["ann", *flows]})
    last_y = base_cols.with_columns(pl.col("y") + 1).rename({c: f"{c}__ly" for c in ["ann", *flows]})
    annual = base_cols.filter(pl.col("m") == 12).drop("m").with_columns(pl.col("y") + 1).rename(
        {c: f"{c}__an" for c in ["ann", *flows]})
    q = q.join(prev_q, on=key, how="left").join(last_y, on=key, how="left").join(annual, on=["ts_code", "y"], how="left")

    exprs: list[pl.Expr] = []
    for f in flows:
        exprs.append(pl.when(pl.col("m") == 3).then(pl.col(f)).otherwise(pl.col(f) - pl.col(f"{f}__pq")).alias(f"{f}_q"))
        exprs.append(pl.when(pl.col("m") == 12).then(pl.col(f))
                     .otherwise(pl.col(f) + pl.col(f"{f}__an") - pl.col(f"{f}__ly")).alias(f"{f}_ttm"))
    q = q.with_columns(exprs).with_columns(
        # 派生值用到了其他报告：可用日取最晚的那一个
        pl.max_horizontal("ann", pl.when(pl.col("m") != 3).then(pl.col("ann__pq")),
                          pl.when(pl.col("m") != 12).then(pl.max_horizontal("ann__an", "ann__ly"))).alias("ann"),
    )

    # 年报值（_y）：最近一期年报，随报告期向前填充
    stocks: list[str] = [k for cols in STOCK.values() for k in cols]
    year_src: list[str] = flows + stocks
    q = q.with_columns(
        *[pl.when(pl.col("m") == 12).then(pl.col(c)).forward_fill().over("ts_code").alias(f"{c}_y") for c in year_src],
        pl.when(pl.col("m") == 12).then(pl.col("ann")).forward_fill().over("ts_code").alias("ann_y"),
    ).with_columns(pl.max_horizontal("ann", "ann_y").alias("ann"))

    keep: list[str] = (["ts_code", "end", "ann"] + [f"{f}_{s}" for f in flows for s in ("q", "ttm")]
                       + flows + stocks + [f"{c}_y" for c in year_src])
    return q.select(keep).filter(pl.col("ann").is_not_null())


def lag_end(end: int, quarters: int) -> int:
    """报告期 YYYYMMDD 往前 quarters 个季度"""
    y, m = divmod(end // 100, 100)
    m -= 3 * quarters
    while m <= 0:
        m += 12
        y -= 1
    return y * 10000 + m * 100 + (31 if m in (3, 12) else 30)


class FinData:
    """财务字段按需展开成 日期 × 股票 矩阵（可用日的下一个交易日起生效）"""

    def __init__(self, quarterly: pl.DataFrame, dates: list[str], symbols: list[str]) -> None:
        self.dates_int: np.ndarray = np.array([int(d.replace("-", "")) for d in dates])
        self.n_dates, self.n_symbols = len(dates), len(symbols)
        self.columns: list[str] = [c for c in quarterly.columns if c not in ("ts_code", "end", "ann")]
        self._cache: dict[str, np.ndarray] = {}

        sym_idx: dict[str, int] = {f"{s[2:]}.{s[:2]}": j for j, s in enumerate(symbols)}
        self.rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        q = quarterly.with_columns(pl.col("ann").cast(pl.Int64), pl.col("end").dt.strftime("%Y%m%d").cast(pl.Int64))
        for (code,), g in q.group_by("ts_code"):
            j: int | None = sym_idx.get(code)
            if j is None:
                continue
            g = g.sort(["ann", "end"])
            ann: np.ndarray = g["ann"].to_numpy()
            end: np.ndarray = g["end"].to_numpy()
            # 截至每一行（按公告日排序）已公告的报告里，报告期最新的是哪一行
            best: np.ndarray = np.zeros(len(end), dtype=np.int64)
            cur: int = 0
            for i in range(len(end)):
                if end[i] >= end[cur]:
                    cur = i
                best[i] = cur
            self.rows[j] = (ann, best, g)

    def get(self, name: str) -> np.ndarray:
        if name in self._cache:
            return self._cache[name]
        out: np.ndarray = np.full((self.n_dates, self.n_symbols), np.nan, dtype=np.float64)
        for j, (ann, best, g) in self.rows.items():
            vals: np.ndarray = g[name].to_numpy().astype(np.float64)
            # 公告日严格早于当天才可用（side="left"）：公告当天视为不可用
            k: np.ndarray = np.searchsorted(ann, self.dates_int, side="left") - 1
            ok: np.ndarray = k >= 0
            out[ok, j] = vals[best[k[ok]]]
        self._cache[name] = out
        return out

    def lag_q(self, name: str, quarters: int) -> np.ndarray:
        """按报告期滞后：当天所用报告期往前 quarters 个季度那一期的值（须已公告）"""
        key: str = f"{name}__lagq{quarters}"
        if key in self._cache:
            return self._cache[key]
        out: np.ndarray = np.full((self.n_dates, self.n_symbols), np.nan, dtype=np.float64)
        for j, (ann, best, g) in self.rows.items():
            vals: np.ndarray = g[name].to_numpy().astype(np.float64)
            ends: np.ndarray = g["end"].to_numpy()
            pos: dict[int, int] = {int(e): i for i, e in enumerate(ends)}
            lag_val: np.ndarray = np.full(len(ends), np.nan)
            for i, e in enumerate(ends):
                k: int | None = pos.get(lag_end(int(e), quarters))
                # 滞后那一期的公告不能晚于本期（否则当时还看不到）
                if k is not None and ann[k] <= ann[i]:
                    lag_val[i] = vals[k]
            idx: np.ndarray = np.searchsorted(ann, self.dates_int, side="left") - 1
            ok: np.ndarray = idx >= 0
            out[ok, j] = lag_val[best[idx[ok]]]
        self._cache[key] = out
        return out

    def clear(self) -> None:
        self._cache.clear()


def load_fin(tushare_dir: Path, dates: list[str], symbols: list[str], cache: Path) -> FinData:
    if cache.exists():
        quarterly: pl.DataFrame = pl.read_parquet(cache)
    else:
        quarterly = build_quarterly(tushare_dir)
        quarterly.write_parquet(cache)
    return FinData(quarterly, dates, symbols)


def load_dividend(tushare_dir: Path, dates: list[str], symbols: list[str]) -> np.ndarray:
    """每股税前现金分红，记在除息日（只算已实施的）"""
    frames: list[pl.DataFrame] = []
    for p in (tushare_dir / "dividend").glob("*.parquet"):
        d: pl.DataFrame = pl.read_parquet(p)
        if d.height and "ex_date" in d.columns:
            frames.append(d.select(["ts_code", "div_proc", "ex_date", pl.col("cash_div_tax").cast(pl.Float64)]))
    df: pl.DataFrame = pl.concat(frames).filter((pl.col("div_proc") == "实施") & pl.col("ex_date").is_not_null()) \
        .unique(["ts_code", "ex_date"])
    d_idx: dict[str, int] = {d.replace("-", ""): i for i, d in enumerate(dates)}
    s_idx: dict[str, int] = {f"{s[2:]}.{s[:2]}": j for j, s in enumerate(symbols)}
    out: np.ndarray = np.zeros((len(dates), len(symbols)))
    for code, ex, cash in df.select(["ts_code", "ex_date", "cash_div_tax"]).iter_rows():
        i, j = d_idx.get(ex), s_idx.get(code)
        if i is not None and j is not None and cash:
            out[i, j] += cash
    return out


# ----------------------------------------------------------------------
# 因子
# ----------------------------------------------------------------------
def fin_factor(name: str, category: str):
    def wrap(fn: Callable[[Panel], np.ndarray]) -> Callable[[Panel], np.ndarray]:
        FACTORS[name] = (category, fn)
        return fn
    return wrap


def F(p: Panel, name: str) -> np.ndarray:
    return p.fin.get(name)


def shares(p: Panel) -> np.ndarray:
    return p.basic["total_share"] * 1e4


def mv(p: Panel) -> np.ndarray:
    return p.basic["total_mv"] * 1e4


def raw_close(p: Panel) -> np.ndarray:
    return p.lvl(p.c)


def growth(x: np.ndarray, lag: np.ndarray) -> np.ndarray:
    return safe_div(x, lag) - 1


def yoy_d(x: np.ndarray, n: int = 252) -> np.ndarray:
    """按交易日滞后的增长率"""
    return growth(x, shift(x, n))


def yoy_q(p: Panel, ratio: Callable[[Callable[[str], np.ndarray]], np.ndarray], quarters: int = 4) -> np.ndarray:
    """按报告期滞后的增长率：ratio 接受一个取字段的函数，当期与 quarters 季前各算一次"""
    now = ratio(lambda n: p.fin.get(n))
    then = ratio(lambda n: p.fin.lag_q(n, quarters))
    return growth(now, then)


def roe_ttm(p: Panel) -> np.ndarray:
    return safe_div(F(p, "npp_ttm"), F(p, "se"))


def roa_ttm(p: Panel) -> np.ndarray:
    return safe_div(F(p, "np_ttm"), F(p, "ta"))


def gpm_ttm(p: Panel) -> np.ndarray:
    return safe_div(F(p, "rev_ttm") - F(p, "cost_ttm"), F(p, "rev_ttm"))


def npm_ttm(p: Panel) -> np.ndarray:
    return safe_div(F(p, "np_ttm"), F(p, "rev_ttm"))


def eps_ttm(p: Panel) -> np.ndarray:
    return safe_div(F(p, "npp_ttm"), shares(p))


# ---------------- 成长 ----------------
@fin_factor("peg_252d", "growth")
def _peg(p: Panel) -> np.ndarray:
    e = eps_ttm(p)
    return safe_div(safe_div(raw_close(p), e), yoy_d(e) * 100)


fin_factor("np_ttm_qoq", "growth")(lambda p: R(yoy_q(p, lambda g: g("np_ttm"), 1)))
fin_factor("yoy_net_profit", "growth")(lambda p: yoy_d(F(p, "np_ttm")))
fin_factor("yoy_ocf", "growth")(lambda p: R(yoy_d(F(p, "ocf_ttm"))))


@fin_factor("sa", "growth")
def _sa(p: Panel) -> np.ndarray:
    sg = yoy_d(safe_div(F(p, "rev_q"), shares(p)))
    return R(sg - shift(sg, 63))


fin_factor("gross_margin_qoq", "growth")(lambda p: R(growth(gpm_ttm(p), shift(gpm_ttm(p), 63))))


@fin_factor("pa", "growth")
def _pa(p: Panel) -> np.ndarray:
    roa = roa_ttm(p)
    pg = roa - shift(roa, 252)
    return R(pg - shift(pg, 63))


fin_factor("yoy_roa", "growth")(lambda p: R(yoy_d(roa_ttm(p))))
fin_factor("yoy_net_asset", "growth")(lambda p: R(yoy_d(F(p, "se"))))
fin_factor("yoy_revenue", "growth")(lambda p: yoy_d(F(p, "rev_ttm")))
fin_factor("yoy_roe", "growth")(lambda p: R(yoy_d(roe_ttm(p))))
fin_factor("yoy_total_asset", "growth")(lambda p: R(yoy_d(F(p, "ta"))))


@fin_factor("eaa", "growth")
def _eaa(p: Panel) -> np.ndarray:
    ega = yoy_d(F(p, "eps_q"))
    return R(ega - shift(ega, 63))


@fin_factor("eap", "growth")
def _eap(p: Panel) -> np.ndarray:
    e = F(p, "eps_q")
    egp = safe_div(e - shift(e, 252), raw_close(p))
    return R(egp - shift(egp, 63))


fin_factor("asset_growth_qoq", "growth")(lambda p: R(yoy_q(p, lambda g: g("ta"), 1)))


# ---------------- 质量 ----------------
fin_factor("roe_ttm_lag63d", "quality")(lambda p: shift(roe_ttm(p), 63))
fin_factor("debt_asset_ratio", "quality")(lambda p: safe_div(F(p, "tl_y"), F(p, "ta_y")))
fin_factor("eps_ttm", "quality")(lambda p: R(F(p, "eps_ttm")))
fin_factor("financial_leverage", "quality")(lambda p: R(safe_div(F(p, "ta"), F(p, "te"))))
fin_factor("gpm_ttm", "quality")(lambda p: R(gpm_ttm(p)))
fin_factor("icr", "quality")(lambda p: R(safe_div(F(p, "ebit_ttm"), F(p, "int_ttm"))))
fin_factor("income_tax_yoy", "quality")(lambda p: R(yoy_q(p, lambda g: g("tax_ttm"))))
fin_factor("np_to_inventory_yoy", "quality")(lambda p: R(yoy_q(p, lambda g: safe_div(g("np_q"), g("inv")))))
fin_factor("npm_q", "quality")(lambda p: R(safe_div(F(p, "np_q"), F(p, "rev_q"))))


@fin_factor("quality_composite", "quality")
def _qc(p: Panel) -> np.ndarray:
    cash_in = F(p, "ocf_in_ttm") + F(p, "inv_in_ttm")
    parts = [safe_div(F(p, "tp_ttm"), F(p, "ta")), safe_div(F(p, "np_ttm"), F(p, "te")),
             safe_div(F(p, "np_ttm"), F(p, "ta")), safe_div(cash_in, F(p, "ta")),
             safe_div(F(p, "tp_ttm"), F(p, "trev_ttm")), safe_div(F(p, "np_ttm"), cash_in)]
    stack = np.stack(parts)
    out = np.nansum(stack, axis=0)
    return np.where(np.all(np.isnan(stack), axis=0), np.nan, out)


fin_factor("ar_ap_to_revenue", "quality")(
    lambda p: R(safe_div(np.nan_to_num(F(p, "adv")) + np.nan_to_num(F(p, "contract")) - np.nan_to_num(F(p, "pre")),
                         F(p, "rev_ttm"))))
fin_factor("asset_turnover", "quality")(lambda p: R(safe_div(F(p, "rev_ttm"), F(p, "ta"))))
fin_factor("delta_current_ratio", "quality")(
    lambda p: R(safe_div(F(p, "ca"), F(p, "cl")) - shift(safe_div(F(p, "ca"), F(p, "cl")), 252)))


def de(p: Panel) -> np.ndarray:
    return safe_div(F(p, "tl"), F(p, "te"))


fin_factor("delta_de", "quality")(lambda p: R(de(p) - shift(de(p), 252)))
fin_factor("gpm_q", "quality")(lambda p: R(safe_div(F(p, "rev_q") - F(p, "cost_q"), F(p, "rev_q"))))
fin_factor("cash_profit_ratio", "quality")(
    lambda p: R(safe_div(F(p, "ocf_ttm") - F(p, "np_ttm"), F(p, "np_ttm"))))


def opm_ttm(p: Panel) -> np.ndarray:
    return safe_div(F(p, "op_ttm"), F(p, "rev_ttm"))


fin_factor("delta_opm", "quality")(lambda p: R(opm_ttm(p) - shift(opm_ttm(p), 252)))
fin_factor("eps_q", "quality")(lambda p: R(F(p, "eps_q")))
fin_factor("eps_y", "quality")(lambda p: R(F(p, "eps_y")))
fin_factor("delta_npm", "quality")(lambda p: R(npm_ttm(p) - shift(npm_ttm(p), 252)))
fin_factor("market_value_leverage", "quality")(lambda p: R(safe_div(mv(p) - F(p, "ncl"), mv(p))))
fin_factor("npm_y", "quality")(lambda p: R(safe_div(F(p, "np_y"), F(p, "rev_y"))))
fin_factor("opm_y", "quality")(lambda p: R(safe_div(F(p, "op_y"), F(p, "rev_y"))))
fin_factor("quick_ratio", "quality")(lambda p: safe_div(F(p, "ca_y") - np.nan_to_num(F(p, "inv_y")), F(p, "cl_y")))
fin_factor("delta_gpm", "quality")(lambda p: R(gpm_ttm(p) - shift(gpm_ttm(p), 252)))
fin_factor("gpm_y", "quality")(lambda p: R(safe_div(F(p, "rev_y") - F(p, "cost_y"), F(p, "rev_y"))))


def expenses_q(g: Callable[[str], np.ndarray]) -> np.ndarray:
    return np.nan_to_num(g("sell_q")) + np.nan_to_num(g("admin_q")) + np.nan_to_num(g("fin_q"))


fin_factor("np_to_total_expenses_yoy", "quality")(lambda p: R(yoy_q(p, lambda g: safe_div(g("np_q"), expenses_q(g)))))
fin_factor("np_to_deferred_tax_yoy", "quality")(lambda p: R(yoy_q(p, lambda g: safe_div(g("np_q"), g("dta")))))
fin_factor("roe_y", "quality")(lambda p: safe_div(F(p, "npp_y"), F(p, "se_y")))
fin_factor("roa_q", "quality")(lambda p: R(safe_div(F(p, "np_q"), F(p, "ta"))))
fin_factor("gpm_qoq", "quality")(lambda p: R(growth(gpm_ttm(p), shift(gpm_ttm(p), 63))))


def inv_turn(p: Panel) -> np.ndarray:
    return safe_div(F(p, "cost_ttm"), F(p, "inv"))


fin_factor("delta_inventory_turnover", "quality")(lambda p: R(inv_turn(p) - shift(inv_turn(p), 252)))
fin_factor("delta_roa", "quality")(lambda p: R(roa_ttm(p) - shift(roa_ttm(p), 252)))
fin_factor("fixed_asset_turnover", "quality")(lambda p: R(safe_div(F(p, "rev_ttm"), F(p, "fa"))))
fin_factor("npm_ttm", "quality")(lambda p: R(npm_ttm(p)))
fin_factor("opm_ttm", "quality")(lambda p: R(opm_ttm(p)))
fin_factor("receivable_turnover", "quality")(lambda p: R(safe_div(F(p, "rev_ttm"), F(p, "ar"))))
fin_factor("cfcr", "quality")(lambda p: R(safe_div(F(p, "ocf_ttm"), F(p, "int_ttm"))))


def cash_ratio(p: Panel) -> np.ndarray:
    return safe_div(np.nan_to_num(F(p, "cash")) + np.nan_to_num(F(p, "trad")), F(p, "cl"))


fin_factor("delta_cash_ratio", "quality")(lambda p: R(cash_ratio(p) - shift(cash_ratio(p), 252)))
fin_factor("lra_yoy", "quality")(lambda p: R(yoy_q(p, lambda g: g("ltr"))))
fin_factor("np_to_fixed_assets_yoy", "quality")(lambda p: R(yoy_q(p, lambda g: safe_div(g("np_q"), g("fa")))))
fin_factor("np_to_salary_yoy", "quality")(lambda p: R(yoy_q(p, lambda g: safe_div(g("np_ttm"), g("staff_ttm")))))
fin_factor("npm_q_qoq", "quality")(lambda p: R(yoy_q(p, lambda g: safe_div(g("np_q"), g("rev_q")), 1)))


@fin_factor("npm_tsh", "quality")
def _npm_tsh(p: Panel) -> np.ndarray:
    # 按定义原样："平均股本"用的是股东权益（定义本身的笔误，照做并在报告里标注）
    avg = (F(p, "te") + shift(F(p, "te"), 63)) / 2
    return R(safe_div(F(p, "npp_ttm"), avg))


fin_factor("npm_ttm_qoq", "quality")(lambda p: R(growth(npm_ttm(p), shift(npm_ttm(p), 63))))
fin_factor("cash_ratio", "quality")(lambda p: R(cash_ratio(p)))
fin_factor("current_ratio", "quality")(lambda p: safe_div(F(p, "ca_y"), F(p, "cl_y")))
fin_factor("de", "quality")(de)


def asset_turn(p: Panel) -> np.ndarray:
    return safe_div(F(p, "rev_ttm"), F(p, "ta"))


def quick(p: Panel) -> np.ndarray:
    return safe_div(F(p, "ca") - np.nan_to_num(F(p, "inv")), F(p, "cl"))


fin_factor("delta_asset_turnover", "quality")(lambda p: R(asset_turn(p) - shift(asset_turn(p), 252)))
fin_factor("delta_quick_ratio", "quality")(lambda p: R(quick(p) - shift(quick(p), 252)))
fin_factor("delta_roe", "quality")(lambda p: R(roe_ttm(p) - shift(roe_ttm(p), 252)))
fin_factor("inventory_turnover", "quality")(lambda p: R(inv_turn(p)))
fin_factor("roa_ttm", "quality")(lambda p: R(roa_ttm(p)))
fin_factor("roe_ttm", "quality")(roe_ttm)
fin_factor("tax_surcharge_yoy", "quality")(lambda p: R(yoy_q(p, lambda g: g("bts_ttm"))))
fin_factor("equity_turnover", "quality")(lambda p: R(safe_div(F(p, "rev_ttm"), F(p, "te"))))
fin_factor("expenses_to_equity_yoy", "quality")(lambda p: R(yoy_q(p, lambda g: safe_div(expenses_q(g), g("se")))))
fin_factor("roa_y", "quality")(lambda p: R(safe_div(F(p, "np_y"), F(p, "ta_y"))))
fin_factor("opt_tpro", "quality")(lambda p: R(safe_div(F(p, "op_q"), F(p, "tp_q"))))


# ---------------- 价值 ----------------
@fin_factor("dividend_yield_3y_avg", "value")
def _dy3(p: Panel) -> np.ndarray:
    paid = ts_sum(p.dividend, 735) if hasattr(p, "dividend") else np.nan
    return safe_div(paid / 3, raw_close(p))


@fin_factor("pegh5", "value")
def _pegh5(p: Panel) -> np.ndarray:
    eps_y = F(p, "eps_y")
    g5 = np.sign(safe_div(eps_y, shift(eps_y, 1260))) * np.abs(safe_div(eps_y, shift(eps_y, 1260))) ** 0.2 - 1
    return -R(safe_div(raw_close(p), g5 * F(p, "eps_ttm")))


fin_factor("etp5", "value")(lambda p: R(safe_div(ts_mean(F(p, "np_y"), 1260), ts_mean(mv(p), 1260))))
fin_factor("ncf_to_market", "value")(
    lambda p: safe_div(F(p, "fcf_fin_ttm") + F(p, "icf_ttm") + F(p, "ocf_ttm"), mv(p)))
fin_factor("fcf_to_market", "value")(lambda p: safe_div(F(p, "ocf_ttm") - F(p, "inv_out_ttm"), mv(p)))
fin_factor("ebitda_to_market", "value")(lambda p: safe_div(F(p, "ebitda_ttm"), mv(p)))
fin_factor("earnings_to_price", "value")(lambda p: safe_div(F(p, "npp_ttm"), mv(p)))
fin_factor("book_to_market", "value")(lambda p: safe_div(F(p, "se") + np.nan_to_num(F(p, "dta")), mv(p)))
fin_factor("earnings_cut_to_market", "value")(lambda p: safe_div(F(p, "np_dedt_ttm"), mv(p)))
fin_factor("ocf_to_market", "value")(lambda p: safe_div(F(p, "ocf_ttm"), mv(p)))
fin_factor("sales_to_market", "value")(lambda p: safe_div(F(p, "rev_q"), mv(p)))
