"""
遗传规划挖掘单因子

从 Qlib 格式的数据（qlib_cn_v3，等比后复权，含退市股；股票池 ashare_nost 已按时点剔除 ST，
并剔除科创板、北交所）载入日线面板，用遗传规划（符号回归）自动生成因子公式，
按 RankIC 进化，产出可读的公式。

防止数据挖掘偏差（最要紧）
--------------------------
试上万个公式，总有一些在历史上碰巧好看。所以数据严格分三段：
    挖掘 2016-2020    遗传规划只看这一段
    验证 2021-2022    方向一致、|t| > 3 才算通过
    测试 2023-2026    挖掘全程不碰，最后只报告一次
另外剔除与经典因子、与彼此高度相关（|相关| > 0.7）的公式，只留真正新的。

速度
----
Qlib 表达式引擎逐个算太慢（约2秒一个），这里一次性把数据载成"日期 × 股票"矩阵，
算子用 bottleneck 的滑动窗口在矩阵上算；进化时只抽 1500 只股票、隔天算 IC 打分，
入围的再用全市场复核。

标签：t+1 开盘买、t+6 开盘卖的收益，对齐5日调仓。

用法：
    python factor_mining.py                 # 默认种群400、25代
    python factor_mining.py --generations 10 --population 200   # 快速试跑
"""

import argparse
import json
import random
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import bottleneck as bn
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))


WINDOWS: tuple[int, ...] = (5, 10, 20, 60)
FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "vwap", "volume", "ret")

UNARY: tuple[str, ...] = ("neg", "abs", "slog", "sign", "cs_rank")
BINARY: tuple[str, ...] = ("add", "sub", "mul", "div")
TS: tuple[str, ...] = ("ts_mean", "ts_std", "ts_max", "ts_min", "ts_rank", "delta", "delay", "ts_sum")
TS2: tuple[str, ...] = ("ts_corr",)

SPLITS: dict[str, tuple[str, str]] = {
    "train": ("2016-01-01", "2020-12-31"),
    "valid": ("2021-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2026-11-05"),
}

# 2026-11-06 由实验室重新导出：含退市股（10-22 补进实验室），日线到 2026-11-05（tushare 续接、
# 修正了 miniQMT 时期没复权的除权日）。qlib_cn_v2（10-15 导出）没有退市股，用它算的 IC 有幸存者偏差。
QLIB_DATA: str = "D:/WorkSpace/alpha_lab/qlib_cn_v3"


def cache_dir(lab: str, sub: str, qlib_data: str) -> Path:
    """缓存与报告按数据版本分目录，换数据后不会读到旧面板"""
    out: Path = Path(lab) / sub / Path(qlib_data).name
    out.mkdir(parents=True, exist_ok=True)
    return out


# ----------------------------------------------------------------------
# 表达式树
# ----------------------------------------------------------------------
@dataclass
class Node:
    """表达式树节点。kind: field / unary / binary / ts / ts2"""

    kind: str
    op: str
    children: list["Node"] = field(default_factory=list)
    window: int = 0

    def __str__(self) -> str:
        if self.kind == "field":
            return self.op
        args: list[str] = [str(c) for c in self.children]
        if self.window:
            args.append(str(self.window))
        return f"{self.op}({', '.join(args)})"

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def depth(self) -> int:
        return 1 + max((c.depth() for c in self.children), default=0)

    def nodes(self) -> list["Node"]:
        out: list[Node] = [self]
        for c in self.children:
            out.extend(c.nodes())
        return out

    def copy(self) -> "Node":
        return Node(self.kind, self.op, [c.copy() for c in self.children], self.window)


def random_tree(rng: random.Random, depth: int) -> Node:
    """随机生成一棵树"""
    if depth <= 1 or rng.random() < 0.25:
        return Node("field", rng.choice(FIELDS))

    r: float = rng.random()
    if r < 0.45:
        return Node("ts", rng.choice(TS), [random_tree(rng, depth - 1)], rng.choice(WINDOWS))
    if r < 0.55:
        return Node("ts2", rng.choice(TS2),
                    [random_tree(rng, depth - 1), random_tree(rng, depth - 1)], rng.choice(WINDOWS[1:]))
    if r < 0.75:
        return Node("unary", rng.choice(UNARY), [random_tree(rng, depth - 1)])
    return Node("binary", rng.choice(BINARY), [random_tree(rng, depth - 1), random_tree(rng, depth - 1)])


def parse_formula(text: str) -> Node:
    """把 str(Node) 的输出解析回表达式树，用于从结果文件重建因子"""
    kinds: dict[str, str] = {**{o: "unary" for o in UNARY}, **{o: "binary" for o in BINARY},
                             **{o: "ts" for o in TS}, **{o: "ts2" for o in TS2}}
    pos: int = 0

    def parse() -> Node:
        nonlocal pos
        start: int = pos
        while pos < len(text) and (text[pos].isalnum() or text[pos] == "_"):
            pos += 1
        name: str = text[start:pos]
        if pos >= len(text) or text[pos] != "(":
            if name not in FIELDS:
                raise ValueError(f"未知字段 {name}：{text}")
            return Node("field", name)

        if name not in kinds:
            raise ValueError(f"未知算子 {name}：{text}")
        kind: str = kinds[name]
        pos += 1
        children: list[Node] = [parse()]
        if kind in ("binary", "ts2"):
            pos += 2                                                   # ", "
            children.append(parse())
        window: int = 0
        if kind in ("ts", "ts2"):
            pos += 2
            start = pos
            while text[pos].isdigit():
                pos += 1
            window = int(text[start:pos])
        if text[pos] != ")":
            raise ValueError(f"第 {pos} 个字符应为右括号：{text}")
        pos += 1
        return Node(kind, name, children, window)

    node: Node = parse()
    if pos != len(text):
        raise ValueError(f"公式末尾有多余内容：{text}")
    return node


def to_qlib(node: Node) -> str:
    """转写成 Qlib 表达式。截面排名 Qlib 表达式不支持，原样标出"""
    k, op, ch, w = node.kind, node.op, node.children, node.window
    if k == "field":
        return "($close/Ref($close,1)-1)" if op == "ret" else f"${op}"
    a: str = to_qlib(ch[0])
    if k == "unary":
        return {"neg": f"(-{a})", "abs": f"Abs({a})", "slog": f"(Sign({a})*Log(Abs({a})+1))",
                "sign": f"Sign({a})", "cs_rank": f"CSRank({a})"}[op]
    if k == "binary":
        b: str = to_qlib(ch[1])
        return {"add": f"({a}+{b})", "sub": f"({a}-{b})", "mul": f"({a}*{b})", "div": f"({a}/{b})"}[op]
    if k == "ts":
        return {"ts_mean": f"Mean({a},{w})", "ts_std": f"Std({a},{w})", "ts_max": f"Max({a},{w})",
                "ts_min": f"Min({a},{w})", "ts_rank": f"Rank({a},{w})", "delta": f"({a}-Ref({a},{w}))",
                "delay": f"Ref({a},{w})", "ts_sum": f"Sum({a},{w})"}[op]
    return f"Corr({a},{to_qlib(ch[1])},{w})"


# ----------------------------------------------------------------------
# 矩阵算子（时间在第0维）
# ----------------------------------------------------------------------
def shift(x: np.ndarray, n: int) -> np.ndarray:
    """向后移 n 天（取 n 天前的值），开头补 NaN"""
    out: np.ndarray = np.full_like(x, np.nan)
    if 0 < n < x.shape[0]:
        out[n:] = x[:-n]
    return out


def lead(x: np.ndarray, n: int) -> np.ndarray:
    """向前取 n 天后的值，末尾补 NaN。只用于构造标签"""
    out: np.ndarray = np.full_like(x, np.nan)
    if 0 < n < x.shape[0]:
        out[:-n] = x[n:]
    return out


def cs_rank(x: np.ndarray) -> np.ndarray:
    """截面排名，归一到 0~1"""
    r: np.ndarray = bn.nanrankdata(x, axis=1)
    n: np.ndarray = np.sum(~np.isnan(x), axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (r - 1) / np.maximum(n - 1, 1)


def ts_corr(a: np.ndarray, b: np.ndarray, w: int) -> np.ndarray:
    """
    滚动相关系数，只用两边都有值的日子

    两个序列各自跳过缺失值再算均值、方差，停牌缺口附近用到的日子就对不上，
    相关系数算偏——和 pandas 对拍时发现的。先把缺失对齐。
    """
    gap: np.ndarray = np.isnan(a) | np.isnan(b)
    a = np.where(gap, np.nan, a)
    b = np.where(gap, np.nan, b)
    mc: int = max(w // 2, 3)
    ma, mb = bn.move_mean(a, w, axis=0, min_count=mc), bn.move_mean(b, w, axis=0, min_count=mc)
    cov: np.ndarray = bn.move_mean(a * b, w, axis=0, min_count=mc) - ma * mb
    sa, sb = bn.move_std(a, w, axis=0, min_count=mc), bn.move_std(b, w, axis=0, min_count=mc)
    with np.errstate(invalid="ignore", divide="ignore"):
        out: np.ndarray = cov / (sa * sb)
    out[~np.isfinite(out)] = np.nan
    return np.clip(out, -1, 1)


def evaluate(node: Node, data: dict[str, np.ndarray]) -> np.ndarray:
    """在矩阵上求值"""
    k, op, w = node.kind, node.op, node.window
    if k == "field":
        return data[op]

    a: np.ndarray = evaluate(node.children[0], data)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if k == "unary":
            if op == "neg":
                return -a
            if op == "abs":
                return np.abs(a)
            if op == "slog":
                return np.sign(a) * np.log1p(np.abs(a))
            if op == "sign":
                return np.sign(a)
            return cs_rank(a)

        if k == "binary":
            b: np.ndarray = evaluate(node.children[1], data)
            if op == "add":
                return a + b
            if op == "sub":
                return a - b
            if op == "mul":
                return a * b
            out = a / np.where(np.abs(b) > 1e-12, b, np.nan)
            out[~np.isfinite(out)] = np.nan
            return out

        mc: int = max(w // 2, 2)
        if k == "ts":
            if op == "ts_mean":
                return bn.move_mean(a, w, axis=0, min_count=mc)
            if op == "ts_std":
                return bn.move_std(a, w, axis=0, min_count=mc)
            if op == "ts_max":
                return bn.move_max(a, w, axis=0, min_count=mc)
            if op == "ts_min":
                return bn.move_min(a, w, axis=0, min_count=mc)
            if op == "ts_rank":
                return bn.move_rank(a, w, axis=0, min_count=mc)
            if op == "ts_sum":
                return bn.move_sum(a, w, axis=0, min_count=mc)
            if op == "delay":
                return shift(a, w)
            return a - shift(a, w)

        return ts_corr(a, evaluate(node.children[1], data), w)


def daily_rank_ic(factor: np.ndarray, label: np.ndarray, rows: np.ndarray, min_count: int = 50) -> np.ndarray:
    """逐日 RankIC（只算 rows 指定的日子）"""
    f: np.ndarray = factor[rows].astype(np.float64)
    y: np.ndarray = label[rows]
    bad: np.ndarray = np.isnan(f) | np.isnan(y)
    f = np.where(bad, np.nan, f)
    y = np.where(bad, np.nan, y)

    rf, ry = bn.nanrankdata(f, axis=1), bn.nanrankdata(y, axis=1)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 全空的日子（数据开头），IC 记为 NaN
        rf = rf - np.nanmean(rf, axis=1, keepdims=True)
        ry = ry - np.nanmean(ry, axis=1, keepdims=True)

    with np.errstate(invalid="ignore", divide="ignore"):
        ic: np.ndarray = np.nansum(rf * ry, axis=1) / np.sqrt(np.nansum(rf ** 2, axis=1) * np.nansum(ry ** 2, axis=1))

    n: np.ndarray = np.sum(~bad, axis=1)
    ic[n < min_count] = np.nan
    return ic


def neutralize(factor: np.ndarray, z_rank: np.ndarray, buckets: int = 20) -> np.ndarray:
    """
    逐日剔除因子排名里能被 z（流动性排名）解释的部分

    不做这一步，遗传规划第一个挖出来的就是"成交量"——也就是小盘、低流动性
    效应，人尽皆知。打分前先剔掉它，逼着进化去找流动性以外的信息。

    分段线性剔除：每天按 z 分成若干组，组内对 z 回归取残差。单一线性回归只能
    剔掉线性部分，排名与流动性之间常是 S 形关系（测试里残差仍有 0.06 的秩相关）；
    只去组均值又剔不掉组内的变化（仍有 0.05）。分段回归对两者都有效。
    """
    rf: np.ndarray = cs_rank(factor)
    gap: np.ndarray = np.isnan(rf) | np.isnan(z_rank)
    # 先把空值换成0再转整数：np.where 两个分支都会算，NaN 转 int 会每次告警刷屏
    bucket: np.ndarray = np.minimum(np.nan_to_num(z_rank * buckets).astype(np.int32), buckets - 1)
    group: np.ndarray = np.where(gap, -1, bucket)

    out: np.ndarray = np.full_like(rf, np.nan)
    for g in range(buckets):
        mask: np.ndarray = group == g
        y: np.ndarray = np.where(mask, rf, np.nan)
        x: np.ndarray = np.where(mask, z_rank, np.nan)
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            ym: np.ndarray = y - np.nanmean(y, axis=1, keepdims=True)
            xm: np.ndarray = x - np.nanmean(x, axis=1, keepdims=True)
            beta: np.ndarray = np.nansum(xm * ym, axis=1, keepdims=True) / np.nansum(xm ** 2, axis=1, keepdims=True)
        # 组内再做一次线性剔除：只去组均值的话，组内因子仍随流动性高低变化
        out = np.where(mask, ym - np.nan_to_num(beta) * xm, out)

    return out


def ic_stats(ic: np.ndarray) -> dict:
    s: np.ndarray = ic[~np.isnan(ic)]
    if s.size < 20:
        return {"ic": np.nan, "icir": np.nan, "t": np.nan, "pos": np.nan, "n": int(s.size)}
    m, sd = float(s.mean()), float(s.std(ddof=1))
    return {"ic": m, "icir": m / sd if sd else np.nan, "t": m / sd * np.sqrt(s.size) if sd else np.nan,
            "pos": float((s > 0).mean()), "n": int(s.size)}


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
def load_panel(qlib_data: str, cache: Path) -> tuple[dict[str, np.ndarray], list, list[str]]:
    """从 Qlib 载入日线面板（日期 × 股票），并缓存成 npz"""
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        data = {k: z[k] for k in z.files if k not in ("dates", "symbols")}
        return data, list(z["dates"]), list(z["symbols"])

    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=qlib_data, region=REG_CN, kernels=4)

    fields: list[str] = ["$open", "$high", "$low", "$close", "$vwap", "$volume"]
    df = D.features(D.instruments("ashare_nost"), fields, start_time="2015-10-01", end_time=SPLITS["test"][1])
    df.columns = [f[1:] for f in fields]

    data: dict[str, np.ndarray] = {}
    wide = None
    for col in df.columns:
        wide = df[col].unstack(level="instrument").sort_index()
        data[col] = wide.to_numpy(dtype=np.float32)

    dates: list = [d.strftime("%Y-%m-%d") for d in wide.index]
    symbols: list[str] = list(wide.columns)

    np.savez(cache, dates=np.array(dates), symbols=np.array(symbols), **data)
    return data, dates, symbols


def prepare(data: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """派生字段与标签：日收益、t+1开盘到t+6开盘的收益"""
    close, opn = data["close"], data["open"]
    with np.errstate(invalid="ignore", divide="ignore"):
        data["ret"] = close / shift(close, 1) - 1
        label: np.ndarray = lead(opn, 6) / lead(opn, 1) - 1
    label[~np.isfinite(label)] = np.nan
    return data, label.astype(np.float32)


def classic_factors(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """用于判定"新不新"的经典因子：反转、动量、波动、量比、流动性、高点距离、量价相关、振幅、均价偏离"""
    c, v, h, lo, vw, r = (data[k] for k in ("close", "volume", "high", "low", "vwap", "ret"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "ret_5": c / shift(c, 5) - 1,
            "ret_20": c / shift(c, 20) - 1,
            "ret_60": c / shift(c, 60) - 1,
            "std_20": bn.move_std(r, 20, axis=0, min_count=10),
            "vol_ratio": v / bn.move_mean(v, 20, axis=0, min_count=10),
            "liquidity": np.log1p(bn.move_mean(v * vw, 20, axis=0, min_count=10)),
            "dist_high": c / bn.move_max(h, 60, axis=0, min_count=30),
            "corr_pv": ts_corr(c, v, 20),
            "amp_20": bn.move_mean((h - lo) / shift(c, 1), 20, axis=0, min_count=10),
            "vwap_bias": vw / c - 1,
        }


def sample_corr(a: np.ndarray, b: np.ndarray, rows: np.ndarray) -> float:
    """两个因子在若干天上的平均截面秩相关"""
    return float(np.nanmean(daily_rank_ic(a, b, rows)))


# ----------------------------------------------------------------------
# 遗传规划
# ----------------------------------------------------------------------
@dataclass
class Individual:
    tree: Node
    fitness: float = -np.inf
    ic: float = np.nan


def mutate(tree: Node, rng: random.Random, max_depth: int) -> Node:
    t: Node = tree.copy()
    target: Node = rng.choice(t.nodes())
    r: float = rng.random()
    if r < 0.4 or target.kind == "field":
        new: Node = random_tree(rng, max(2, max_depth - 2))
        target.kind, target.op, target.children, target.window = new.kind, new.op, new.children, new.window
    elif target.window and r < 0.7:
        target.window = rng.choice(WINDOWS)
    else:
        pool: tuple[str, ...] = {"unary": UNARY, "binary": BINARY, "ts": TS, "ts2": TS2}[target.kind]
        target.op = rng.choice(pool)
    return t


def crossover(a: Node, b: Node, rng: random.Random) -> Node:
    child: Node = a.copy()
    target: Node = rng.choice(child.nodes())
    donor: Node = rng.choice(b.nodes()).copy()
    target.kind, target.op, target.children, target.window = donor.kind, donor.op, donor.children, donor.window
    return child


def run_gp(
    data: dict, label: np.ndarray, rows: np.ndarray, z_rank: np.ndarray, args: argparse.Namespace
) -> list[Individual]:
    rng: random.Random = random.Random(args.seed)
    cache: dict[str, tuple[float, float]] = {}

    def score(ind: Individual) -> None:
        key: str = str(ind.tree)
        if key not in cache:
            if ind.tree.size() > args.max_nodes or ind.tree.depth() > args.max_depth:
                cache[key] = (-np.inf, np.nan)
            else:
                f: np.ndarray = evaluate(ind.tree, data)
                cov: float = float(np.mean(~np.isnan(f[rows])))
                resid: np.ndarray = neutralize(f[rows], z_rank[rows])
                ic: float = ic_stats(daily_rank_ic(resid, label[rows], np.arange(len(rows))))["ic"]
                if cov < 0.5 or not np.isfinite(ic):
                    cache[key] = (-np.inf, np.nan)
                else:
                    cache[key] = (abs(ic) - args.parsimony * ind.tree.size(), ic)
        ind.fitness, ind.ic = cache[key]

    pop: list[Individual] = [Individual(random_tree(rng, rng.randint(2, args.max_depth)))
                             for _ in range(args.population)]
    hof: dict[str, Individual] = {}

    def tournament() -> Individual:
        return max(rng.sample(pop, args.tournament), key=lambda i: i.fitness)

    for gen in range(args.generations):
        t0: float = time.time()
        for ind in pop:
            score(ind)
            if np.isfinite(ind.fitness):
                hof[str(ind.tree)] = ind

        pop.sort(key=lambda i: i.fitness, reverse=True)
        best: Individual = pop[0]
        print(f"{datetime.now():%H:%M:%S} | 第{gen + 1:>2}代 最优|IC| {abs(best.ic):.4f} "
              f"（{best.tree.size()}节点）用时 {time.time() - t0:5.1f}s，已评估 {len(cache)} 个公式："
              f"{str(best.tree)[:90]}", flush=True)

        elite: list[Individual] = pop[: max(1, args.population // 10)]
        nxt: list[Individual] = [Individual(e.tree.copy(), e.fitness, e.ic) for e in elite]
        while len(nxt) < args.population:
            r: float = rng.random()
            if r < 0.6:
                tree = crossover(tournament().tree, tournament().tree, rng)
            elif r < 0.9:
                tree = mutate(tournament().tree, rng, args.max_depth)
            else:
                tree = random_tree(rng, rng.randint(2, args.max_depth))
            nxt.append(Individual(tree))
        pop = nxt

    return sorted(hof.values(), key=lambda i: i.fitness, reverse=True)


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="遗传规划挖掘单因子")
    parser.add_argument("--qlib-data", default=QLIB_DATA)
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--population", type=int, default=400)
    parser.add_argument("--generations", type=int, default=25)
    parser.add_argument("--tournament", type=int, default=7)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--max-nodes", type=int, default=20)
    parser.add_argument("--parsimony", type=float, default=0.0003, help="每多一个节点扣的分，压制过长的公式")
    parser.add_argument("--sample-stocks", type=int, default=1500)
    parser.add_argument("--finalists", type=int, default=300, help="进化结束后拿去全市场复核的公式数")
    parser.add_argument("--max-corr", type=float, default=0.7)
    parser.add_argument("--keep", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--resave", action="store_true",
                        help="不重新挖掘，按 mined_factors.json 里入选的公式重新生成信号")
    return parser.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def save_signal(lab_path: str, name: str, f: np.ndarray, sign: float, rows: np.ndarray,
                dates: list, symbols: list[str]) -> None:
    """
    存成 vnpy 信号，方向统一成"越大越好"

    覆盖验证期和测试期：持仓数、调仓周期要在验证期里选，再到测试期跑一次。
    挖掘期不存——那一段的回测是自己考自己。
    """
    from vnpy.alpha import AlphaLab

    block: np.ndarray = (f[rows] * sign).astype(np.float64)
    rr, cc = np.nonzero(~np.isnan(block))
    days: list[datetime] = [datetime.strptime(dates[i], "%Y-%m-%d") for i in rows]
    AlphaLab(lab_path).save_signal(name, pl.DataFrame({
        "datetime": [days[i] for i in rr],
        "vt_symbol": [f"{symbols[j][2:]}.{'SSE' if symbols[j][:2] == 'SH' else 'SZSE'}" for j in cc],
        "signal": block[rr, cc],
    }).with_columns(pl.col("datetime").cast(pl.Datetime("us"))))


def resave(args: argparse.Namespace, data: dict, z_rank: np.ndarray, rows: np.ndarray,
           dates: list, symbols: list[str], out_dir: Path) -> None:
    """按结果文件里入选的公式重建因子并重新存信号"""
    result: dict = json.loads((out_dir / "mined_factors.json").read_text(encoding="utf-8"))
    for rec in result["selected"]:
        f: np.ndarray = neutralize(evaluate(parse_formula(rec["formula"]), data), z_rank)
        save_signal(args.lab, rec["name"], f, 1.0 if rec["train_ic"] > 0 else -1.0, rows, dates, symbols)
        log(f"{rec['name']} 已重存（{dates[rows[0]]} ~ {dates[rows[-1]]}）：{rec['formula']}")


def main() -> None:
    args: argparse.Namespace = parse_args()
    out_dir: Path = Path(args.lab) / "mining"
    out_dir.mkdir(parents=True, exist_ok=True)

    log("载入 Qlib 日线面板")
    data, dates, symbols = load_panel(args.qlib_data, cache_dir(args.lab, "mining", args.qlib_data) / "panel.npz")
    data, label = prepare(data)
    log(f"面板 {len(dates)} 天 × {len(symbols)} 只（ashare_nost，ST期间为空）")

    d: np.ndarray = np.array(dates)
    idx: dict[str, np.ndarray] = {k: np.flatnonzero((d >= a) & (d <= b)) for k, (a, b) in SPLITS.items()}
    signal_rows: np.ndarray = np.concatenate([idx["valid"], idx["test"]])

    if args.resave:
        resave(args, data, cs_rank(classic_factors(data)["liquidity"]), signal_rows, dates, symbols, out_dir)
        return

    # 进化用的抽样：1500 只股票、挖掘期隔天
    rng = np.random.default_rng(args.seed)
    cols: np.ndarray = np.sort(rng.choice(len(symbols), min(args.sample_stocks, len(symbols)), replace=False))
    sub: dict[str, np.ndarray] = {k: v[:, cols] for k, v in data.items()}
    sub_rows: np.ndarray = idx["train"][::2]

    classics: dict[str, np.ndarray] = classic_factors(data)
    z_rank: np.ndarray = cs_rank(classics["liquidity"])

    log(f"遗传规划：种群 {args.population}，{args.generations} 代，只用挖掘期 {SPLITS['train']}，"
        f"打分前剔除流动性")
    hof: list[Individual] = run_gp(sub, label[:, cols], sub_rows, z_rank[:, cols], args)
    log(f"进化结束，共评估 {len(hof)} 个有效公式，取前 {args.finalists} 个全市场复核")

    corr_rows: np.ndarray = idx["train"][::10]

    results: list[dict] = []
    kept: list[tuple[dict, np.ndarray]] = []
    for ind in hof[: args.finalists]:
        raw: np.ndarray = evaluate(ind.tree, data)
        f: np.ndarray = neutralize(raw, z_rank)
        tr = ic_stats(daily_rank_ic(f, label, idx["train"]))
        va = ic_stats(daily_rank_ic(f, label, idx["valid"]))
        rec: dict = {"formula": str(ind.tree), "qlib": to_qlib(ind.tree), "nodes": ind.tree.size(),
                     "raw_train_ic": ic_stats(daily_rank_ic(raw, label, idx["train"]))["ic"],
                     **{f"train_{k}": v for k, v in tr.items()}, **{f"valid_{k}": v for k, v in va.items()}}

        # 验证：方向一致、显著，而且验证期的 IC 不能比挖掘期衰减一半以上。
        # 只看 t 不够：全市场四千多只股票，t 动辄十几，t>3 几乎拦不住任何公式
        same_sign: bool = np.sign(tr["ic"]) == np.sign(va["ic"])
        stable: bool = abs(va["ic"]) >= 0.5 * abs(tr["ic"])
        rec["pass_valid"] = bool(same_sign and stable and abs(va["t"]) > 3)

        # 新不新：与经典因子、与已入选的都不能高度相关
        max_classic = max(((abs(sample_corr(f, c, corr_rows)), n) for n, c in classics.items()), default=(0, ""))
        max_kept = max((abs(sample_corr(f, g, corr_rows)) for _, g, _ in kept), default=0.0)
        rec["max_corr_classic"], rec["closest_classic"] = max_classic
        rec["max_corr_kept"] = max_kept
        rec["novel"] = bool(max_classic[0] < args.max_corr and max_kept < args.max_corr)

        results.append(rec)
        if rec["pass_valid"] and rec["novel"] and len(kept) < args.keep:
            kept.append((rec, f, raw))

    passed: int = sum(r["pass_valid"] for r in results)
    log(f"复核 {len(results)} 个：通过验证 {passed} 个，其中够新的入选 {len(kept)} 个")

    # 测试期只在最后对入选的报告一次
    final: list[dict] = []
    for n, (rec, f, raw) in enumerate(kept, 1):
        te = ic_stats(daily_rank_ic(f, label, idx["test"]))
        rec.update({f"test_{k}": v for k, v in te.items()})
        rec["test_raw_ic"] = ic_stats(daily_rank_ic(raw, label, idx["test"]))["ic"]
        rec["name"] = f"mined_{n:02d}"
        final.append(rec)

        # 存成信号：方向按挖掘期 IC 统一成"越大越好"
        save_signal(args.lab, rec["name"], f, 1.0 if rec["train_ic"] > 0 else -1.0, signal_rows, dates, symbols)

    (out_dir / "mined_factors.json").write_text(json.dumps(
        {"args": vars(args), "evaluated": len(hof), "finalists": results, "selected": final},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    print()
    print(f"{'名称':10s}{'挖掘IC':>9s}{'验证IC':>9s}{'验证t':>8s}{'测试IC':>9s}{'测试ICIR':>10s}{'测试t':>8s}"
          f"{'最像的经典因子':>18s}  公式")
    for r in final:
        closest: str = f"{r['closest_classic']}({r['max_corr_classic']:.2f})"
        print(f"{r['name']:10s}{r['train_ic']:>9.4f}{r['valid_ic']:>9.4f}{r['valid_t']:>8.1f}"
              f"{r['test_ic']:>9.4f}{r['test_icir']:>10.3f}{r['test_t']:>8.1f}{closest:>18s}  {r['formula']}")
    log(f"结果：{out_dir / 'mined_factors.json'}；信号 mined_01 ~ mined_{len(final):02d} 已存入实验室（验证期+测试期）")


if __name__ == "__main__":
    main()
