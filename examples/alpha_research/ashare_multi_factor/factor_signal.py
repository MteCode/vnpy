"""
规则法多因子合成

不依赖机器学习模型，直接把多个因子合成为一个选股信号，是传统多因子框架
（打分法）的实现。适合作为机器学习模型的基线对照，也便于理解每个因子的贡献。

流程：
1. 对每个因子做横截面排序归一化（rank normalize），消除量纲和异常值的影响
2. 确定每个因子的权重
   * equal 模式：使用ashare_dataset.FACTOR_DIRECTIONS中的方向先验，等权合成
   * ic    模式：在训练集上计算每个因子的RankIC，用IC作为权重（方向由数据决定）
3. 加权求和得到综合打分，即策略使用的signal
"""

import polars as pl

from vnpy.alpha import AlphaDataset, Segment


def cs_rank_normalize(df: pl.DataFrame, names: list[str]) -> pl.DataFrame:
    """横截面排序归一化，将每个因子映射到[-0.5, 0.5]区间"""
    exprs: list[pl.Expr] = []

    for name in names:
        col: pl.Expr = pl.col(name).fill_nan(None)

        rank: pl.Expr = col.rank().over("datetime")
        count: pl.Expr = col.is_not_null().sum().over("datetime")

        exprs.append(
            pl.when(count > 1)
            .then((rank - 1) / (count - 1) - 0.5)
            .otherwise(0.0)
            .alias(name)
        )

    return df.with_columns(exprs)


def slice_by_date(df: pl.DataFrame, start: str, end: str) -> pl.DataFrame:
    """按日期区间切片"""
    return df.filter(
        (pl.col("datetime") >= pl.lit(start).str.to_datetime("%Y-%m-%d"))
        & (pl.col("datetime") <= pl.lit(end).str.to_datetime("%Y-%m-%d"))
    )


def calculate_ic_on_df(df: pl.DataFrame, names: list[str]) -> pl.DataFrame:
    """
    在给定数据上计算各因子的RankIC

    与calculate_factor_ic的区别是直接吃DataFrame而不是数据集的某个固定段，
    滚动训练需要用任意日期窗口做训练集。
    """
    valid: list[str] = [n for n in names if n in df.columns]

    ranked: pl.DataFrame = cs_rank_normalize(df, valid + ["label"])

    daily_ic: pl.DataFrame = ranked.group_by("datetime").agg([
        pl.corr(pl.col(n), pl.col("label")).alias(n) for n in valid
    ])

    records: list[dict] = []

    for name in valid:
        series: pl.Series = daily_ic[name].drop_nulls().drop_nans()
        if series.is_empty():
            continue

        ic_mean: float = float(series.mean())
        ic_std: float = float(series.std()) if len(series) > 1 else 0.0

        records.append({
            "factor": name,
            "ic": ic_mean,
            "ir": ic_mean / ic_std if ic_std else 0.0,
            "days": len(series),
        })

    ic_df: pl.DataFrame = pl.DataFrame(records)
    if ic_df.is_empty():
        return ic_df

    return ic_df.sort(pl.col("ic").abs(), descending=True)


def compose_signal_on_df(
    df: pl.DataFrame,
    weights: dict[str, float]
) -> pl.DataFrame:
    """按给定权重把因子合成为信号"""
    names: list[str] = [n for n in weights if n in df.columns]
    if not names:
        raise ValueError("数据中找不到任何待合成的因子列")

    ranked: pl.DataFrame = cs_rank_normalize(df, names)

    total: float = sum(abs(w) for w in weights.values())

    score: pl.Expr = sum(
        (pl.col(n).fill_null(0.0) * weights[n] for n in names),
        start=pl.lit(0.0)
    ) / total

    return (
        ranked
        .with_columns(score.alias("signal"))
        .select(["datetime", "vt_symbol", "signal"])
        .drop_nulls()
        .sort(["datetime", "vt_symbol"])
    )


def calculate_factor_ic(
    dataset: AlphaDataset,
    names: list[str],
    segment: Segment = Segment.TRAIN
) -> pl.DataFrame:
    """
    计算各因子在指定数据段上的RankIC

    Returns
    -------
    pl.DataFrame
        包含factor（因子名）、ic（RankIC均值）、ir（IC均值/IC标准差）、
        icir_t（t统计量）四列，按IC绝对值降序排列
    """
    df: pl.DataFrame = dataset.fetch_learn(segment)

    valid_names: list[str] = [name for name in names if name in df.columns]

    ranked: pl.DataFrame = cs_rank_normalize(df, valid_names + ["label"])

    # 逐日计算因子排序值与标签排序值的相关系数
    daily_ic: pl.DataFrame = ranked.group_by("datetime").agg([
        pl.corr(pl.col(name), pl.col("label")).alias(name)
        for name in valid_names
    ])

    records: list[dict] = []

    for name in valid_names:
        series: pl.Series = daily_ic[name].drop_nulls().drop_nans()

        if series.is_empty():
            continue

        ic_mean: float = float(series.mean())
        ic_std: float = float(series.std()) if len(series) > 1 else 0.0
        ir: float = ic_mean / ic_std if ic_std else 0.0

        records.append({
            "factor": name,
            "ic": ic_mean,
            "ir": ir,
            "icir_t": ir * (len(series) ** 0.5),
            "days": len(series)
        })

    ic_df: pl.DataFrame = pl.DataFrame(records)

    if ic_df.is_empty():
        return ic_df

    return ic_df.sort(pl.col("ic").abs(), descending=True)


def calculate_composite_signal(
    dataset: AlphaDataset,
    segment: Segment,
    directions: dict[str, int],
    method: str = "ic",
    min_abs_ic: float = 0.005
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    合成多因子信号

    Parameters
    ----------
    dataset : AlphaDataset
        已完成prepare_data和process_data的数据集
    segment : Segment
        生成信号的数据段，回测时使用Segment.TEST
    directions : dict[str, int]
        因子方向先验，同时也用于确定参与合成的因子列表
    method : str
        equal使用方向先验等权合成，ic使用训练集RankIC加权合成
    min_abs_ic : float
        ic模式下的因子筛选阈值，IC绝对值低于该值的因子不参与合成

    Returns
    -------
    tuple[pl.DataFrame, pl.DataFrame]
        (信号数据, 因子权重明细)
    """
    df: pl.DataFrame = dataset.fetch_infer(segment)

    names: list[str] = [name for name in directions if name in df.columns]
    if not names:
        raise ValueError("数据集中找不到任何待合成的因子列，请检查因子名称")

    # 确定因子权重
    if method == "equal":
        weights: dict[str, float] = {name: float(directions[name]) for name in names}
        weight_df: pl.DataFrame = pl.DataFrame({
            "factor": names,
            "weight": [weights[name] for name in names]
        })
    else:
        ic_df: pl.DataFrame = calculate_factor_ic(dataset, names, Segment.TRAIN)

        if ic_df.is_empty():
            raise ValueError("训练集上无法计算因子IC，请检查数据区间设置")

        ic_df = ic_df.filter(pl.col("ic").abs() >= min_abs_ic)

        if ic_df.is_empty():
            raise ValueError(f"没有因子的IC绝对值达到{min_abs_ic}，请降低min_abs_ic阈值")

        weights = dict(zip(ic_df["factor"], ic_df["ic"], strict=True))
        names = list(weights.keys())
        weight_df = ic_df.select(["factor", "ic", "ir", "days"]).rename({"ic": "weight"})

    # 横截面归一化后加权求和
    ranked: pl.DataFrame = cs_rank_normalize(df, names)

    total_weight: float = sum(abs(w) for w in weights.values())

    score: pl.Expr = sum(
        (pl.col(name).fill_null(0.0) * weights[name] for name in names),
        start=pl.lit(0.0)
    ) / total_weight

    signal: pl.DataFrame = (
        ranked
        .with_columns(score.alias("signal"))
        .select(["datetime", "vt_symbol", "signal"])
        .drop_nulls()
        .sort(["datetime", "vt_symbol"])
    )

    return signal, weight_df
