"""
A股多因子数据集

基于vnpy.alpha的表达式引擎构建，覆盖A股市场中经过长期验证的七大类因子：

1. 动量反转类（Momentum / Reversal）
2. 波动率类（Volatility）
3. 流动性类（Liquidity）
4. 量价关系类（Price-Volume Correlation）
5. 趋势技术类（Trend / Technical）
6. 日内形态类（Intraday Pattern）
7. 市场风险类（Beta / Idiosyncratic Volatility）

所有因子只依赖日线量价数据（open/high/low/close/volume/turnover/vwap），
无需财务数据，可直接由AlphaLab.load_bar_df的输出计算。

注意：AlphaLab.load_bar_df会对每只股票的价格做首日归一化处理，
因此所有因子都必须写成比值或收益率形式，不能使用价格绝对值做横截面比较。
"""

import polars as pl

from vnpy.alpha import AlphaDataset
from vnpy.alpha.dataset.utility import DataProxy, register_functions


# 单日收益率表达式（多处复用）
RET1: str = "(close / ts_delay(close, 1) - 1)"

# 市场等权收益率表达式（用横截面均值近似市场组合）
MKT_RET: str = f"cs_mean({RET1})"


def ts_pct_rank(feature: DataProxy, window: int) -> DataProxy:
    """
    当前值在窗口内的百分位排名（并列取平均名次 ÷ 窗口长度）

    与 vnpy 的 ts_rank（逐窗口调 scipy percentileofscore）结果相同，快两个数量级
    """
    return DataProxy(feature.df.select(
        "datetime", "vt_symbol",
        (pl.col("data").rolling_rank(window, method="average").over("vt_symbol") / window).alias("data"),
    ))


register_functions([ts_pct_rank])

# 真实价格 = 实验室价格 × 换算系数（load_bar_df 的价格是后复权再除以首日收盘，open_interest 是当天不复权收盘价）。
# 截面比较价格水平的因子（Alpha101 里的 rank(open) 等）要用真实价格
REAL: str = "(open_interest / close)"

# 候选因子：不在现行 43 个里，run_walkforward.py --extra-factors 名字 加进模型做对比。
# 2026-11-06 由 factor_increment.py 选出：相对现行信号的增量 IC 在 2019-2020、2021-2022 都同号且显著，
# 只用日线（QMT 里能原样算）。原始定义见 factor_library.py / mining/mined_factors.json
EXTRA_FACTORS: dict[str, str] = {
    "a101_3": f"-1 * ts_corr(cs_rank(open * {REAL}), cs_rank(volume), 10)",
    "a101_6": "-1 * ts_corr(open, volume, 10)",
    "a101_7": (
        "(ts_mean(volume, 20) < volume) * (-1 * ts_pct_rank(abs(ts_delta(close, 7)), 60) * sign(ts_delta(close, 7)))"
        " - (ts_mean(volume, 20) >= volume)"
    ),
    "a101_12": f"-1 * sign(ts_delta(volume, 1)) * ts_delta(close, 1) * {REAL}",
    "a101_14": f"-1 * cs_rank(ts_delta({RET1}, 3)) * ts_corr(open, volume, 10)",
    # RSRS：18 日最低价对最高价回归的斜率，相对自身 200 日均值的标准分
    "rsrs": (
        "(ts_corr(low, high, 18) * ts_std(low, 18) / ts_std(high, 18)"
        " - ts_mean(ts_corr(low, high, 18) * ts_std(low, 18) / ts_std(high, 18), 200))"
        " / ts_std(ts_corr(low, high, 18) * ts_std(low, 18) / ts_std(high, 18), 200)"
    ),
    "mined_01": "ts_std(high / low, 60) * ts_corr(ts_mean(close, 20) - high, volume, 10)",
    "mined_05": "ts_std(high / low, 10) * ts_corr(ts_mean(high, 20) - high, volume, 5)",
    "mined_06": "ts_std(high / low, 60) * ts_corr(ts_mean(high, 20) - high, volume, 20)",
}


class AShareMultiFactor(AlphaDataset):
    """A股日频多因子数据集"""

    def __init__(
        self,
        df: pl.DataFrame,
        train_period: tuple[str, str],
        valid_period: tuple[str, str],
        test_period: tuple[str, str],
        label_horizon: int = 5,
        extra_factors: list[str] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        df : pl.DataFrame
            由AlphaLab.load_bar_df加载的行情数据
        train_period : tuple[str, str]
            训练集起止日期
        valid_period : tuple[str, str]
            验证集起止日期
        test_period : tuple[str, str]
            测试集起止日期
        label_horizon : int
            标签的持有期（交易日），默认5日
        extra_factors : list[str] | None
            额外加入的候选因子（EXTRA_FACTORS 的键），默认不加
        """
        super().__init__(
            df=df,
            train_period=train_period,
            valid_period=valid_period,
            test_period=test_period,
        )

        self.label_horizon: int = label_horizon

        self._add_momentum_features()
        self._add_volatility_features()
        self._add_liquidity_features()
        self._add_corr_features()
        self._add_trend_features()
        self._add_intraday_features()
        self._add_risk_features()

        for name in extra_factors or []:
            self.add_feature(name, EXTRA_FACTORS[name])

        # 标签：T+1收盘买入、T+1+horizon收盘卖出的收益率
        # 回测引擎在T日收盘发单、T+1日开盘成交，因此标签从T+1开始计算，避免前视偏差
        self.set_label(
            f"ts_delay(close, {-(label_horizon + 1)}) / ts_delay(close, -1) - 1"
        )

    # ------------------------------------------------------------------
    # 1. 动量反转类
    # ------------------------------------------------------------------
    def _add_momentum_features(self) -> None:
        """A股短周期反转效应显著，中长周期存在弱动量"""
        for w in [1, 5, 10, 20, 60, 120]:
            self.add_feature(f"ret_{w}", f"close / ts_delay(close, {w}) - 1")

        # 剔除最近一个月的中期动量（经典12-1动量的日频版本）
        self.add_feature("mom_120_20", "ts_delay(close, 20) / ts_delay(close, 120) - 1")

        # 风险调整后的动量（收益除以波动，排序结果与ret_20不同）
        self.add_feature(
            "sharpe_mom_20",
            f"(close / ts_delay(close, 20) - 1) / (ts_std({RET1}, 20) + 1e-12)"
        )

    # ------------------------------------------------------------------
    # 2. 波动率类
    # ------------------------------------------------------------------
    def _add_volatility_features(self) -> None:
        """低波动异象：高波动股票长期收益反而更低"""
        for w in [5, 20, 60]:
            self.add_feature(f"vol_{w}", f"ts_std({RET1}, {w})")

        # 日均振幅
        self.add_feature("amp_20", "ts_mean((high - low) / ts_delay(close, 1), 20)")

        # 彩票效应：过去20日最大单日涨幅越高，未来收益越低
        self.add_feature("max_ret_20", f"ts_max({RET1}, 20)")
        self.add_feature("min_ret_20", f"ts_min({RET1}, 20)")

        # 上行波动占比（近似收益分布偏度）
        self.add_feature(
            "updown_vol_20",
            f"ts_sum(ts_greater({RET1}, 0), 20) / (ts_sum(ts_abs({RET1}), 20) + 1e-12)"
        )

    # ------------------------------------------------------------------
    # 3. 流动性类
    # ------------------------------------------------------------------
    def _add_liquidity_features(self) -> None:
        """成交额与非流动性，在A股上兼具规模和关注度的代理作用"""
        # 对数成交额（小市值 / 低关注度代理）
        self.add_feature("ln_amount_20", "ts_log(ts_mean(turnover, 20) + 1)")

        # 量能相对强度（量比）
        self.add_feature("amount_ratio_5", "ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 1e-12)")
        self.add_feature("volume_ratio", "volume / (ts_mean(volume, 20) + 1e-12)")

        # Amihud非流动性指标（乘以1e8避免数值过小）
        self.add_feature(
            "illiq_20",
            f"ts_mean(ts_abs({RET1}) / (turnover + 1), 20) * 1e8"
        )

        # 成交量稳定性
        self.add_feature("vstd_20", "ts_std(volume, 20) / (ts_mean(volume, 20) + 1e-12)")

    # ------------------------------------------------------------------
    # 4. 量价关系类
    # ------------------------------------------------------------------
    def _add_corr_features(self) -> None:
        """量价配合度，衡量价格变动是否有成交量支撑"""
        self.add_feature("corr_pv_20", "ts_corr(close, volume, 20)")
        self.add_feature(
            "corr_rv_20",
            f"ts_corr({RET1}, volume / ts_delay(volume, 1), 20)"
        )

        # 成交量加权的价格波动（换手拥挤度）
        self.add_feature(
            "wvma_20",
            f"ts_std(ts_abs({RET1}) * volume, 20) / (ts_mean(ts_abs({RET1}) * volume, 20) + 1e-12)"
        )

    # ------------------------------------------------------------------
    # 5. 趋势技术类
    # ------------------------------------------------------------------
    def _add_trend_features(self) -> None:
        """均线乖离、通道位置与趋势强度"""
        for w in [5, 20, 60]:
            self.add_feature(f"bias_{w}", f"close / (ts_mean(close, {w}) + 1e-12) - 1")

        # KDJ中的RSV，衡量收盘价在近期通道中的位置
        self.add_feature(
            "rsv_20",
            "(close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 1e-12)"
        )

        # 线性回归斜率与拟合优度（趋势方向与趋势质量）
        self.add_feature("slope_20", "ts_slope(close, 20) / close")
        self.add_feature("rsqr_20", "ts_rsquare(close, 20)")
        self.add_feature("resi_20", "ts_resi(close, 20) / close")

        # RSI（用表达式实现，避免依赖TA-Lib）
        self.add_feature(
            "rsi_14",
            "ts_sum(ts_greater(close - ts_delay(close, 1), 0), 14)"
            " / (ts_sum(ts_abs(close - ts_delay(close, 1)), 14) + 1e-12)"
        )

        # 上涨天数占比
        # 注意：比较运算返回的是整型列，必须乘以1.0转成浮点，否则ts_mean会做整数运算恒等于0
        self.add_feature("up_ratio_20", "ts_mean((close > ts_delay(close, 1)) * 1.0, 20)")

    # ------------------------------------------------------------------
    # 6. 日内形态类
    # ------------------------------------------------------------------
    def _add_intraday_features(self) -> None:
        """隔夜跳空、日内收益与均价偏离，刻画资金行为"""
        # K线形态
        self.add_feature("kmid", "(close - open) / (open + 1e-12)")
        self.add_feature("klen", "(high - low) / (open + 1e-12)")
        self.add_feature("kup", "(high - ts_greater(open, close)) / (high - low + 1e-12)")
        self.add_feature("klow", "(ts_less(open, close) - low) / (high - low + 1e-12)")

        # 隔夜收益与日内收益的分解（A股隔夜/日内收益的截面差异明显）
        self.add_feature("gap_20", "ts_mean(open / ts_delay(close, 1) - 1, 20)")
        self.add_feature("intraday_20", "ts_mean(close / (open + 1e-12) - 1, 20)")

        # 收盘收益与成交均价收益之差，刻画尾盘拉抬 / 砸盘
        # 注意：不能直接写close / vwap，因为load_bar_df只对OHLC做了首日归一化、
        # 没有对vwap做同样处理，两者量纲不一致，相除得到的是股票初始价位而非日内位置
        self.add_feature("cvwap", f"{RET1} - (vwap / ts_delay(vwap, 1) - 1)")
        self.add_feature("cvwap_20", f"ts_mean({RET1} - (vwap / ts_delay(vwap, 1) - 1), 20)")

    # ------------------------------------------------------------------
    # 7. 市场风险类
    # ------------------------------------------------------------------
    def _add_risk_features(self) -> None:
        """市场Beta与特质波动率，低Beta和低特质波动在A股上同样有效"""
        self.add_feature(
            "beta_60",
            f"ts_cov({RET1}, {MKT_RET}, 60)"
            f" / (ts_std({MKT_RET}, 60) * ts_std({MKT_RET}, 60) + 1e-12)"
        )
        self.add_feature("corr_mkt_60", f"ts_corr({RET1}, {MKT_RET}, 60)")
        self.add_feature("ivol_60", f"ts_std({RET1} - {MKT_RET}, 60)")


# ----------------------------------------------------------------------
# 因子方向先验
# ----------------------------------------------------------------------
# 用于规则法（等权打分）合成信号时确定因子符号：
#   +1 表示因子值越大、未来收益越高
#   -1 表示因子值越大、未来收益越低
#
# 这里给出的是学术与业界对A股市场的常见先验（短期反转、低波动、
# 低关注度、彩票效应、低Beta等异象），并不保证在任意样本上都成立。
# 使用factor_signal.py中的IC加权模式，可以让符号和权重完全由训练集数据决定。
FACTOR_DIRECTIONS: dict[str, int] = {
    # 动量反转：短周期反转，中长周期弱动量
    "ret_1": -1,
    "ret_5": -1,
    "ret_10": -1,
    "ret_20": -1,
    "ret_60": 1,
    "ret_120": 1,
    "mom_120_20": 1,
    "sharpe_mom_20": -1,
    # 波动率：低波动异象、彩票效应
    "vol_5": -1,
    "vol_20": -1,
    "vol_60": -1,
    "amp_20": -1,
    "max_ret_20": -1,
    "min_ret_20": 1,
    "updown_vol_20": -1,
    # 流动性：低关注度溢价、非流动性溢价
    "ln_amount_20": -1,
    "amount_ratio_5": -1,
    "volume_ratio": -1,
    "illiq_20": 1,
    "vstd_20": -1,
    # 量价关系
    "corr_pv_20": -1,
    "corr_rv_20": -1,
    "wvma_20": -1,
    # 趋势技术：乖离回归
    "bias_5": -1,
    "bias_20": -1,
    "bias_60": -1,
    "rsv_20": -1,
    "slope_20": -1,
    "rsqr_20": -1,
    "resi_20": -1,
    "rsi_14": -1,
    "up_ratio_20": -1,
    # 日内形态
    "kmid": -1,
    "klen": -1,
    "kup": -1,
    "klow": 1,
    "gap_20": -1,
    "intraday_20": -1,
    "cvwap": -1,
    "cvwap_20": -1,
    # 市场风险：低Beta、低特质波动
    "beta_60": -1,
    "corr_mkt_60": -1,
    "ivol_60": -1,
}
