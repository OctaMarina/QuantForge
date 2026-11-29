"""Larry Connors 3 Day High/Low Strategy (EdgeTools, Pine v5) - Pine rules with QuantForge execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._long_only import simulate_long_only
from .._pine import PineAccount, pine_spec_account_rows
from ..base import SignalSet, Strategy, StrategyConfig, check_execution_settings, check_int
from ..execution import CostModel
from ..indicators import sma
from ..inputs import BAR_INPUTS
from ..spec import FeatureSpec, IndicatorSpec, StrategySpec, param, parameters_from_config

EXIT_REASON = "CLOSE_ABOVE_SMA_FAST"


@dataclass(frozen=True)
class Connors3DayConfig(StrategyConfig):
    sma_trend_length: int = param(200, "Pine `ta.sma(close, 200)` trend filter length (>= 1).")
    sma_fast_length: int = param(5, "Pine `ta.sma(close, 5)` entry/exit average length (>= 1).")
    initial_capital: float = param(1_000_000.0, "Pine v5 default initial capital.")
    fee_bps: float = param(0.0, "Commission per fill in bps (the script sets none; Pine default 0).")
    slippage_ticks: int = param(0, "Slippage per fill in ticks (Pine default 0).")
    tick_size: float = param(0.01, "Price value of one tick.")
    execution: str = param("next_open", "'next_open' (Pine default order processing) or 'signal_close'.")

    def __post_init__(self):
        check_int("sma_trend_length", self.sma_trend_length, 1)
        check_int("sma_fast_length", self.sma_fast_length, 1)
        check_execution_settings(execution=self.execution, initial_capital=self.initial_capital,
                                 fee_bps=self.fee_bps, slippage_ticks=self.slippage_ticks, tick_size=self.tick_size)

    @property
    def account(self) -> PineAccount:
        # Pine v5 language defaults: strategy.fixed, 1 unit, margin 0 (no funds check)
        return PineAccount(self.initial_capital, "fixed", 1.0, 0.0, 0.0)


SPEC = StrategySpec(
    name="connors_3day_high_low",
    title="Larry Connors 3 Day High/Low (EdgeTools, Pine v5)",
    description="Long-only pullback: close above SMA(200) and below SMA(5) after three consecutive bars with lower "
                "highs AND lower lows; exit when the close is above SMA(5).",
    source="TradingView script 2DMs2jT9 (EdgeTools), Pine v5, sha256 c1ac15ff...163268; see pine_sources.py",
    aliases=(),
    inputs=BAR_INPUTS,
    timestamp_rules=("bar_start_us strictly increasing; decision time = max(bar_end, bar_available, decision_time)",
                     "next_open orders fill at the first trade of the next bar at/after the decision time"),
    indicators=(
        IndicatorSpec("sma_trend", "Pine ta.sma(close, 200)", "NaN until 200 closes", "restarted per segment",
                      ("sma_trend_length",), ("sma_trend",)),
        IndicatorSpec("sma_fast", "Pine ta.sma(close, 5)", "NaN until 5 closes", "restarted per segment",
                      ("sma_fast_length",), ("sma_fast",)),
    ),
    features=(
        FeatureSpec("sma_trend", True, "SMA(200) of close on the signal bar"),
        FeatureSpec("sma_fast", True, "SMA(5) of close on the signal bar"),
        FeatureSpec("trend_distance", False, "close / SMA(200) - 1", formula="close / sma_trend - 1"),
        FeatureSpec("fast_distance", False, "close / SMA(5) - 1", formula="close / sma_fast - 1"),
    ),
    parameters=parameters_from_config(Connors3DayConfig),
    warmup="SMA(200) defines the first candidate at segment offset sma_trend_length - 1 (the 3-bar pattern needs 4 bars).",
    invalid_data=("invalid bars never signal; a break restarts the SMAs, censors an open position and discards a "
                  "pending order (QuantForge convention; TradingView has no data breaks)",),
    entry_rules=("close > SMA(200) and close < SMA(5) and high[2] < high[3] and low[2] < low[3] and high[1] < high[2] "
                 "and low[1] < low[2] and high < high[1] and low < low[1]  ->  strategy.entry('Buy', long)",),
    exit_rules=("close > SMA(5)  ->  strategy.close('Buy') (market order, next open)",),
    stateful_behavior=("pyramiding 1: an entry call while long creates no order",
                       "strategy.close without an open trade has no effect",
                       "the exit is evaluated on the fill bar's close"),
    execution=pine_spec_account_rows(Connors3DayConfig().account, "v5", "language defaults: strategy.fixed 1, "
                                     "1,000,000, margin 0") + ("market orders fill at the next bar's open",),
    limitations=("chart drawings are not ported (no trading effect)",),
)


class Connors3DayHighLow(Strategy):
    name = "connors_3day_high_low"
    config_class = Connors3DayConfig
    spec = SPEC
    trade_extra_roles = {}

    def cost_model(self, config):
        return CostModel(config.fee_bps, config.slippage_ticks, config.tick_size)

    def min_segment_bars(self, config):
        return max(config.sma_trend_length, config.sma_fast_length, 4)

    def compute_features(self, bars, config):
        f = {k: np.full(bars.n, np.nan) for k in ("sma_trend", "sma_fast")}
        for idx in bars.segments():
            if bars.valid[idx].all():
                f["sma_trend"][idx] = sma(bars.c[idx], config.sma_trend_length)
                f["sma_fast"][idx] = sma(bars.c[idx], config.sma_fast_length)
        return f

    def optional_features(self, bars, feats, config):
        return {"trend_distance": bars.c / feats["sma_trend"] - 1, "fast_distance": bars.c / feats["sma_fast"] - 1}

    def generate_signals(self, bars, feats, config):
        h, l, c = bars.h, bars.l, bars.c
        h1, h2, h3 = bars.lag(h), bars.lag(bars.lag(h)), bars.lag(bars.lag(bars.lag(h)))
        l1, l2, l3 = bars.lag(l), bars.lag(bars.lag(l)), bars.lag(bars.lag(bars.lag(l)))
        slow, fast = feats["sma_trend"], feats["sma_fast"]
        with np.errstate(invalid="ignore"):
            buy = ((c > slow) & (c < fast) & (h2 < h3) & (l2 < l3) & (h1 < h2) & (l1 < l2) & (h < h1) & (l < l1))
            sell = c > fast
        reason = np.where(sell, EXIT_REASON, None).astype(object)
        return SignalSet(buy.astype(np.int8), {"exit_reason": reason})

    def simulate(self, bars, feats, signals, config):
        return simulate_long_only(bars, signals.entry_side > 0, signals.extras["exit_reason"],
                                  execution=config.execution, cost=self.cost_model(config),
                                  initial_capital=config.initial_capital, quantity_for=lambda i, eq: 1.0)
