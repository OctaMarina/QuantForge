"""Candle Breakout Strategy (hashem-trader, Pine v5) - Pine rules with QuantForge execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._pine import PINE_TRADE_EXTRA_ROLES, PineAccount, PineBroker, pine_spec_account_rows
from ..base import (SignalSet, Strategy, StrategyConfig, check_choice, check_execution_settings, check_int,
                   check_positive)
from ..execution import SKIPPED_LONG_FLAT, SKIPPED_POSITION_OPEN, SKIPPED_RANGE_CONSUMED, CostModel
from ..inputs import BAR_INPUTS
from ..spec import FeatureSpec, IndicatorSpec, StrategySpec, param, parameters_from_config

DAY_US = 86_400_000_000.0
DIRECTIONS = ("pine", "long_flat")


def reference_candles(start_us, target_hour: int, target_minute: int) -> np.ndarray:
    """``isFirstCandle``: bar OPEN time is target_hour:target_minute UTC and the previous bar's is not."""
    minute = np.floor((np.asarray(start_us, float) % DAY_US) / 60_000_000.0).astype(np.int64)
    target = target_hour * 60 + target_minute
    first = minute == target
    first[1:] &= minute[:-1] != target
    if len(first):
        first[0] = False          # Pine compares with time[1], which does not exist on the first bar
    return first


@dataclass(frozen=True)
class CandleBreakoutConfig(StrategyConfig):
    target_hour: int = param(13, "Pine input `Target Hour (UTC)` (13).")
    target_minute: int = param(0, "Pine input `Target Minute` (0).")
    risk_reward: float = param(1.0, "Pine input `Risk:Reward Ratio` (1.0): target = close +/- risk * RR.")
    direction: str = param("pine", "'pine' (long and short) or 'long_flat' (spot adaptation).")
    initial_capital: float = param(10_000.0, "Declared in strategy(): initial_capital = 10000.")
    equity_pct: float = param(100.0, "Declared default_qty_type = percent_of_equity, default_qty_value = 100.")
    margin_pct: float = param(0.0, "Pine v5 default margin (0 = no funds check).")
    fee_bps: float = param(0.0, "Commission per fill in bps (Pine default 0).")
    slippage_ticks: int = param(0, "Slippage per fill in ticks (Pine default 0).")
    tick_size: float = param(0.01, "Price value of one tick.")
    execution: str = param("next_open", "Pine default order processing; only 'next_open' is supported.")

    def __post_init__(self):
        check_int("target_hour", self.target_hour, 0)
        check_int("target_minute", self.target_minute, 0)
        if self.target_hour > 23 or self.target_minute > 59:
            raise ValueError("target_hour must be <= 23 and target_minute <= 59")
        check_positive("risk_reward", self.risk_reward)
        check_positive("equity_pct", self.equity_pct)
        check_choice("direction", self.direction, DIRECTIONS)
        check_choice("execution", self.execution, ("next_open",))
        check_execution_settings(execution=self.execution, initial_capital=self.initial_capital,
                                 fee_bps=self.fee_bps, slippage_ticks=self.slippage_ticks, tick_size=self.tick_size)

    @property
    def account(self) -> PineAccount:
        return PineAccount(self.initial_capital, "percent_of_equity", self.equity_pct, self.margin_pct, self.margin_pct)


SPEC = StrategySpec(
    name="candle_breakout",
    title="Candle Breakout (hashem-trader, Pine v5)",
    description="Capture the high/low of the bar opening at 13:00 UTC; while flat, the first close above the high "
                "(below the low) enters long (short) with the stop at the opposite end of the range and the target at "
                "risk x RR beyond the signal close. One breakout per reference candle.",
    source="TradingView script YJjFy8kD (hashem-trader), Pine v5, sha256 dbce80ec...5f3120; see pine_sources.py",
    aliases=(),
    inputs=BAR_INPUTS,
    timestamp_rules=(
        "the reference candle is the bar whose OPEN time is 13:00:00 UTC (Pine hour(time, 'UTC')); feeds without "
        "such bars (e.g. 4h bars opening at 12:00/16:00, daily bars, event bars) never trade - structural "
        "incompatibility, not a zero-signal result",
        "next_open orders fill at the first trade of the next bar at/after the decision time",
    ),
    indicators=(IndicatorSpec("range", "high/low of the latest reference candle", "none before the first one",
                              "persists across bars (Pine var)", ("target_hour", "target_minute"),
                              ("range_high", "range_low")),),
    features=(FeatureSpec("range_high", True, "reference-candle high"),
              FeatureSpec("range_low", True, "reference-candle low"),
              FeatureSpec("range_width_rel", False, "(range_high - range_low) / close",
                          formula="(range_high - range_low) / close")),
    parameters=parameters_from_config(CandleBreakoutConfig),
    warmup="No indicator warm-up; the first candidate follows the first reference candle.",
    invalid_data=("a data break censors an open position and discards a pending order; the range state persists "
                  "(Pine `var`)",),
    entry_rules=("long: waiting and close > range_high and position flat -> entry + exit(stop=range_low, "
                 "limit=close + (close - range_low) * RR); waiting := false",
                 "short: waiting and close < range_low and position flat -> mirror image; waiting := false"),
    exit_rules=("bracket fixed at the signal bar, active from the fill (fill bar included)",),
    stateful_behavior=("a breakout while a position is open does not consume the range (Pine only resets `waiting` "
                       "inside the entry branch)", "a new reference candle re-arms the range",
                       "direction='long_flat' (spot adaptation): a short breakout consumes the range, opens nothing"),
    execution=pine_spec_account_rows(CandleBreakoutConfig().account, "v5", "declared capital 10,000 and 100 % of "
                                     "equity; v5 default margin 0") + ("market orders fill at the next bar's open",),
    limitations=("quantity rounding to the instrument's minimum size is not modelled (bounded, immaterial effect)",
                 "boxes, lines, alerts and the info table are not ported"),
)


class CandleBreakout(Strategy):
    name = "candle_breakout"
    config_class = CandleBreakoutConfig
    spec = SPEC
    trade_extra_roles = dict(PINE_TRADE_EXTRA_ROLES)

    def cost_model(self, config):
        return CostModel(config.fee_bps, config.slippage_ticks, config.tick_size)

    def min_segment_bars(self, config):
        return 2

    def compute_features(self, bars, config):
        first = reference_candles(bars.start_us, config.target_hour, config.target_minute) & bars.valid
        idx = np.where(first, np.arange(bars.n), -1)
        last = np.maximum.accumulate(idx) if bars.n else idx
        hi = np.where(last >= 0, bars.h[np.maximum(last, 0)], np.nan)
        lo = np.where(last >= 0, bars.l[np.maximum(last, 0)], np.nan)
        return {"range_high": hi, "range_low": lo, "reference_candle": first}

    def optional_features(self, bars, feats, config):
        return {"range_width_rel": (feats["range_high"] - feats["range_low"]) / bars.c}

    def generate_signals(self, bars, feats, config):
        """Rule-level candidates: closes outside the active range.  Whether the range is still armed and the account
        flat is position state, resolved in :meth:`simulate` (statuses ``skipped_range_consumed`` /
        ``skipped_position_open``)."""
        c, hi, lo = bars.c, feats["range_high"], feats["range_low"]
        with np.errstate(invalid="ignore"):
            longs = (c > hi) & bars.valid
            shorts = (c < lo) & bars.valid
        side = np.where(longs, 1, np.where(shorts, -1, 0)).astype(np.int8)
        return SignalSet(side, {"reference_candle": feats["reference_candle"]})

    def simulate(self, bars, feats, signals, config):
        br = PineBroker(bars, self.cost_model(config), config.account)
        side_at, ref = signals.entry_side, signals.extras["reference_candle"]
        # the box is read from the features: on the reference candle range_high/low equal that candle's high/low, and
        # a cross-venue run (quant_forge.strategy_testing.venue) can supply the signal venue's box there
        range_h, range_l = feats["range_high"], feats["range_low"]
        long_flat = config.direction == "long_flat"
        waiting, box_h, box_l = False, np.nan, np.nan
        for i in range(bars.n):
            if not bars.valid[i] or (i > 0 and not bars.adjacent[i]):
                br.data_break(i)
            if not bars.valid[i]:
                continue
            br.fill_pending(i)
            br.check_bracket(i)
            if ref[i]:
                box_h, box_l, waiting = range_h[i], range_l[i], True
            s = int(side_at[i])
            if s == 0:
                continue
            if not waiting:
                br.ledger.mark(i, SKIPPED_RANGE_CONSUMED)
                continue
            if br.position is not None:
                br.ledger.mark(i, SKIPPED_POSITION_OPEN)
                continue
            waiting = False
            c = bars.c[i]
            if s < 0 and long_flat:
                br.ledger.mark(i, SKIPPED_LONG_FLAT)
                continue
            if s > 0:
                bracket = (box_l, c + (c - box_l) * config.risk_reward)
            else:
                bracket = (box_h, c - (box_h - c) * config.risk_reward)
            br.submit(i, "entry", s, "ENTRY", bracket=bracket)
        return br.finish()
