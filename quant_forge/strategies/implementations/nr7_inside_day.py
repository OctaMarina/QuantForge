"""NR7ID: Narrow Range + Inside Day, Long Only Strategy (ChartArt, Pine v2) - Pine rules with QuantForge execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._long_only import simulate_long_only
from .._pine import AFFORDABILITY_UNKNOWN, AFFORDABLE, PineAccount, pine_spec_account_rows
from ..base import SignalSet, Strategy, StrategyConfig, check_execution_settings, check_int
from ..execution import CostModel
from ..indicators import sma
from ..inputs import BAR_INPUTS
from ..results import ROLE_EXECUTION
from ..spec import FeatureSpec, IndicatorSpec, StrategySpec, param, parameters_from_config

EXIT_REASON = "BULLISH_BAR_CLOSE"
#: The Pine v1-v3 reference documents neither an initial-capital nor a margin default.  Entries whose notional exceeds
#: the lowest documented default capital of later versions (v4: 100,000) are flagged ``unknown``.
UNKNOWN_ABOVE_NOTIONAL = 100_000.0


@dataclass(frozen=True)
class Nr7InsideDayConfig(StrategyConfig):
    nr_length: int = param(7, "Narrow-range window: range < each of the previous nr_length - 1 ranges (Pine: 7).")
    ma_length: int = param(14, "Pine input `SMA Length` (default 14).")
    initial_capital: float = param(1_000_000.0, "Display capital only: undocumented for Pine v2 (see limitations).")
    fee_bps: float = param(0.0, "Commission per fill in bps (Pine default 0).")
    slippage_ticks: int = param(0, "Slippage per fill in ticks (Pine default 0).")
    tick_size: float = param(0.01, "Price value of one tick.")
    execution: str = param("next_open", "'next_open' (Pine default order processing) or 'signal_close'.")

    def __post_init__(self):
        check_int("nr_length", self.nr_length, 2)
        check_int("ma_length", self.ma_length, 1)
        check_execution_settings(execution=self.execution, initial_capital=self.initial_capital,
                                 fee_bps=self.fee_bps, slippage_ticks=self.slippage_ticks, tick_size=self.tick_size)

    @property
    def account(self) -> PineAccount:
        return PineAccount(self.initial_capital, "fixed", 1.0, 0.0, 0.0, unknown_above_notional=UNKNOWN_ABOVE_NOTIONAL)


SPEC = StrategySpec(
    name="nr7_inside_day_long",
    title="NR7ID: Narrow Range + Inside Day, Long Only (ChartArt, Pine v2)",
    description="Long when the bar is both NR7 (strictly narrower range than each of the previous six) and an inside "
                "bar (high < high[1] and low > low[1]), the bar is bullish and SMA(14) rises; exit on the next bullish "
                "close.",
    source="TradingView script Dln4aFaM (ChartArt), Pine v2, sha256 5290d523...b5c730e; see pine_sources.py",
    aliases=(),
    inputs=BAR_INPUTS,
    timestamp_rules=("bar_start_us strictly increasing; decision time = max(bar_end, bar_available, decision_time)",
                     "next_open orders fill at the first trade of the next bar at/after the decision time"),
    indicators=(
        IndicatorSpec("nr7", "range = high - low; range < range[k] for k = 1..6 (strict)", "needs 7 bars",
                      "restarted per segment", ("nr_length",), ("bar_range",)),
        IndicatorSpec("sma", "Pine sma(close, 14); ma_change = change(sma) > 0", "needs ma_length + 1 bars",
                      "restarted per segment", ("ma_length",), ("sma_value", "sma_change")),
    ),
    features=(
        FeatureSpec("bar_range", True, "high - low of the signal bar"),
        FeatureSpec("sma_value", True, "SMA(14) of close"),
        FeatureSpec("sma_change", True, "SMA(14) - SMA(14)[1]"),
        FeatureSpec("range_rel", False, "bar range / close", formula="bar_range / close"),
    ),
    parameters=parameters_from_config(Nr7InsideDayConfig),
    warmup="First candidate at segment offset max(nr_length - 1, ma_length).",
    invalid_data=("invalid bars never signal; a break restarts indicators, censors an open position and discards a "
                  "pending order (QuantForge convention)",),
    entry_rules=("NR7 and inside bar and open < close and change(SMA(14)) > 0  ->  strategy.entry('long', long)",
                 "the short side is commented out in the source (not enabled)"),
    exit_rules=("open < close  ->  strategy.close('long') (market order, next open)",),
    stateful_behavior=(
        "on the signal bar both calls are true (the entry requires open < close); flat at that moment, strategy.close "
        "has no open trade and no effect, so the entry fills next open and the earliest exit is the fill bar's close",
        "while long, a new signal creates no entry order (pyramiding 1) and the close call exits at the next open",
    ),
    execution=pine_spec_account_rows(Nr7InsideDayConfig().account, "v2", "1 unit documented; capital and margin "
                                     "undocumented for v1-v3, 1,000,000 used for display") +
    ("market orders fill at the next bar's open",
     f"entries with notional > {UNKNOWN_ABOVE_NOTIONAL:,.0f} are flagged affordability 'unknown'"),
    limitations=("bar colours / plotchar drawings are not ported (no trading effect)",),
)


class Nr7InsideDayLong(Strategy):
    name = "nr7_inside_day_long"
    config_class = Nr7InsideDayConfig
    spec = SPEC
    trade_extra_roles = {"affordability": ROLE_EXECUTION}

    def cost_model(self, config):
        return CostModel(config.fee_bps, config.slippage_ticks, config.tick_size)

    def min_segment_bars(self, config):
        return max(config.nr_length, config.ma_length + 1)

    def compute_features(self, bars, config):
        f = {k: np.full(bars.n, np.nan) for k in ("bar_range", "sma_value", "sma_change")}
        f["bar_range"] = np.where(bars.valid, bars.h - bars.l, np.nan)
        for idx in bars.segments():
            if bars.valid[idx].all():
                m = sma(bars.c[idx], config.ma_length)
                f["sma_value"][idx] = m
                f["sma_change"][idx] = np.r_[np.nan, np.diff(m)]
        return f

    def optional_features(self, bars, feats, config):
        return {"range_rel": feats["bar_range"] / bars.c}

    def generate_signals(self, bars, feats, config):
        rng = feats["bar_range"]
        nr = np.isfinite(rng)
        lagged = rng
        with np.errstate(invalid="ignore"):
            for _ in range(config.nr_length - 1):
                lagged = bars.lag(lagged)
                nr &= rng < lagged            # NaN (warm-up / break) compares False, as Pine's na comparisons
            inside = (bars.h < bars.lag(bars.h)) & (bars.l > bars.lag(bars.l))
            bullish = bars.o < bars.c
            entry = nr & inside & bullish & (feats["sma_change"] > 0)
        reason = np.where(bullish, EXIT_REASON, None).astype(object)
        return SignalSet(entry.astype(np.int8), {"exit_reason": reason})

    def simulate(self, bars, feats, signals, config):
        ledger = simulate_long_only(bars, signals.entry_side > 0, signals.extras["exit_reason"],
                                    execution=config.execution, cost=self.cost_model(config),
                                    initial_capital=config.initial_capital, quantity_for=lambda i, eq: 1.0)
        unknown = 0
        for t in ledger.trades:
            flag = AFFORDABILITY_UNKNOWN if t.qty * t.entry_price > UNKNOWN_ABOVE_NOTIONAL else AFFORDABLE
            t.extras["affordability"] = flag
            unknown += flag == AFFORDABILITY_UNKNOWN
        ledger.counters["entries_unknown"] = unknown
        return ledger
