"""What the testing package needs to know about each registered strategy beyond its spec: short label, family,
the spot (long/flat) adaptation, native timeframes, clock dependence (bar-type compatibility), EMA-seed variants and
the conceptually closest reference strategy.  Unknown (newly registered) strategies get conservative defaults."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import quant_forge.strategies as qs

DAY_US = 86_400_000_000

# compatibility statuses
COMPATIBLE = "compatible"
INCOMPATIBLE = "structurally incompatible"
ALTERED = "semantics not preserved"
INSUFFICIENT = "insufficient history"


@dataclass(frozen=True)
class StrategyInfo:
    name: str
    label: str
    family: str                                   # "reference" | "pine"
    has_shorts: bool                              # in its default (source) configuration
    spot_overrides: dict = field(default_factory=dict)     # long/flat adaptation (empty for long-only strategies)
    native_timeframes: tuple[str, ...] = ()       # BarConfig keys regarded as native
    native_note: str = ""
    seed_variants: tuple[str, ...] = ()           # EMA seeds to compare (ambiguous Pine initialisation)
    event_bars: str = COMPATIBLE                  # status on volume / dollar bars ("...: reason" for others)
    volume_bars: str | None = None                # override for volume bars only
    closest_reference: str | None = None          # conceptual nearest reference strategy (pine ports)

    @property
    def is_pine(self) -> bool:
        return self.family == "pine"


_TIME_ALL = ("time_30m", "time_1h", "time_4h", "time_1d")

CATALOG: dict[str, StrategyInfo] = {i.name: i for i in (
    StrategyInfo("rsi_cross_above", "RSI", "reference", False, {}, ("time_4h",),
                 "4h = timeframe of the earlier QuantForge research on this strategy"),
    StrategyInfo("donchian_breakout_continuation", "DONCHIAN", "reference", False, {}, ("time_4h",),
                 "4h = timeframe of the earlier QuantForge research (long-only default)"),
    StrategyInfo("tis_btc_momentum_confluence", "TIS", "reference", False, {}, ("time_4h",),
                 "4h with a 1D higher-timeframe confirmation",
                 event_bars=f"{ALTERED}: daily-candle confirmation on bars not aligned with UTC days"),
    StrategyInfo("supertrend_regime_confluence", "SUPERTREND", "reference", True, {"spot_long_flat": True},
                 ("time_4h",), "4h = timeframe of the earlier QuantForge research",
                 volume_bars=f"{ALTERED}: the volume filter compares near-constant bar volumes"),
    StrategyInfo("connors_3day_high_low", "CONNORS3D", "pine", False, {}, ("time_1d",),
                 "'3 day' pattern and '200-day' SMA: daily bars; other timeframes are transfers",
                 closest_reference="rsi_cross_above"),
    StrategyInfo("nr7_inside_day_long", "NR7ID", "pine", False, {}, ("time_1d",),
                 "NR7 and inside DAY: daily bars; other timeframes are transfers",
                 closest_reference="donchian_breakout_continuation"),
    StrategyInfo("vwap_mean_reversion_2candle", "VWAPMR", "pine", True, {"direction": "long_flat"},
                 ("time_30m", "time_1h"), "daily VWAP and New York night session imply intraday bars; the source "
                 "fixes no timeframe", seed_variants=("first", "sma"), closest_reference="rsi_cross_above"),
    StrategyInfo("liquidity_sweep_vwap_reversal", "SWEEP", "pine", True, {"direction": "long_flat"},
                 ("time_30m",), "intraday; the 09:30-16:00 session aligns with 30m bar opens only",
                 seed_variants=("first", "sma"),
                 event_bars=f"{INCOMPATIBLE}: requested daily levels and the session need calendar-aligned bars",
                 closest_reference="supertrend_regime_confluence"),
    StrategyInfo("obv_oscillator", "OBVOSC", "pine", True, {"direction": "long_flat"}, _TIME_ALL,
                 "the source fixes no timeframe: all time-bar timeframes treated as native",
                 volume_bars=f"{ALTERED}: OBV weights become near-constant bar volumes",
                 closest_reference="supertrend_regime_confluence"),
    StrategyInfo("candle_breakout", "CANDLEBO", "pine", True, {"direction": "long_flat"}, ("time_30m", "time_1h"),
                 "needs a bar opening at 13:00 UTC (30m and 1h bars)",
                 event_bars=f"{INCOMPATIBLE}: no bar opens exactly at 13:00 UTC on event bars",
                 closest_reference="donchian_breakout_continuation"),
)}


def strategy_info(name) -> StrategyInfo:
    name = qs.get_strategy(name).name
    if name in CATALOG:
        return CATALOG[name]
    st = qs.get_strategy(name)
    has_shorts = bool(getattr(st.default_config(), "allow_shorts", False))
    return StrategyInfo(name, name.upper()[:12], "other", has_shorts)


def resolve_strategies(strategies="all") -> list[str]:
    """``"all"`` (registry order), one name / enum member, or a sequence of them -> canonical names."""
    if strategies in (None, "all"):
        return qs.list_strategies()
    if isinstance(strategies, str) or not hasattr(strategies, "__iter__"):
        strategies = [strategies]
    return list(dict.fromkeys(qs.get_strategy(s).name for s in strategies))


def label_of(name: str) -> str:
    return strategy_info(name).label


def compatibility(name: str, bar_key: str, bars: pd.DataFrame | None, *, min_bars: int = 0) -> tuple[str, str]:
    """``(status, reason)`` of strategy ``name`` on a bar configuration (``BarConfig.key``) and its data."""
    info = strategy_info(name)
    event = not bar_key.startswith("time_")
    if event:
        status = info.volume_bars if (bar_key.startswith("volume_") and info.volume_bars) else info.event_bars
        if status != COMPATIBLE:
            s, _, reason = status.partition(": ")
            return s, reason
    if bars is None or len(bars) == 0:
        return INSUFFICIENT, "no bars"
    start = bars["bar_start_us"].to_numpy(np.int64)
    minute = (start % DAY_US) // 60_000_000
    if name == "candle_breakout":
        cfg = qs.get_strategy(name).default_config()
        if not (minute == cfg.target_hour * 60 + cfg.target_minute).any():
            return INCOMPATIBLE, "no bar opens at 13:00 UTC (the reference candle never exists)"
    if name == "liquidity_sweep_vwap_reversal":
        cfg = qs.get_strategy(name).default_config()
        if not ((minute >= cfg.session_start_minute) & (minute < cfg.session_end_minute)).any():
            return INCOMPATIBLE, "no bar opens inside the 09:30-16:00 UTC session"
    if len(bars) < min_bars:
        return INSUFFICIENT, f"{len(bars)} bars < {min_bars} required (warm-up + pre-roll)"
    return COMPATIBLE, ""


def timeframe_role(name: str, bar_key: str) -> str:
    """``native`` / ``transfer`` / ``event-bar`` for reporting."""
    if not bar_key.startswith("time_"):
        return "event-bar"
    return "native" if bar_key in strategy_info(name).native_timeframes else "transfer"
