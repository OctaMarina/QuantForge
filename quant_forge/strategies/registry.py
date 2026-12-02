"""Strategy registry and the public entry points."""

from __future__ import annotations

from typing import Any

import pandas as pd

from enum import Enum

from .base import Strategy
from .implementations import (CandleBreakout, Connors3DayHighLow, DonchianBreakoutContinuation,
                              LiquiditySweepVwapReversal, Nr7InsideDayLong, ObvOscillator, RsiCrossAbove,
                              SupertrendRegimeConfluence, TisMomentumConfluence, VwapMeanReversion2Candle)
from .results import StrategyResult
from .spec import StrategySpec

_STRATEGIES: dict[str, Strategy] = {}
_ALIASES: dict[str, str] = {}


def register(strategy: Strategy) -> None:
    if strategy.name in _STRATEGIES or strategy.name in _ALIASES:
        raise ValueError(f"strategy {strategy.name!r} is already registered")
    _STRATEGIES[strategy.name] = strategy
    for alias in strategy.aliases:
        if alias in _STRATEGIES or alias in _ALIASES:
            raise ValueError(f"alias {alias!r} is already registered")
        _ALIASES[alias] = strategy.name


def unregister(name: str) -> None:
    """Remove a strategy added with :func:`register`, with its aliases (plug-in and test strategies)."""
    strategy = _STRATEGIES.pop(name, None)
    if strategy is None:
        raise ValueError(f"strategy {name!r} is not registered")
    for alias in strategy.aliases:
        _ALIASES.pop(alias, None)


#: The four strategies of the reference notebook (behavioural oracle in tests/strategies/reference).
REFERENCE_STRATEGIES = ("rsi_cross_above", "donchian_breakout_continuation", "tis_btc_momentum_confluence",
                        "supertrend_regime_confluence")
#: TradingView ports (Pine rules with QuantForge execution); provenance in pine_sources.PINE_SOURCES.
PINE_STRATEGIES = ("connors_3day_high_low", "nr7_inside_day_long", "vwap_mean_reversion_2candle",
                   "liquidity_sweep_vwap_reversal", "obv_oscillator", "candle_breakout")

for _cls in (RsiCrossAbove, DonchianBreakoutContinuation, TisMomentumConfluence, SupertrendRegimeConfluence,
             Connors3DayHighLow, Nr7InsideDayLong, VwapMeanReversion2Candle, LiquiditySweepVwapReversal,
             ObvOscillator, CandleBreakout):
    register(_cls())


def list_strategies() -> list[str]:
    """Canonical names of the registered strategies."""
    return list(_STRATEGIES)


def get_strategy(name: str | Enum) -> Strategy:
    """Look a strategy up by ``Strategies`` member, canonical name or alias (e.g. ``strategy_432_btc``)."""
    if isinstance(name, Enum):
        name = name.value
    canonical = _ALIASES.get(name, name)
    try:
        return _STRATEGIES[canonical]
    except KeyError:
        raise ValueError(f"Unknown strategy {name!r}; choose one of {list_strategies()}") from None


def describe_strategy(name: str | Enum) -> StrategySpec:
    """The inspectable :class:`StrategySpec` of a strategy."""
    return get_strategy(name).spec


def run_strategy(df: pd.DataFrame, strategy: str | Enum, config=None, *, evaluate: bool = True,
                 features="all", context_columns=(), **overrides: Any) -> StrategyResult:
    """Run ``strategy`` on the bar DataFrame ``df``; ``df`` is never modified.

    strategy         a ``Strategies`` member (preferred) or a strategy name.
    config           a strategy's config dataclass (see ``get_strategy(name).config_class``)
                     or ``None`` for the defaults.
    overrides        keyword overrides of config fields, e.g. ``fee_bps=5``.
    evaluate         ``False`` returns candidate events and decision-time features only.
    features         ``'all'``, ``'required'`` or a list of feature names.
    context_columns  input columns copied from the signal bar as extra model inputs;
                     the caller asserts they are known at decision time.
    """
    return get_strategy(strategy).run(df, config, evaluate=evaluate, features=features,
                                      context_columns=context_columns, **overrides)
