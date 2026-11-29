"""The strategies themselves: one module per strategy, each holding its configuration, specification and
implementation (features, signals, position handling).  Framework code (pipeline, results, indicators, execution
accounting) lives one level up in :mod:`quant_forge.strategies`.

Reference-notebook strategies: RSI cross above, Donchian breakout continuation, TIS momentum confluence, SuperTrend
regime confluence.  TradingView ports ("Pine rules with QuantForge execution", sources in
:mod:`quant_forge.strategies.pine_sources`): Connors 3-day high/low, NR7 inside day, VWAP mean reversion, liquidity
sweep + VWAP reversal, OBV oscillator, candle breakout.
"""

from .candle_breakout import CandleBreakout, CandleBreakoutConfig
from .connors_3day import Connors3DayConfig, Connors3DayHighLow
from .donchian_breakout import DonchianBreakoutConfig, DonchianBreakoutContinuation
from .liquidity_sweep_vwap import LiquiditySweepConfig, LiquiditySweepVwapReversal
from .nr7_inside_day import Nr7InsideDayConfig, Nr7InsideDayLong
from .obv_oscillator import ObvOscillator, ObvOscillatorConfig
from .rsi_cross_above import RsiCrossAbove, RsiCrossAboveConfig
from .supertrend_regime import SupertrendRegimeConfig, SupertrendRegimeConfluence
from .tis_momentum import TisMomentumConfig, TisMomentumConfluence
from .vwap_mean_reversion import VwapMeanReversion2Candle, VwapMeanReversionConfig

__all__ = [
    "RsiCrossAbove", "RsiCrossAboveConfig",
    "DonchianBreakoutContinuation", "DonchianBreakoutConfig",
    "TisMomentumConfluence", "TisMomentumConfig",
    "SupertrendRegimeConfluence", "SupertrendRegimeConfig",
    "Connors3DayHighLow", "Connors3DayConfig",
    "Nr7InsideDayLong", "Nr7InsideDayConfig",
    "VwapMeanReversion2Candle", "VwapMeanReversionConfig",
    "LiquiditySweepVwapReversal", "LiquiditySweepConfig",
    "ObvOscillator", "ObvOscillatorConfig",
    "CandleBreakout", "CandleBreakoutConfig",
]
