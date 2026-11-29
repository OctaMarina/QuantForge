"""Editable configuration of binance_okx_strategy_transfer.ipynb (the notebook imports and displays it).

Everything that defines the venue-transfer experiment is here: universe, strategies and bars, venues and quote
currencies, data end, pre-roll, cost scenarios, sizing and the decision rule (fixed before any OKX result is computed).
"""
from pathlib import Path

import pandas as pd

import quant_forge.strategies as qs
import quant_forge.strategy_testing as qt
from quant_forge import data as qd

# ---------------------------------------------------------------- data
DATA_END = pd.Timestamp("2026-11-19", tz="UTC")       # end of the cached Binance data; OKX is trimmed at the same end
ASSETS = list(qd.ALL_ASSETS)                          # the 40-asset universe of the earlier QuantForge research
BINANCE_QUOTE = "USDT"                                # research venue (cache preserved, never updated here)
OKX_QUOTES = ("USDT", "EUR", "USDC")                  # OKX spot books examined (USDT: global; EUR, USDC: EEA)
OKX_FX = ("USDT-EUR", "USDC-EUR", "USDC-USDT")        # OKX quote-currency crosses (currency effect)
WARMUP_DAYS = 30                                      # first days after the first candle dropped (as for Binance)
OKX_EMPTY_BARS = "flat"                               # zero-volume OKX candles stay valid flat bars (as published) ...
EMPTY_BARS_SENSITIVITY = "invalid"                    # ... sensitivity: they break indicator segments (Binance rule)
CONSISTENT_OKX_FROM = pd.Timestamp("2022-06-01", tz="UTC")   # OKX USDT 1Dutc and 4H agree exactly from here on
PREROLL_DAYS = 90                                     # indicator pre-roll before any trade is counted

# ---------------------------------------------------------------- strategies (rules, exits, parameters frozen)
S = qs.Strategies
STRATEGY_BARS = {                                     # strategy -> (Binance interval, OKX bar, bars per day)
    S.DONCHIAN_BREAKOUT_CONTINUATION.value: ("4h", "4H", 6),
    S.RSI_CROSS_ABOVE.value: ("1d", "1Dutc", 1),
}
LABELS = {S.DONCHIAN_BREAKOUT_CONTINUATION.value: "Donchian 4h", S.RSI_CROSS_ABOVE.value: "RSI 1d"}
SIGNAL_TOLERANCE_BARS = {"4h": 3, "1d": 2}            # a matching signal within this many bars counts as "delayed"

# ---------------------------------------------------------------- extension (2026-11-27): all ten primary strategies
# Timeframe = the time-bar timeframe of each strategy's best cell in primary_strategy_evaluation.ipynb §6.3 (verified
# in the notebook against qt.recommend on that study's cache).  Every strategy runs its spot (long/flat) configuration.
EXTENDED_BARS = {                                     # strategy -> (Binance interval, OKX bar, bars per day)
    S.DONCHIAN_BREAKOUT_CONTINUATION.value: ("4h", "4H", 6),
    S.RSI_CROSS_ABOVE.value: ("1d", "1Dutc", 1),
    S.TIS_BTC_MOMENTUM_CONFLUENCE.value: ("4h", "4H", 6),
    S.SUPERTREND_REGIME_CONFLUENCE.value: ("4h", "4H", 6),
    S.OBV_OSCILLATOR.value: ("1d", "1Dutc", 1),
    S.CONNORS_3DAY_HIGH_LOW.value: ("1d", "1Dutc", 1),
    S.NR7_INSIDE_DAY_LONG.value: ("1d", "1Dutc", 1),
    S.VWAP_MEAN_REVERSION_2CANDLE.value: ("30m", "30m", 48),
    S.LIQUIDITY_SWEEP_VWAP_REVERSAL.value: ("30m", "30m", 48),
    S.CANDLE_BREAKOUT.value: ("1h", "1H", 24),
}
EXTENDED_LABELS = {S.DONCHIAN_BREAKOUT_CONTINUATION.value: "DONCHIAN 4h", S.RSI_CROSS_ABOVE.value: "RSI 1d",
                   S.TIS_BTC_MOMENTUM_CONFLUENCE.value: "TIS 4h", S.SUPERTREND_REGIME_CONFLUENCE.value: "SUPERTREND 4h",
                   S.OBV_OSCILLATOR.value: "OBVOSC 1d", S.CONNORS_3DAY_HIGH_LOW.value: "CONNORS3D 1d",
                   S.NR7_INSIDE_DAY_LONG.value: "NR7ID 1d", S.VWAP_MEAN_REVERSION_2CANDLE.value: "VWAPMR 30m",
                   S.LIQUIDITY_SWEEP_VWAP_REVERSAL.value: "SWEEP 30m", S.CANDLE_BREAKOUT.value: "CANDLEBO 1h"}
# matching tolerance, fixed before any extended signal comparison: the original 4h (12 h) and 1d (2 days) values;
# 6 hours for the intraday timeframes (12 x 30m, 6 x 1h).  Exact-bar agreement is always reported beside it.
EXTENDED_TOLERANCE_BARS = {"4h": 3, "1d": 2, "1h": 6, "30m": 12}
EXTENDED_N_JOBS = 8
# classification of a paired difference d with interval [lo, hi] against the material margin m = 0.10 Sharpe (the
# original DECISION_MARGIN_SHARPE), fixed before the eight added strategies were evaluated:
# see transfer_helpers.classify_difference
MATERIAL_SHARPE = 0.10

# ---------------------------------------------------------------- sizing and costs
NOTIONAL = 10_000.0                                   # fixed notional per trade in the quote currency (non-compounding)
SIZING = qt.Sizing(directional_notional=NOTIONAL, spot_capital=NOTIONAL, spot_min_notional=10.0)
# per-fill fee scenarios (bps) -- verified public schedules; the account tier is an assumption (see notebook §1)
FEES_BPS = {
    "binance_regular_taker": 10.0,                    # Binance spot regular tier (QuantForge BASE_COSTS)
    "okx_eea_xperps_taker": 10.0,                     # OKX EEA Regular, account WITH an X-Perps account: 0.08 % / 0.10 %
    "okx_eea_xperps_maker": 8.0,
    "okx_eea_plain_taker": 35.0,                      # OKX EEA Regular, account WITHOUT X-Perps: 0.20 % / 0.35 %
    "okx_eea_plain_maker": 20.0,
}
BASE_SLIPPAGE_BPS = 2.0                               # QuantForge base slippage per fill (replaced by measured books)
COST_GRID_BPS = (0.0, 5.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 37.0, 45.0, 60.0)   # all-in cost per fill
ORDER_BOOK_NOTIONAL = 10_000.0                        # market order size used to measure book impact

# ---------------------------------------------------------------- historical quotes (OKX L2 400-level snapshots)
BOOK_SAMPLE_DAYS = ["2024-01-17", "2024-05-15", "2024-09-18", "2025-01-15", "2025-05-14", "2025-09-17",
                    "2026-01-14", "2026-05-13", "2026-09-16", "2026-11-04"]          # fixed mid-month Wednesdays
BOOK_SAMPLE_QUOTES = ("EUR", "USDC", "USDT")
BOOK_USDT_ASSETS = ("BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "LINK", "LTC", "AVAX", "TRX")   # USDT books are large

# ---------------------------------------------------------------- fill timing (1-minute data at decision times)
FILL_DELAYS_MIN = (1, 5)                              # fill at the close of minute 1 / minute 5 after the decision

# ---------------------------------------------------------------- decision rule (fixed before the OKX runs)
# C (OKX signals, OKX execution) is preferred unless, on identical history and the EEA-tradeable instrument, B beats C
# by more than the decision margin AND the paired block-bootstrap interval of (B - C) excludes 0.  The overlap is
# "too thin to distinguish" when the interval of (B - C) is wider than DECISION_MARGIN_SHARPE on both sides.
DECISION_MARGIN_SHARPE = 0.10
BOOTSTRAP_N = 2000                                    # paired bootstrap resampling whole calendar months
SEED = 20261126
# eligibility of an asset for the comparison and for the selected universe (fixed before the OKX runs)
MIN_MATCHED_DAYS = 180                                # matched window (after the OKX pre-roll) needed in a comparison
MAX_BOOK_COST_BPS = 25.0                              # median cost vs mid of a 10k market order at 4h boundaries
MIN_BOOK_SNAPSHOTS = 12                               # snapshots needed before the book criterion is applied

# ---------------------------------------------------------------- compute and caches
N_JOBS = 8
CACHE_DIR = Path("~/.cache/quantforge/okx_transfer").expanduser()
OKX_CANDLE_DIRS = {bar: qd.okx.default_okx_dir(bar) for bar in ("4H", "1Dutc")}
ARTIFACT = Path(__file__).resolve().parent / "okx_transfer_selection.json"
