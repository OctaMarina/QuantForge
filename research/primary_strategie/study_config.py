"""Editable configuration of primary_strategy_evaluation.ipynb (the notebook imports and displays it).

Everything that defines the experiment is here: universe, bar configurations, periods, costs, sizing and the
recommendation criteria (fixed before the final chronological window is evaluated).
"""
from pathlib import Path

import pandas as pd

import quant_forge.strategy_testing as qt
from quant_forge import data as qd

# ---------------------------------------------------------------- data
DATA_END = pd.Timestamp("2026-11-19", tz="UTC")       # end of the cached Binance spot data (no new downloads)
ASSETS = list(qd.ALL_ASSETS)                          # the 40-asset universe of the earlier QuantForge research
FREQS = [48, 24, 6, 1]                                # bars per day: 30m, 1h, 4h, 1d (and event-bar targets)
TIME_BARS = [qd.BarConfig("time", n) for n in FREQS]
EVENT_BARS = [qd.BarConfig(t, n) for t in ("volume", "dollar") for n in FREQS]
BAR_CONFIGS = TIME_BARS + EVENT_BARS
DEMO_ASSET, DEMO_BAR = "BTC", qd.BarConfig("time", 6)  # single-dataset demonstration

# ---------------------------------------------------------------- periods
DEV_END = pd.Timestamp("2025-07-01", tz="UTC")        # development | final chronological window
PREROLL_DAYS = 90                                     # indicator pre-roll before any trade is counted
WINDOWS = qt.Windows(data_end=DATA_END, dev_end=DEV_END, preroll_days=PREROLL_DAYS)

# ---------------------------------------------------------------- execution views
COSTS = (qt.BASE_COSTS, qt.HIGH_COSTS)                # 10 + 2 bps and 20 + 10 bps per fill
SIZING = qt.Sizing(directional_notional=10_000.0, spot_capital=10_000.0, spot_min_notional=10.0)

# ---------------------------------------------------------------- compute
N_JOBS = 8
CACHE_DIR = Path("~/.cache/quantforge/primary_strategy_eval").expanduser()
