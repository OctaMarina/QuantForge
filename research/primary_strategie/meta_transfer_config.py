"""Frozen protocol of binance_okx_meta_label_transfer.ipynb.

Written before any meta-model was fitted to or evaluated on an OKX event (2026-11-27).  The notebook imports and
displays this file in its protocol section; nothing here is changed after target results are seen (amendments, if
any, are listed in AMENDMENTS with their reason).

Question: can a meta-model trained on Binance's long history improve the primary strategies when they signal and
execute on OKX, and does recalibrating its probabilities on a small amount of earlier, settled OKX data help?
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import transfer_config as TC
from quant_forge import data as qd
from quant_forge import metalabeling as ml

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- inputs from the transfer study (read-only)
DATA_END = TC.DATA_END                         # 2026-11-19 00:00 UTC, exclusive (same as the transfer study)
TRANSFER_ARTIFACT = TC.ARTIFACT                # okx_transfer_selection.json (eligible assets, decisions, numbers)
TRANSFER_NOTEBOOK = HERE / "binance_okx_strategy_transfer.ipynb"
WARMUP_DAYS = TC.WARMUP_DAYS                   # 30 days dropped after each instrument's first candle
OKX_EMPTY_BARS = TC.OKX_EMPTY_BARS             # "flat": zero-volume OKX candles stay valid bars (as published)


# ---------------------------------------------------------------- research configurations
@dataclass(frozen=True)
class Config:
    key: str                  # short id used everywhere in the notebook
    strategy: str             # registered quant_forge strategy
    model: str                # meta-model id: one Binance-trained model per strategy and timeframe
    binance_interval: str
    okx_bar: str
    signal_quote: str         # OKX instrument whose bars generate signals and features
    exec_quote: str           # OKX instrument that fills, exits, costs and returns come from
    role: str                 # main / targeted / exploratory

    @property
    def label(self) -> str:
        return f"{self.key} · signals OKX X-{self.signal_quote} → execution OKX X-{self.exec_quote}"


CONFIGS = [
    Config("DONCHIAN", "donchian_breakout_continuation", "DONCHIAN", "4h", "4H", "USDT", "EUR", "main"),
    Config("RSI", "rsi_cross_above", "RSI", "1d", "1Dutc", "EUR", "EUR", "main"),
    Config("TIS-E", "tis_btc_momentum_confluence", "TIS", "4h", "4H", "EUR", "EUR", "targeted"),
    Config("TIS-U", "tis_btc_momentum_confluence", "TIS", "4h", "4H", "USDT", "EUR", "targeted"),
    Config("OBVOSC", "obv_oscillator", "OBVOSC", "1d", "1Dutc", "EUR", "EUR", "exploratory"),
]
CFG = {c.key: c for c in CONFIGS}
MODELS = {c.model: (c.strategy, c.binance_interval) for c in CONFIGS}   # 4 Binance-trained models
MAIN = ["DONCHIAN", "RSI"]                     # the decision; TIS and OBVOSC are reported separately
COMBINED = ("DONCHIAN", "RSI")                 # the one shared-capital portfolio

# ---------------------------------------------------------------- universes
TRAIN_ASSETS = tuple(qd.SEEN_ASSETS)           # existing research protocol: meta-models pool the 20 SEEN assets
# OKX evaluation assets = the transfer artifact's eligible EUR instruments that have a matched window there
# (computed and asserted in the notebook: 7 of the 8 eligible; ZEC-EUR, listed 2026-02-26, has none)

# ---------------------------------------------------------------- walk-forward schedule (one schedule, common calendar)
WF_START = pd.Timestamp("2024-01-01", tz="UTC")   # first quarter that contains OKX EUR evaluation events
WF_MONTHS = 3                                  # calendar quarters; the last window ends at DATA_END
# At each window start w0 the Binance model is refitted on SEEN Binance trades whose exit fill is before w0
# (expanding window) and frozen for the OKX events decided in [w0, w1).  Optimising the cadence is a later study.

# ---------------------------------------------------------------- meta-model (the frequency study's specification)
MLCFG = ml.MetaLabelingConfig(train_assets=TRAIN_ASSETS, model_names=("LR",), pca_models=(), feature_selection=False,
                              seed=0, asset_column="model_asset")
# = L2 logistic regression on median-imputed, normal-quantile-transformed features; C in {0.003, 0.01, 0.03, 0.1,
#   0.3} by inner purged calendar K-fold log loss (4 folds, purge by decision-to-exit overlap, 1 % embargo); Platt
#   calibration on the inner out-of-fold probabilities; sizing constants from the same training trades; at least
#   200 training trades; features with >= 70 % coverage in training.

# Candidate features: the frequency study's point-in-time set (elapsed-time families V, T, F, CAL, M, R, X of the
# signal bar + the strategy's own LIB features + track record S), minus what cannot be measured the same way on
# both venues.  Fixed before any OKX model result.
EXCLUDED_FEATURES = {
    "f_taker_imb_1d": "OKX publishes no taker volume: the library sums NaN as 0 and returns a constant -1 on OKX",
    "f_taker_imb_7d": "OKX publishes no taker volume: constant -1 on OKX (see above)",
    "f_ntrades_rel_1d_30d": "OKX publishes no trade count: always missing on OKX",
    "f_amihud_7d": "illiquidity level (|return| per unit of quote volume): set by the venue's depth and quote "
                   "currency, EUR books are one to two orders of magnitude thinner than Binance USDT",
    "S (track record, 10 features)": "normalised by and computed over the traded universe: 40 Binance assets in "
                                     "training against 7 OKX books in the target, so the same value means a "
                                     "different thing",
}
EXCLUDED_COLUMNS = ("f_taker_imb_1d", "f_taker_imb_7d", "f_ntrades_rel_1d_30d", "f_amihud_7d")
# Panel families (M, R, X) on OKX are computed over the OKX USDT panel (39 assets; VET is not listed), with each
# asset entering the cross-section through its signal instrument (the EUR book when signals come from EUR).
PANEL_FROM = pd.Timestamp("2023-01-01", tz="UTC")   # OKX panel rows needed for the evaluation dates (as-of, 3 days)

# ---------------------------------------------------------------- local probability calibration (alternative C)
CAL_MIN_EVENTS = 50                            # settled earlier OKX events of the same configuration ...
CAL_MIN_PER_CLASS = 15                         # ... with at least this many wins AND losses
# At window start w0: calibration set = OKX events of the configuration whose exit fill is before w0, each with
# the probability B gave it out of sample (its own window's frozen Binance model).  Platt map (the library's
# PlattCalibrator) fitted on logit(p_B) -> y.  Not eligible -> C is not run in that window (C = B there, and those
# dates are excluded from every C comparison).  Eligibility can only switch on (the set only grows).
# C keeps B's features, coefficients, p_be, inverse-volatility reference and rule normalisations: only p changes.

# ---------------------------------------------------------------- sizing rules (quant_forge.sizing, frequency study)
RULES = {"U": "U", "D": "D", "DxF": "DxF_be", "DxP": "DxP"}
SIZE_CAP = 10.0                                # no trade larger than 10 units after normalisation

# ---------------------------------------------------------------- capital and replay
NOTIONAL = 10_000.0                            # one unit (EUR on OKX, USDT in the Binance reference)
UNITS_PER_ASSET = 1                            # budget K = one unit per evaluation asset and strategy
# Per-strategy portfolio: K = 7 units.  Donchian + RSI: one shared K = 14 units.  Exposure = entry notional of open
# positions <= K (as quant_forge.sizing.capital_constrained_sizes); entries at the same instant are scaled pro rata
# (the allocation rule of meta_labeling_portfolio_validation); capital is released at the exit fill; fixed capital
# (no compounding); every position marked to market at each UTC day end with the execution book's daily close.

# ---------------------------------------------------------------- costs per fill (bps)
BINANCE_FEE_BPS = TC.FEES_BPS["binance_regular_taker"]           # 10 (training labels)
BINANCE_FALLBACK_SLIP_BPS = TC.BASE_SLIPPAGE_BPS                 # 2, when the current snapshot lacks the asset
OKX_FEE_SCENARIOS = {"primary": TC.FEES_BPS["okx_eea_xperps_taker"],   # 10: OKX EEA with an X-Perps account
                     "stress": TC.FEES_BPS["okx_eea_plain_taker"]}     # 35: without one
PRIMARY_SCENARIO = "primary"
COST_CAP_BPS = 500.0
# OKX book cost of a fill = median 10k market-order cost of that EUR instrument's 15-minute L2 snapshots at the same
# UTC hour over the transfer study's 10 sample days (transfer notebook section 18); fallback: instrument median.
# Binance = 10 bps + the asset's cost in the transfer study's current Binance snapshot.
# Labels and every learned quantity use the primary scenario; the stress scenario re-prices the same decisions.

# ---------------------------------------------------------------- inference and decision rule
N_BOOT = 2000
SEED = 20261127
MARGIN = TC.MATERIAL_SHARPE                    # 0.10 Sharpe, the transfer study's material margin
PRIMARY_COMPARISON = ("DxP_B", "D")            # D x P with the frozen Binance model vs inverse volatility
N_PERM = 1000                                  # random-filter null (p shuffled within each window)

DECISION_RULE = [
    "Classification of a paired Sharpe difference d with 95 % month-block interval [lo, hi] and margin 0.10: the "
    "transfer study's classify_difference (material improvement / improvement / equivalent / no material "
    "improvement or deterioration / insufficient evidence / deterioration / material deterioration).",
    "B adds value for a strategy if D×P(B) − D is an improvement or material improvement in the primary scenario, "
    "stays positive under the 35 bps stress, and B's log loss is not above the training win-rate baseline.",
    "C is preferred to B only if, on the dates where C runs, D×P(C) − D×P(B) is an improvement (interval above 0) "
    "and C's log loss is below B's (interval below 0); otherwise B is the simpler choice.",
    "If neither holds, the primary strategy is carried forward without a meta-model; it trades with D unless D − U "
    "is a deterioration (interval below 0), then with U.  A meta-model whose D×P − D is a deterioration is dropped; "
    "an inconclusive one may only run in shadow beside the traded baseline.",
    "Too thin to decide: the interval of D×P − D is wider than ±0.10 on both sides; the years of data needed for "
    "a ±0.10 half-width are reported (half-width scales with 1/sqrt(years)).",
]

AMENDMENTS: list[str] = []                     # changes after target results were seen (none at freeze time)

# ---------------------------------------------------------------- compute, caches, outputs
N_JOBS = 8
CACHE_DIR = Path("~/.cache/quantforge/okx_meta_transfer").expanduser()
PREDICTIONS_OUT = HERE / "okx_meta_label_oos_predictions.csv"
DECISION_OUT = HERE / "okx_meta_label_decision.json"
