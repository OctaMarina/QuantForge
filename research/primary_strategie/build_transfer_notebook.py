"""Write research/primary_strategie/binance_okx_strategy_transfer.ipynb from the cell sources below.

    python transfer_warm_cache.py      # optional: front-load OKX downloads (candles, books, minutes)
    python build_transfer_notebook.py  # then: python run_transfer_notebook.py
"""
from pathlib import Path

import sys

import nbformat as nbf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


# =====================================================================================================================
md(r"""
# Binance → OKX: transferring the primary strategies (signals vs execution)

**Two questions for every primary strategy.** QuantForge will trade on **OKX spot from Romania** (an OKX Europe / EEA
account), while its research used Binance for the longer history.

1. If signals keep coming from Binance and execution moves to OKX, what changes?
2. If signal generation also moves to OKX, what changes again?

**Structure.**

* **Section P** grounds every strategy and timeframe in the executed results of the earlier research.
* **Part I** is the original study of the two strategies advanced to paper trading (Donchian 4h, RSI 1d), re-executed
  and checked against its frozen outputs (section 10.2).
* **Part II** (sections 12–22) extends the same comparison to all ten strategies and ends with one decision row per
  strategy.

The deliverable is a historical transfer study across exchanges over overlapping dates. Meta-model training,
retraining and the paper-trading system belong to later stages.

### Part I as originally framed (2026-11-26)

**Decision.** QuantForge will trade on **OKX spot from Romania** (an OKX Europe / EEA account). Binance was the research
venue because its history is longer, with years before 2021. Should the two paper-trading strategies **generate their
signals on OKX**, or **keep generating them on Binance and execute on OKX**?

**Strategies (rules, exits and parameters frozen).** The two cells that `primary_strategy_evaluation.ipynb` advanced to
paper trading: **Donchian breakout continuation on 4h bars** and **RSI cross-above on daily bars**, run through
`quant_forge.strategies` with their default configurations. Both are long-only and close-based: entries and exits are
decided at a bar close and filled at the next bar's open. Neither strategy places a resting stop or take-profit.

**Three ways to run them, on matched instruments and dates.**

| | signals decided on | orders filled and marked on |
|---|---|---|
| **A** | Binance `X-USDT` bars | Binance `X-USDT` |
| **B** | Binance `X-USDT` bars | OKX book `X-q` |
| **C** | OKX book `X-q` bars | OKX book `X-q` |
| CU (currency diagnostic) | OKX `X-USDT` bars | OKX book `X-q` |

`q` is the OKX quote currency: **EUR** and **USDC**, the books an EEA account can trade, and **USDT** as a diagnostic.
USDT has OKX's longest history and isolates the venue effect from the currency effect, but EEA users cannot trade it.

**Who controls what in B.**

| | decided by | executed / priced on |
|---|---|---|
| entry | the Binance bar close (decision time T = Binance bar end) | an OKX market order, filled at the open of the first valid OKX bar that starts at or after T |
| signal-driven exit (Donchian: close below the channel or the 20-bar maximum hold; RSI: cross back below 70) | Binance bars; the hold counter counts Binance bars | OKX, at the first valid OKX bar at or after the exit decision |
| protective orders | none in either strategy. If one is added later, it must rest on OKX, where the position is, and trigger on OKX prices | OKX |
| mark-to-market, fees, book costs | | OKX |
| data break on Binance | Binance censors the position | censored at the last OKX close before the break |

**Evidence status.** The strategies, parameters, universe and the whole Binance calendar were selected in earlier
QuantForge notebooks. A on Binance is therefore in-sample. **OKX prices were never used by QuantForge before this
notebook**, so B and C are a venue transfer of frozen rules. They are not an untouched period: the calendar is the same.
The decision rule, the eligibility thresholds and the cost scenarios were fixed in `transfer_config.py` before any OKX
strategy result was computed.
""")

md("## 0. Configuration")

code(r"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from IPython.display import display, Markdown

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def find_project_root():
    for path in [Path.cwd(), *Path.cwd().parents]:
        if (path / "quant_forge/strategies").exists():
            return path
    raise FileNotFoundError("QuantForge project root not found")


ROOT = find_project_root()
for p in (str(ROOT), str(ROOT / "research/primary_strategie")):
    if p not in sys.path:
        sys.path.insert(0, p)

import quant_forge
import quant_forge.strategies as qs
import quant_forge.strategy_testing as qt
from quant_forge import data as qd
from quant_forge.data import okx
from quant_forge.utils import frame_fingerprint
import transfer_config as C              # the single place where the experiment is configured
import transfer_helpers as H

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.4g}")
matplotlib.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "font.size": 9, "axes.spines.top": False,
                            "axes.spines.right": False})
COL = {"A": "#4c6a92", "B": "#d98c3f", "C": "#3f8f5f", "CU": "#9a5ea8", "TR": "#8a8980", "CUSD": "#2f2f2f"}
VNAME = {"A": "A  Binance signals, Binance fills", "B": "B  Binance signals, OKX fills",
         "C": "C  OKX signals, OKX fills", "CU": "CU OKX-USDT signals, OKX fills"}
T0 = time.time()
STRATS = list(C.STRATEGY_BARS)
LBL = C.LABELS
IV = {s: C.STRATEGY_BARS[s][0] for s in STRATS}        # Binance interval
OB = {s: C.STRATEGY_BARS[s][1] for s in STRATS}        # OKX bar
BAR_TD = {s: pd.Timedelta(hours=24 / C.STRATEGY_BARS[s][2]) for s in STRATS}
print("quant_forge", quant_forge.__version__, "| pandas", pd.__version__, "| numpy", np.__version__,
      "| python", sys.version.split()[0])
cfg = {
    "data end (exclusive)": C.DATA_END, "universe": f"{len(C.ASSETS)} assets of the earlier research: {', '.join(C.ASSETS)}",
    "research venue": f"Binance spot {C.BINANCE_QUOTE} (existing kline caches, read-only)",
    "OKX books": ", ".join(f"X-{q}" for q in C.OKX_QUOTES) + " | FX crosses: " + ", ".join(C.OKX_FX),
    "bars": "; ".join(f"{LBL[s]}: Binance {IV[s]} / OKX {OB[s]}" for s in STRATS),
    "listing warm-up dropped (days)": C.WARMUP_DAYS, "indicator pre-roll on OKX (days)": C.PREROLL_DAYS,
    "sizing": f"{C.NOTIONAL:,.0f} per trade in the execution book's quote currency, non-compounding",
    "common cost (all variants)": f"{C.FEES_BPS['binance_regular_taker']:g} bps fee + {C.BASE_SLIPPAGE_BPS:g} bps per fill",
    "fee scenarios (bps/fill)": ", ".join(f"{k} {v:g}" for k, v in C.FEES_BPS.items()),
    "order-book sample": f"{len(C.BOOK_SAMPLE_DAYS)} days, {C.ORDER_BOOK_NOTIONAL:,.0f} market order at 4h boundaries",
    "fill delays (minutes)": C.FILL_DELAYS_MIN, "decision margin (Sharpe)": C.DECISION_MARGIN_SHARPE,
    "comparison eligibility": f">= {C.MIN_MATCHED_DAYS} matched days",
    "universe eligibility": f"median 10k book cost <= {C.MAX_BOOK_COST_BPS:g} bps (>= {C.MIN_BOOK_SNAPSHOTS} snapshots)",
    "caches": f"{C.CACHE_DIR} | OKX candles {okx.default_okx_dir('4H').parent}/okx_candles_<bar>",
}
display(pd.Series(cfg, name="value").to_frame())
FROZEN = {s: qs.get_strategy(s).default_config().to_dict() for s in STRATS}
display(Markdown("**Frozen rule parameters** (library defaults; execution fields such as capital and fees are replaced "
                 "by the standardised ledgers below):"))
display(pd.DataFrame({LBL[s]: pd.Series(v) for s, v in FROZEN.items()}))
""")

# =====================================================================================================================
md(r"""
## P. Provenance: which strategy, timeframe and configuration, and why

The table is computed, not copied. The cell loads the cached universe of `primary_strategy_evaluation.ipynb` (same
`study_config.py`, same cache) and recomputes its recommendation table (§6.3) with `qt.recommend`. It then checks the
result against the mapping given for this extension. For each strategy this study uses the timeframe of the best
cell, the strategy's **spot (long/flat) configuration**, and a fixed 10,000 notional per trade. Every strategy keeps
its original verdict and `next_action`. Including all ten broadens research coverage; it does not re-rank them.
""")

code(r"""
import gc
import study_config as SC
EXPECTED = {   # mapping given for the ten-strategy extension: timeframe, best_cell, verdict
    "donchian_breakout_continuation": ("4h", "4h spot", "advance to paper-trading evaluation"),
    "rsi_cross_above": ("1d", "1d spot", "advance to paper-trading evaluation"),
    "tis_btc_momentum_confluence": ("4h", "4h dir", "retain for a targeted experiment"),
    "supertrend_regime_confluence": ("4h", "4h spot", "retain for a targeted experiment"),
    "obv_oscillator": ("1d", "1d dir", "retain for a targeted experiment"),
    "connors_3day_high_low": ("1d", "1d spot", "deprioritize"),
    "nr7_inside_day_long": ("1d", "1d spot", "deprioritize"),
    "vwap_mean_reversion_2candle": ("30m", "30m dir", "deprioritize"),
    "liquidity_sweep_vwap_reversal": ("30m", "30m spot", "deprioritize"),
    "candle_breakout": ("1h", "1h spot", "deprioritize"),
}
t = time.time()
U_EVAL = qt.run_universe(SC.ASSETS, SC.BAR_CONFIGS, "all", end=SC.DATA_END, windows=SC.WINDOWS, costs=SC.COSTS,
                         sizing=SC.SIZING, n_jobs=SC.N_JOBS, cache_dir=SC.CACHE_DIR, keep_trades="none", verbose=False)
REC_EVAL, CELLS_EVAL = qt.recommend(U_EVAL, qt.RecommendationCriteria(), bars=[b.key for b in SC.TIME_BARS],
                                    event_bars=[b.key for b in SC.EVENT_BARS])
del U_EVAL; gc.collect()
print(f"primary_strategy_evaluation cache loaded and §6.3 recomputed in {time.time() - t:.0f} s")
CT = CELLS_EVAL[CELLS_EVAL.family == "time bars"]
prov = []
for s, (tf, cell, verdict) in EXPECTED.items():
    r = REC_EVAL.loc[s]
    iv = C.EXTENDED_BARS[s][0]
    sp = CT[(CT.strategy == s) & (CT.bar == f"time_{iv}") & (CT.view == "spot")].iloc[0]
    info = qt.strategy_info(s)
    prov.append({
        "strategy": s, "label": r["label"], "best_cell": r["best_cell"], "verdict": r["verdict"],
        "next_action": r["next_action"],
        "matches the given mapping": (r["best_cell"] == cell and r["verdict"] == verdict and iv == tf),
        "spot configuration tested here": (f"time_{iv}; " + (", ".join(f"{k}={v}" for k, v in info.spot_overrides.items())
                                                            or "long-only rules, no adaptation needed")
                                           + "; fixed 10,000 notional per trade"),
        "source spot cell (dev): trades / Sharpe / eligible": (f"{int(sp.trades) if np.isfinite(sp.trades) else 0} / "
                                                               f"{sp.port_sharpe:.2f} / {bool(sp.eligible)}"),
        "supporting evidence": "primary_strategy_evaluation.ipynb §6.3 (recommendation table) and §6.1 (cell table)",
    })
PROV = pd.DataFrame(prov)
with pd.option_context("display.max_colwidth", 200):
    display(PROV.set_index("strategy"))
assert PROV["matches the given mapping"].all(), "mapping differs from the executed result"
print("the given mapping matches the executed §6.3 table for all ten strategies")
""")

md(r"""
### P.1 Best cell versus the spot configuration tested here (TIS, OBVOSC, VWAPMR)

Three best cells are *directional* (fixed notional, long and short as the source trades them), while the study here
runs the **spot** configuration. The difference depends on the implementation:

* **TIS** is long-only in its source (`spot_overrides` empty). Its directional and spot views trade *the same
  trades*: directional sizes them at a fixed 10,000, spot compounds one fully invested account. Here the trades are
  those of the best cell and the sizing is the directional one. Its 4h spot cell failed only the multiplicity test
  (adjusted p 0.058).
* **OBVOSC** reverses long/short on OBV-EMA crosses. The spot configuration (`direction="long_flat"`) keeps every long
  entry, turns a short signal into an exit and never opens a short. The best cell was carried by the long leg (long
  1.12 vs short −0.22, §6.3 `next_action`). The 1d spot cell had Sharpe 0.95 and failed significance and drawdown.
* **VWAPMR** opens long and short mean-reversion trades with a stop/VWAP bracket. Long/flat keeps the long trades and
  their brackets. A short signal closes a long. The 30m spot configuration produced **290 development trades against
  the eligibility threshold of 300**, so its spot cell was *not eligible* in the source study. That fact is kept, and
  VWAPMR's verdict stays *deprioritize*.
""")

code(r"""
cols = ["view", "bar", "eligible", "trades", "port_sharpe", "port_sharpe_lo", "port_sharpe_hi", "p_holm", "passes_dev",
        "failed_checks", "final_sharpe", "long_sharpe", "short_sharpe"]
sel = CT[CT.strategy.isin(["tis_btc_momentum_confluence", "obv_oscillator", "vwap_mean_reversion_2candle"])
         & CT.bar.isin(["time_4h", "time_1d", "time_30m"])]
sel = sel[[(C.EXTENDED_BARS[s][0] == b.replace("time_", "")) for s, b in zip(sel.strategy, sel.bar)]]
display(sel.set_index(["label"])[cols].round(3))
print("eligibility threshold (min trades):", qt.RecommendationCriteria().min_trades)
""")

md(r"""
### P.2 What the bar-type and frequency study found for the four reference strategies

`bar_type_frequency_meta_labeling.ipynb` used a different experiment, and its numbers stay tied to it:

* the source (directional) rules, including SuperTrend's shorts;
* 5 bps per fill, one budget of 20 notionals per strategy, daily mark-to-market, 2019-03 → 2026-11;
* **NEW** = 20 assets never used for model fitting (its main result), SEEN = 20 training assets.

**U** is fixed sizing. **D×P** is inverse-volatility sizing times a walk-forward meta-model's probability (AFML §10.3,
centred at the break-even win rate). The values below are copied from that notebook's §7.1 and §7.2 outputs.

| strategy | NEW U: 4h / 1d / volume 1/d | NEW D×P: 4h / 1d / volume 1/d | SEEN U: 4h / 1d / volume 1/d | meta at 4h (NEW): D×P − D [95 % CI] |
|---|---|---|---|---|
| RSI | −0.17 / **0.90** / 0.60 | −0.06 / **0.84** / 0.41 | 1.01 / **1.21** / 0.97 | +0.26 [−0.12, +0.59] |
| DONCHIAN | 0.95 / 1.18 / **1.20** | 0.94 / **1.21** / 1.17 | **1.86** / 1.09 / 1.54 | +0.04 [−0.07, +0.16] |
| TIS | **1.08** / 0.77 / −0.36 | **1.13** / 0.58 / −0.36 | **1.07** / 0.95 / −0.62 | +0.05 [−0.02, +0.11] |
| SUPERTREND | **0.51** / 0.37 / −0.08 | **1.08** / 0.73 / −0.35 | **0.49** / 0.27 / 0.01 | +0.26 [−0.03, +0.58]; D − U +0.31 [+0.11, +0.47] |

* **Fixed sizing (U).** Daily bars help RSI (+1.07 [+0.55, +1.69] against 4h on NEW). For Donchian the best NEW
  configuration is volume 1/d, but neither volume 1/d (+0.26 [−0.56, +1.02]) nor time 1d (+0.24 [−0.41, +0.84])
  differs significantly from 4h. On SEEN, time 1d is significantly *worse* than 4h (−0.77 [−1.28, −0.29]). TIS and
  SuperTrend are best on 4h. Event bars hurt TIS (its daily-candle rule needs day-aligned bars) and SuperTrend (its
  volume filter degenerates on volume bars).
* **Probability-adjusted volatility sizing (D×P).** Per strategy at 4h on NEW, D×P − D ranged from +0.04 to +0.26 and
  no single interval excludes 0. The pooled four-strategy portfolio's +0.22 [+0.06, +0.41] is the only significant
  meta-labeling value. Inverse volatility alone helped SuperTrend (D − U +0.31). On daily bars meta-labeling added
  nothing (RSI 1d D×P − D −0.02, Donchian 1d −0.01).
* **Why this study uses Donchian 4h.** In `primary_strategy_evaluation.ipynb` (spot view, 10 + 2 bps, development
  period, 40 assets) 4h is the strategy's native timeframe and its best cell: development Sharpe 1.35, against 1.18
  on 1d. Both pass every development check, but 4h stayed positive in the final window (1.22) while 1d did not
  (−0.05; table below). The event-bar versions (dollar 1/d 1.04, volume 1/d 1.02) fail the multiplicity test. The
  frequency study's volume-1/d and time-1d advantages on NEW are within noise and reverse on SEEN, so they do not
  overturn the primary-strategy choice.
""")

code(r"""
d_ = CELLS_EVAL[(CELLS_EVAL.strategy == "donchian_breakout_continuation")
                & CELLS_EVAL.bar.isin(["time_30m", "time_1h", "time_4h", "time_1d", "volume_1", "dollar_1", "volume_6"])]
display(d_.set_index(["view", "bar"])[["family", "trades", "port_sharpe", "port_sharpe_lo", "port_sharpe_hi", "p_holm",
                                       "passes_dev", "failed_checks", "final_sharpe"]].sort_index().round(3))
""")

md(r"""
# Part I — the original study (Donchian 4h, RSI 1d), re-executed

Sections 1–11 are the original study, unchanged in code and parameters. Section 10.2 compares their re-executed outputs
with the frozen copies in `reference/` before Part II interprets the other eight strategies.
""")

# =====================================================================================================================
md(r"""
## 1. What is verified, and what depends on the account

Documentation was read on **2026-11-26** (OKX API v5 reference and OKX help pages). Every row below was checked against
the source and, where it says *empirical*, against the API responses cached by this notebook.

| fact | status | source |
|---|---|---|
| `GET /api/v5/market/history-candles`: "history candlestick charts from recent years", ≤ 300 rows per request, 20 requests / 2 s, rows `[ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]`; `ts` = candle **open** time (ms); SPOT `vol` = base, `volCcy` = quote | verified (docs) | okx.com/docs-v5 → Market data → Get candlesticks history |
| bar codes `1m`…`4H`; **UTC+8** opening for `6H/12H/1D/…`; **UTC+0** opening for `6Hutc/12Hutc/1Dutc/…` | verified (docs); `4H` boundaries are multiples of 4 h in UTC (empirical, asserted by the loader) | same |
| `confirm` = 1 when the candle is complete; a candle without trades takes the previous close | verified (docs); only `confirm = 1` is stored, zero-volume candles are marked incomplete | Get candlesticks |
| `history-trades`: last 3 months only | verified (docs) | Get trades history |
| `GET /api/v5/public/market-data-history`: daily files of trades, 1-minute candles and **400-level L2 order books** (T+2 / T+3; "backfill in progress") | verified (docs) and empirical (files exist for the EUR, USDC and USDT books sampled below) | Public data → Get historical market data |
| accounts registered on `my.okx.com` (EEA) must use the **`eea.okx.com`** API domain | verified (docs) | Overview → Regional API domain requirement |
| `eea.okx.com` public instrument list and candles are **identical** to `www.okx.com` (USDT, TRY, BRL books included) | empirical (cell below) | API |
| instrument `listTime` of the USDT books is `2021-01-29 08:08` for most assets: a system re-listing stamp, not the first trade. Candles go back further | empirical | API |
| OKX Europe "cannot offer USDT for trading" to EEA users; supported USD stablecoins: **USDC and USDG** | OKX's own page (dated 2026-06-17/22) | okx.com/learn/usdt-not-tradeable-okx-europe-stablecoin-guide |
| `X-USDC` books trade with quote list **USDG, USD, USDC, RLUSD** (a unified USD book); `X-EUR` books with **EUR, EURC** | empirical (`tradeQuoteCcyList`) | API |
| EEA spot fees, **Regular** tier: **0.20 % maker / 0.35 % taker without an X-Perps account**, **0.08 % / 0.10 % with one**; zero-fee pairs exist (list only in the logged-in schedule) | verified (help page, updated 2026-09-03) | okx.com/en-eu/help/what-are-the-new-trading-fees-for-eea-users |
| OKX holds a MiCA licence (MFSA, 27 Jan 2025); Romania was in the first passporting list (Feb 2025) | OKX pages and press release | okx.com/learn/our-mica-license; PR Newswire 2025-02 |

**Account-specific assumptions (not verifiable from public data).**

1. That the account can trade every `X-EUR` / `X-USDC` book selected below. The public instrument list is the same on
   both domains and does not show regional or per-account restrictions. The authenticated
   `GET /api/v5/account/instruments` would.
2. The fee tier. With an X-Perps account a taker fill costs 10 bps; without one it costs 35 bps. Zero-fee pairs are
   not public.
3. That USDT stays untradeable for the account, and that EUR deposits (SEPA) or USDC are the funding route. Conversion
   costs between RON, EUR and USDC are not modelled.
4. Order acceptance: minimum sizes and lot sizes from the instrument list are respected by a 10,000 order on every
   selected book. Rejections and rate limits of live trading are not modelled.
""")

code(r"""
INST_G, INST_E, STAMP = H.instrument_snapshots()
key = ["instId", "state", "listTime", "tradeQuoteCcyList"]
same = (INST_G[key].sort_values("instId").reset_index(drop=True)
        .equals(INST_E[key].sort_values("instId").reset_index(drop=True)))
print(f"instrument snapshot {STAMP}: www.okx.com {len(INST_G)} SPOT instruments, eea.okx.com {len(INST_E)}; "
      f"identical (instId, state, listTime, quote list): {same}")
print("quote currencies (global = EEA list):", INST_G.quoteCcy.value_counts().head(8).to_dict())
U = INST_G[INST_G.baseCcy.isin(C.ASSETS) & INST_G.quoteCcy.isin(C.OKX_QUOTES)].set_index("instId")
not_listed = [a for a in C.ASSETS if not (U.baseCcy == a).any()]
print("universe assets without any OKX spot book:", not_listed or "none")
display(U.groupby("quoteCcy").agg(books=("baseCcy", "count"), live=("state", lambda s: int((s == "live").sum())),
                                  quote_list=("tradeQuoteCcyList", "first"),
                                  earliest_listTime=("listTime", "min"), latest_listTime=("listTime", "max")))
""")

# =====================================================================================================================
md(r"""
## 2. Coverage: which instruments have usable, overlapping history?

Binance bars come from the existing QuantForge kline caches with `update=False`, so the longer Binance dataset is read
and never rewritten. A fingerprint of every Binance series is stored in the artifact so the next study can check it.
OKX candles are downloaded once into `~/.cache/quantforge/okx_candles_<bar>/<INST>.parquet` and trimmed at the same data
end. Both venues go through the same bar format: the bar end is the decision time, the first 30 days after the first
candle are dropped, and a missing bar breaks the indicator segment. Daily RSI uses Binance `1d` klines and OKX
**`1Dutc`** candles. Both open at 00:00 UTC.

**Bars without trades.** OKX never leaves a hole in its candle grid. A period without trades is published as a
confirmed candle with zero volume, priced at the previous close. On thin books, many EUR pairs among them, such bars
are common. Binance klines almost never have them. Treating them as invalid (the Binance-kline rule) would restart
the indicators at every quiet 4h bar. The primary convention therefore keeps them as **flat bars, as OKX publishes
them**, and section 4 repeats the comparison with the segment-break rule as a sensitivity. The *traded share* (bars
with trades / bars on the grid) measures how thin a book is.
""")

code(r"""
t = time.time()
BIN = {iv: H.binance_bars(iv) for iv in ("4h", "1d")}
OKXB = {(q, bar): H.okx_bars(q, bar) for q in C.OKX_QUOTES for bar in ("4H", "1Dutc")}
OKXB_INV = {(q, bar): H.okx_bars(q, bar, empty_bars=C.EMPTY_BARS_SENSITIVITY) for q in C.OKX_QUOTES
            for bar in ("4H", "1Dutc")}
OKXS = {C.OKX_EMPTY_BARS: OKXB, C.EMPTY_BARS_SENSITIVITY: OKXB_INV}
FX = {(inst, bar): H.okx_series(inst, bar) for inst in C.OKX_FX for bar in ("4H", "1Dutc")}
print(f"loaded in {time.time() - t:.0f} s")
assert all(b["bar_end"].iloc[-1] == C.DATA_END for iv in BIN for b in BIN[iv].values()), "Binance cache changed?"
BIN_FP = {iv: {a: frame_fingerprint(b, columns=["open", "high", "low", "close", "volume"]) for a, b in BIN[iv].items()}
          for iv in BIN}
print("Binance series:", {iv: len(v) for iv, v in BIN.items()}, "| OKX series:",
      {f"{q} {b}": len(v) for (q, b), v in OKXB.items()})

rows = []
for a in C.ASSETS:
    r = {"asset": a, "Binance 4h first": BIN["4h"][a]["bar_start"].iloc[0].date() if a in BIN["4h"] else None}
    for q in C.OKX_QUOTES:
        inst = f"{a}-{q}"
        r[f"{q} listTime"] = U.loc[inst, "listTime"].date() if inst in U.index else None
        for bar in ("4H", "1Dutc"):
            c = okx.load_okx_candles(inst, bar, end=C.DATA_END)
            r[f"{q} {bar} first candle"] = pd.to_datetime(int(c["ts"].min()), unit="ms", utc=True).date() if len(c) else None
    rows.append(r)
AVAIL = pd.DataFrame(rows).set_index("asset")
display(Markdown("**Listing time vs first candle served by `history-candles`** (dates, UTC). The first candle is the "
                 "earliest the API returns, not necessarily the listing."))
display(AVAIL)
""")

code(r"""
SOURCES = [("Binance", "USDT", "4h", BIN["4h"]), ("Binance", "USDT", "1d", BIN["1d"])] + \
          [("OKX", q, bar, OKXB[(q, bar)]) for q in C.OKX_QUOTES for bar in ("4H", "1Dutc")]
cov = []
for venue, q, bar, d in SOURCES:
    td = pd.Timedelta(hours=4) if bar.lower().startswith("4") else pd.Timedelta(days=1)
    for a in C.ASSETS:
        cov.append({"venue": venue, "quote": q, "bar": bar, "asset": a, **H.coverage_row(d.get(a), td)})
COV = pd.DataFrame(cov)
summ = COV.groupby(["venue", "quote", "bar"], sort=False).agg(
    assets=("bars", lambda s: int((s > 0).sum())), earliest=("first_bar", "min"), median_first=("first_bar", "median"),
    latest_first=("first_bar", "max"), missing_bars=("missing_bars", "sum"), gap_episodes=("gap_episodes", "sum"),
    longest_gap_bars=("longest_gap_bars", "max"), zero_volume_bars=("zero_volume_bars", "sum"),
    median_traded_share=("traded_share", "median"), min_traded_share=("traded_share", "min"))
display(summ)
ts_piv = COV.pivot_table(index="asset", columns=["quote", "bar"], values="traded_share", aggfunc="first")
display(Markdown("**Traded share per instrument** (bars with at least one trade / bars on the grid, whole history):"))
display(ts_piv.reindex(C.ASSETS).round(3).T)
gaps = []
for venue, q, bar, d in SOURCES:
    td = pd.Timedelta(hours=4) if bar.lower().startswith("4") else pd.Timedelta(days=1)
    for a, b in d.items():
        g = H.gap_list(b, td)
        if len(g):
            gaps.append(g.assign(venue=venue, quote=q, bar=bar, asset=a))
GAPS = pd.concat(gaps, ignore_index=True)
display(Markdown("**Largest missing-bar episodes** (all sources). A gap restarts the indicators on that venue only, so "
                 "it produces venue-exclusive or delayed signals."))
display(GAPS[GAPS.kind == "missing"].sort_values("missing_bars", ascending=False).head(15)
        [["venue", "quote", "bar", "asset", "gap_start", "missing_bars"]])
ep = GAPS[GAPS.kind == "missing"].groupby([GAPS.gap_start.dt.floor("D"), "venue", "bar"]).asset.nunique()
display(Markdown("**Days on which a gap hit many instruments at once** (exchange-wide outages or maintenance):"))
display(ep[ep >= 5].rename("instruments").reset_index().sort_values("instruments", ascending=False).head(10))
""")

md(r"""
### 2.1 Do the venues quote the same prices?

The close of every common 4h bar is compared: Binance `X-USDT` against OKX `X-USDT` (same quote: the pure venue basis),
and OKX `X-EUR` against the synthetic `X-USDT × USDT-EUR` on OKX (the EUR book against the USDT book translated at OKX's
own EUR rate).
""")

code(r"""
pa = []
for a in C.ASSETS:
    b, o = BIN["4h"].get(a), OKXB[("USDT", "4H")].get(a)
    if b is None or o is None:
        continue
    j = b[["close", "volume"]].join(o[["close", "volume"]], rsuffix="_o", how="inner")
    j = j[(j.volume > 0) & (j.volume_o > 0)]                    # traded bars on both venues
    d = 1e4 * np.log(j.close_o / j.close)
    rb, ro = np.log(j.close).diff(), np.log(j.close_o).diff()
    row = {"asset": a, "common 4h bars": len(j), "median |basis| bps": d.abs().median(),
           "p99 |basis| bps": d.abs().quantile(0.99), "bars |basis| > 50 bps": int((d.abs() > 50).sum()),
           "return corr": rb.corr(ro)}
    e = OKXB[("EUR", "4H")].get(a)
    if e is not None:
        syn = H.synthetic_bars(o, FX[("USDT-EUR", "4H")])
        k = syn[["close", "volume"]].join(e[["close", "volume"]], rsuffix="_e", how="inner")
        k = k[(k.volume > 0) & (k.volume_e > 0)]
        de = 1e4 * np.log(k.close_e / k.close)
        row.update({"EUR bars": len(k), "EUR median |basis| bps": de.abs().median(),
                    "EUR p99 |basis| bps": de.abs().quantile(0.99), "EUR bars > 50 bps": int((de.abs() > 50).sum())})
    pa.append(row)
PRICE_AGREE = pd.DataFrame(pa).set_index("asset")
display(PRICE_AGREE.round(3))
print("medians across assets:", PRICE_AGREE.median(numeric_only=True).round(2).to_dict())
""")

md(r"""
### 2.2 OKX `1Dutc` against OKX 4H candles

For RSI the daily bar must be a closed UTC day. On days with six 4H candles, the `1Dutc` candle is compared with the
day rebuilt from those candles: first open, max high, min low, last close. The check runs separately before and after
2022-06-01. A day can legitimately differ when one of its 4H candles had no trades. That flat candle carries the
previous close, while the daily candle is built from traded prices only. Those days are counted apart from
unexplained differences.
""")

code(r"""
chk = []
for q in C.OKX_QUOTES:
    for a, d1 in OKXB[(q, "1Dutc")].items():
        h4 = OKXB[(q, "4H")].get(a)
        if h4 is None:
            continue
        h = h4.copy()
        h["day"] = h["bar_start"].dt.floor("D")
        h["flat"] = h["volume"] <= 0
        g = h.groupby("day").agg(n=("open", "size"), o=("open", "first"), hi=("high", "max"), lo=("low", "min"),
                                 c=("close", "last"), v=("volume", "sum"), first_flat=("flat", "first"),
                                 any_flat=("flat", "any"))
        g = g[g.n == 6]
        j = d1.set_index("bar_start")[["open", "high", "low", "close", "volume"]].join(g, how="inner")
        rel = lambda x, y: (np.abs(x / y - 1) < 1e-9)
        for per, jj in (("before 2022-06", j[j.index < C.CONSISTENT_OKX_FROM]), ("from 2022-06", j[j.index >= C.CONSISTENT_OKX_FROM])):
            if not len(jj):
                continue
            ok = rel(jj.open, jj.o) & rel(jj.high, jj.hi) & rel(jj.low, jj.lo) & rel(jj.close, jj.c)
            # a flat (no-trade) 4H bar carries the previous close; the daily candle only uses traded prices
            explained = ~ok & jj.any_flat
            chk.append({"quote": q, "period": per, "asset": a, "days": len(jj), "all four equal": ok.mean(),
                        "close equal": rel(jj.close, jj.c).mean(),
                        "differ, day has a no-trade 4H bar": int(explained.sum()),
                        "differ, unexplained": int((~ok & ~jj.any_flat).sum()),
                        "1Dutc volume 0 while 4H traded": int(((jj.volume <= 0) & (jj.v > 0)).sum())})
DCHK = pd.DataFrame(chk)
display(DCHK.groupby(["quote", "period"]).agg(instruments=("asset", "count"), days=("days", "sum"),
                                              all_four_equal=("all four equal", "mean"),
                                              close_equal=("close equal", "mean"),
                                              differ_no_trade_4h_bar=("differ, day has a no-trade 4H bar", "sum"),
                                              differ_unexplained=("differ, unexplained", "sum"),
                                              stale_daily_candles=("1Dutc volume 0 while 4H traded", "sum")))
bad = DCHK[DCHK["differ, unexplained"] > 0].sort_values("differ, unexplained", ascending=False)
print("instrument-periods with unexplained differences:", len(bad), "| all of them USDT before 2022-06:",
      bool(((bad.period == "before 2022-06") & (bad.quote == "USDT")).all()))
display(bad.head(8))
""")

md(r"""
### 2.3 Matched windows

On each asset and OKX book, trades are counted from **max(first Binance bar, first OKX bar) + 90 days**, rounded up to
the next UTC day, until the data end. B, C and CU use the OKX book from its first valid bar. A uses Binance's full
history for its indicators but counts only trades entered in the same window. Every variant of one asset therefore
covers identical dates. An asset enters a comparison when its window has at least 180 days.
""")

code(r"""
WIN = {}
rows = []
for s in STRATS:
    for q in C.OKX_QUOTES:
        for a in C.ASSETS:
            w = H.matched_window(BIN[IV[s]].get(a), OKXB[(q, OB[s])].get(a))
            days = (w[1] - w[0]).days if w else 0
            WIN[(s, q, a)] = w if days >= C.MIN_MATCHED_DAYS else None
            rows.append({"strategy": LBL[s], "quote": q, "asset": a, "start": w[0] if w else pd.NaT, "days": days,
                         "in comparison": days >= C.MIN_MATCHED_DAYS,
                         "traded share": H.traded_share(OKXB[(q, OB[s])][a], w) if w else np.nan})
WTAB = pd.DataFrame(rows)
display(WTAB.groupby(["strategy", "quote"], sort=False).agg(
    assets_in_comparison=("in comparison", "sum"), earliest_start=("start", "min"), median_start=("start", "median"),
    median_days=("days", "median"), asset_days=("days", lambda d: int(d[d >= C.MIN_MATCHED_DAYS].sum())),
    median_traded_share=("traded share", "median"), min_traded_share=("traded share", "min")))
short = WTAB[(~WTAB["in comparison"])].groupby(["strategy", "quote"]).asset.apply(lambda s: ", ".join(s))
display(Markdown("**Assets left out of each comparison** (no OKX book, or fewer than 180 matched days):"))
display(short.to_frame("assets"))
""")

# =====================================================================================================================
md(r"""
## 3. Signals: same bar, delayed, venue-exclusive

Every entry signal (a rule-level candidate: an RSI cross above 70, a qualifying Donchian breakout) in the matched window
is paired across venues. Pairs on the **same bar** come first. Then come one-to-one nearest pairs within 3 bars (4h)
or 2 days (1d), counted as **delayed**, with the venue that signalled first. A signal without a partner is
**venue-exclusive**, unless the other venue had no valid bar at that time (**without data**). Shares are of distinct
signal events: a pair counts once. Executed entries depend on the position state, so they are compared separately.
""")

code(r"""
RAW_CACHE = {}


def raw_of(s, venue, a, q="USDT", conv=C.OKX_EMPTY_BARS):
    cache = RAW_CACHE.setdefault((conv, s), {})
    k = ("binance", a) if venue == "binance" else ("okx", q, a)
    if k not in cache:
        if venue == "binance" and ("binance", a) in RAW_CACHE.get((C.OKX_EMPTY_BARS, s), {}):
            cache[k] = RAW_CACHE[(C.OKX_EMPTY_BARS, s)][k]          # Binance runs do not depend on the OKX rule
        else:
            b = BIN[IV[s]][a] if venue == "binance" else OKXS[conv][(q, OB[s])][a]
            cache[k] = H.raw_run(b, s)
    return cache[k]


def in_window(times, w):
    t = pd.to_datetime(pd.Series(times), utc=True)
    return t[(t >= w[0]) & (t < w[1])]


SIGM, SIG_ROWS = {}, []
for s in STRATS:
    tol = C.SIGNAL_TOLERANCE_BARS[IV[s]]
    for q in C.OKX_QUOTES:
        parts, parts_tr = [], []
        for a in C.ASSETS:
            w = WIN[(s, q, a)]
            if w is None:
                continue
            rb, ro = raw_of(s, "binance", a), raw_of(s, "okx", a, q)
            eb = in_window(rb.events.loc[rb.events.side > 0, "decision_time"], w)
            eo = in_window(ro.events.loc[ro.events.side > 0, "decision_time"], w)
            ob_ = OKXB[(q, OB[s])][a]
            bb_ = BIN[IV[s]][a]
            vo = ob_.loc[ob_.complete == 1, "bar_end"]
            vb = bb_.loc[bb_.complete == 1, "bar_end"]
            m = qt.match_signals(eb, eo, bar=BAR_TD[s], tolerance=tol, valid_a=vb, valid_b=vo,
                                 labels=("Binance", "OKX"))
            parts.append(m.assign(asset=a))
            tb = in_window(rb.trades["decision_time"], w)
            to = in_window(ro.trades["decision_time"], w)
            mt = qt.match_signals(tb, to, bar=BAR_TD[s], tolerance=tol, valid_a=vb, valid_b=vo, labels=("Binance", "OKX"))
            parts_tr.append(mt.assign(asset=a))
        for kind, pp in (("entry signals", parts), ("executed entries", parts_tr)):
            M = pd.concat(pp, ignore_index=True)
            SIGM[(s, q, kind)] = M
            SIG_ROWS.append({"strategy": LBL[s], "OKX book": q, "compared": kind, "assets": len(pp),
                             **qt.signal_match_summary(M, labels=("Binance", "OKX"))})
SIGTAB = pd.DataFrame(SIG_ROWS)
show = ["strategy", "OKX book", "compared", "assets", "events", "share same bar", "share delayed", "Binance first",
        "OKX first", "share Binance only", "share OKX only", "Binance without data", "OKX without data"]
display(SIGTAB[show])
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
cats = ["same bar", "delayed", "Binance only", "OKX only", "without data"]
ccol = ["#3f8f5f", "#d9b23f", "#4c6a92", "#c0504d", "#bdbdbd"]
for ax, s in zip(axes, STRATS):
    labels, data = [], []
    for q in C.OKX_QUOTES:
        M = SIGM[(s, q, "entry signals")]
        n = len(M)
        c = M.category.value_counts()
        wd = c.get("Binance without data", 0) + c.get("OKX without data", 0)
        data.append([c.get("same bar", 0) / n, c.get("delayed", 0) / n, c.get("Binance only", 0) / n,
                     c.get("OKX only", 0) / n, wd / n])
        labels.append(f"OKX {q}\n(n={n})")
    data = np.array(data)
    left = np.zeros(len(labels))
    for k, cat in enumerate(cats):
        ax.barh(labels, data[:, k], left=left, color=ccol[k], label=cat)
        left += data[:, k]
    ax.set_xlim(0, 1)
    ax.set_title(f"{LBL[s]}: entry signals, Binance vs OKX", loc="left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
axes[1].legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout(); plt.show()
""")

md(r"""
For pairs of executed trades that enter on the same bar on both venues, the table below shows how often the exit
decision also falls on the same bar. A different exit changes the trade's return even when the entries agree.
""")

code(r"""
ex_rows = []
for s in STRATS:
    for q in C.OKX_QUOTES:
        same_exit, lags = 0, []
        n = 0
        for a in C.ASSETS:
            w = WIN[(s, q, a)]
            if w is None:
                continue
            tb = raw_of(s, "binance", a).trades
            to = raw_of(s, "okx", a, q).trades
            tb = tb[(tb.decision_time >= w[0]) & (tb.decision_time < w[1]) & (tb.trade_status == "closed")]
            to = to[(to.decision_time >= w[0]) & (to.decision_time < w[1]) & (to.trade_status == "closed")]
            j = tb.merge(to, on="decision_time", suffixes=("_b", "_o"))
            n += len(j)
            lag = (j.exit_decision_time_o - j.exit_decision_time_b) / BAR_TD[s]
            same_exit += int((lag == 0).sum())
            lags += list(lag[lag != 0])
        lags = np.array(lags)
        ex_rows.append({"strategy": LBL[s], "OKX book": q, "same-bar entry pairs": n,
                        "same exit bar": same_exit / n if n else np.nan,
                        "OKX exits later": float((lags > 0).sum() / n) if n else np.nan,
                        "OKX exits earlier": float((lags < 0).sum() / n) if n else np.nan,
                        "median |exit lag| bars (when different)": float(np.median(np.abs(lags))) if len(lags) else np.nan})
display(pd.DataFrame(ex_rows))
""")

# =====================================================================================================================
md(r"""
## 4. A, B and C on matched history, at identical costs

Every variant pays the same cost per fill (10 bps fee + 2 bps slippage), so the differences come only from signals and
prices. Each trade has a fixed notional of 10,000 in the quote currency of its execution book: USDT for A, EUR or USDC
for B, C and CU on those books. The **sleeve** is the equal-weight average of the daily mark-to-market returns of the
assets live that day. Sharpe uses 365 days per year. Intervals come from a paired bootstrap that resamples whole
calendar months, identically for all variants.
""")

code(r"""
VARIANTS = ("A", "B", "C", "CU")
COMMON = (C.FEES_BPS["binance_regular_taker"], C.BASE_SLIPPAGE_BPS)


def make_runs(s, q, conv=C.OKX_EMPTY_BARS, start_floor=None):
    okxb = OKXS[conv]
    runs = []
    for a in C.ASSETS:
        w = WIN[(s, q, a)]
        if w is None:
            continue
        if start_floor is not None:
            w = (max(w[0], start_floor), w[1])
            if (w[1] - w[0]).days < C.MIN_MATCHED_DAYS:
                continue
        raw_of(s, "binance", a, conv=conv)
        raw_of(s, "okx", a, q, conv)
        if a in okxb[("USDT", OB[s])]:
            raw_of(s, "okx", a, "USDT", conv)
        okx_by = {qq: okxb[(qq, OB[s])][a] for qq in C.OKX_QUOTES if a in okxb[(qq, OB[s])]}
        runs.append(H.build_asset_runs(a, s, BIN[IV[s]][a], okx_by, q, w, RAW_CACHE[(conv, s)]))
    return runs


RUNS = {(s, q): make_runs(s, q) for s in STRATS for q in C.OKX_QUOTES}
RAWC = {s: RAW_CACHE[(C.OKX_EMPTY_BARS, s)] for s in STRATS}       # primary-convention raw runs


def evaluate(s, q, costs, variants=VARIANTS, fill_prices=None, runs=None):
    led = H.variant_ledgers(RUNS[(s, q)] if runs is None else runs, costs, variants, fill_prices=fill_prices)
    led = {v: l for v, l in led.items() if l}
    ser = {v: H.sleeve_returns(H.daily_panel(l)) for v, l in led.items()}
    return led, ser


LED, SER, STATS, PAIRS = {}, {}, [], []
for s in STRATS:
    for q in C.OKX_QUOTES:
        led, ser = evaluate(s, q, {v: COMMON for v in VARIANTS})
        LED[(s, q)], SER[(s, q)] = led, ser
        for v in led:
            st = H.sleeve_stats(led[v], v)
            lo, hi = H.sharpe_ci(ser[v])
            STATS.append({"strategy": LBL[s], "OKX book": q, **st, "sharpe_lo": lo, "sharpe_hi": hi})
        pairs = [("B", "A"), ("C", "A"), ("C", "B")] + ([("CU", "B"), ("C", "CU")] if "CU" in ser else [])
        pt = H.paired_table(ser, pairs).reset_index()
        PAIRS.append(pt.assign(strategy=LBL[s], **{"OKX book": q}))
STATS = pd.DataFrame(STATS)
PAIRS = pd.concat(PAIRS, ignore_index=True)
cols = ["strategy", "OKX book", "variant", "assets", "days", "trades", "trades_per_asset_year",
        "turnover_x_notional_per_asset_year", "win_rate", "mean_trade_bps", "ann_return", "sharpe", "sharpe_lo",
        "sharpe_hi", "max_dd", "exposure"]
for s in STRATS:
    display(Markdown(f"**{LBL[s]}**: sleeve statistics at identical costs (ann_return and max_dd per unit of "
                     f"notional per asset slot)"))
    display(STATS[STATS.strategy == LBL[s]][cols].set_index(["OKX book", "variant"]).drop(columns="strategy").round(3))
    display(PAIRS[PAIRS.strategy == LBL[s]].set_index(["OKX book", "comparison"]).drop(columns="strategy").round(3))
""")

code(r"""
fig, axes = plt.subplots(len(STRATS), len(C.OKX_QUOTES), figsize=(15, 6.6), squeeze=False)
for i, s in enumerate(STRATS):
    for j, q in enumerate(C.OKX_QUOTES):
        ax = axes[i, j]
        for v, x in SER[(s, q)].items():
            ax.plot(x.index, x.cumsum(), color=COL[v], lw=1.4 if v in ("B", "C") else 1.0,
                    ls="--" if v == "CU" else "-", label=v)
        ax.set_title(f"{LBL[s]} · OKX {q} book", loc="left", fontsize=9)
        ax.axhline(0, color="#bdbdbd", lw=0.7)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
axes[0, 0].set_ylabel("cumulative sleeve return\n(sum of daily returns)")
axes[1, 0].set_ylabel("cumulative sleeve return\n(sum of daily returns)")
axes[0, -1].legend(fontsize=8, frameon=False)
fig.suptitle("A / B / C (and CU) on matched dates, identical costs: windows differ by book (USDT from 2018-20, "
             "EUR from 2024, USDC from late 2025)", x=0.01, ha="left")
fig.tight_layout(); plt.show()
""")

md(r"""
### 4.1 Sensitivity: bars without trades, and OKX's older history

Two choices could drive the comparison, so both are repeated:

* **Zero-volume OKX bars as segment breaks** (the Binance-kline rule) instead of flat bars. This affects C and CU,
  whose indicators restart on every quiet bar. B is affected only through its fills, which wait for a traded bar.
* **The USDT window from 2022-06-01.** Before that date OKX's USDT `1Dutc` and 4H histories disagree (section 2.2:
  older price precision, stale daily candles). From then on they agree exactly.
""")

code(r"""
sens = []
settings = [("primary (flat bars)", q, {}) for q in ("USDT", "EUR")] + \
           [("empty bars = segment breaks", q, {"conv": C.EMPTY_BARS_SENSITIVITY}) for q in ("USDT", "EUR")] + \
           [("USDT window from 2022-06-01", "USDT", {"start_floor": C.CONSISTENT_OKX_FROM})]
for s in STRATS:
    for name, q, kw in settings:
        runs = RUNS[(s, q)] if not kw else make_runs(s, q, **kw)
        led, ser = evaluate(s, q, {v: COMMON for v in VARIANTS}, runs=runs)
        row = {"strategy": LBL[s], "OKX book": q, "setting": name, "assets": len(runs)}
        for v in led:
            st = H.sleeve_stats(led[v], v)
            row[f"Sharpe {v}"] = st["sharpe"]
            row[f"trades {v}"] = st["trades"]
        pt = H.paired_table(ser, [("C", "B"), ("C", "A")])
        for comp in pt.index:
            row[f"{comp}"] = pt.loc[comp, "Δ Sharpe"]
            row[f"{comp} CI"] = f"[{pt.loc[comp, 'CI low']:+.2f}, {pt.loc[comp, 'CI high']:+.2f}]"
        sens.append(row)
SENS = pd.DataFrame(sens)
display(SENS.set_index(["strategy", "OKX book", "setting"]).round(3))
""")

md(r"""
### 4.2 Per-asset agreement

A sleeve can agree while assets disagree. For each asset on the EUR and USDT books, the table counts whether the net
P&L has the same sign under the variants, and gives the per-asset Sharpe difference.
""")

code(r"""
pa_rows = []
for s in STRATS:
    for q in ("EUR", "USDT"):
        led = LED[(s, q)]
        for a in led["A"]:
            r = {"strategy": LBL[s], "OKX book": q, "asset": a}
            for v in ("A", "B", "C"):
                l = led[v][a]
                r[f"pnl_{v}"] = float(l.daily_pnl.sum())
                r[f"sharpe_{v}"] = qt.sharpe(l.daily_returns.to_numpy())
            pa_rows.append(r)
PA = pd.DataFrame(pa_rows)
agg = PA.groupby(["strategy", "OKX book"]).apply(lambda d: pd.Series({
    "assets": len(d), "B and C same sign": float((np.sign(d.pnl_B) == np.sign(d.pnl_C)).mean()),
    "A and C same sign": float((np.sign(d.pnl_A) == np.sign(d.pnl_C)).mean()),
    "median Sharpe C − B": float((d.sharpe_C - d.sharpe_B).median()),
    "assets C > B": int((d.pnl_C > d.pnl_B).sum()), "assets B > C": int((d.pnl_B > d.pnl_C).sum())}))
display(agg)
""")

# =====================================================================================================================
md(r"""
## 5. Execution costs: historical quotes, finer data and estimates

**Historical OKX order books.** OKX publishes daily 400-level L2 files with a full snapshot every 15 minutes. On 10 fixed
mid-month days (EUR books from January 2024; USDC and a USDT reference group on the 5 days after the USDC books opened),
the snapshot at every **4h boundary** is read. Those boundaries are the fill times of both strategies. Measured per
snapshot: the quoted half-spread, and the cost against mid of a **10,000 market order** walking the book (buy and sell
averaged).

**Binance** publishes no historical spot order books. Its cost is the QuantForge assumption (2 bps slippage), checked
against one current snapshot of both venues. That snapshot is cached at the first run and is a single point, not a
history.
""")

code(r"""
from transfer_warm_cache import book_tasks
tasks = book_tasks()
BK = pd.concat([H.book_snapshots(inst, day) for inst, day in tasks], ignore_index=True)
BK["asset"] = BK.inst.str.split("-").str[0]
BK["quote"] = BK.inst.str.split("-").str[1]
BK["day"] = BK.ts.dt.strftime("%Y-%m-%d")
BK["cost_bps"] = BK[["buy_cost_bps", "sell_cost_bps"]].mean(axis=1)
BK["unfillable"] = BK[["buy_cost_bps", "sell_cost_bps"]].isna().any(axis=1)
BK.loc[BK.unfillable, "cost_bps"] = np.inf          # the 400 levels hold less than 10,000: counted as unaffordable
print(f"{len(tasks)} instrument-days, {len(BK):,} snapshots at 4h boundaries; snapshots whose 400-level book "
      f"could not fill a 10,000 order on one side: {int(BK.unfillable.sum())}")
BOOKSUM = BK.groupby(["quote", "asset"]).agg(snapshots=("cost_bps", "size"), days=("day", "nunique"),
                                             half_spread_bps=("half_spread_bps", "median"),
                                             cost_10k_bps=("cost_bps", "median"),
                                             cost_10k_p90=("cost_bps", lambda x: x.quantile(0.9)),
                                             unfillable_share=("unfillable", "mean"),
                                             depth_400lv=("depth_bid_quote", "median"))
piv = BOOKSUM["cost_10k_bps"].unstack("quote").reindex(C.ASSETS)
display(Markdown("**Median cost of a 10,000 market order vs mid, at the 4h boundaries of the sample days (bps)**; "
                 "`inf` = the book could not fill the order in most snapshots"))
display(piv.round(1).T)
display(Markdown("**Share of snapshots where 10,000 could not be filled within 400 levels**"))
display(BOOKSUM["unfillable_share"].unstack("quote").reindex(C.ASSETS).round(2).T)
cohort = {q: set.intersection(*[set(g.asset) for _, g in BK[BK.quote == q].groupby("day")]) for q in C.OKX_QUOTES}
grp = pd.concat([BK[(BK.quote == q) & BK.asset.isin(cohort[q])].groupby("day").cost_bps.median().rename(
    f"{q} ({len(cohort[q])} books on every day)") for q in C.OKX_QUOTES], axis=1)
display(Markdown("**Median across a fixed set of books, by sample day** (books present on every sample day of their "
                 "quote, so new listings do not move the median)"))
display(grp.round(1))
same_days = BK[BK.day.isin(BK[BK.quote == "USDT"].day.unique()) & BK.asset.isin(C.BOOK_USDT_ASSETS)]
display(Markdown("**Same assets and days, three books** (the 10 USDT reference assets on the USDC-era days):"))
display(same_days.groupby(["asset", "quote"]).cost_bps.median().unstack("quote").round(2))
""")

code(r"""
cur_files = sorted(C.CACHE_DIR.glob("current_books_*.parquet"))
if cur_files:
    CUR = pd.read_parquet(cur_files[-1])
else:
    CUR = H.current_books([f"{a}-{q}" for q in C.OKX_QUOTES for a in C.ASSETS], [f"{a}USDT" for a in C.ASSETS])
    CUR.to_parquet(C.CACHE_DIR / f"current_books_{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H%M%SZ}.parquet", index=False)
CUR["quote"] = np.where(CUR.venue == "Binance", "USDT (Binance)", CUR.inst.str.split("-").str[1] + " (OKX)")
CUR["cost_bps"] = CUR[["buy_cost_bps", "sell_cost_bps"]].mean(axis=1)
print("current snapshot taken at", CUR.retrieved_utc.iloc[0])
display(CUR.groupby("quote").agg(books=("inst", "count"), median_half_spread=("half_spread_bps", "median"),
                                 median_cost_10k=("cost_bps", "median"), p90_cost_10k=("cost_bps", lambda x: x.quantile(.9)),
                                 max_cost_10k=("cost_bps", "max")).round(2))

# cost per fill used in the venue scenarios: measured median per OKX book (fallback: median of its quote group),
# capped at COST_CAP so that an unaffordable book does not turn a sleeve into -inf (such books are excluded from the
# selected universe anyway); Binance: the current snapshot (one point, ESTIMATED history)
COST_CAP = 500.0
qmed = BOOKSUM.groupby("quote").cost_10k_bps.median()
COST_OKX = {}
for q in C.OKX_QUOTES:
    for a in C.ASSETS:
        COST_OKX[(q, a)] = float(min(BOOKSUM.cost_10k_bps.get((q, a), qmed.get(q, np.nan)), COST_CAP))
bin_cur = CUR[CUR.venue == "Binance"].assign(asset=lambda d: d.inst.str.replace("USDT", "", regex=False))
COST_BIN = bin_cur.set_index("asset").cost_bps.clip(upper=COST_CAP).to_dict()
COST_SRC = pd.DataFrame([
    {"component": "fee, Binance", "value": "10 bps taker (regular tier)", "status": "public schedule; QuantForge base"},
    {"component": "fee, OKX EEA", "value": "10 bps taker with X-Perps, 35 bps without (maker 8 / 20)",
     "status": "public schedule; the tier is an ACCOUNT ASSUMPTION"},
    {"component": "spread + impact, OKX, sample days", "value": "measured (10k market order vs mid, 4h boundaries)",
     "status": "historical L2 snapshots"},
    {"component": "spread + impact, OKX, other days", "value": "median of the instrument's sample snapshots",
     "status": "ESTIMATED (stationarity assumed; EUR books thickened over time)"},
    {"component": "spread + impact, Binance", "value": f"{C.BASE_SLIPPAGE_BPS:g} bps per fill (identical-cost runs); "
     "the current-snapshot cost per asset in the venue scenarios",
     "status": "ESTIMATED (no public historical spot book; one current snapshot)"},
    {"component": "latency / fill timing", "value": "fill at the bar open; sensitivity at +1 and +5 minutes",
     "status": "1-minute candles of each venue at the fill times"},
    {"component": "EUR↔USDC / RON conversion, deposits, withdrawals", "value": "not modelled", "status": "ESTIMATED as 0"},
])
display(COST_SRC)
""")

# =====================================================================================================================
md(r"""
## 6. Net results under venue costs, cost sensitivity and fill delays

Three cost scenarios per fill:

* *identical*: 10 + 2 bps everywhere (section 4);
* *OKX with X-Perps*: A pays Binance's 10 bps fee plus the asset's cost in the current Binance book (one snapshot,
  so an estimate of history). B, C and CU pay OKX's 10 bps taker fee plus the measured median cost of their own book
  and asset, capped at 500 bps;
* *OKX without X-Perps*: the same, with OKX's 35 bps taker fee.

These sleeves contain every asset of the comparison, including books the selected universe excludes as too
expensive. Section 10 repeats the net results on the selected universe only.

The cost sweep charges one all-in cost per fill to every variant. Profit is linear in that cost under fixed notional,
so the break-even cost (where the sleeve's annual return reaches 0) follows from two runs.
""")

code(r"""
A_VENUE = lambda a: (C.FEES_BPS["binance_regular_taker"], COST_BIN.get(a, C.BASE_SLIPPAGE_BPS))
SCEN = {
    "identical 10+2": lambda v, q, a: COMMON,
    "OKX with X-Perps": lambda v, q, a: A_VENUE(a) if v == "A" else (C.FEES_BPS["okx_eea_xperps_taker"], COST_OKX[(q, a)]),
    "OKX without X-Perps": lambda v, q, a: A_VENUE(a) if v == "A" else (C.FEES_BPS["okx_eea_plain_taker"], COST_OKX[(q, a)]),
}
srows, SCEN_SER = [], {}
for s in STRATS:
    for q in ("EUR", "USDC", "USDT"):
        for name, f in SCEN.items():
            costs = {(v, r.asset): f(v, q, r.asset) for r in RUNS[(s, q)] for v in VARIANTS}
            led, ser = evaluate(s, q, costs)
            SCEN_SER[(s, q, name)] = ser
            for v in led:
                st = H.sleeve_stats(led[v], v)
                srows.append({"strategy": LBL[s], "OKX book": q, "scenario": name, "variant": v,
                              "ann_return": st["ann_return"], "sharpe": st["sharpe"], "max_dd": st["max_dd"],
                              "mean_trade_bps": st["mean_trade_bps"]})
SCEN_TAB = pd.DataFrame(srows)
for s in STRATS:
    display(Markdown(f"**{LBL[s]}**: Sharpe by cost scenario"))
    display(SCEN_TAB[SCEN_TAB.strategy == LBL[s]].pivot_table(index=["OKX book", "scenario"], columns="variant",
                                                               values="sharpe", sort=False).round(3))
avg_cost = {q: np.nanmedian([COST_OKX[(q, r.asset)] for s in STRATS for r in RUNS[(s, q)]]) for q in C.OKX_QUOTES}
print("median measured book cost per fill over the assets in the comparisons (bps):",
      {q: round(v, 2) for q, v in avg_cost.items()})
""")

code(r"""
def sweep(s, q, variants=VARIANTS):
    out = {}
    for c0 in (0.0, 10.0):
        led, ser = evaluate(s, q, {v: (c0, 0.0) for v in variants})
        out[c0] = {v: x for v, x in ser.items()}
    rows = []
    for v in out[0.0]:
        r0 = out[0.0][v]
        r1 = out[10.0][v].reindex(r0.index)
        slope = (r1 - r0) / 10.0                                   # daily return per bp of cost per fill
        for c in C.COST_GRID_BPS:
            x = r0 + slope * c
            rows.append({"variant": v, "cost_bps": c, "sharpe": qt.sharpe(x.to_numpy()), "ann_return": x.mean() * 365})
        be = -r0.mean() / slope.mean() if slope.mean() < 0 else np.nan
        rows.append({"variant": v, "cost_bps": "break-even", "sharpe": 0.0, "ann_return": 0.0, "break_even": be})
    return pd.DataFrame(rows)


SWEEP = {}
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
k = 0
for s in STRATS:
    for q in ("EUR", "USDT"):
        sw = sweep(s, q)
        SWEEP[(s, q)] = sw
        ax = axes[k]; k += 1
        g = sw[sw.cost_bps != "break-even"]
        for v, x in g.groupby("variant"):
            ax.plot(x.cost_bps.astype(float), x.sharpe, color=COL[v], marker="o", ms=3, label=v,
                    ls="--" if v == "CU" else "-")
        for name, c in (("Binance 10+2", 12), ("OKX 10+book", 10 + avg_cost[q]), ("OKX 35+book", 35 + avg_cost[q])):
            ax.axvline(c, color="#bdbdbd", lw=0.8, ls=":")
            ax.text(c, 0.98, name, rotation=90, fontsize=7, va="top", ha="right", color="#8a8980",
                    transform=ax.get_xaxis_transform())
        ax.axhline(0, color="#8a8980", lw=0.7)
        ax.set_title(f"{LBL[s]} · OKX {q} window", loc="left", fontsize=9)
        ax.set_xlabel("all-in cost per fill (bps)")
axes[0].set_ylabel("sleeve Sharpe"); axes[-1].legend(fontsize=8, frameon=False)
fig.tight_layout(); plt.show()
be = pd.concat([sw[sw.cost_bps == "break-even"].assign(strategy=LBL[s], book=q)
                for (s, q), sw in SWEEP.items()])[["strategy", "book", "variant", "break_even"]]
display(Markdown("**Break-even all-in cost per fill (bps)**: the cost at which the sleeve's mean daily return is 0"))
display(be.pivot_table(index=["strategy", "book"], columns="variant", values="break_even").round(1))
""")

md(r"""
### 6.1 Fill timing: what if the order fills one or five minutes after the bar close?

The ledgers fill at the bar open, which is the first trade at or after the decision. A live system sees the closed bar
a moment later: in B it must also fetch the Binance bar and send the order to OKX. 1-minute candles of each execution
venue are loaded at every fill time of the EUR-window trades. The fill price is then replaced by the close of the
first minute or of the fifth minute. Costs are identical (10 + 2 bps).
""")

code(r"""
DELAY_ROWS, SLIP_ROWS = [], []
for s in STRATS:
    q = "EUR"
    need, buys, sells, asset_of = {}, {}, {}, {}
    for r in RUNS[(s, q)]:
        for v in VARIANTS:
            if v not in r.trades:
                continue
            tr = r.trades[v]
            tr = tr[(tr.entry_time >= r.window[0]) & (tr.entry_time < r.window[1])]
            venue, inst = ("Binance", f"{r.asset}USDT") if v == "A" else ("OKX", f"{r.asset}-{q}")
            times = pd.concat([tr.entry_time, tr.exit_time.dropna()])
            need.setdefault((venue, inst), set()).update(times)
            buys.setdefault((venue, inst), set()).update(tr.entry_time)
            sells.setdefault((venue, inst), set()).update(tr.exit_time.dropna())
            asset_of[(venue, inst)] = r.asset
    MIN = {k: H.minute_fills(k[0], k[1], sorted(t)) for k, t in need.items()}
    for d in (0,) + tuple(C.FILL_DELAYS_MIN):
        fp = None
        if d:
            fp = {}
            for r in RUNS[(s, q)]:
                for v in VARIANTS:
                    k = ("Binance", f"{r.asset}USDT") if v == "A" else ("OKX", f"{r.asset}-{q}")
                    if k in MIN:
                        fp[(v, r.asset)] = MIN[k][f"close_{d}m"].dropna()
        led, ser = evaluate(s, q, {v: COMMON for v in VARIANTS}, fill_prices=fp)
        for v in led:
            st = H.sleeve_stats(led[v], v)
            DELAY_ROWS.append({"strategy": LBL[s], "fill": "bar open" if d == 0 else f"+{d} min", "variant": v,
                               "sharpe": st["sharpe"], "ann_return": st["ann_return"],
                               "mean_trade_bps": st["mean_trade_bps"]})
    for (venue, inst), m in MIN.items():
        a = asset_of[(venue, inst)]
        bars = BIN[IV[s]][a] if venue == "Binance" else OKXB[(q, OB[s])][a]
        bar_open = bars.set_index("bar_start")["open"].reindex(m.index)
        late_first_trade = (np.abs(m["open_1m"] / bar_open - 1) > 1e-9).mean()
        is_buy = m.index.isin(list(buys[(venue, inst)]))
        is_sell = m.index.isin(list(sells[(venue, inst)]))
        for d in C.FILL_DELAYS_MIN:
            x = 1e4 * (m[f"close_{d}m"] / bar_open - 1)                 # move from the price the ledger used
            adverse = pd.concat([x[is_buy], -x[is_sell]])
            SLIP_ROWS.append({"strategy": LBL[s], "venue": venue, "delay": f"+{d} min", "inst": inst,
                              "fills": int(x.notna().sum()), "mean |move| bps": float(x.abs().mean()),
                              "mean adverse move bps": float(adverse.mean()),
                              "bar open ≠ first-minute open": float(late_first_trade),
                              "missing minutes": int(m[f"close_{d}m"].isna().sum())})
DELAY = pd.DataFrame(DELAY_ROWS)
display(DELAY.pivot_table(index=["strategy", "fill"], columns="variant", values="sharpe", sort=False).round(3))
display(DELAY.pivot_table(index=["strategy", "fill"], columns="variant", values="mean_trade_bps", sort=False).round(1))
SLIP = pd.DataFrame(SLIP_ROWS)
display(Markdown("**From the bar open used by the ledgers to the delayed fill** (bps; median over instruments). "
                 "*Adverse* is signed against the order (a buy filling higher, a sell lower). *Bar open ≠ first-minute "
                 "open* is the share of fill times where the bar's open is not the first-minute open. On a thin book "
                 "the bar's first trade can come long after the boundary, so its 'open' is not the price at the "
                 "decision time."))
display(SLIP.groupby(["strategy", "venue", "delay"]).agg(
    instruments=("inst", "count"), fills=("fills", "sum"), median_abs_move=("mean |move| bps", "median"),
    median_adverse_move=("mean adverse move bps", "median"),
    bar_open_not_first_minute=("bar open ≠ first-minute open", "median"),
    missing_minutes=("missing minutes", "sum")).round(2))
""")

# =====================================================================================================================
md(r"""
## 7. The currency effect

`B − A` on the EUR book mixes three things: the trades are measured in EUR instead of USDT, the EUR book trades at a
small basis to the USDT book, and C also computes its indicators on EUR prices. The chain below separates them on the
EUR-window assets, at identical costs:

| step | signals | fills and marks | effect isolated by the step |
|---|---|---|---|
| **CUSD** | OKX `X-USDT` | OKX `X-USDT` (in USDT) | |
| **TR** | OKX `X-USDT` | synthetic `X-USDT × USDT-EUR` (in EUR) | TR − CUSD: **FX translation** of identical trades |
| **CU** | OKX `X-USDT` | real OKX `X-EUR` book | CU − TR: **EUR-book basis** (liquidity, staleness) |
| **C** | OKX `X-EUR` | OKX `X-EUR` | C − CU: **signals computed on EUR prices** |

The USDC books get the same chain, with `X-USDT / USDC-USDT`.
""")

code(r"""
CUR_ROWS, CUR_PAIRS, CUR_SER = [], [], {}
for s in STRATS:
    for q, fxinst, divide in (("EUR", "USDT-EUR", False), ("USDC", "USDC-USDT", True)):
        fx = FX[(fxinst, OB[s])]
        led = {"CUSD": {}, "TR": {}, "CU": {}, "C": {}}
        for r in RUNS[(s, q)]:
            if "USDT" not in r.okx_bars:
                continue
            ub = r.okx_bars["USDT"]
            ru = RAWC[s][("okx", "USDT", r.asset)]
            syn = H.synthetic_bars(ub, fx, divide=divide)
            led["CUSD"][r.asset] = H.ledger(ru.trades, ub, r.window, *COMMON)
            led["TR"][r.asset] = H.ledger(qt.rebase_trades(ru.trades, syn), syn, r.window, *COMMON)
            led["CU"][r.asset] = H.ledger(r.trades["CU"], r.exec_bars["CU"], r.window, *COMMON)
            led["C"][r.asset] = H.ledger(r.trades["C"], r.exec_bars["C"], r.window, *COMMON)
        ser = {k: H.sleeve_returns(H.daily_panel(v)) for k, v in led.items()}
        CUR_SER[(s, q)] = ser
        for k in led:
            st = H.sleeve_stats(led[k], k)
            CUR_ROWS.append({"strategy": LBL[s], "book": q, "step": k, "assets": st["assets"], "days": st["days"],
                             "trades": st["trades"], "mean_trade_bps": st["mean_trade_bps"],
                             "ann_return": st["ann_return"], "sharpe": st["sharpe"]})
        pt = H.paired_table(ser, [("TR", "CUSD"), ("CU", "TR"), ("C", "CU"), ("C", "CUSD")]).reset_index()
        CUR_PAIRS.append(pt.assign(strategy=LBL[s], book=q))
CUR_TAB = pd.DataFrame(CUR_ROWS)
display(CUR_TAB.set_index(["strategy", "book", "step"]).round(3))
display(pd.concat(CUR_PAIRS).set_index(["strategy", "book", "comparison"]).round(3))
""")

md(r"""
**The account currency.** The chain above measures each trade in its own quote currency. A Romanian account funded in
EUR that trades USD-quoted books (USDC) also holds USD stablecoins **while flat**. Its EUR value then moves with EUR/USD
all the time, not only during trades. The table measures both accounts in EUR on the EUR-window assets: the USD-quoted
OKX run (CUSD, in USDT, translated daily with OKX's `USDT-EUR` close, cash included) against the EUR-quoted C.
USDC itself is also not exactly USDT: its OKX `USDC-USDT` rate is shown below, including the March 2023 de-peg.
""")

code(r"""
fx_d = FX[("USDT-EUR", "1Dutc")].set_index("bar_start")["close"]
fx_d.index = fx_d.index + pd.Timedelta(days=1)            # the close is known at the end of its day
acct = []
for s in STRATS:
    ser = CUR_SER[(s, "EUR")]
    usd = ser["CUSD"]
    g = fx_d.reindex(usd.index.tz_convert("UTC").normalize() + pd.Timedelta(days=1)).ffill().to_numpy()
    fxr = pd.Series(g, index=usd.index).pct_change().fillna(0.0)
    usd_in_eur = (1 + usd) * (1 + fxr) - 1
    for name, x in (("USD-quoted account in USDT", usd), ("USD-quoted account in EUR (cash in USD)", usd_in_eur),
                    ("EUR-quoted account (C on X-EUR)", ser["C"]), ("EUR/USDT itself (always held)", fxr)):
        acct.append({"strategy": LBL[s], "series": name, "days": len(x), "ann_return": x.mean() * 365,
                     "ann_vol": x.std() * np.sqrt(365), "sharpe": qt.sharpe(x.to_numpy())})
display(pd.DataFrame(acct).set_index(["strategy", "series"]).round(3))

peg = FX[("USDC-USDT", "1Dutc")].set_index("bar_start")
dev = 1e4 * (peg["close"] - 1)
print(f"OKX USDC-USDT daily close: {len(peg)} days from {peg.index[0].date()}; median |deviation| "
      f"{dev.abs().median():.1f} bps, p99 {dev.abs().quantile(.99):.1f} bps; lowest low {peg['low'].min():.4f} on "
      f"{peg['low'].idxmin().date()}")
fig, ax = plt.subplots(figsize=(12, 2.6))
ax.plot(peg.index, peg["close"], color="#4c6a92", lw=0.9, label="close")
ax.fill_between(peg.index, peg["low"], peg["high"], color="#4c6a92", alpha=0.2, lw=0, label="daily range")
ax.axvline(pd.Timestamp("2025-08-21", tz="UTC"), color="#c0504d", ls=":", lw=1)
ax.text(pd.Timestamp("2025-08-21", tz="UTC"), ax.get_ylim()[0], " OKX X-USDC books open", color="#c0504d", fontsize=8,
        va="bottom")
ax.set_title("OKX USDC-USDT (1Dutc)", loc="left"); ax.legend(fontsize=8, frameon=False, loc="lower right")
plt.show()
""")

# =====================================================================================================================
md(r"""
## 8. Trades that explain the differences

On each asset, the executed trades of A and C are paired by entry decision: same bar, or within the signal tolerance.
The rows show the largest P&L differences per 10,000 notional, at identical costs, on the EUR book (EEA-tradeable, with
currency) and on the USDT book (pure venue). Every timestamp is the UTC bar end at which the decision was taken. For
an exclusive trade, the other venue's indicator on that same bar shows how close it came to signalling.
""")

code(r"""
IND = {}


def ind(s, venue, a, q):
    k = (s, venue, a, q)
    if k not in IND:
        b = BIN[IV[s]][a] if venue == "Binance" else OKXB[(q, OB[s])][a]
        IND[k] = H.indicator_series(b, s)
    return IND[k]


def describe(s, venue, a, q, t):
    x = ind(s, venue, a, q)
    if t not in x.index:
        return "no bar"
    r = x.loc[t]
    if s == "rsi_cross_above":
        prev = x["rsi_value"].shift(1).get(t, np.nan)
        return f"RSI {prev:.1f}→{r.rsi_value:.1f}"
    return (f"brk {r.long_breakout_atr:.2f} ATR, ADX {r.adx_value:.1f}, "
            f"{'>' if r.close > r.ema_trend else '<'}EMA, close {r.close:.6g} vs dc_high {r.dc_high:.6g}")


EXPL = {}
for s in STRATS:
    tol = C.SIGNAL_TOLERANCE_BARS[IV[s]]
    for q in ("EUR", "USDT"):
        rows = []
        for r in RUNS[(s, q)]:
            la, lc = LED[(s, q)]["A"][r.asset].trades, LED[(s, q)]["C"][r.asset].trades
            ta = r.trades["A"].set_index("trade_id")
            tc = r.trades["C"].set_index("trade_id")
            la = la.assign(dec=la.trade_id.map(ta.decision_time), xdec=la.trade_id.map(ta.exit_decision_time),
                           why=la.trade_id.map(ta.exit_reason))
            lc = lc.assign(dec=lc.trade_id.map(tc.decision_time), xdec=lc.trade_id.map(tc.exit_decision_time),
                           why=lc.trade_id.map(tc.exit_reason))
            m = qt.match_signals(la.dec, lc.dec, bar=BAR_TD[s], tolerance=tol, labels=("A", "C"))
            ia, ic = la.set_index("dec"), lc.set_index("dec")
            for row in m.itertuples():
                ra = ia.loc[row.time_A] if pd.notna(row.time_A) else None
                rc = ic.loc[row.time_C] if pd.notna(row.time_C) else None
                pnl_a = float(ra.net_pnl) if ra is not None and pd.notna(ra.net_pnl) else 0.0
                pnl_c = float(rc.net_pnl) if rc is not None and pd.notna(rc.net_pnl) else 0.0
                note = ""
                if ra is None:
                    note = "Binance on that bar: " + describe(s, "Binance", r.asset, q, row.time_C)
                elif rc is None:
                    note = f"OKX {q} on that bar: " + describe(s, "OKX", r.asset, q, row.time_A)
                rows.append({"asset": r.asset, "category": row.category if row.category != "delayed" else
                             f"delayed {int(row.lag_bars):+d} bars", "A decision": row.time_A, "C decision": row.time_C,
                             "A exit decision": ra.xdec if ra is not None else pd.NaT,
                             "C exit decision": rc.xdec if rc is not None else pd.NaT,
                             "A exit": ra.why if ra is not None else "", "C exit": rc.why if rc is not None else "",
                             "A entry px": ra.entry_price if ra is not None else np.nan,
                             "C entry px": rc.entry_price if rc is not None else np.nan,
                             "A net %": 100 * ra.net_return if ra is not None else np.nan,
                             "C net %": 100 * rc.net_return if rc is not None else np.nan,
                             "Δ P&L (C − A)": pnl_c - pnl_a, "why": note})
        E = pd.DataFrame(rows)
        E["abs"] = E["Δ P&L (C − A)"].abs()
        EXPL[(s, q)] = E
        tot = E["Δ P&L (C − A)"].sum()
        by = E.assign(cat=E.category.str.replace(r"delayed.*", "delayed", regex=True)).groupby("cat")["Δ P&L (C − A)"]
        display(Markdown(f"**{LBL[s]} · OKX {q} book**: total Δ P&L (C − A) {tot:+,.0f} per 10k slot; by pairing "
                         f"category: " + ", ".join(f"{k} {v:+,.0f} ({n} trades)" for (k, v), n in
                                                    zip(by.sum().items(), by.size()))))
        display(E.sort_values("abs", ascending=False).head(6).drop(columns="abs").round(2))
""")

code(r"""
def show_trade(s, q, row, ax):
    a = row["asset"]
    t0 = min(x for x in (row["A decision"], row["C decision"]) if pd.notna(x))
    t1 = max(x for x in (row["A exit decision"], row["C exit decision"], t0) if pd.notna(x))
    lo, hi = t0 - 12 * BAR_TD[s], t1 + 6 * BAR_TD[s]
    xb = ind(s, "Binance", a, q).loc[lo:hi]
    xo = ind(s, "OKX", a, q).loc[lo:hi]
    base_b, base_o = xb["close"].asof(t0), xo["close"].asof(t0)
    ax.plot(xb.index, 100 * (xb["close"] / base_b - 1), color=COL["A"], lw=1.2, label="Binance USDT close")
    ax.plot(xo.index, 100 * (xo["close"] / base_o - 1), color=COL["C"], lw=1.2, label=f"OKX {q} close")
    for col, c, mk in (("A decision", COL["A"], "^"), ("C decision", COL["C"], "^"),
                       ("A exit decision", COL["A"], "v"), ("C exit decision", COL["C"], "v")):
        if pd.notna(row[col]):
            src = xb if col.startswith("A") else xo
            base = base_b if col.startswith("A") else base_o
            y = 100 * (src["close"].asof(row[col]) / base - 1)
            ax.scatter([row[col]], [y], marker=mk, color=c, s=50, zorder=3)
    ax.set_title(f"{LBL[s]} · {a} · OKX {q}: {row['category']}, Δ {row['Δ P&L (C − A)']:+,.0f}", loc="left",
                 fontsize=9)
    ax.set_ylabel("% from first decision close")
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))


picks = []
for s in STRATS:
    for q in ("EUR", "USDT"):
        E = EXPL[(s, q)]
        picks += [(s, q, E.sort_values("abs", ascending=False).iloc[0])]
fig, axes = plt.subplots(2, 2, figsize=(14, 6.4))
for ax, (s, q, row) in zip(axes.ravel(), picks):
    show_trade(s, q, row, ax)
axes[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Largest A-vs-C difference per strategy and book (▲ entry decision, ▼ exit decision; blue Binance, "
             "green OKX)", x=0.01, ha="left")
fig.tight_layout(); plt.show()
""")

# =====================================================================================================================
md(r"""
## 9. Identical history, and how much of the original universe it covers

The *original* reference is A on the full Binance history used in `primary_strategy_evaluation.ipynb`: 40 assets, each
from its first bar + 90 days to the data end, at the same identical costs. Each OKX comparison covers only part of
it. The table reports that part in assets, asset-days, A's trades and A's net P&L.
""")

code(r"""
full = {}
for s in STRATS:
    leds = {}
    for a, b in BIN[IV[s]].items():
        w = ((b["bar_start"].iloc[0] + pd.Timedelta(days=C.PREROLL_DAYS)).ceil("D"), C.DATA_END)
        leds[a] = H.ledger(raw_of(s, "binance", a).trades, b, w, *COMMON)
    full[s] = leds
FULL_STATS = {s: H.sleeve_stats(l, "A full") for s, l in full.items()}
frac = []
for s in STRATS:
    fs = FULL_STATS[s]
    full_days = sum(len(l.daily_equity) for l in full[s].values())
    for q in C.OKX_QUOTES:
        st = STATS[(STATS.strategy == LBL[s]) & (STATS["OKX book"] == q) & (STATS.variant == "A")].iloc[0]
        days = sum(len(l.daily_equity) for l in LED[(s, q)]["A"].values())
        frac.append({"strategy": LBL[s], "comparison": f"OKX {q} book", "assets": f"{st.assets} / {len(C.ASSETS)}",
                     "asset-days": days / full_days, "A trades": st.trades / fs["trades"],
                     "A net P&L": st.net_pnl / fs["net_pnl"], "A Sharpe (window)": st.sharpe,
                     "A Sharpe (full Binance)": fs["sharpe"],
                     "window": f"{min(r.window[0] for r in RUNS[(s, q)]).date()} → {C.DATA_END.date()}"})
FRAC = pd.DataFrame(frac)
display(FRAC.set_index(["strategy", "comparison"]).round(3))
""")

# =====================================================================================================================
md(r"""
## 10. Decision per strategy

The rule was fixed before the OKX runs (`transfer_config.py`):

* **Signal venue.** OKX signals (C) are preferred, unless on the EEA-tradeable book B beats C by more than 0.10 Sharpe
  **and** the paired interval of B − C excludes 0. The same test between CU (OKX USDT signals) and C decides whether
  C's own book should supply the signals.
* **Too thin to distinguish.** When the half-width of the interval of B − C exceeds 0.10, the overlap cannot tell the
  choices apart at that margin. The years of overlap needed are then extrapolated, assuming the half-width shrinks
  like 1/√T.
* **Execution book.** A single quote currency per account: the EEA book (EUR or USDC) with the lower median measured
  10k cost over the assets both books share. EUR wins ties within 2 bps, because the account is funded in EUR and a USD
  book adds EUR/USD exposure while flat (section 7).
* **Eligible universe.** Every asset whose chosen book is listed and live, with a median measured 10k cost of at most
  25 bps over at least 12 snapshots. Assets outside that are listed with the reason.

**Two amendments, made after the results and shown next to the literal reading.**

1. *Execution book.* The pre-registered statistic, the median over all shared assets, is set by books that the
   eligibility criterion excludes anyway (median costs from 30 bps to above 10,000 bps, or unfillable). The amended
   statistic is the median over the assets that pass the eligibility criterion on at least one of the two books.
2. *Signal source.* The rule compares B with C and CU with C. It does not say what to do when B beats C, CU does
   not, and B and CU cannot be told apart. The amended reading applies the stated preference for OKX. The candidates
   are ordered C (signals on the execution book), CU (OKX USDT book), B (Binance). The choice is the most preferred
   candidate that no less-preferred candidate beats by the rule.
""")

code(r"""
def beats(pt, x, y):
    # (x beats y by the rule, Δ Sharpe x − y, CI low, CI high) from a paired table with rows "p − q"
    if f"{x} − {y}" in pt.index:
        r = pt.loc[f"{x} − {y}"]; d, lo, hi = r["Δ Sharpe"], r["CI low"], r["CI high"]
    elif f"{y} − {x}" in pt.index:
        r = pt.loc[f"{y} − {x}"]; d, lo, hi = -r["Δ Sharpe"], -r["CI high"], -r["CI low"]
    else:
        return False, np.nan, np.nan, np.nan
    return bool(d > C.DECISION_MARGIN_SHARPE and lo > 0), float(d), float(lo), float(hi)


# ---------------------------------------------------------------- execution book
ce = BOOKSUM.xs("EUR", level="quote").cost_10k_bps
cu_ = BOOKSUM.xs("USDC", level="quote").cost_10k_bps
shared = ce.index.intersection(cu_.index)
elig_any = [a for a in shared if min(ce[a], cu_[a]) <= C.MAX_BOOK_COST_BPS]
pick = lambda e, u: "EUR" if e <= u + 2.0 else "USDC"
BOOK_RULE = pd.DataFrame([
    {"statistic": "pre-registered: median 10k cost, all shared assets", "assets": len(shared),
     "EUR": ce[shared].median(), "USDC": cu_[shared].median()},
    {"statistic": "amended: median 10k cost, assets eligible on either book", "assets": len(elig_any),
     "EUR": ce[elig_any].median(), "USDC": cu_[elig_any].median()},
    {"statistic": "assets eligible (median cost <= 25 bps, >= 12 snapshots)", "assets": len(shared),
     "EUR": float(((ce[shared] <= C.MAX_BOOK_COST_BPS)).sum()), "USDC": float((cu_[shared] <= C.MAX_BOOK_COST_BPS).sum())},
]).set_index("statistic")
EXEC_PRE = pick(*BOOK_RULE.iloc[0][["EUR", "USDC"]])
EXEC_Q = pick(*BOOK_RULE.iloc[1][["EUR", "USDC"]])
display(BOOK_RULE.round(1))
display(Markdown(f"Execution book: pre-registered statistic → **X-{EXEC_PRE}**; amended statistic → **X-{EXEC_Q}** "
                 f"(used below). Assets eligible on either book: {', '.join(elig_any)}."))

# ---------------------------------------------------------------- signal source
drows = []
for s in STRATS:
    for q in ("EUR", "USDC"):
        pt = PAIRS[(PAIRS.strategy == LBL[s]) & (PAIRS["OKX book"] == q)].set_index("comparison")
        if "C − B" not in pt.index:                                                    # overlap too short
            continue
        b_c, cu_c, b_cu = beats(pt, "B", "C"), beats(pt, "CU", "C"), beats(pt, "B", "CU")
        half = (b_c[3] - b_c[2]) / 2
        days = int(pt.loc["C − B", "days"])
        literal = "Binance X-USDT" if b_c[0] else ("OKX X-USDT" if cu_c[0] else f"OKX X-{q}")
        order = [("C", f"OKX X-{q}"), ("CU", "OKX X-USDT"), ("B", "Binance X-USDT")]
        okx_first = next(name for i, (v, name) in enumerate(order)
                         if not any(beats(pt, w, v)[0] for w, _ in order[i + 1:]))
        p2 = H.paired_table(SCEN_SER[(s, q, "OKX with X-Perps")], [("C", "B")])
        drows.append({"strategy": LBL[s], "book": q, "overlap years": days / 365,
                      "B − C": b_c[1], "B − C CI": f"[{b_c[2]:+.2f}, {b_c[3]:+.2f}]",
                      "CU − C": cu_c[1], "CU − C CI": f"[{cu_c[2]:+.2f}, {cu_c[3]:+.2f}]",
                      "B − CU": b_cu[1], "B − CU CI": f"[{b_cu[2]:+.2f}, {b_cu[3]:+.2f}]",
                      "B − C (OKX costs)": -float(p2.loc["C − B", "Δ Sharpe"]) if len(p2) else np.nan,
                      "B beats C": b_c[0], "CU beats C": cu_c[0], "B beats CU": b_cu[0],
                      "half-width B − C": half, "too thin": half > C.DECISION_MARGIN_SHARPE,
                      "years needed for ±0.10": days / 365 * (half / C.DECISION_MARGIN_SHARPE) ** 2,
                      "literal rule": literal, "OKX-first rule": okx_first})
DTAB = pd.DataFrame(drows)
display(DTAB.set_index(["strategy", "book"]).round(3))
VENUE_EFFECT = SENS[SENS["OKX book"] == "USDT"][["strategy", "setting", "assets", "C − B", "C − B CI"]]
display(Markdown("**The pure venue effect** (same quote currency, OKX USDT vs Binance USDT): C − B over the long "
                 "window and the internally consistent window:"))
display(VENUE_EFFECT.set_index(["strategy", "setting"]).round(3))
""")

code(r"""
CODE_OF = {"OKX X-USDT": "CU", "Binance X-USDT": "B"}
DEC, ELIG, NET = {}, {}, []
for s in STRATS:
    row = DTAB[(DTAB.strategy == LBL[s]) & (DTAB.book == EXEC_Q)].iloc[0]
    sig = row["OKX-first rule"]
    sig_code = CODE_OF.get(sig, "C")
    incl, excl = [], {}
    for a in C.ASSETS:
        inst = f"{a}-{EXEC_Q}"
        if inst not in U.index or U.loc[inst, "state"] != "live":
            excl[a] = f"no live OKX {inst} book"
            continue
        if (EXEC_Q, a) not in BOOKSUM.index or BOOKSUM.loc[(EXEC_Q, a), "snapshots"] < C.MIN_BOOK_SNAPSHOTS:
            excl[a] = "book cost not verified (fewer than 12 historical snapshots)"
            continue
        c = BOOKSUM.loc[(EXEC_Q, a), "cost_10k_bps"]
        if not c <= C.MAX_BOOK_COST_BPS:
            excl[a] = ("10k order unfillable in most snapshots" if not np.isfinite(c)
                       else f"median 10k book cost {c:.1f} bps > {C.MAX_BOOK_COST_BPS:g}")
            continue
        if sig_code == "CU" and a not in OKXB[("USDT", OB[s])]:
            excl[a] = "no OKX USDT candles for the signals"
            continue
        incl.append(a)
    ELIG[s] = (incl, excl)
    # net results of the selected configuration on the selected universe (assets with a matched window)
    sel = [r for r in RUNS[(s, EXEC_Q)] if r.asset in incl]
    sel_pairs = None
    for name, f in SCEN.items():
        costs = {(v, r.asset): f(v, EXEC_Q, r.asset) for r in sel for v in VARIANTS}
        led, ser = evaluate(s, EXEC_Q, costs, runs=sel)
        if name == "identical 10+2":
            sel_pairs = H.paired_table(ser, [("C", "B"), ("CU", "C"), ("B", "CU")])
            sel_days = sum(len(l.daily_equity) for l in led["A"].values())
            sel_trades = sum(len(l.trades) for l in led["A"].values())
        for v in led:
            st = H.sleeve_stats(led[v], v)
            lo, hi = H.sharpe_ci(ser[v])
            NET.append({"strategy": LBL[s], "scenario": name, "variant": v + (" (selected)" if v == sig_code else ""),
                        "assets": st["assets"], "days": st["days"], "trades": st["trades"],
                        "mean_trade_bps": st["mean_trade_bps"], "ann_return": st["ann_return"], "sharpe": st["sharpe"],
                        "sharpe CI": f"[{lo:+.2f}, {hi:+.2f}]", "max_dd": st["max_dd"]})
    DEC[s] = {"signal_venue": "Binance" if sig_code == "B" else "OKX", "signal_instrument": sig,
              "signal_instrument_literal_rule": row["literal rule"], "execution_book": f"OKX X-{EXEC_Q}",
              "execution_book_preregistered_statistic": f"OKX X-{EXEC_PRE}", "quote_currency": EXEC_Q,
              "B_minus_C_sharpe": float(row["B − C"]), "B_minus_C_ci": row["B − C CI"],
              "CU_minus_C_sharpe": float(row["CU − C"]), "CU_minus_C_ci": row["CU − C CI"],
              "B_minus_CU_sharpe": float(row["B − CU"]), "B_minus_CU_ci": row["B − CU CI"],
              "too_thin": bool(row["too thin"]), "overlap_years": float(row["overlap years"]),
              "years_needed_for_pm_0.10": float(row["years needed for ±0.10"]),
              "selected_universe_pairs_identical_costs": {k: f"{v['Δ Sharpe']:+.3f} [{v['CI low']:+.2f}, "
                                                             f"{v['CI high']:+.2f}]" for k, v in sel_pairs.iterrows()},
              "selected_universe_share_of_original": {
                  "assets": f"{len(incl)} / {len(C.ASSETS)}",
                  "assets_with_matched_history": len(sel),
                  "asset_days": sel_days / sum(len(l.daily_equity) for l in full[s].values()),
                  "A_trades": sel_trades / FULL_STATS[s]["trades"]}}
    display(Markdown(f"**{LBL[s]}**: signals from **{sig}** (literal rule: {row['literal rule']}), execution on "
                     f"**OKX X-{EXEC_Q}**; {len(incl)} eligible assets: {', '.join(incl)}. B − C = {row['B − C']:+.2f} "
                     f"{row['B − C CI']}, CU − C = {row['CU − C']:+.2f} {row['CU − C CI']}, B − CU = "
                     f"{row['B − CU']:+.2f} {row['B − CU CI']} over {row['overlap years']:.1f} years"
                     f"{'; the B − C interval is too wide to resolve ±0.10' if row['too thin'] else ''}."))
    sh = DEC[s]["selected_universe_share_of_original"]
    display(Markdown(f"On the selected universe ({sh['assets_with_matched_history']} assets with matched history, "
                     f"{sh['asset_days']:.1%} of the original asset-days, {sh['A_trades']:.1%} of A's original trades), "
                     "identical costs: " + "; ".join(f"{k} {v}" for k, v in
                                                     DEC[s]["selected_universe_pairs_identical_costs"].items())))
    display(pd.Series(excl, name="excluded: reason").to_frame())
NET = pd.DataFrame(NET)
display(Markdown(f"**Net results on the selected universe** (OKX X-{EXEC_Q} window, assets with ≥ 180 matched days; "
                 "A on Binance for reference):"))
display(NET.set_index(["strategy", "scenario", "variant"]).round(3))
""")


md(r"""
### 10.1 Machine-readable selection for the next study

`okx_transfer_selection.json`, next to this notebook, holds the selected universe per strategy, the instrument IDs,
the data conventions of both venues, the fingerprints of the preserved Binance series, the verified venue facts and
the open account assumptions.
""")

code(r"""
def iso(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else str(x)


art = {
    "study": "binance_okx_strategy_transfer", "notebook": "research/primary_strategie/binance_okx_strategy_transfer.ipynb",
    "created_utc": str(pd.Timestamp.now(tz="UTC").floor("s")), "data_end_exclusive": str(C.DATA_END),
    "quant_forge_version": quant_forge.__version__,
    "venue_facts": {
        "verified_on": "2026-11-26",
        "okx_candles_endpoint": "GET /api/v5/market/history-candles (<= 300 rows, 20 req / 2 s, ts = open time ms UTC)",
        "okx_bars": {"donchian": "4H (UTC multiples of 4 h)", "rsi": "1Dutc (opens 00:00 UTC)"},
        "okx_api_domain_eea": okx.OKX_EEA_REST_URL, "okx_public_data_identical_on_eea_domain": bool(same),
        "okx_eea_tradeable_quotes": ["EUR (book quote list EUR, EURC)", "USDC (unified book: USDG, USD, USDC, RLUSD)"],
        "okx_usdt_for_eea": "not tradeable (OKX statement, 2026-06)",
        "okx_eea_spot_fees_regular": {"with_xperps": {"maker_bps": 8, "taker_bps": 10},
                                      "without_xperps": {"maker_bps": 20, "taker_bps": 35}},
        "okx_history_start": {"USDT_4H_BTC_ETH": "2018-01-11", "USDT_1Dutc_most": "2020-01-01",
                              "EUR_books": "from 2023-11-21 (listing)", "USDC_books": "from 2025-08-21 (listing)"},
        "okx_not_listed": not_listed, "instrument_snapshot": STAMP,
    },
    "account_assumptions_unresolved": [
        "the account can trade every selected book (public lists show no regional restriction; check "
        "GET /api/v5/account/instruments with the account's key)",
        "fee tier: 10 bps taker needs an X-Perps account; otherwise 35 bps (zero-fee pairs not public)",
        "funding in EUR via SEPA; RON/EUR/USDC conversion costs not modelled",
        "fills at the bar open; live latency adds the +1/+5 minute sensitivity measured in section 6.1",
        "book costs outside the sample days assumed equal to the instrument's sample median",
    ],
    "data_conventions": {
        "binance": {"source": "Binance spot REST klines, QuantForge cache (read-only here)",
                    "cache_dirs": {iv: str(qd.binance.default_klines_dir(iv)) for iv in BIN},
                    "quote": C.BINANCE_QUOTE, "intervals": {s: IV[s] for s in STRATS}, "warmup_days": C.WARMUP_DAYS,
                    "preserved": True, "fingerprints": BIN_FP,
                    "first_bar": {iv: {a: str(b["bar_start"].iloc[0]) for a, b in BIN[iv].items()} for iv in BIN}},
        "okx": {"source": "OKX public REST history-candles, confirm == 1 only", "cache_dirs": {b: str(d) for b, d in
                C.OKX_CANDLE_DIRS.items()}, "loader": "quant_forge.data.load_okx_bars / okx_candles_to_bars",
                "bars": {s: OB[s] for s in STRATS}, "warmup_days": C.WARMUP_DAYS, "preroll_days": C.PREROLL_DAYS,
                "empty_bars": "flat: zero-volume confirmed candles (published with the previous close) stay valid "
                              "bars; sensitivity 'invalid' = segment break (Binance-kline rule)",
                "consistent_history_from": str(C.CONSISTENT_OKX_FROM),
                "missing_candles": "bar_seq jump -> indicator segment break (same rule as Binance klines)"},
        "bar_frame": "quant_forge.data.klines_to_bars columns; index = bar end (UTC) = decision time",
        "fills": "next valid bar open of the execution venue at/after the decision time "
                 "(quant_forge.strategy_testing.rebase_trades for cross-venue execution)",
        "sizing": f"{C.NOTIONAL:,.0f} per trade in the execution quote currency, non-compounding sleeve, equal weight",
        "costs_bps_per_fill": {"identical": list(COMMON), "okx_fee_xperps": C.FEES_BPS["okx_eea_xperps_taker"],
                               "okx_fee_plain": C.FEES_BPS["okx_eea_plain_taker"],
                               "okx_book_cost_median_by_quote": {q: iso(v) for q, v in qmed.items()}},
    },
    "decision_rule": {
        "preregistered": "C preferred unless B beats C by > 0.10 Sharpe with the paired month-block interval "
                         "excluding 0; same test CU vs C; too thin if the B − C half-width > 0.10; execution book = "
                         "lower median 10k cost over shared assets (EUR on ties within 2 bps); universe = live book, "
                         "median 10k cost <= 25 bps over >= 12 snapshots",
        "amendments_after_results": [
            "execution book statistic computed over assets eligible on either book (the all-asset median was set "
            "by excluded books)",
            "signal source: OKX-first order C > CU > B, choose the most preferred candidate not beaten by a "
            "less-preferred one (the rule did not cover B beats C, CU does not, B ~ CU)"],
        "book_rule_table": BOOK_RULE.reset_index().to_dict(orient="records"),
    },
    "strategies": {},
}
for s in STRATS:
    incl, excl = ELIG[s]
    last_year = (C.DATA_END - pd.Timedelta(days=365), C.DATA_END)
    art["strategies"][s] = {
        "label": LBL[s], "parameters_frozen": FROZEN[s], "decision": DEC[s],
        "net_results_selected_universe": NET[NET.strategy == LBL[s]].to_dict(orient="records"),
        "universe": [{"asset": a, "signal_instrument": (f"{a}{C.BINANCE_QUOTE}" if DEC[s]["signal_venue"] == "Binance"
                                                        else (f"{a}-USDT" if "USDT" in DEC[s]["signal_instrument"]
                                                              else f"{a}-{EXEC_Q}")),
                      "execution_instrument": f"{a}-{EXEC_Q}",
                      "okx_listTime": iso(U.loc[f"{a}-{EXEC_Q}", "listTime"]),
                      "median_book_cost_10k_bps": iso(round(float(BOOKSUM.loc[(EXEC_Q, a), "cost_10k_bps"]), 2)),
                      "traded_bar_share_last_365d": iso(round(H.traded_share(OKXB[(EXEC_Q, OB[s])][a], last_year), 3)),
                      "in_matched_comparison": WIN[(s, EXEC_Q, a)] is not None}
                     for a in incl],
        "excluded": excl,
    }
C.ARTIFACT.write_text(json.dumps(art, indent=2, default=str))
print("wrote", C.ARTIFACT, f"({C.ARTIFACT.stat().st_size / 1024:.1f} KB)")
print(json.dumps({s: {"decision": v["decision"], "n_assets": len(v["universe"])} for s, v in art["strategies"].items()},
                 indent=1))
print(f"notebook runtime: {(time.time() - T0) / 60:.1f} min")
""")

md(r"""
### 10.2 Reproduction check against the frozen original outputs

Before the eight added strategies are interpreted, Part I's re-executed results are compared with the frozen copies:

* `reference/transfer_v1_results.json`: the main tables of the original run;
* `reference/okx_transfer_selection_v1.json`: the original artifact;
* `reference/binance_okx_strategy_transfer_v1.ipynb`: the original executed notebook.

Data cutoff, universe, costs and configuration are the original ones. A material discrepancy would have to be
explained here.
""")

code(r"""
REFV1 = json.loads((Path("reference") / "transfer_v1_results.json").read_text())
ART_V1 = json.loads((Path("reference") / "okx_transfer_selection_v1.json").read_text())


def _records(df):
    return json.loads(df.reset_index().to_json(orient="records", date_format="iso", default_handler=str))


def _compare(a, b):
    # (cells compared, cells different, max |numeric difference|) between two lists of records
    if len(a) != len(b):
        return np.nan, np.nan, np.inf
    n = diff = 0
    mx = 0.0
    for ra, rb in zip(a, b):
        for k in set(ra) | set(rb):
            va, vb = ra.get(k), rb.get(k)
            n += 1
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va is not None and vb is not None:
                d = abs(float(va) - float(vb))
                if not (np.isnan(va) and np.isnan(vb)) and d > 1e-9:
                    diff += 1
                    mx = max(mx, d)
            elif va != vb:
                diff += 1
    return n, diff, mx


now = {"STATS": STATS, "PAIRS": PAIRS, "SIGTAB": SIGTAB, "SCEN_TAB": SCEN_TAB, "DELAY": DELAY, "CUR_TAB": CUR_TAB,
       "FRAC": FRAC, "DTAB": DTAB, "NET": NET, "BOOK_RULE": BOOK_RULE, "SENS": SENS, "BOOKSUM": BOOKSUM.reset_index()}
rep = []
for k, df in now.items():
    n, d, mx = _compare(_records(df), REFV1[k])
    rep.append({"table": k, "cells compared": n, "cells different": d, "max |numeric difference|": mx})
REPRO = pd.DataFrame(rep).set_index("table")
display(REPRO)
dec_same = {s: (DEC[s]["signal_instrument"] == REFV1["DEC"][s]["signal_instrument"]
                and DEC[s]["execution_book"] == REFV1["DEC"][s]["execution_book"]
                and ELIG[s][0] == REFV1["ELIG"][s]) for s in STRATS}
art_now = json.loads(C.ARTIFACT.read_text())
art_same = {s: (art_now["strategies"][s]["decision"] == ART_V1["strategies"][s]["decision"]
                and [u["asset"] for u in art_now["strategies"][s]["universe"]] ==
                [u["asset"] for u in ART_V1["strategies"][s]["universe"]]) for s in STRATS}
display(pd.DataFrame({"signal source / execution book / eligible assets unchanged": dec_same,
                      "artifact decision and universe unchanged": art_same}))
assert (REPRO["cells different"] == 0).all() and all(dec_same.values()) and all(art_same.values()), \
    "Part I does not reproduce the frozen outputs: investigate before reading Part II"
print("Part I reproduces the original outputs exactly: every compared cell is identical, and so are the decisions "
      "and the artifact.")
""")

md("__NARRATIVE__")



def build() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    narrative = (HERE / "transfer_narrative.md").read_text() if (HERE / "transfer_narrative.md").exists() else \
        "_Conclusions written after the results are reviewed (transfer_narrative.md)._"
    narrative_ext = (HERE / "transfer_narrative_ext.md").read_text() if (HERE / "transfer_narrative_ext.md").exists() \
        else "_Conclusions of Part II written after the results are reviewed (transfer_narrative_ext.md)._"
    from transfer_notebook_part2 import CELLS as PART2
    for kind, src in CELLS + PART2:
        if src == "__NARRATIVE__":
            src = narrative
        if src == "__NARRATIVE_EXT__":
            src = narrative_ext
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "markdown" else nbf.v4.new_code_cell(src))
    out = HERE / "binance_okx_strategy_transfer.ipynb"
    nbf.write(nb, out)
    return out


if __name__ == "__main__":
    print("wrote", build())
