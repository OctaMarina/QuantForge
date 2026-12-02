"""SUPERSEDED - record of the first engine version (commit 91f3821).

This module targets the API of the first paper-trading engine (family A only).  The engine was generalised afterwards
(configuration schema 2, several experiments, paper_spot policies); the notebook this file belongs to,
paper_trading_replay_validation.ipynb, is kept with its outputs as the record of that version and is not re-run.  Its
checks live on in quant_forge.paper_trading.validation, tests/paper_trading and
paper_trading_system_validation.ipynb (build_paper_trading_system_notebook.py).
"""
"""Write research/primary_strategie/paper_trading_replay_validation.ipynb from the cell sources below.

    python build_paper_trading_notebook.py        # then: python run_paper_trading_notebook.py (nbclient, clean kernel)

The engine is quant_forge.paper_trading; study helpers are paper_trading_reference.py (research reference at full
precision), paper_trading_validation.py (reference tables, audits) and build_paper_trading_artifacts.py (frozen models,
historical configuration).  Conclusions: paper_trading_narrative.md (cells split by ``<!-- cell -->``), written from the
executed outputs.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


# =====================================================================================================================
md(r"""
# Paper-trading replay validation: the OKX engine against the research implementation

**Question.** Does the engine we will connect to live OKX market data take the same decisions, with the same money, as
the research implementation of the portfolio selected in `binance_okx_strategy_transfer.ipynb` and
`binance_okx_meta_label_transfer.ipynb`?

**Portfolio under test.** Donchian breakout continuation on 4h bars with signals from OKX `X-USDT`, and RSI cross-above
on closed UTC daily bars with signals from OKX `X-EUR`; both execute and are marked on OKX `X-EUR`; seven assets (BTC,
ETH, SOL, XRP, ADA, DOGE, LTC). Three independent paper portfolios share nothing but the market: **U** (one unit per
signal), **D** (inverse volatility) and **D×P** (inverse volatility × the frozen Binance model's AFML probability size).
Inside each portfolio Donchian and RSI share one budget of 14 units of EUR 10,000.

**What is validated, and how.**

1. The research outputs are rebuilt at full precision with the study's own code and caches and checked against its
   saved artifacts (section 2).
2. The engine's configuration and frozen models are re-derived from the research pipeline (sections 3–4).
3. The market is replayed chronologically through the engine — closed bars in timestamp order, a decision barrier per
   timestamp, then the first price after each decision. Every input is point in time and that is audited (sections 5–6).
4. Decisions and money are reconciled event by event, position by position and day by day with explicit tolerances
   (section 7), with the simultaneous-entry and UTC-boundary cases shown (section 8).
5. The engine is stopped mid-replay with open positions and pending orders, persisted, restarted and fed a duplicate
   event (section 9).
6. The fresh paper-trading start is configured and rehearsed on the live code path (section 10).
7. Separately from the replay: the corrected section-18 log-loss comparison of the meta-label study (section 11).

The engine lives in `quant_forge/paper_trading` (callable from any process; CLI `python -m quant_forge.paper_trading`);
its frozen configuration and models are in `paper_trading/okx_eur/`.
""")

md("## 1. Setup")

code(r"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, shutil, hashlib, warnings, importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display, Markdown


def find_project_root():
    for path in [Path.cwd(), *Path.cwd().parents]:
        if (path / "quant_forge/paper_trading").exists():
            return path
    raise FileNotFoundError("QuantForge project root not found")


ROOT = find_project_root()
HERE = ROOT / "research/primary_strategie"
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import quant_forge
from quant_forge import paper_trading as pt, data as qd
import meta_transfer as T
import meta_transfer_config as M
import paper_trading_reference as R
import paper_trading_validation as V
import build_paper_trading_artifacts as B

T0 = time.time()
TIMES = {}
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 120)
pd.set_option("display.max_colwidth", 90)

# ---- parameters of this run (the fresh-start section uses the first four) --------------------------------------
PAPER_START = "2026-12-01"          # declared UTC start of the real paper trading
PAPER_CAPITAL_EUR = 140_000.0       # starting balance of EACH portfolio (U, D, D×P)
PAPER_FEE_BPS = 10.0                # OKX EEA taker fee with an X-Perps account (35 without)
REHEARSAL_START = "2026-07-01"      # fresh-start dress rehearsal on the live code path, to the data end
REHEARSAL_CAPITAL_EUR = 50_000.0
N_JOBS = 8
SIGNAL_CACHE = Path("~/.cache/quantforge/paper_trading/signal_rows").expanduser()
RESULTS = {}                        # parity rows collected through the notebook
print("quant_forge", quant_forge.__version__, "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", importlib.metadata.version("scikit-learn"), "| python", sys.version.split()[0],
      "| cpus", os.cpu_count())
""")

# =====================================================================================================================
md(r"""
## 2. Research reference at full precision

`binance_okx_meta_label_transfer.ipynb` saved its event-level outputs to `okx_meta_label_oos_predictions.csv` with six
significant digits, and its per-strategy allocations there are for the K = 7 sleeve portfolios, not for the shared
K = 14 portfolio. The reference used for validation is therefore rebuilt in full float64 precision by
`paper_trading_reference.build()`: the study's own functions (`meta_transfer.py`), frozen protocol and caches — the
transfer study's trade digests, the feature cache, and the walk-forward cache (asserted to be cache *hits*, so no model
is refitted). The rebuilt reference must reproduce the saved CSV to its six digits and the decision JSON's combined
Sharpe ratios to their stored precision.
""")

code(r"""
t = time.time()
REF = R.build()
TIMES["research reference"] = time.time() - t
CHK = R.check_against_artifacts(REF)
display(CHK.round(12))
ev_counts = REF["PCOMB"]["config"].value_counts().to_dict()
assert ev_counts == {"DONCHIAN": 217, "RSI": 89}, ev_counts
ok_csv = bool((CHK.filter(like="max rel diff").dropna().to_numpy() < 5e-6).all()) and bool(CHK["timestamps identical"].dropna().all())
ok_json = bool((CHK["abs diff"].dropna() < 1e-9).all())
assert ok_csv and ok_json
RESULTS["research reference = saved artifacts"] = {
    "compared": "306 events (CSV, 6 significant digits); 3 combined Sharpe values (JSON)", "mismatches": 0,
    "max difference": f"rel {CHK.filter(like='max rel diff').max().max():.1e}; Sharpe {CHK['abs diff'].max():.1e}",
    "tolerance": "rel 5e-6 (CSV rounding); abs 1e-9 (Sharpe)", "status": "pass"}
print(f"Donchian events {ev_counts['DONCHIAN']}, RSI events {ev_counts['RSI']}; combined Sharpe U / D / D×P = "
      + " / ".join(f"{CHK.loc[f'DONCHIAN+RSI {p}', 'Sharpe (rebuilt)']:.6f}" for p in ("U", "D", "DxP_B"))
      + f"  ({TIMES['research reference']:.0f} s)")
""")

# =====================================================================================================================
md(r"""
## 3. The engine's historical configuration

`pt.historical_reproduction()` loads the frozen configuration `paper_trading/okx_eur/historical_reproduction.json`
written by `build_paper_trading_artifacts.py`. The cell re-derives it from the research reference and asserts that every
field is identical: sleeves and their strategy parameters (raw fills: fee 0 and slippage 0 inside the strategy, costs are
charged by the portfolio), the seven assets, per-asset trading starts (the transfer study's matched windows: an entry is
traded when it is decided at or after them), inception (first calendar day of the study), the shared budget, the size
cap, the cost model (OKX fee 10 bps + the median 10k market-order cost of the EUR book at the fill's UTC hour), the
next-candle-open fill rule, the walk-forward model policy and the OKX X-USDT feature panel.

| research definition | where | engine |
|---|---|---|
| Donchian / RSI entries, exits, warm-up, segment restarts on missing candles | `quant_forge.strategies` (`compute_features`, `generate_signals`, `simulate`), run by `strategy_testing.cross_venue_run` | the same functions: `signals.signal_row` on the history ending at each bar, the strategy's own `simulate` in `signals.StrategyRunner` |
| signal on one instrument, orders on another (`X-USDT` → `X-EUR`) | `cross_venue_run` alignment by bar start, price levels scaled by the close ratio | `StrategyRunner._append_aligned` (same rules) |
| fill at the next open of the execution bar series | strategy `next_open` (fill bar = first bar starting at/after the decision) | `on_quote` with quotes `candle_open:<bar>` at the decision time |
| bars: OKX confirmed candles, first 30 days dropped, empty candles kept flat | `quant_forge.data.load_okx_bars(warmup_days=30, empty_bars="flat")` | `replay.load_market_history` / `market.Bar.as_row` (same `bar_seq`, `complete`) |
| decision-time features (own V/T/F/CAL on the signal instrument, panel M/R/X over OKX X-USDT, float32) + LIB | `meta_transfer.okx_features`, `build_events` | `features.okx_meta_features` (batch) / `okx_meta_features_at` (live), `features.event_inputs` |
| model vintage of the window holding the decision; Platt calibration | `metalabeling.run_walk_forward` predictions | `models.ModelRegistry.select("walk_forward")`, `FrozenMetaModel.predict_one` |
| inverse volatility, break-even filter, AFML probability size, normalisation, cap 10 | `sizing.rule_sizes` / `normalized_sizes` via `meta_transfer.rule_sizes` | `engine._event`: `sizing.rule_sizes` / `constants.norm`, cap `size_cap_units` (the break-even filter is inside D×P: size 0 when p ≤ p_be) |
| budget, release at the exit fill, pro-rata scaling of simultaneous entries | `meta_transfer.allocate` | `portfolio.allocate_group` on all entries decided at a barrier, `Portfolio.committed_units` |
| cost per fill (fee + hour-matched book cost), fee-like on traded value | `meta_transfer.hour_cost`, `add_costs`, `Book` | `execution.CostModel`, `Portfolio.apply_entry` / `apply_exit` |
| daily mark-to-market with the EUR 1Dutc close | `evaluation.daily_close_panel`, `meta_transfer.Book` | `Portfolio.snapshot` at each 00:00 barrier, before the fills of that instant |
""")

code(r"""
cfg = pt.historical_reproduction()
derived = B.historical_config(REF, cfg.model_artifact_sha256)
same = derived.to_dict() == cfg.to_dict()
display(cfg.describe())
assert same, "the frozen configuration differs from the one derived from the research pipeline"
roles = pd.Series({f"{k[0]} {k[1]}": ", ".join(v) for k, v in cfg.streams().items()})
cnt = roles.str.split(", ").explode().str.split(":").str[0].value_counts()
print(f"configuration {cfg.name} ({cfg.fingerprint()}) re-derived from the research pipeline: identical = {same}")
print(f"bar streams: {len(roles)} ({dict(cnt)}); the historical replay feeds the signal, execution and mark streams; "
      "the X-USDT panel streams are only needed by the live feature source (section 10)")
RESULTS["configuration = research definitions"] = {"compared": "every field of the frozen JSON", "mismatches": 0 if same else 1,
    "max difference": "-", "tolerance": "identical", "status": "pass" if same else "FAIL"}
""")

# =====================================================================================================================
md(r"""
## 4. Frozen models: rebuilt from the original configuration and cutoffs

The study kept only the walk-forward *predictions*; the fitted models were not persisted. They are rebuilt here for every
quarterly cutoff of both strategies with `quant_forge.metalabeling.fit_window(keep_models=True)` — the same function,
training table, candidate features, configuration and seed — and their test predictions are compared with the study's
walk-forward cache (full precision, Binance and OKX rows). The persisted artifact `okx_frozen_models.joblib` (loaded with
its sha256) must give the same probabilities when applied to the study's feature rows, and those must match the 6-digit
`p_B` of the predictions CSV for the 306 OKX events. The sizing constants (break-even win rate, inverse-volatility
reference, rule normalisations) travel with each vintage.
""")

code(r"""
t = time.time()
REG_NEW, CMP = B.fit_models(REF, n_jobs=N_JOBS)
TIMES["model rebuild"] = time.time() - t
display(Markdown("**Rebuilt models vs the study's walk-forward predictions:**")); display(CMP)
MODELS = pt.ModelRegistry.load(pt.DEFAULT_ARTIFACT_DIR / cfg.model_artifact, cfg.model_artifact_sha256)
PP = B.persisted_predictions(REF, MODELS)
display(Markdown(f"**Persisted artifact** `{cfg.model_artifact}` (sha256 `{MODELS.manifest['sha256'][:16]}…`, scikit-learn "
                 f"{MODELS.manifest.get('sklearn')}) applied to the study's rows:"))
display(PP.set_index("vintage").T)
oos = pd.read_csv(M.PREDICTIONS_OUT, parse_dates=["decision_time"])
rows = []
for k in R.MAIN:
    P = REF["PC"][k]
    p = np.array([MODELS.select(k, t_, "walk_forward")[0].predict_one(P.iloc[i]) for i, t_ in enumerate(P["decision_time"])])
    o = oos[oos["configuration"] == k]["p_B"].to_numpy()
    rows.append({"model": k, "OKX events": len(P), "max |p_engine - p_study|": float(np.abs(p - P["p"]).max()),
                 "max rel diff vs CSV p_B (6 digits)": float(np.max(np.abs(p - o) / o))})
OKXP = pd.DataFrame(rows).set_index("model")
display(OKXP)
display(Markdown("**Vintages** (one per strategy and quarter; `valid_from` = training cutoff):"))
display(MODELS.summary().assign(valid_from=lambda d: d["valid_from"].dt.date, valid_until=lambda d: d["valid_until"].dt.date,
                                refit_due=lambda d: d["refit_due"].dt.date).round(4))
mx = max(CMP["max |p_refit - p_study|"].max(), PP["max |p_persisted - p_study|"].max(), OKXP["max |p_engine - p_study|"].max())
assert mx < 1e-12 and (OKXP["max rel diff vs CSV p_B (6 digits)"] < 5e-6).all()
RESULTS["frozen models reproduce the study's probabilities"] = {"compared": f"{int(PP['test rows'].sum())} test rows, 24 vintages",
    "mismatches": 0, "max difference": f"{mx:.1e}", "tolerance": "abs 1e-12", "status": "pass"}
print(f"rebuilt in {TIMES['model rebuild']:.0f} s; largest probability difference {mx:.1e}")
""")

# =====================================================================================================================
md(r"""
## 5. Point-in-time inputs

**5.1 Bars.** The replay reads the same cached OKX candles as the research (`load_okx_bars`, 30-day warm-up drop, flat
empty candles). The engine stores them in its own buffers, rebuilt bar by bar from the events it receives; the cell
checks that both the loaded frames and the buffers' frames equal the research frames.

**5.2 Signals.** At each bar close the engine evaluates `signals.signal_row`: the strategy's own `compute_features` and
`generate_signals` on the signal history **ending with that bar**. For the replay these rows are produced ahead of time
by applying exactly that function to each truncated history (in parallel; cached on disk); the engine checks that every
row it receives was computed from the same number of bars as its buffer holds. Before the inception the strategies are
warmed up with one evaluation of the history that ends there (what the fresh start does). The audit compares every
point-in-time row with one evaluation on the full history: if any indicator used a later bar, they would differ.

**5.3 Features.** The batch feature pipeline of the engine (`features.okx_meta_features`) is compared with the study's
feature cache; the live pipeline (`okx_meta_features_at`, histories truncated at the decision) is audited at every
replayed decision in section 7.5.
""")

code(r"""
t = time.time()
HIST = pt.load_market_history(cfg)
rows = []
for (inst, bar), f in HIST.items():
    asset, quote = inst.split("-")
    ref = (REF["OKX_USDT"] if quote == "USDT" else REF["OKX_EUR"])[bar][asset]
    buf = pt.BarBuffer((inst, bar), f).frame()
    cols = ["open", "high", "low", "close", "volume", "quote_volume", "bar_start_us", "bar_end_us", "bar_seq", "complete"]
    rows.append({"stream": f"{inst} {bar}", "bars": len(f), "first bar end": f.index[0], "last bar end": f.index[-1],
                 "loader = research": f[cols].equals(ref[cols]) and f.index.equals(ref.index),
                 "engine buffer = research": buf[cols].reset_index(drop=True).equals(ref[cols].reset_index(drop=True))})
BARS = pd.DataFrame(rows).set_index("stream")
display(BARS)
assert BARS[["loader = research", "engine buffer = research"]].all().all()
SIG_FRAMES = {(s.key, a): HIST[(s.signal_instrument(a), s.bar)] for s in cfg.sleeves for a in cfg.assets}
ROWS = pt.precompute_signal_rows(cfg, SIG_FRAMES, cfg.inception, n_jobs=N_JOBS, cache_dir=SIGNAL_CACHE)
TIMES["signal rows"] = time.time() - t
AUD = V.signal_causality_audit(cfg, SIG_FRAMES, ROWS)
display(Markdown("**Point-in-time signal rows vs one full-history evaluation** (every bar from the inception to the data end):"))
display(AUD.set_index(["sleeve", "asset"]))
assert (AUD["mismatching values"] == 0).all()
RESULTS["bars = research bars"] = {"compared": f"{len(BARS)} streams, {int(BARS['bars'].sum()):,} bars", "mismatches": 0,
    "max difference": "-", "tolerance": "identical", "status": "pass"}
RESULTS["signals are point in time"] = {"compared": f"{int(AUD['bars checked'].sum()):,} bar rows x all signal values",
    "mismatches": int(AUD["mismatching values"].sum()), "max difference": "0", "tolerance": "identical", "status": "pass"}
print(f"{int(AUD['bars checked'].sum()):,} point-in-time rows, {int(AUD['entry candidates'].sum())} entry candidates, "
      f"{TIMES['signal rows']:.0f} s (cache: {SIGNAL_CACHE})")
""")

code(r"""
t = time.time()
PANEL = {b: dict(qd.load_okx_bars(list(cfg.panel_assets), end=cfg.data_end, quote="USDT", bar=b, warmup_days=cfg.warmup_days,
                                  update=False, empty_bars=cfg.empty_bars)) for b in ("4H", "1Dutc")}
EURB = {b: {a: HIST[(f"{a}-EUR", b)] for a in cfg.assets} for b in ("4H", "1Dutc")}
FEAT = {b: pt.okx_meta_features(PANEL[b], EURB[b], panel_from=cfg.panel_from, n_jobs=N_JOBS) for b in ("4H", "1Dutc")}
TIMES["batch features"] = time.time() - t
rows = []
for b in FEAT:
    for q, d in FEAT[b].items():
        for a, f in d.items():
            r = REF["OF"][b][q][a]
            rows.append({"bar": b, "quote": q, "asset": a, "rows": len(f), "columns": f.shape[1],
                         "identical to the study's cache": f.equals(r)})
FCMP = pd.DataFrame(rows)
display(FCMP.groupby(["bar", "quote"]).agg(instruments=("asset", "size"), rows=("rows", "sum"),
                                            identical=("identical to the study's cache", "all")))
assert FCMP["identical to the study's cache"].all()
RESULTS["batch features = study's feature cache"] = {"compared": f"{len(FCMP)} frames, {int(FCMP['rows'].sum()):,} rows",
    "mismatches": int((~FCMP['identical to the study\'s cache']).sum()), "max difference": "0", "tolerance": "identical (float32)",
    "status": "pass"}
print(f"batch features in {TIMES['batch features']:.0f} s")
""")

# =====================================================================================================================
md(r"""
## 6. Chronological replay of the research window

One engine, the historical configuration, inception 2024-03-20 00:00 UTC (bars that ended before it only warm up the
strategies), to the study's data end 2026-11-19 00:00 UTC. `pt.historical_events` produces the same sequence a live
adapter produces: for every timestamp `T` the candles closing at `T`, then the decision barrier `T`, then one price per
execution stream — the open of the candle that starts at `T`, tagged with its bar series (so an RSI order fills at the
1Dutc open and a Donchian order at the 4H open, as in the research; the two differ on thin EUR books, section 8). Each
D×P decision reads its features through `BatchFeatureSource`, which refuses any row later than the engine clock.
""")

code(r"""
def new_engine(config=cfg, journal_path=None):
    return pt.PaperTradingEngine(config, MODELS, pt.ReplaySignalSource(config, ROWS), pt.BatchFeatureSource(FEAT),
                                 journal_path=journal_path)


t = time.time()
ENG = new_engine()
ENG.warm_start(HIST)
EVENTS = list(pt.historical_events(HIST, cfg, start=cfg.inception, end=cfg.data_end))
RUN = pt.run_events(ENG, EVENTS)
TIMES["replay"] = time.time() - t
J = ENG.journal.frame()
kinds = pd.Series([e[0] for e in EVENTS]).value_counts()
print(f"{RUN['processed']:,} market events ({dict(kinds)}) in {TIMES['replay']:.0f} s "
      f"(strategies {ENG.timing['signals_s']:.0f} s, features + model {ENG.timing['features_s']:.0f} s)")
display(J["type"].value_counts().rename("journal records").to_frame().T)
TAB = pt.engine_tables(ENG.journal.records)
wk = TAB["warnings"]["type"].value_counts().to_dict() if len(TAB["warnings"]) else {}
print("journal warnings by type:", wk or "none",
      "(gap / conflicting_bar_ignored / order_cancelled / cash_negative; cash_negative is discussed in 7.2)",
      "| unfilled orders at the data end:", len(ENG.pending_orders()))
""")

# =====================================================================================================================
md(r"""
## 7. Reconciliation: decisions, money, every day

Keys: an event is `(sleeve, asset, decision time)`; a position adds the portfolio; a day adds the portfolio. Tolerances
are fixed before comparing: timestamps, sides, reasons and model vintages must be identical; prices, probabilities and
sizes may differ only by float rounding (relative 1e-12 for prices and quantities, absolute 1e-12 for probabilities and
units); EUR amounts by at most EUR 0.000001. Reference cash and open-position counts are rebuilt from the research
events (fills up to each day's end); reference equity is the starting balance plus the cumulative research daily PnL.
""")

code(r"""
C = pt.Check
E = V.engine_keyed(TAB)
RE, RP, RD = V.reference_events(REF, cfg), V.reference_positions(REF, cfg), V.reference_daily(REF, cfg)
S_EV, M_EV = pt.compare(RE, E["events"], ["sleeve", "asset", "decision_time"], [
    C("signal bar start", "ref_signal_bar_start", "eng_signal_bar_start", "exact"),
    C("side", "ref_side", "eng_side", "exact"),
    C("entry fill time (strategy)", "ref_entry_time", "eng_strategy_entry_time", "exact"),
    C("entry price (strategy)", "ref_entry_price", "eng_strategy_entry_price", "rel", 1e-12),
    C("exit decision time", "ref_exit_decision_time", "eng_exit_decision_time", "exact"),
    C("exit reason", "ref_exit_reason", "eng_exit_reason", "exact"),
    C("exit fill time (strategy)", "ref_exit_time", "eng_strategy_exit_time", "exact"),
    C("exit price (strategy)", "ref_exit_price", "eng_strategy_exit_price", "rel", 1e-12),
    C("model vintage", "ref_model_vintage", "eng_model_vintage", "exact"),
    C("predicted probability p", "ref_p", "eng_p", "abs", 1e-12),
    C("break-even win rate p_be", "ref_p_be", "eng_p_be", "abs", 1e-15),
    C("30-day volatility (D input)", "ref_vol", "eng_vol", "abs", 0.0),
    C("requested units U", "ref_req_U", "eng_req_U", "abs", 1e-12),
    C("requested units D", "ref_req_D", "eng_req_D", "abs", 1e-12),
    C("requested units D×P", "ref_req_DxP", "eng_req_DxP", "abs", 1e-12)], time_col="decision_time", label="events")
S_PO, M_PO = pt.compare(RP, E["positions"], ["sleeve", "asset", "decision_time", "policy"], [
    C("requested units", "ref_requested", "eng_requested", "abs", 1e-12),
    C("allocated units", "ref_allocated", "eng_allocated", "abs", 1e-12),
    C("entry fill time", "ref_entry_time", "eng_entry_time", "exact"),
    C("entry fill price", "ref_entry_price", "eng_entry_price", "rel", 1e-12),
    C("entry notional EUR", "ref_notional", "eng_entry_notional", "abs", 1e-6),
    C("quantity", "ref_qty", "eng_entry_qty", "rel", 1e-12),
    C("entry fee EUR", "ref_entry_fee", "eng_entry_fee", "abs", 1e-6),
    C("entry book cost EUR", "ref_entry_book", "eng_entry_book", "abs", 1e-6),
    C("exit fill time", "ref_exit_time", "eng_exit_time", "exact"),
    C("exit fill price", "ref_exit_price", "eng_exit_price", "rel", 1e-12),
    C("exit value EUR", "ref_exit_value", "eng_exit_value", "abs", 1e-6),
    C("exit fee EUR", "ref_exit_fee", "eng_exit_fee", "abs", 1e-6),
    C("exit book cost EUR", "ref_exit_book", "eng_exit_book", "abs", 1e-6),
    C("trade PnL EUR", "ref_trade_pnl", "eng_exit_trade_pnl", "abs", 1e-6)], time_col="decision_time", label="positions")
S_DA, M_DA = pt.compare(RD, E["daily"], ["policy", "day"], [
    C("equity EUR", "ref_equity", "eng_equity", "abs", 1e-6),
    C("daily PnL EUR", "ref_daily_pnl", "eng_daily_pnl", "abs", 1e-6),
    C("cash EUR", "ref_cash", "eng_cash", "abs", 1e-6),
    C("open positions", "ref_open_positions", "eng_open_positions", "exact"),
    C("drawdown EUR", "ref_drawdown", "eng_drawdown", "abs", 1e-6)], time_col="day", label="daily")
SUMMARY = pd.concat([S_EV, S_PO, S_DA], ignore_index=True)
display(SUMMARY.set_index(["table", "check"]))
FIRST = pt.first_divergence([M_EV, M_PO, M_DA])
if FIRST is None:
    display(Markdown("**First divergence: none** — every check of every event, position and day is within tolerance."))
else:
    display(Markdown("**First divergence:**")); display(FIRST.to_frame().T)
for name, s in (("events", S_EV), ("positions", S_PO), ("daily", S_DA)):
    RESULTS[f"reconciliation: {name}"] = {"compared": f"{int(s['compared'].iloc[0]):,} rows x {len(s) - 1} checks",
        "mismatches": int(s["mismatches"].sum()), "max difference": "see table", "tolerance": "per check (above)",
        "status": "pass" if s["mismatches"].sum() == 0 else "FAIL"}
""")

md(r"""
### 7.1 Aggregates

The aggregate checks follow from the event-level ones; they are shown because they are the numbers quoted in the
research. Engine Sharpe = mean / sd of its daily equity changes × √365 over the study's 974 days.
""")

code(r"""
snap = ENG.snapshots_frame()
rows = []
for pol, rp in V.POL_REF.items():
    g = snap[snap["policy"] == pol]
    d = g["daily_pnl"].to_numpy()
    st = R.portfolio_stats(REF, rp)
    al = TAB["positions"][TAB["positions"]["policy"] == pol]
    rows.append({"portfolio": pol, "days": len(g), "Sharpe (engine)": T.sharpe(d), "Sharpe (research)": st["Sharpe"],
                 "Sharpe (decision JSON)": CHK.loc[f"DONCHIAN+RSI {rp}", "Sharpe (decision JSON)"],
                 "net PnL EUR (engine)": g["equity"].iloc[-1] - cfg.capital_eur, "net PnL EUR (research)": st["net PnL"],
                 "max DD / K (engine)": g["drawdown"].min() / cfg.capital_eur, "max DD / K (research)": st["max DD / K"],
                 "entries cut by the budget (engine)": int(((al["allocated"] < al["requested"] - 1e-12) & (al["requested"] > 0)).sum()),
                 "cut by budget (research)": st["cut by budget"],
                 "fees EUR": g["fees"].iloc[-1], "book costs EUR": g["book_costs"].iloc[-1]})
AGG = pd.DataFrame(rows).set_index("portfolio")
display(AGG.round(9))
ev = TAB["events"]
print("traded events:", ev["sleeve"].value_counts().to_dict(), "(research: 217 Donchian, 89 RSI)")
assert ev["sleeve"].value_counts().to_dict() == {"DONCHIAN": 217, "RSI": 89}
assert (abs(AGG["Sharpe (engine)"] - AGG["Sharpe (research)"]) < 1e-9).all()
assert (abs(AGG["net PnL EUR (engine)"] - AGG["net PnL EUR (research)"]) < 1e-6).all()
RESULTS["aggregates (counts, Sharpe, PnL, drawdown)"] = {"compared": "217 + 89 events; U, D, D×P",
    "mismatches": 0, "max difference": f"Sharpe {abs(AGG['Sharpe (engine)'] - AGG['Sharpe (research)']).max():.1e}",
    "tolerance": "Sharpe abs 1e-9, PnL abs EUR 1e-6", "status": "pass"}
""")

md(r"""
### 7.2 Cash under the research capital model

The research budget limits the **entry notional** of open positions to K = 14 units; it does not look at cash. After
losses, a fully invested portfolio therefore needs more euros than it holds, and its cash goes below zero (an implicit
loan that a spot account would refuse). The engine reproduces the research and journals every such fill
(`cash_negative`). This is an execution assumption the paper-trading run has to settle (keep the research rule, or cap
entries by available cash); the table shows how often it mattered in the historical window.
""")

code(r"""
cash = []
for pol in cfg.policies:
    g = snap[snap["policy"] == pol]
    w = [r for r in ENG.journal.records if r["type"] == "cash_negative" and r["portfolio"] == pol]
    cash.append({"portfolio": pol, "lowest daily cash EUR": g["cash"].min(), "day": g.loc[g["cash"].idxmin(), "day"][:10],
                 "days with negative cash": int((g["cash"] < 0).sum()), "entry fills leaving cash < 0": len(w),
                 "lowest equity EUR": g["equity"].min()})
CASH = pd.DataFrame(cash).set_index("portfolio")
display(CASH.round(2))
RESULTS["cash below zero under the research budget rule"] = {"compared": "974 days x 3 portfolios",
    "mismatches": 0, "max difference": f"{int(CASH['days with negative cash'].sum())} portfolio-days < 0, min EUR {CASH['lowest daily cash EUR'].min():,.0f}",
    "tolerance": "-", "status": "finding (decision needed)"}
""")

md(r"""
### 7.3 The one difference absorbed by a tolerance rule: research float dust

The research allocator keeps a running sum of open units (`open_u += size`, `-= size` at exits). After hundreds of
additions it drifts by ~1e-15, so when the budget is exactly full the research saw a free room of ~1e-15 units and gave
two D×P entries (RSI DOGE and RSI XRP, 2026-08-21) positions of 7.5e-16 and 1.0e-15 units (about EUR 1e-11), and its
budget-cut counter counts them. The engine recomputes the committed units from its positions and finds the budget full
(room 0). The configuration makes the rule explicit: allocations at or below `min_alloc_units = 1e-9` units are not
traded, and the reference tables apply the same rule. The cell shows the two research allocations and their economic
weight.
""")

code(r"""
d = RP[(RP["policy"] == "DxP") & (RP["ref_allocated"] > 0) & (RP["ref_allocated"] <= cfg.min_alloc_units)]
P = REF["PCOMB"]
dust = d[["sleeve", "asset", "decision_time", "ref_requested", "ref_allocated"]].copy()
idx = [int(np.flatnonzero((P["config"] == r.sleeve).to_numpy() & (P["asset"] == r.asset).to_numpy()
                          & (pd.to_datetime(P["decision_time"], utc=True) == r.decision_time).to_numpy())[0]) for r in d.itertuples()]
dust["research trade PnL EUR"] = M.NOTIONAL * d["ref_allocated"].to_numpy() * P.loc[idx, "net_primary"].to_numpy()
eng_rows = E["positions"].merge(d[["sleeve", "asset", "decision_time", "policy"]])
dust["engine allocated"] = eng_rows["eng_allocated"].to_numpy()
dust["engine room (units)"] = eng_rows["eng_room"].to_numpy()
display(dust)
RESULTS["research float dust (<= 1e-9 units) not traded"] = {"compared": "2 D×P allocations of ~1e-15 units",
    "mismatches": 0, "max difference": f"EUR {dust['research trade PnL EUR'].abs().max():.1e} PnL", "tolerance": "min_alloc_units 1e-9",
    "status": "explained"}
""")

md(r"""
### 7.4 Stress scenario: the same decisions at 35 bps

Re-pricing with the OKX fee without an X-Perps account (35 bps per fill) must change money but not one decision, and
must reproduce the research's stress replay.
""")

code(r"""
import dataclasses
t = time.time()
cfg35 = cfg.replace(name="historical_reproduction_fee35", cost=dataclasses.replace(cfg.cost, fee_bps=35.0))
E35 = new_engine(cfg35); E35.warm_start(HIST); pt.run_events(E35, EVENTS)
TIMES["stress replay"] = time.time() - t
T35 = pt.engine_tables(E35.journal.records)
same_dec = T35["events"][["event_id", "decision_time", "p", "req_D", "req_DxP"]].equals(TAB["events"][["event_id", "decision_time", "p", "req_D", "req_DxP"]])
rows = []
for pol, rp in V.POL_REF.items():
    g = E35.snapshots_frame().query("policy == @pol")
    ref = np.asarray(REF["DAILY"][("stress", rp)])
    rows.append({"portfolio": pol, "Sharpe @35 (engine)": T.sharpe(g["daily_pnl"].to_numpy()), "Sharpe @35 (research)": T.sharpe(ref),
                 "max |daily PnL diff| EUR": float(np.abs(g["daily_pnl"].to_numpy() - ref).max())})
S35 = pd.DataFrame(rows).set_index("portfolio")
display(S35.round(10))
print("decisions identical to the 10 bps replay:", same_dec, f"({TIMES['stress replay']:.0f} s)")
assert same_dec and (S35["max |daily PnL diff| EUR"] < 1e-6).all()
RESULTS["stress (35 bps) re-pricing"] = {"compared": "974 days x 3 portfolios", "mismatches": 0,
    "max difference": f"EUR {S35['max |daily PnL diff| EUR'].max():.1e}", "tolerance": "abs EUR 1e-6", "status": "pass"}
""")

md(r"""
### 7.5 Live feature pipeline at every replayed decision

`okx_meta_features_at` is what the engine runs live: it cuts every history (the 39 X-USDT panel instruments and the EUR
signal book) at the decision time and recomputes the features. It is evaluated at each of the 306 replayed entry
decisions (parallel processes; cached on disk) and compared with the batch row the replay used.
""")

code(r"""
t = time.time()
DEC = TAB["events"][["sleeve", "asset", "decision_time"]]
PIT = V.pit_feature_audit(cfg, DEC, PANEL, EURB, FEAT, n_jobs=N_JOBS)
TIMES["live feature audit"] = time.time() - t
display(PIT.groupby(["bar", "signal quote"]).agg(decisions=("asset", "size"), columns=("columns", "max"),
                                                 mismatching_columns=("mismatching columns", "sum"), max_abs_diff=("max |diff|", "max")))
assert (PIT["mismatching columns"] == 0).all()
RESULTS["live feature pipeline = replay features"] = {"compared": f"{len(PIT)} decisions x {int(PIT['columns'].max())} columns",
    "mismatches": int(PIT["mismatching columns"].sum()), "max difference": f"{PIT['max |diff|'].max():.1e}",
    "tolerance": "identical", "status": "pass"}
print(f"{TIMES['live feature audit']:.0f} s")
""")

# =====================================================================================================================
md(r"""
## 8. Simultaneous entries, the shared budget and the UTC boundary

Every allocation is journalled with the free budget before it, the requested total, the common scale and each entry's
requested and allocated units. The first table is the earliest timestamp at which several entries arrived together and
the budget cut them pro rata (the research `alloc` beside the engine's). The second is a 00:00 UTC barrier at which a
daily RSI decision and 4h Donchian decisions were allocated as one group. The third shows why the replay keeps one price
stream per bar series: at 00:00 the OKX 1Dutc candle's open differs from the 4H candle's open on thin EUR books, and the
research filled RSI at the former and Donchian at the latter.
""")

code(r"""
allocs = [r for r in ENG.journal.records if r["type"] == "allocation"]
multi_cut = [r for r in allocs if r["cut_by_budget"] and len([e for e in r["entries"] if e["requested"] > 0]) >= 2]
both = [r for r in allocs if len({e["sleeve"] for e in r["entries"]}) == 2]


def show_alloc(r):
    df = pd.DataFrame(r["entries"])[["sleeve", "asset", "requested", "allocated", "why_zero"]]
    t_ = pd.Timestamp(r["clock"])
    df["research allocated"] = [float(RP[(RP.sleeve == s) & (RP.asset == a) & (RP.decision_time == t_) & (RP.policy == r["policy"])]["ref_allocated"].iloc[0])
                                for s, a in zip(df["sleeve"], df["asset"])]
    head = (f"**{r['policy']} at {t_}**: committed {r['committed_before']:.4f} of {r['budget']:g} units, free {r['room']:.4f}, "
            f"requested {r['requested_total']:.4f}, scale {r['scale']:.6f}")
    display(Markdown(head)); display(df)


print(f"allocations with a pro-rata cut of several simultaneous entries: {len(multi_cut)}; "
      f"barriers allocating RSI and Donchian entries together: {len(both)}")
if multi_cut:
    show_alloc(multi_cut[0])
if both:
    show_alloc(both[0])
ex = []
for a in cfg.assets:
    b4 = HIST[(f"{a}-EUR", "4H")].set_index("bar_start")["open"]; b1 = HIST[(f"{a}-EUR", "1Dutc")].set_index("bar_start")["open"]
    c = b1.index.intersection(b4.index)
    diff = c[(b1.loc[c] != b4.loc[c]).to_numpy()]
    ex.append({"asset": a, "00:00 opens compared": len(c), "1Dutc open != 4H open": len(diff),
               "example": str(diff[-1].date()) if len(diff) else "",
               "1Dutc open": b1.loc[diff[-1]] if len(diff) else np.nan, "4H open": b4.loc[diff[-1]] if len(diff) else np.nan})
display(pd.DataFrame(ex).set_index("asset"))
fills = ENG.journal.frame("fill")
m00 = fills[pd.to_datetime(fills["time"]).dt.hour.eq(0)].groupby(["sleeve", "source"]).size().rename("fills at 00:00")
display(m00.to_frame().T)
""")

# =====================================================================================================================
md(r"""
## 9. Stop, persist, restart, duplicate event

Engine B replays the same events up to a barrier where every portfolio holds open positions and orders are still waiting
for their fill — chosen as the first barrier with a pro-rata budget cut of several simultaneous entries — and saves its
state (`state.json`: portfolios, positions, pending orders, strategy anchors and emitted decisions, model sha and config
fingerprint; parquet buffers of every stream and strategy). The object is discarded, engine C is created from the files,
receives the last candle and the barrier **again** (a duplicate delivery), and then the rest of the events. Every record
C writes after the restart — decisions, allocations, orders, fills, daily snapshots — must equal what the uninterrupted
engine A wrote at the same point, and the final cash and equity must be identical.
""")

code(r"""
t = time.time()
STOP_T = pd.Timestamp(multi_cut[0]["clock"]) if multi_cut else pd.Timestamp([r for r in allocs if r["cut_by_budget"]][0]["clock"])
k = next(i for i, e in enumerate(EVENTS) if e[0] == "barrier" and e[1] == STOP_T)
EB = new_engine(); EB.warm_start(HIST); pt.run_events(EB, EVENTS[:k + 1])
n_before = len(EB.journal.records)
at_stop = pd.DataFrame({p: {"open positions": len(x.positions), "pending entry orders": len(x.pending_entry_units),
                            "cash EUR": x.cash, "committed units": x.committed_units()} for p, x in EB.portfolios.items()}).T
display(Markdown(f"**State at the stop** (after the barrier {STOP_T}, before its fills):")); display(at_stop)
STATE_DIR = Path("~/.cache/quantforge/paper_trading/restart_test").expanduser()
shutil.rmtree(STATE_DIR, ignore_errors=True)
EB.save_state(STATE_DIR)
files = sorted(p.relative_to(STATE_DIR).as_posix() for p in STATE_DIR.rglob("*") if p.is_file())
print(f"persisted {len(files)} files to {STATE_DIR}: state.json, journal.jsonl, {sum(f.startswith('streams/') for f in files)} stream buffers, "
      f"{sum(f.startswith('runners/') for f in files)} strategy files")
del EB
EC = pt.PaperTradingEngine.load_state(STATE_DIR, cfg, MODELS, pt.ReplaySignalSource(cfg, ROWS), pt.BatchFeatureSource(FEAT))
last_bar = next(e[1] for e in reversed(EVENTS[:k]) if e[0] == "bar")
dup = (EC.on_bar(last_bar), EC.on_barrier(STOP_T))
pt.run_events(EC, EVENTS[k + 1:])
TIMES["restart test"] = time.time() - t
ra, rc = V.comparable(ENG.journal.records[n_before:]), V.comparable(EC.journal.records[n_before:])
eq, where = V.records_equal(ra, rc)
display(pd.DataFrame(EC.journal.records[n_before:n_before + 3]).reindex(columns=["type", "clock", "from_state", "stream", "start", "barrier"]).fillna(""))
fin = pd.DataFrame({p: {"cash A": ENG.portfolios[p].cash, "cash C": EC.portfolios[p].cash,
                        "final equity A": ENG.portfolios[p].snapshots[-1]["equity"],
                        "final equity C": EC.portfolios[p].snapshots[-1]["equity"],
                        "orders after the stop A": sum(r["type"] == "order" for r in ra),
                        "orders after the stop C": sum(r["type"] == "order" for r in rc)} for p in cfg.policies}).T
display(fin)
print(f"duplicate candle -> {dup[0]!r}, duplicate barrier -> {len(dup[1])} orders; {len(ra)} records after the stop, "
      f"identical: {eq}; {TIMES['restart test']:.0f} s")
assert eq and dup[0] == "duplicate" and dup[1] == [] and (at_stop["open positions"] > 0).all()
assert (fin["cash A"] == fin["cash C"]).all() and (fin["final equity A"] == fin["final equity C"]).all()
RESULTS["restart with open positions + duplicate event"] = {"compared": f"{len(ra):,} journal records after the stop",
    "mismatches": 0, "max difference": "0 (bit-identical)", "tolerance": "identical", "status": "pass"}
""")

# =====================================================================================================================
md(r"""
## 10. The paper-trading start

### 10.1 Fresh-start configuration

`pt.paper_fresh_start(...)` keeps the research sleeves, models and sizing and makes every live assumption explicit:
start time, starting balance of each portfolio, unit notional (balance / 14, the research budget), fee tier, book-cost
model (walk the first order book after the decision, with the hour-matched table as fallback), fill rule (first quote at
or after the decision, entries cancelled after 15 minutes without one), minimum order (EUR 10), model policy (newest
vintage, flagged when its quarterly refit is due) and gap policy (a missing candle raises: the adapter must backfill
before delivering). The historical reproduction stays available as `pt.historical_reproduction()`.

The cell warms a fresh-start engine on the local caches (they end at the study's data end, 2026-11-19) and shows what it
would hold at the declared start: flat portfolios, the strategies' virtual positions (positions the strategy holds from
history are never bought late — the research event lists only contain entries decided after the start), the model
vintage and the streams the adapter must backfill.
""")

code(r"""
PCFG = pt.paper_fresh_start(PAPER_START, capital_eur=PAPER_CAPITAL_EUR, fee_bps=PAPER_FEE_BPS)
display(PCFG.describe())
t = time.time()
PH = pt.load_market_history(PCFG, end=cfg.data_end, include_panel=True)
PE = pt.PaperTradingEngine(PCFG, MODELS, pt.LiveSignalSource(PCFG), pt.LiveFeatureSource(PCFG))
PE.warm_start(PH)
virt = {f"{k[0]} {k[1]}": r.open_event.split("|")[-1] for k, r in PE.runners.items() if r.open_event}
lag = pd.Series({f"{k[0]} {k[1]}": pd.Timestamp(b.last_end_us, unit="us", tz="UTC") for k, b in PE.streams.items() if len(b)})
vint = {m: MODELS.select(m, PCFG.inception, PCFG.model_policy) for m in sorted({s.model for s in PCFG.sleeves})}
display(pd.DataFrame({p: {"cash EUR": x.cash, "positions": len(x.positions), "budget units": x.budget, "unit EUR": x.unit}
                      for p, x in PE.portfolios.items()}).T)
display(pd.DataFrame([{"model": m, "vintage": v.vintage, "trained on Binance trades exited before": v.valid_from.date(),
                       "refit due": v.refit_due.date(), "due at the start": fl["stale"]} for m, (v, fl) in vint.items()]))
print("strategy positions held at the start (virtual, never bought):", virt or "none")
print(f"{len(lag)} streams loaded; all end at {lag.min()} .. {lag.max()}: the adapter backfills to {PCFG.inception} "
      f"before the first barrier ({time.time() - t:.0f} s)")
""")

md(r"""
### 10.2 Dress rehearsal on the live code path

The same fresh-start mode, declared start 2026-07-01 00:00 UTC and EUR 50,000 per portfolio, run to the data end on the
**live** sources: `LiveSignalSource` evaluates the strategies on the engine's own buffers at every bar close and
`LiveFeatureSource` recomputes the decision-time features from the buffered X-USDT panel at each decision; the panel
streams are fed bar by bar like every other stream. Fills use the candle opens (no historical order books exist) and the
hour-matched table, so the strategy events can be compared with the historical replay. Expected: identical decisions,
probabilities and requested sizes for every event decided after the start; different allocations, because these
portfolios start flat while the historical ones carry positions — the journal explains each difference.
""")

code(r"""
t = time.time()
RCFG = pt.paper_fresh_start(REHEARSAL_START, capital_eur=REHEARSAL_CAPITAL_EUR, fee_bps=10.0, book_cost="hourly_table",
                            fill_source="candle_open", max_fill_delay=None, name="dress_rehearsal")
RH = pt.load_market_history(RCFG, end=cfg.data_end, include_panel=True)
RE_ = pt.PaperTradingEngine(RCFG, MODELS, pt.LiveSignalSource(RCFG), pt.LiveFeatureSource(RCFG))
RE_.warm_start(RH)
virt_r = {f"{k[0]} {k[1]}": r.open_event for k, r in RE_.runners.items() if r.open_event}
REV = list(pt.historical_events(RH, RCFG, start=RCFG.inception, end=cfg.data_end, include_panel=True))
pt.run_events(RE_, REV)
TIMES["dress rehearsal"] = time.time() - t
TR = pt.engine_tables(RE_.journal.records)
h = TAB["events"][TAB["events"]["decision_time"] >= RCFG.inception]
m = h.merge(TR["events"], on=["sleeve", "asset", "decision_time"], how="outer", suffixes=("_replay", "_live"), indicator=True)
b = m[m["_merge"] == "both"]
z = pd.Timestamp(0, tz="UTC")
REH = pd.Series({"market events fed (incl. 78 panel streams)": len(REV),
                 "entry decisions after the start: replay / live": f"{len(h)} / {len(TR['events'])}",
                 "matched on (sleeve, asset, decision time)": int(len(b)),
                 "max |p_live - p_replay|": float((b["p_replay"] - b["p_live"]).abs().max()),
                 "max |requested D×P diff|": float((b["req_DxP_replay"] - b["req_DxP_live"]).abs().max()),
                 "exit decision times identical": bool((b["exit_decision_time_replay"].fillna(z) == b["exit_decision_time_live"].fillna(z)).all()),
                 "strategy positions held at the start (not bought)": len(virt_r),
                 "orders decided before the start": int(sum(pd.Timestamp(o.decision_time) < RCFG.inception for o in RE_.orders.values())),
                 "seconds (strategies / features)": f"{TIMES['dress rehearsal']:.0f} ({RE_.timing['signals_s']:.0f} / {RE_.timing['features_s']:.0f})"})
display(REH.to_frame("dress rehearsal"))
bad = b[(b["p_replay"] != b["p_live"]) | (b["req_DxP_replay"] != b["req_DxP_live"])]
if len(bad):
    display(Markdown("**Decisions whose live inputs differ from the replay:**"))
    display(bad[["sleeve", "asset", "decision_time", "p_replay", "p_live", "req_DxP_replay", "req_DxP_live"]])
ok_reh = (len(b) == len(h) == len(TR["events"]) and REH["max |p_live - p_replay|"] == 0 and REH["max |requested D×P diff|"] == 0
          and REH["exit decision times identical"] and REH["orders decided before the start"] == 0)
assert ok_reh
RESULTS["fresh start on the live code path = replay decisions"] = {"compared": f"{len(b)} decisions since {REHEARSAL_START}",
    "mismatches": 0, "max difference": "0", "tolerance": "identical", "status": "pass"}
snapr = RE_.snapshots_frame()
display(snapr.groupby("policy").tail(1).set_index("policy")[["day", "equity", "cash", "open_positions", "fees", "book_costs"]].round(2))
""")

md(r"""
**Why two portfolios took different positions or fills.** Every entry decision is journalled once with its inputs
(`decision_entry`: model vintage, p, p_be, volatility, the requested units of each policy, the hash of the model inputs
and the inputs themselves), every allocation per portfolio with the budget state (`allocation`), every order and every
fill with its reference price, quote source, delay, fee and book cost in bps and EUR and the cash after it (`fill`). The
table reconstructs one decision of the rehearsal across the three portfolios from those records alone.
""")

code(r"""
ev0 = TR["events"].iloc[-1]
rec = next(r for r in RE_.journal.records if r["type"] == "decision_entry" and r["event_id"] == ev0["event_id"])
rows = []
for r in RE_.journal.records:
    if r["type"] == "allocation":
        for e in r["entries"]:
            if e["event_id"] == ev0["event_id"]:
                f = next((x for x in RE_.journal.records if x["type"] == "fill" and x["order_id"] == e["order_id"]), {})
                rows.append({"portfolio": r["policy"], "requested units": e["requested"], "committed before": r["committed_before"],
                             "free budget": r["room"], "group requested": r["requested_total"], "scale": r["scale"],
                             "allocated units": e["allocated"], "why zero": e["why_zero"], "fill price": f.get("price"),
                             "fill time": f.get("time"), "quote source": f.get("source"), "fee EUR": f.get("fee"),
                             "book cost bps": f.get("book_bps"), "cash after EUR": f.get("cash_after")})
display(Markdown(f"`{ev0['event_id']}` decided {ev0['decision_time']}: model `{rec['model_vintage']}`, p = {rec['p']:.6f}, "
                 f"p_be = {rec['p_be']:.4f}, 30-day vol {rec['vol']:.4f} (median {rec['vol_med']:.4f}), inputs sha `{rec['inputs_sha']}`"))
display(pd.DataFrame(rows).set_index("portfolio"))
""")

md(r"""
### 10.3 Where a live adapter connects

| step | call | what the adapter delivers / receives |
|---|---|---|
| start | `pt.paper_fresh_start(...)`, `PaperTradingEngine(cfg, models, LiveSignalSource, LiveFeatureSource, journal_path=...)`, `warm_start(load_market_history(cfg, end=start, include_panel=True, update=True))` or `PaperTradingEngine.load_state(dir, ...)`; CLI `python -m quant_forge.paper_trading init` | history from the OKX REST candles; a flat state |
| closed bar | `engine.on_bar(pt.Bar(instrument, bar, start, o, h, l, c, vol, volCcy))` | every **confirmed** candle (`confirm = 1`) of every stream in `engine.streams` (`cfg.streams()`: 7 X-USDT 4H + 7 X-EUR 4H + 7 X-EUR 1Dutc + the 39-instrument X-USDT panel in 4H and 1Dutc); returns `appended`, `duplicate`, `conflict` or raises `GapError` (backfill from REST, then deliver) |
| decision | `engine.on_barrier(T)` | once all of `engine.required_streams(T)` have delivered (or a grace period expired); returns the new orders |
| execution | `engine.on_quote(pt.Quote(instrument, ts, mid, bid=..., ask=..., bids=[...], asks=[...]))` | the **first** order-book observation (e.g. `books5`) of each instrument in `engine.pending_orders()` at or after the decision; fills, costs and cash are booked there |
| persistence | `engine.save_state(dir)` after each barrier and fill batch; journal appended continuously (`journal.jsonl`) | restart = `load_state` + re-delivery of anything after the saved clock (duplicates are ignored) |
""")

# =====================================================================================================================
md(r"""
## 11. Correction to section 18 of the meta-label transfer study (separate from the replay)

In `binance_okx_meta_label_transfer.ipynb` section 18, the combined Donchian + RSI row compared C with B in log loss on
`L[c_eligible]` — each strategy's own eligibility, so Donchian events from 2025-01-01 entered — while its economic
comparison used only the dates from the first window where C runs for **both** strategies (2025-10-01, 98 events). The
corrected comparison uses that common window. The value is recomputed at full precision from the reference and, as a
cross-check, from the 6-digit predictions CSV.
""")

code(r"""
CORR = R.combined_c_vs_b_logloss(REF)
oos = pd.read_csv(M.PREDICTIONS_OUT, parse_dates=["decision_time", "label_time"])
L = oos[oos["configuration"].isin(R.MAIN) & oos["y_primary"].notna()]
Lc = L[pd.to_datetime(L["decision_time"], utc=True) >= CORR["common window start"]]
y = Lc["y_primary"].to_numpy(float)
csv_val = float((T.log_loss(Lc["p_C"], y) - T.log_loss(Lc["p_B"], y)).mean())
tab18 = pd.DataFrame({"as published (L[c_eligible])": CORR["original"], "corrected (common window)": CORR["corrected"]}).T
tab18["window"] = ["per-strategy eligibility (Donchian from 2025-01-01, RSI from 2025-10-01)", f"from {CORR['common window start'].date()}"]
display(tab18)
print(f"economic comparison events from {CORR['common window start'].date()}: {CORR['economic comparison events']}; "
      f"corrected log-loss count {CORR['corrected']['labelled events']}; value from the 6-digit CSV {csv_val:+.4f}")
assert CORR["corrected"]["labelled events"] == CORR["economic comparison events"] == 98
""")

# =====================================================================================================================
md("## 12. Parity table, discrepancies, reproduction, verdict")

code(r"""
PAR = pd.DataFrame(RESULTS).T
PAR.index.name = "check"
display(PAR)
fails = PAR[~PAR["status"].isin(["pass", "explained", "finding (decision needed)"])]
print(f"checks: {len(PAR)}; failed: {len(fails)}; total runtime {(time.time() - T0) / 60:.1f} min")
display(pd.Series(TIMES).round(0).rename("seconds").to_frame().T)
print("verdict:", "READY to receive live market data (see the conditions below)" if fails.empty else "NOT READY")
""")


def build() -> Path:
    narrative = HERE / "paper_trading_narrative.md"
    if narrative.exists():
        for block in narrative.read_text().split("\n<!-- cell -->\n"):
            if block.strip():
                md(block)
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(s) if t == "markdown" else nbf.v4.new_code_cell(s) for t, s in CELLS]
    path = HERE / "paper_trading_replay_validation.ipynb"
    nbf.write(nb, path)
    return path


if __name__ == "__main__":
    print(build(), len(CELLS), "cells")
