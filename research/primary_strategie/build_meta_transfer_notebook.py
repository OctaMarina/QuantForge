"""Write research/primary_strategie/binance_okx_meta_label_transfer.ipynb from the cell sources below.

    python build_meta_transfer_notebook.py      # then execute with run_meta_transfer_notebook.py (nbclient)

Part 1 (this file): question, starting point, frozen protocol, data, events, reconciliation, splits.
Part 2 (meta_transfer_notebook_part2.py): meta-models, probabilities, economics, diagnostics, decision.
Conclusions: meta_transfer_narrative.md (written from the executed outputs).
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
# Binance-trained meta-labeling for strategies that signal and execute on OKX

**Decision this notebook supports (before paper trading).** Can Binance's long history train a meta-model that improves
the primary strategies when they generate signals and execute on OKX? Does recalibrating that model's probabilities on
a small amount of earlier, settled OKX data improve the result?

**Configurations** (from `binance_okx_strategy_transfer.ipynb` and its artifact `okx_transfer_selection.json`):

| configuration | role | signals | execution |
|---|---|---|---|
| Donchian breakout continuation, 4h | main candidate | OKX `X-USDT` 4H | OKX `X-EUR` |
| RSI cross-above, 1d | main candidate | OKX `X-EUR` 1Dutc | OKX `X-EUR` |
| TIS momentum confluence, 4h | targeted experiment | OKX `X-EUR` **and** OKX `X-USDT` (two runs) | OKX `X-EUR` |
| OBV oscillator, 1d (long/flat) | separate exploratory experiment | OKX `X-EUR` 1Dutc | OKX `X-EUR` |

**Three alternatives on identical OKX events and dates.**

* **A** the primary strategy with no meta-model (sized `U` or `D`);
* **B** a meta-model trained on Binance (20 `SEEN` assets, Binance execution costs) and **frozen** during each OKX test
  window: features, coefficients, probability calibration, break-even threshold and sizing constants all come from
  Binance;
* **C** the same model with **only its probability calibration** refitted on earlier OKX events whose outcome was
  already known; features, coefficients and the economic decision rule stay B's, so C − B isolates local calibration.

**Primary economic comparison:** `D×P − D` (probability sizing on top of the filter and inverse volatility, against
inverse volatility alone), per strategy, on the full OKX event set, under one capital budget with daily mark-to-market,
in the primary cost scenario (OKX fee 10 bps + estimated book cost). `D×F − D` isolates filtering, `D×P − D×F`
probability sizing, and `U` shows the original strategy.

**What was seen before (evidence status).** The strategies, their parameters, the 40-asset universe and the calendar were
chosen on Binance in earlier studies. The OKX prices of 2023-11 → 2026-11 were examined by the transfer study (primary
trades and their returns, not any meta-model). The meta-model specification is the frequency study's, unchanged. No
meta-model has ever been fitted to or evaluated on an OKX event before this notebook, and its protocol (section 3) was
written before any such result existed. This is a historical replay over a short, already-examined calendar window: it
can rule things out, it cannot certify a forward edge.
""")

md(r"""
### Where each piece comes from

| piece | source |
|---|---|
| eligible EUR books, matched windows, signal sources, cost estimates, cached trade digests | `binance_okx_strategy_transfer.ipynb` (`transfer_config.py`, `transfer_extended.py`, `okx_transfer_selection.json`, caches in `~/.cache/quantforge/okx_transfer`) |
| meta-model: L2 logistic regression, elapsed-time point-in-time features, `C` by purged calendar K-fold, Platt calibration, sizing constants | `research/bar_types/bar_type_frequency_meta_labeling.ipynb` §5 (`MetaLabelingConfig(model_names=("LR",), feature_selection=False)`) |
| label `y = 1[net trade return > 0]`, AFML §10.3 sizing centred at the break-even win rate, rule normalisation to equal expected exposure, 10-unit cap | `research/meta-labeling/solid/meta_labeling_economic_value_quant_forge.ipynb` (`quant_forge.sizing`) |
| capital-constrained replay, pro-rata allocation of simultaneous signals, daily returns, month-block bootstrap | `research/meta-labeling/solid/meta_labeling_portfolio_validation.ipynb`, `quant_forge.evaluation.portfolio` |
| new here | OKX target events with signal-instrument features, Binance-trained models applied to them, local recalibration (C), per-fill venue costs in the labels, the OKX replays and the decision rows |
""")

md("## 1. Setup")

code(r"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per process: the walk-forward runs several processes
import sys, json, time, hashlib, warnings, importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown


def find_project_root():
    for path in [Path.cwd(), *Path.cwd().parents]:
        if (path / "quant_forge/strategies").exists():
            return path
    raise FileNotFoundError("QuantForge project root not found")


ROOT = find_project_root()
HERE = ROOT / "research/primary_strategie"
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import quant_forge
import quant_forge.strategies as qs
import quant_forge.strategy_testing as qt
from quant_forge import data as qd, features as qf, metalabeling as ml, evaluation as qe, sizing as qz, models as qm
from quant_forge.validation import calendar_windows
from quant_forge.utils import DiskCache, frame_fingerprint

import transfer_config as TC
import transfer_extended as X
import meta_transfer_config as M
import meta_transfer as T

T0 = time.time()
DAY = pd.Timedelta(days=1)
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
pd.set_option("display.max_colwidth", 120)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# chart style: categorical slots 1-4 of the validated default palette in fixed order (validator: all checks pass;
# contrast < 3:1 for slots 2-4 -> every line is direct-labelled and every chart has a table beside it)
COL = {"DxP_B": "#257de0", "D": "#f47230", "DxF_B": "#00b894", "U": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlesize": 10,
                     "font.size": 9, "legend.frameon": False, "lines.linewidth": 2.0, "axes.spines.top": False,
                     "axes.spines.right": False})
PNAME = {"U": "U", "D": "D", "DxF_B": "D×F (B)", "DxP_B": "D×P (B)", "DxF_C": "D×F (C)", "DxP_C": "D×P (C)",
         "DxS": "D×S (diag.)"}
print("quant_forge", quant_forge.__version__, "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", importlib.metadata.version("scikit-learn"), "| python", sys.version.split()[0],
      "| cpus", os.cpu_count())
""")

# =====================================================================================================================
md(r"""
## 2. Starting point: what the transfer study established

The transfer study selected the signal source and execution book per strategy and an **eligible universe of 8 EUR
books** (10k market-order cost ≤ 25 bps at the fill hours): BTC, ETH, SOL, XRP, ADA, DOGE, LTC, ZEC. A strategy's
OKX trades are counted inside each asset's **matched window**: both venues live, a 90-day OKX pre-roll, at least 180
days. The cell reads the artifact and the transfer study's cached per-asset digests (the same windows and trade lists
it reported) and asserts the counts quoted in its conclusions.
""")

code(r"""
ART = T.transfer_artifact()
XD = X.run_all(list(dict.fromkeys(c.strategy for c in M.CONFIGS)), verbose=False)      # transfer study's digests (cached)
UNIV = T.evaluation_universe(XD)
ELIG = ART["transfer_study_all_strategies"]["strategies"][M.CONFIGS[0].strategy]["eligible"]
EVAL = [a for a in qd.ALL_ASSETS if a in set(UNIV.loc[UNIV["in_matched_comparison"], "asset"])]
NOT_EVAL = [a for a in ELIG if a not in EVAL]
assert len(ELIG) == 8 and len(EVAL) == 7, (ELIG, EVAL)
assert all(set(ART["transfer_study_all_strategies"]["strategies"][c.strategy]["eligible"]) == set(ELIG) for c in M.CONFIGS)
part1 = {u["asset"]: u["in_matched_comparison"] for u in ART["strategies"]["donchian_breakout_continuation"]["universe"]}
assert {a for a, v in part1.items() if v} == set(EVAL), "matched assets differ from Part I of the artifact"

rows = []
for c in M.CONFIGS:
    st = ART["transfer_study_all_strategies"]["strategies"][c.strategy]
    rows.append({"configuration": c.key, "role": c.role, "strategy": st["strategy"],
                 "artifact signal source (amended rule)": st["signal_source_amended"],
                 "signals used here": f"OKX X-{c.signal_quote}", "execution": f"OKX X-{c.exec_quote}",
                 "transfer stability": st["transfer stability"], "strategy quality": st["strategy quality"],
                 "net on eligible universe, X-Perps (artifact)": st["net on the eligible universe, X-Perps"]})
display(pd.DataFrame(rows).set_index("configuration"))

win = UNIV.pivot_table(index="asset", columns="config", values="window_start", aggfunc="first", sort=False)
win = win.apply(lambda s: s.dt.strftime("%Y-%m-%d"))
info = UNIV.drop_duplicates("asset").set_index("asset")[["seen_on_binance", "in_matched_comparison"]]
days = UNIV.pivot_table(index="asset", columns="config", values="matched_days", aggfunc="first", sort=False)
info.columns = pd.MultiIndex.from_product([["asset"], info.columns])
tab = pd.concat({"matched window start": win, "matched days": days}, axis=1).join(info)
tab[("asset", "role in this study")] = np.where(tab[("asset", "in_matched_comparison")], "evaluation asset",
                                                "no matched window (EUR book listed 2026-02-26): not in the test")
display(Markdown("**Eligible EUR books, their matched windows (per bar type) and whether the Binance meta-models "
                 "train on the asset** (`seen_on_binance` = in the 20 `SEEN` training assets):"))
display(tab)
p1 = {(r["strategy"], r["variant"]): r for s in ("donchian_breakout_continuation", "rsi_cross_above")
      for r in ART["strategies"][s]["net_results_selected_universe"] if r["scenario"] == "identical 10+2"}
print("Part I of the transfer study, selected configurations at identical costs (7 matched assets):",
      f"Donchian CU {p1[('Donchian 4h', 'CU (selected)')]['trades']} trades,",
      f"RSI C {p1[('RSI 1d', 'C (selected)')]['trades']} trades")
assert p1[("RSI 1d", "C (selected)")]["trades"] == 89
""")

md(r"""
All seven evaluation assets are in the Binance training universe (`SEEN`), so every OKX test here is a **cross-exchange
transfer of an asset the model has seen on Binance** (never at the same dates: the model only trains on Binance trades
that exited before each test window). The only eligible asset the models never saw, ZEC (a `NEW` asset), has no
matched window, so **cross-asset transfer is not tested here**; its few post-pre-roll events are shown as a diagnostic.

### What is taken from the three meta-labeling notebooks

| element | definition used here (unchanged) |
|---|---|
| label | `y = 1[net trade return > 0]`, net of the venue's costs; the primary strategy fixes side, entry and exit |
| model | logistic regression (L2) on median-imputed, normal-quantile-transformed features; `C ∈ {0.003, 0.01, 0.03, 0.1, 0.3}` by inner purged calendar K-fold log loss (4 folds, purge by decision→exit overlap, 1 % embargo); Platt calibration on the inner out-of-fold probabilities |
| features | elapsed-time families of the signal bar (V volatility, T trend, F flow, CAL calendar, M market, R relative strength, X ranks) + the strategy's own features (LIB); see §3 for the subset that can be measured on both venues |
| sizing | `U` = 1; `D = clip(vol_med / vol, 0.25, 4)` with `vol` = 30-day realised volatility at the signal; `D×F = D · 1[p ≥ p_be]`; `D×P = D · (2Φ(z) − 1)`, `z = (p − p_be) / √(p(1 − p))`, 0 when `p ≤ p_be`; `p_be = L / (W + L)` from the training payouts; every rule divided by its mean on the training trades (equal expected exposure per signal), capped at 10 units |
| replay | one capital budget per portfolio, trades sized at entry, simultaneous entries scaled pro rata, daily mark-to-market, Sharpe of daily PnL × √365, paired bootstrap of whole calendar months |
""")

# =====================================================================================================================
md(r"""
## 3. Frozen evaluation protocol

Everything below was fixed in `meta_transfer_config.py` **before any meta-model was fitted to or evaluated on an OKX
event**; the cell prints it with the file's hash. Sections 4–7 build data, events and splits (no model output); target
model results start in section 8.
""")

code(r"""
cfg_src = (HERE / "meta_transfer_config.py").read_bytes()
print("meta_transfer_config.py sha256:", hashlib.sha256(cfg_src).hexdigest()[:16], "| amendments after results:",
      M.AMENDMENTS or "none")
WINDOWS = calendar_windows(M.WF_START, end=M.DATA_END, months=M.WF_MONTHS)
display(Markdown("**Walk-forward schedule** (common calendar quarters for every asset and venue). At each start `w0` the "
                 "Binance model is refitted on `SEEN` Binance trades whose exit fill is before `w0` and frozen for the OKX "
                 "events decided in `[w0, w1)`; C's calibration uses OKX events whose exit fill is before `w0`."))
display(pd.DataFrame({"fold": range(len(WINDOWS)), "w0 (train / calibration cutoff)": [w[0].date() for w in WINDOWS],
                      "w1": [w[1].date() for w in WINDOWS]}).set_index("fold").T)
lr = qm.lr_spec()
spec = {"model": "logistic regression (L2), quant_forge.models.lr_spec", "C grid": [g["C"] for g in lr.grid],
        "inner folds": M.MLCFG.inner_splits, "embargo": M.MLCFG.embargo_frac, "min training trades": M.MLCFG.min_train,
        "min feature coverage": M.MLCFG.min_coverage, "calibration": "Platt on inner out-of-fold probabilities",
        "training assets (Binance)": ", ".join(M.TRAIN_ASSETS), "feature selection": M.MLCFG.feature_selection,
        "one model per": "strategy and timeframe: " + ", ".join(f"{m} ({s}, Binance {iv})" for m, (s, iv) in M.MODELS.items())}
display(pd.Series(spec, name="B: frozen Binance-trained model").to_frame())
display(Markdown("**Features excluded from the frequency study's set** (cannot be measured the same way on both venues):"))
display(pd.Series(M.EXCLUDED_FEATURES, name="reason").to_frame())
display(Markdown(f"**C (local calibration).** Eligible in a window when at least **{M.CAL_MIN_EVENTS}** settled earlier OKX "
                 f"events of the configuration exist, with at least **{M.CAL_MIN_PER_CLASS} wins and {M.CAL_MIN_PER_CLASS} "
                 "losses**; Platt map `σ(a·logit(p_B) + b)` fitted on their out-of-sample B probabilities. Otherwise C is not "
                 "run (C = B there) and those dates are excluded from every C comparison. A missing outcome class makes the "
                 "window ineligible by the same rule."))
cost = pd.DataFrame([
    {"labels / replay": "Binance training labels", "fee per fill": f"{M.BINANCE_FEE_BPS:g} bps (regular taker)",
     "book cost per fill": "asset's 10k cost in the transfer study's current Binance snapshot (fallback 2 bps)"},
    {"labels / replay": "OKX, primary (labels, C calibration, every decision)", "fee per fill": f"{M.OKX_FEE_SCENARIOS['primary']:g} bps (EEA, with X-Perps)",
     "book cost per fill": "EUR instrument's median 10k cost at the fill's UTC hour (15-min L2 snapshots, 10 sample days)"},
    {"labels / replay": "OKX, stress (same decisions re-priced)", "fee per fill": f"{M.OKX_FEE_SCENARIOS['stress']:g} bps (EEA, without X-Perps)",
     "book cost per fill": "same"}]).set_index("labels / replay")
display(cost)
display(Markdown(f"**Capital.** {M.UNITS_PER_ASSET} unit = {M.NOTIONAL:,.0f} per evaluation asset and strategy: K = 7 units per "
                 "strategy portfolio, K = 14 for Donchian + RSI together. Entry notional of open positions ≤ K; entries at the "
                 "same instant scaled pro rata; capital released at the exit fill; fixed capital; daily mark-to-market with the "
                 "EUR book's daily close."))
display(Markdown("**Primary comparison:** `D×P(B) − D`, primary scenario, daily Sharpe, full test history. **Decision rule:**\n\n"
                 + "\n".join(f"{i + 1}. {r}" for i, r in enumerate(M.DECISION_RULE))))
""")

# =====================================================================================================================
md(r"""
## 4. Data and features

Binance spot USDT klines (4h and 1d, the 40-asset research universe; caches read-only) and OKX candles (`4H`, `1Dutc`;
USDT books of 39 assets, EUR books of the 8 eligible assets; caches read-only, zero-volume candles kept as flat bars as
in the transfer study). Features are the library's elapsed-time families, computed once per venue and bar type (cached
on disk):

* **Binance**: own families on each asset's bars, panel families across the 40 Binance assets (the frequency study's
  `time_4h` / `time_1d` features);
* **OKX**: own families on the **signal instrument** (USDT book for Donchian and TIS-U, EUR book for RSI, TIS-E and
  OBVOSC), panel families across the OKX USDT panel, with the asset entering the cross-section through its signal
  instrument. Fills, exits, costs and returns always come from the EUR book.
""")

code(r"""
BB = {iv: T.binance_bars(iv, qd.ALL_ASSETS) for iv in ("4h", "1d")}
OKX_USDT = {b: T.okx_bars("USDT", b, qd.ALL_ASSETS) for b in ("4H", "1Dutc")}
OKX_EUR = {b: T.okx_bars("EUR", b, ELIG) for b in ("4H", "1Dutc")}
OHLCV = ["open", "high", "low", "close", "volume", "quote_volume"]
FCACHE = DiskCache(M.CACHE_DIR / "features", key={"end": str(M.DATA_END), "qf": quant_forge.__version__,
                                                  "panel_from": str(M.PANEL_FROM), "version": "feat-v1"})


def _binance_feats(bars):
    f = qf.elapsed_bar_features(bars, n_jobs=M.N_JOBS)
    return {a: x.astype({c: np.float32 for c in x.columns if c != "raw_close"}) for a, x in f.items()}


def _okx_feats(usdt, eur):
    f = T.okx_features(usdt, eur)
    return {q: {a: x.astype({c: np.float32 for c in x.columns if c != "raw_close"}) for a, x in d.items()} for q, d in f.items()}


BF = {iv: FCACHE.get_or_compute(f"binance_{iv}_{frame_fingerprint(BB[iv], columns=OHLCV)}", _binance_feats, BB[iv])
      for iv in BB}
OF = {b: FCACHE.get_or_compute(f"okx_{b}_{frame_fingerprint(OKX_USDT[b], columns=OHLCV)}_"
                               f"{frame_fingerprint(OKX_EUR[b], columns=OHLCV)}", _okx_feats, OKX_USDT[b], OKX_EUR[b])
      for b in OKX_USDT}
src = pd.DataFrame([{"source": f"Binance {iv}", "instruments": len(BB[iv]), "first bar": min(b.index[0] for b in BB[iv].values()).date(),
                     "last bar end": max(b.index[-1] for b in BB[iv].values())} for iv in BB] +
                   [{"source": f"OKX USDT {b}", "instruments": len(OKX_USDT[b]), "first bar": min(x.index[0] for x in OKX_USDT[b].values()).date(),
                     "last bar end": max(x.index[-1] for x in OKX_USDT[b].values())} for b in OKX_USDT] +
                   [{"source": f"OKX EUR {b}", "instruments": len(OKX_EUR[b]), "first bar": min(x.index[0] for x in OKX_EUR[b].values()).date(),
                     "last bar end": max(x.index[-1] for x in OKX_EUR[b].values())} for b in OKX_EUR]).set_index("source")
display(src)
CANDS, EXCL = {}, {}
for m, (s, iv) in M.MODELS.items():
    CANDS[m], EXCL[m] = T.candidate_columns(BF[iv]["BTC"], s)
fam = pd.DataFrame({m: pd.Series([qf.feature_family(c) for c in CANDS[m]]).value_counts() for m in CANDS}).fillna(0).astype(int)
fam = fam.reindex([f for f in qf.FAMILY_ORDER if f in fam.index])
display(Markdown("**Candidate features per model, by family** (before the per-window coverage filter; `S` and the four "
                 "venue-specific columns are excluded by the protocol):"))
display(fam.T.assign(total=fam.sum()))
print(f"features: {time.time() - T0:.0f} s since start")
""")

# =====================================================================================================================
md(r"""
## 5. Events: Binance training trades and OKX target trades

**Binance (source).** Each registered strategy runs on Binance bars of the 20 `SEEN` assets with its spot (long/flat)
configuration and raw fills (`qs.run_strategy`, as the transfer study's variant A). Net returns use Binance execution:
10 bps fee plus the asset's current-book cost per fill.

**OKX (target).** For every configuration and eligible asset the trades are regenerated with
`quant_forge.strategy_testing.cross_venue_run`: indicators, entry signals and signal-driven exits on the signal
instrument; orders filled at the next open of the EUR book, which also supplies exits, marks and returns. Trades entered
inside the matched window are kept — **all of them, including trades with no same-bar Binance counterpart**. Features
are taken at the signal bar's close (`decision_time`). Each event records four timestamps: `decision_time` (signal bar
close, when the decision becomes actionable), `entry_time` (fill), `exit_time` (exit fill) and `label_time` (when the
net outcome is known = the exit fill; empty for positions still open at the data end, which carry no label).
""")

code(r"""
COST_BIN = T.binance_book_costs()
HOURLY, INSTMED, BK15 = T.okx_book_costs(ELIG)
BEV = {}
for m, (s, iv) in M.MODELS.items():
    parts = [T.build_events(s, BB[iv][a], BB[iv][a], BF[iv][a], asset=a, cross_venue=False,
                            book_cost=lambda t, a=a: np.full(len(t), COST_BIN.get(a, M.BINANCE_FALLBACK_SLIP_BPS)))
             for a in M.TRAIN_ASSETS]
    ev = T.add_costs(pd.concat(parts, ignore_index=True), {"binance": M.BINANCE_FEE_BPS})
    ev = ev.assign(venue="Binance", config="BINANCE", model=m, strategy_name=s, model_asset=ev["asset"],
                   signal_instrument=ev["asset"] + "USDT (Binance)", execution_instrument=ev["asset"] + "USDT (Binance)",
                   cost_assumption=f"Binance {M.BINANCE_FEE_BPS:g} bps fee + current-book cost")
    BEV[m] = ev

OEV = {}
for c in M.CONFIGS:
    parts = []
    for a in ELIG:
        u = UNIV[(UNIV["config"] == c.key) & (UNIV["asset"] == a)].iloc[0]
        sig = (OKX_USDT if c.signal_quote == "USDT" else OKX_EUR)[c.okx_bar][a]
        exe = OKX_EUR[c.okx_bar][a]
        e = T.build_events(c.strategy, sig, exe, OF[c.okx_bar][c.signal_quote][a], asset=a,
                           window=(u["window_start"], u["window_end"]), cross_venue=True,
                           book_cost=lambda t, a=a: T.hour_cost(HOURLY, INSTMED, a, t))
        parts.append(e.assign(in_test=bool(u["in_matched_comparison"])))
    ev = T.add_costs(pd.concat(parts, ignore_index=True), M.OKX_FEE_SCENARIOS)
    OEV[c.key] = ev.assign(venue="OKX", config=c.key, model=c.model, strategy_name=c.strategy,
                           model_asset=c.key + "|" + ev["asset"], signal_instrument=ev["asset"] + f"-{c.signal_quote}",
                           execution_instrument=ev["asset"] + f"-{c.exec_quote}",
                           cost_assumption="OKX EUR: fee 10 (primary) / 35 (stress) bps + hour-matched 10k book cost")

btab = pd.DataFrame({m: {"strategy": s, "Binance interval": iv, "training assets": ev["asset"].nunique(),
                         "trades (all)": len(ev), "closed trades": int(ev["trade_status"].eq("closed").sum()),
                         "first decision": ev["decision_time"].min().date(),
                         "closed before first cutoff (2024-01-01)": int((ev["label_time"] < WINDOWS[0][0]).sum()),
                         "closed before last cutoff": int((ev["label_time"] < WINDOWS[-1][0]).sum()),
                         "win rate (closed)": ev["y_binance"].mean(), "mean net (bps)": 1e4 * ev["net_binance"].mean()}
                     for m, ev in BEV.items() for s, iv in [M.MODELS[m]]}).T
display(Markdown("**Binance training universe per model** (the 20 `SEEN` assets, pooled):"))
display(btab)
cnt = pd.DataFrame({c: OEV[c].groupby("asset").size() for c in OEV}).reindex(ELIG).fillna(0).astype(int)
cnt.loc["total (evaluation assets)"] = cnt.loc[EVAL].sum()
display(Markdown("**OKX target trades entered in the matched windows**, by configuration and asset (ZEC: its "
                 "post-pre-roll window, diagnostic only):"))
display(cnt)
st = pd.DataFrame({c: OEV[c].loc[OEV[c]["in_test"]].pipe(lambda e: {
    "trades": len(e), "closed (labelled)": int(e["trade_status"].eq("closed").sum()),
    "open at data end (no label)": int(e["trade_status"].eq("open_at_end").sum()),
    "censored": int(e["trade_status"].eq("censored_data_break").sum()),
    "win rate, primary": e["y_primary"].mean(), "win rate, stress": e["y_stress"].mean(),
    "mean gross (bps)": 1e4 * e["gross_return"].mean(), "mean net primary (bps)": 1e4 * e["net_primary"].mean(),
    "mean book cost per fill (bps)": np.r_[e["book_in_bps"], e.loc[e["trade_status"].eq("closed"), "book_out_bps"]].mean(),
    "median holding (days)": ((e["exit_eval_time"] - e["entry_time"]).dt.total_seconds() / 86400).median()})
    for c in OEV}).T
display(st)
display(Markdown("**The four timestamps of every event** (first trade of each configuration):"))
display(pd.concat([OEV[c].loc[OEV[c]["in_test"]].iloc[[0]][["config", "asset", "signal_instrument", "execution_instrument",
                   "decision_time", "entry_time", "exit_decision_time", "exit_time", "label_time", "entry_price",
                   "exit_eval_price", "gross_return", "book_in_bps", "book_out_bps", "net_primary", "y_primary"]] for c in OEV]))
hc = pd.Series(HOURLY).unstack()
display(Markdown("**Estimated book cost of a 10k market order on the EUR books by fill hour (UTC, bps)** — the transfer "
                 "study's hour-matched estimate, used per fill:"))
display(hc.loc[[a for a in ELIG if a in hc.index], [0, 4, 8, 12, 16, 20]].round(1))
""")

# =====================================================================================================================
md(r"""
## 6. Reconciliation with the transfer study (before any model is fitted)

1. **Trade identity.** Each configuration's regenerated OKX trades are compared with the transfer study's cached
   digest of the same variant (`CU` = OKX USDT signals on the EUR book; `C` = EUR signals on the EUR book) asset by
   asset: count, decision / entry / exit times, fill prices and the raw (cost-free) return. For the same-instrument
   configurations the digest was produced by `qs.run_strategy`, here by `cross_venue_run`, so this also checks that
   the cross-venue simulator equals the own-venue run when both bar sets are the same instrument.
2. **Sleeve Sharpe.** The transfer study's own sleeve function is re-run on its digests with the hour-matched cost
   table rebuilt here; the numbers must match the artifact.
3. **Costs.** Per-fill hour-matched costs summed over a configuration's fills must equal the transfer study's
   per-asset average × number of fills.
""")

code(r"""
rec = []
for c in M.CONFIGS:
    v = T.digest_variant(c)
    for a in EVAL:                                  # ZEC has no digest trades (no matched window)
        ref = XD[c.strategy][a]["books"]["EUR"]["trades"][v]
        mine = OEV[c.key][OEV[c.key]["asset"] == a].reset_index(drop=True)
        n_same = len(ref) == len(mine)
        same_t = n_same and all(pd.Series(pd.to_datetime(ref[k], utc=True).values).equals(       # NaT == NaT (open positions)
                                    pd.Series(pd.to_datetime(mine[k], utc=True).values))
                                for k in ("decision_time", "entry_time", "exit_time"))
        ref_x = np.where(ref["trade_status"].eq("closed"), ref["exit_price"].astype(float), np.nan)
        my_x = np.where(mine["trade_status"].eq("closed"), mine["exit_eval_price"], np.nan)
        same_p = n_same and np.allclose(ref["entry_price"].astype(float), mine["entry_price"]) and \
            np.allclose(ref_x, my_x, equal_nan=True)
        g_ref = np.nansum(ref["side"].astype(float) * (ref_x / ref["entry_price"].astype(float) - 1))
        g_mine = np.nansum(np.where(mine["trade_status"].eq("closed"), mine["gross_return"], np.nan))
        rec.append({"configuration": c.key, "digest variant": v, "asset": a, "trades (transfer)": len(ref),
                    "trades (here)": len(mine), "times identical": bool(same_t), "prices identical": bool(same_p),
                    "Σ raw return, closed (transfer)": g_ref, "Σ raw return, closed (here)": g_mine})
REC = pd.DataFrame(rec)
ok = REC["times identical"].all() and REC["prices identical"].all() and np.allclose(REC.iloc[:, -2], REC.iloc[:, -1])
display(REC.groupby("configuration", sort=False).agg(**{"assets": ("asset", "size"),
        "trades (transfer)": ("trades (transfer)", "sum"), "trades (here)": ("trades (here)", "sum"),
        "all times identical": ("times identical", "all"), "all prices identical": ("prices identical", "all"),
        "Σ raw return (transfer)": ("Σ raw return, closed (transfer)", "sum"), "Σ raw return (here)": ("Σ raw return, closed (here)", "sum")}))
print("trade-level reconciliation, all configurations and the 7 evaluation assets:", "IDENTICAL" if ok else "DIFFERENCES (see REC)")
assert ok

# 2. the transfer study's sleeve Sharpe recomputed with its own functions on its digests
XC = {}
for c in M.CONFIGS:
    v = T.digest_variant(c)
    for a in EVAL:
        XC[(c.key, a)] = T.xcost(XD[c.strategy][a]["books"]["EUR"]["trades"][v], a, HOURLY, INSTMED)
art2 = ART["transfer_study_all_strategies"]["strategies"]
rows = []
for c in M.CONFIGS:
    v = T.digest_variant(c)
    ident = X.sleeve_row(XD[c.strategy], "EUR", v, lambda v_, a: 12.0, ci=False, assets=EVAL)
    xp = X.sleeve_row(XD[c.strategy], "EUR", v, lambda v_, a, k=c.key: M.OKX_FEE_SCENARIOS["primary"] + XC[(k, a)], ci=False, assets=EVAL)
    sel = art2[c.strategy]["signal_source_amended"] == f"OKX X-{c.signal_quote}"
    rows.append({"configuration": c.key, "variant": v, "artifact-selected variant": sel, "trades": ident["trades"],
                 "Sharpe identical 10+2": ident["sharpe"], "Sharpe X-Perps venue costs": xp["sharpe"],
                 "artifact X-Perps (selected)": art2[c.strategy]["net_eligible_universe_xperps"]["selected"]["sharpe"] if sel else np.nan})
SLV = pd.DataFrame(rows).set_index("configuration")
SLV.loc["DONCHIAN", "artifact identical 10+2 (Part I)"] = p1[("Donchian 4h", "CU (selected)")]["sharpe"]
SLV.loc["RSI", "artifact identical 10+2 (Part I)"] = p1[("RSI 1d", "C (selected)")]["sharpe"]
display(SLV.round(4))
chk = SLV.dropna(subset=["artifact X-Perps (selected)"])
assert np.allclose(chk["Sharpe X-Perps venue costs"], chk["artifact X-Perps (selected)"], atol=1e-9)
chk = SLV.dropna(subset=["artifact identical 10+2 (Part I)"])
assert np.allclose(chk["Sharpe identical 10+2"], chk["artifact identical 10+2 (Part I)"], atol=1e-9)

# 3. per-fill costs vs the transfer study's per-asset averages
rows = []
for c in M.CONFIGS:
    e = OEV[c.key][OEV[c.key]["in_test"]]
    closed = e["trade_status"].eq("closed")
    mine = e["book_in_bps"].sum() + e.loc[closed, "book_out_bps"].sum()
    fills = e.groupby("asset").apply(lambda g: len(g) + int(g["trade_status"].eq("closed").sum()))
    theirs = sum(XC[(c.key, a)] * fills[a] for a in fills.index)
    rows.append({"configuration": c.key, "fills": int(fills.sum()), "Σ book cost per fill, here (bps)": mine,
                 "Σ transfer per-asset average × fills (bps)": theirs})
display(pd.DataFrame(rows).set_index("configuration").round(3))
""")

md(r"""
**Reading.** The OKX events are the transfer study's trades: same counts (Donchian 217, RSI 89, TIS-E 176, TIS-U 173,
OBVOSC 163 on the seven matched assets), identical timestamps and fill prices, identical raw returns, and the
transfer study's sleeve Sharpe ratios are reproduced to machine precision from the rebuilt cost table. The only
difference is a deliberate refinement of how costs enter the **labels**: the transfer study charged each asset one
average book cost (over all its fills); here every fill pays the estimate for its own UTC hour. The totals per
configuration are identical (table 3), so sleeve-level economics are unchanged; individual trades differ by the
hour-to-hour variation of the estimate (at most a few bps on these books, table in section 5). There is no material
discrepancy to explain.
""")

# =====================================================================================================================
md(r"""
## 7. Same-bar Binance counterparts and usable events after the chronological splits

An OKX event is **matched** when the same strategy entered on the same asset at the same signal bar on Binance (its
Binance twin, a trade the Binance-trained model could in principle have seen in later training). Matched events are a
diagnostic only: restricting the test to them would drop the OKX-only trades, where transfer is most uncertain.

The second table counts what survives the walk-forward schedule: events per test window, and the settled OKX pool
that local calibration could use at each cutoff (counts and outcomes of primary trades only — no model output).
""")

code(r"""
for c in M.CONFIGS:
    tw = BEV[c.model][["asset", "decision_time"]].assign(_twin=True).drop_duplicates(["asset", "decision_time"])
    e = OEV[c.key].drop(columns=[k for k in ("matched_binance_same_bar",) if k in OEV[c.key]])
    e = e.merge(tw, on=["asset", "decision_time"], how="left")
    OEV[c.key] = e.assign(matched_binance_same_bar=e.pop("_twin").fillna(False).astype(bool))
mt = pd.DataFrame({c: {"events": int(OEV[c]["in_test"].sum()),
                       "with a same-bar Binance twin": int(OEV[c].loc[OEV[c]["in_test"], "matched_binance_same_bar"].sum()),
                       "share matched": OEV[c].loc[OEV[c]["in_test"], "matched_binance_same_bar"].mean(),
                       "OKX-only events": int((~OEV[c].loc[OEV[c]["in_test"], "matched_binance_same_bar"]).sum())} for c in OEV}).T
display(mt)

SPLITS = []
for c in M.CONFIGS:
    e = OEV[c.key][OEV[c.key]["in_test"]]
    for i, (w0, w1) in enumerate(WINDOWS):
        inw = (e["decision_time"] >= w0) & (e["decision_time"] < w1)
        pool = e[(e["label_time"] < w0) & e["y_primary"].notna()]
        n, k = len(pool), int(pool["y_primary"].sum())
        SPLITS.append({"configuration": c.key, "fold": i, "w0": w0.date(), "events decided in window": int(inw.sum()),
                       "labelled": int((inw & e["y_primary"].notna()).sum()),
                       "labelled by data end, in window": int((inw & (e["label_time"] < M.DATA_END)).sum()),
                       "settled pool at w0": n, "wins in pool": k, "losses in pool": n - k,
                       "C eligible": n >= M.CAL_MIN_EVENTS and min(k, n - k) >= M.CAL_MIN_PER_CLASS})
SPLITS = pd.DataFrame(SPLITS)
assert (SPLITS.groupby("configuration")["events decided in window"].sum().sort_index() == mt["events"].sort_index()).all()
display(SPLITS.pivot_table(index="configuration", columns="w0", values="events decided in window", sort=False))
display(Markdown("**Settled pool available to local calibration at each cutoff** (`n wins/losses`, `*` = C eligible):"))
display(SPLITS.assign(cell=lambda d: d["settled pool at w0"].astype(str) + " " + d["wins in pool"].astype(str) + "/" +
                      d["losses in pool"].astype(str) + np.where(d["C eligible"], "*", ""))
        .pivot_table(index="configuration", columns="w0", values="cell", aggfunc="first", sort=False))
use = SPLITS.groupby("configuration", sort=False).apply(lambda d: pd.Series({
    "test events (B and A)": d["events decided in window"].sum(), "labelled test events": d["labelled"].sum(),
    "first C-eligible cutoff": d.loc[d["C eligible"], "w0"].min() if d["C eligible"].any() else "never",
    "events where C runs": d.loc[d["C eligible"], "events decided in window"].sum(),
    "labelled events where C runs": d.loc[d["C eligible"], "labelled"].sum()}))
display(Markdown("**Usable events after the chronological splits:**"))
display(use)
""")


def build(extra_cells=None) -> Path:
    import meta_transfer_notebook_part2 as part2

    part2.add_cells(md, code)
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(s) if t == "markdown" else nbf.v4.new_code_cell(s) for t, s in CELLS]
    path = HERE / "binance_okx_meta_label_transfer.ipynb"
    nbf.write(nb, path)
    return path


if __name__ == "__main__":
    print(build(), len(CELLS), "cells")
