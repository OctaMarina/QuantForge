"""Build paper_trading_system_validation.ipynb: the thin validation notebook of the paper-trading system.

    python build_paper_trading_system_notebook.py          # writes the .ipynb (not executed)
    python run_paper_trading_system_notebook.py            # executes it in place (nbclient)

The notebook only calls the library (quant_forge.paper_trading and its validation / reports modules) on run
directories produced by the CLI; every number in its text is computed in the cell that prints it.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "paper_trading_system_validation.ipynb"
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Paper-trading system: validation of families A, B and the research reference

This notebook extends `paper_trading_replay_validation.ipynb` (the first engine: family A only) to the configurable
system of `quant_forge.paper_trading` (see `docs/paper_trading.md`). It is a **client of the library**: it reads run
directories written by the command line, the frozen reference tables and the model manifests, and calls
`quant_forge.paper_trading.validation` / `reports`. Nothing is fitted, tuned or selected here.

| section | question |
|---|---|
| 1 | which runs and configurations are examined (fingerprints) |
| 2 | source mapping: behaviour → library → research source → artifact → verification |
| 3 | family A: does the chronological engine reproduce the research replay event by event and euro by euro? |
| 4 | family A: what do the paper policies (affordability, book execution, instrument rules) change? |
| 5 | family B: the long/flat adaptation - strategy paths, model set, source / target outcomes, results |
| 6 | research reference R: does the engine reproduce the shared-capital study? |
| 7 | comparisons on common windows and how much evidence they are |
| 8 | live path: what was observed on public data |
| 9 | readiness matrix |

Run directories (each command takes about one minute for A, ten for B, thirty for R):

```bash
python -m quant_forge.paper_trading replay --config a_research --state-dir runs/a_research --check-reference
python -m quant_forge.paper_trading replay --config a_research --fee-bps 35 --state-dir runs/a_research_fee35 --check-reference
python -m quant_forge.paper_trading replay --config a_paper_replay --state-dir runs/a_paper_replay
python -m quant_forge.paper_trading replay --config b_research --state-dir runs/b_research
python -m quant_forge.paper_trading replay --config b_paper_replay --state-dir runs/b_paper_replay
python -m quant_forge.paper_trading replay --config r_research --pit none --state-dir runs/r_research --check-reference
python -m quant_forge.paper_trading replay --config r_research_causal --pit none --state-dir runs/r_research_causal
python -m quant_forge.paper_trading smoke --config b_paper --out runs/smoke_b
```
""")

code(r"""
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Markdown, display


def find_project_root():
    for path in [Path.cwd(), *Path.cwd().parents]:
        if (path / "quant_forge/paper_trading").exists():
            return path
    raise FileNotFoundError("QuantForge project root not found")


ROOT = find_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import quant_forge
from quant_forge import data as qd
from quant_forge import paper_trading as pt
from quant_forge.paper_trading import prepare as P, recipes as R, reports as RP, runtime as RT, validation as V

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
pd.set_option("display.max_colwidth", 140)
RUNS = ROOT / "runs"
T0 = time.time()
print("quant_forge", quant_forge.__version__, "| pandas", pd.__version__, "| schema", pt.SCHEMA_VERSION)
""")

md("## 1. Runs and configurations")

code(r"""
NAMES = ["a_research", "a_research_fee35", "a_paper_replay", "b_research", "b_paper_replay", "r_research", "r_research_causal"]
RUN, rows = {}, []
for n in NAMES:
    d = RUNS / n
    if pt.checkpoint_dir(d) is None:              # the committed generation (the directory itself for older runs)
        rows.append({"run": n, "present": False})
        continue
    RUN[n] = V.load_run(d)
    c = RUN[n]["config"]
    named = pt.load_named(n) if n in pt.list_configs() else None
    rows.append({"run": n, "present": True, "family": c.family, "mode": c.mode, "fingerprint": c.fingerprint(),
                 "equals the named configuration": (named.fingerprint() == c.fingerprint()) if named is not None else "derived (--fee-bps 35)",
                 "inception": c.inception.date(), "data end": c.data_end.date() if c.data_end is not None else None,
                 "portfolios": ", ".join(p.key for p in c.portfolios), "journal records": len(RUN[n]["records"]),
                 "opportunities": len(RUN[n]["tables"]["events"])})
RUNS_TAB = pd.DataFrame(rows).set_index("run")
display(RUNS_TAB)
missing = [n for n in NAMES if n not in RUN]
print("missing runs:", missing or "none")
problems = {n: pt.validate(pt.load_named(n), check_artifacts=True) for n in pt.list_configs()}
print("named configurations valid (schema, rules, model files, sha256, sleeve compatibility):",
      {n: (not p) for n, p in problems.items()})
for n in ("a_paper", "b_paper", "r_research"):
    print(f"\n{n}: " + " | ".join(pt.load_named(n).labels))
""")

md(r"""
## 2. Source mapping

Where each implemented behaviour lives in the library, which research artifact defines it, which configuration or file
carries it and what verifies it. Discrepancies between notebooks were resolved by executable definitions: the
economic-value notebooks are one experiment (the `quant_forge` one is the reproduction through the library); the
capital-constrained **+0.07** of that study was superseded by the shared-portfolio **+0.17** of
`meta_labeling_portfolio_validation.ipynb`, which is the reference used here; the cross-asset notebook's run uses 20
assets although its narrative still describes five (only its SEEN-only training rule is used).
""")

code(r"""
TRACE = pd.DataFrame([
 ("Donchian 4h (OKX X-USDT signals) + RSI 1d (OKX X-EUR 1Dutc) on EUR books", "strategies; paper_trading.signals.StrategyRunner (exec_bars)",
  "binance_okx_strategy_transfer.ipynb; primary_strategy_evaluation.ipynb", "configs/a_*.json <- okx_eur/historical_reproduction.json", "section 3; test_research_mode"),
 ("U / D / DxP sizes, training normalisation, cap 10", "sizing.rule_sizes; engine._opportunity", "binance_okx_meta_label_transfer.ipynb s.11",
  "portfolio.rule; vintage constants", "section 3 (requested units)"),
 ("model B: frequency-study LR, quarterly, no local recalibration", "paper_trading.models; metalabeling.fit_window(keep_models)",
  "binance_okx_meta_label_transfer.ipynb s.8; bar_type_frequency_meta_labeling.ipynb (spec)", "okx_eur/models/okx_frozen_models.joblib", "section 3 (probabilities)"),
 ("K = 14, fixed unit, pro-rata simultaneous entries, daily MTM at EUR 1Dutc closes", "portfolio.allocate; engine", "meta-label transfer study s.15",
  "a_research portfolios", "section 3 (positions, days)"),
 ("cash can go negative in the research replay; paper mode forbids it", "portfolio (cash: unconstrained / available)", "paper_trading_replay_validation.ipynb (finding)",
  "a_research vs a_paper_replay", "section 4; test_research_budget_can_drive_cash_negative"),
 ("four 4h strategies, SuperTrend long/flat, virtual strategy state", "strategies (spot_long_flat); StrategyRunner (signal_bars, cooldown anchor)",
  "meta_labeling_economic_value_quant_forge.ipynb; primary_strategy_evaluation.ipynb (spot view)", "configs/b_*.json", "section 5.2; test_triggers"),
 ("168 candidate features on the 40-asset Binance panel incl. point-in-time track record", "features.bar_features, add_ffd_features; metalabeling.build_trade_panel(strategy_params, statuses); features.track_record_features(closed=); paper_trading.features (binance_panel_v1); ledger",
  "economic-value study s.3-5", "data.panels.binance_usdt; manifest feature_columns", "test_binance_panel (live = batch); section 5.4"),
 ("META: clustered-MDA selection, LR/RF/HGB x FULL/SEL + LR-PCA, Platt, break-even sizing", "metalabeling.fit_window (unchanged); paper_trading.recipes, prepare",
  "economic-value study s.6-9", "models/meta_selection_v1_*.joblib + manifest", "section 5.1 (cache reproduction); test_no_lookahead"),
 ("SEEN-only fitting; SEEN / NEW portfolio groups", "MetaLabelingConfig(train_assets=SEEN); portfolio.assets", "economic-value study; cross_asset_transfer_meta_labeling.ipynb (20 assets in its run)",
  "configs/r_research.json", "section 6"),
 ("shared portfolio: K = 40, unit = value / 40, gross <= 100 %, 5 bps, value at 00:00", "portfolio.allocate (compounding, gross_mtm); engine.settle",
  "meta_labeling_portfolio_validation.ipynb s.4 (+0.17, not the earlier +0.07)", "configs/r_research.json; reference/r_research", "section 6"),
 ("execution on OKX EUR books: fee + hour-matched book cost (research) / bid-ask fills (paper)", "execution, replay, CostModel", "transfer studies (10k cost by hour)",
  "cost.hourly_bps; execution.*", "sections 3-4; test_paper_spot"),
 ("stops / targets: signal-price trigger, execution-price fill; causal live monitor", "engine.on_tick; signals._bracket; engine._replay_exit_fill", "SuperTrend spec (strategies); cross_venue_run convention for exec_bars",
  "execution.intrabar_exit_fill", "test_triggers"),
 ("journal, input log, checkpoint generations, recovery, run lock", "engine.Journal; service.InputLog, recover, serve; storage.CheckpointStore, RunLock", "-", "runs/<name>/", "test_service_recovery, test_checkpoint_recovery, test_run_lock, test_service_faults"),
], columns=["behaviour", "library implementation", "research source", "configuration / artifact", "verification"])
display(TRACE.style.set_properties(**{"text-align": "left", "white-space": "pre-wrap"}))
""")

md(r"""
## 3. Family A: research parity

`a_research` is the configuration of `binance_okx_meta_label_transfer.ipynb` §15 (Donchian + RSI, shared budget
14 × EUR 10,000, next-candle-open fills, fee 10 bps + hour-matched book cost). The reference tables in
`paper_trading/okx_eur/reference` were produced by the study's own code (`build_paper_trading_reference.py`), not by
the engine. Tolerances were fixed with the first engine version: identical times, sides, reasons and vintages;
prices and quantities 1e-12 relative; probabilities and units 1e-12; money EUR 1e-6.
""")

code(r"""
names = {"A-U": "U", "A-D": "D", "A-M": "DxP"}
A_REC = {}
for run, scen in (("a_research", "primary"), ("a_research_fee35", "stress")):
    if run not in RUN:
        continue
    ref = V.load_reference(scen)
    rec = V.reconcile_reference(RUN[run]["tables"], ref, policy_names=names)
    A_REC[scen] = rec
    s = rec["summary"]
    print(f"{run} vs reference ({scen}, fee {ref['meta']['scenarios'][scen]['fee_bps']:g} bps): {len(s)} checks over "
          f"{int(s.loc[s['check'].eq('row present on both sides'), 'compared'].sum()):,} rows, "
          f"{int(s['mismatches'].sum())} mismatches; first divergence: {rec['first_divergence'] if not rec['ok'] else 'none'}")
display(A_REC["primary"]["summary"][["table", "check", "kind", "tolerance", "compared", "mismatches", "max difference"]])
""")

code(r"""
rows = []
saved = {"primary": {"U": 1.114138, "D": 1.257820, "DxP": 1.246546}, "stress": {"U": 0.915608, "D": 1.048922, "DxP": 1.020431}}
for run, scen in (("a_research", "primary"), ("a_research_fee35", "stress")):
    if run not in RUN:
        continue
    meta = V.load_reference(scen)["meta"]["scenarios"][scen]
    sh = V.daily_sharpe(RUN[run]["tables"]["daily"])
    ev = RUN[run]["tables"]["events"]
    for k, r in names.items():
        rows.append({"scenario": f"{scen} ({meta['fee_bps']:g} bps)", "portfolio": k, "Sharpe (engine)": sh[k],
                     "Sharpe (frozen reference)": meta["sharpe"][r], "abs diff": abs(sh[k] - meta["sharpe"][r]),
                     "saved study figure": saved[scen][r], "events": len(ev),
                     "Donchian / RSI": f"{(ev['sleeve'] == 'DONCHIAN').sum()} / {(ev['sleeve'] == 'RSI').sum()}",
                     "min cash EUR (engine)": RUN[run]["tables"]["daily"].query("policy == @k")["cash"].min(),
                     "min cash EUR (reference)": meta["min_cash_eur"][r]})
A_SHARPE = pd.DataFrame(rows).set_index(["scenario", "portfolio"])
display(A_SHARPE.style.format({"Sharpe (engine)": "{:.6f}", "Sharpe (frozen reference)": "{:.6f}", "abs diff": "{:.1e}",
                               "saved study figure": "{:.6f}", "min cash EUR (engine)": "{:,.2f}", "min cash EUR (reference)": "{:,.2f}"}))
print("The 35 bps scenario is a full causal re-run with the other fee. In research mode the budget is on entry notional, "
      "so the decisions and allocations are the same and the re-run equals the study's re-pricing of fixed decisions; "
      "under paper_spot (cash-constrained) another fee changes cash and can change later allocations.")
""")

code(r"""
# the strategies' own trades: bar-by-bar engine (anchored re-simulation on point-in-time rows) vs one batch run
cfg_a = RUN["a_research"]["config"]
hist_a = pt.load_market_history(cfg_a)
PAR_A = V.strategy_parity((cfg_a, RUN["a_research"]["ledger"]), hist_a, traded_only=True)
display(PAR_A)
""")

md(r"""
## 4. Family A: what the paper policies change

The research replay limits entry **notional** to the budget K; it does not check cash, and after losses an entry can
need more euros than the account holds. `paper_spot` forbids that. The reference is not rewritten and no tolerance is
loosened: the difference is measured. First the two end points on the same opportunities and models, then a ladder
that changes one policy at a time (each step is a full causal replay):

1. **+ affordability** — entries need unreserved cash and are sized after the barrier's exits have filled;
2. **+ book execution** — fills on synthetic bid / ask books (candle open ± the hour-matched 10k cost, unlimited
   depth) instead of the open with a modelled cost; taker fee charged in the received currency; 5 % reservation on
   market buys;
3. **+ instrument rules** — lot, minimum size, maximum market amount, minimum order (= `a_paper_replay`).
""")

code(r"""
CMP_A = V.compare_runs(RUN["a_research"]["tables"], RUN["a_paper_replay"]["tables"], names=("research", "paper"))
display(CMP_A["portfolios"].T.style.format(precision=4, thousands=","))
ev = CMP_A["events"]
print(f"(event, portfolio) pairs whose allocation differs: {len(ev)}; first ones:")
display(ev.head(12))
tp = RUN["a_paper_replay"]["tables"]
print("paper run, reason of every opportunity:", tp["positions"].groupby("policy")["reason"].value_counts().unstack(fill_value=0).to_dict("index"))
print("paper run, journal warnings:", tp["warnings"]["type"].value_counts().to_dict() if len(tp["warnings"]) else {})
""")

code(r"""
import dataclasses

base = pt.load_named("a_research")
paper = pt.load_named("a_paper_replay")
s1 = base.replace(name="a_ladder_affordability",
                  portfolios=tuple(dataclasses.replace(p, cash="available") for p in base.portfolios),
                  execution=dataclasses.replace(base.execution, allocation="after_exits"))
s2 = s1.replace(name="a_ladder_book_execution", cost=paper.cost,
                execution=dataclasses.replace(paper.execution, enforce_instrument_rules=False, instruments={},
                                              min_order_quote=0.0))
s3 = paper
LADDER_A = V.ladder(base, {"1 + affordability": s1, "2 + book execution": s2, "3 + instrument rules (a_paper_replay)": s3})
display(LADDER_A.style.format({"entry notional": "{:,.0f}", "net PnL": "{:,.0f}", "Sharpe": "{:.4f}", "min cash": "{:,.0f}",
                               "fees + book + slippage": "{:,.0f}", "Δ Sharpe vs previous step": "{:+.4f}",
                               "Δ net PnL vs previous step": "{:+,.0f}"}, na_rep=""))
""")

md(r"""
## 5. Family B: the four-strategy 4h experiment adapted to spot

**Adaptation, not reproduction.** Signals, features and training labels are Binance `X-USDT` (the *source*); fills,
costs and PnL are OKX `X-EUR` (the *target*). The feature panel is the whole 40-asset Binance panel, and the track
record covers the virtual trades of all 40 assets. SuperTrend is long/flat: its strategy path, labels and all four
models were regenerated. K = 14 with a fixed unit is the explicitly proposed convention for seven assets; it is not an
existing validated OKX result.

### 5.1 Model sets
""")

code(r"""
rows = []
REG = {}
for variant, f in P.META_FILES.items():
    reg = pt.ModelRegistry.load(P.MODELS_DIR / f)
    REG[variant] = reg
    m = reg.manifest
    rows.append({"model set": m["set_id"], "file": f, "sha256": m["sha256"][:16], "vintages": len(reg.vintages()),
                 "track record": m["training"]["track_record"], "closed trades in the panel": m["training"]["closed_trades"],
                 "label convention": m["training"]["label"], "pooled FFD order": m["training"]["pooled_ffd_order"],
                 "refit": f"every {m['refit']['months']} months from {m['refit']['anchor']}",
                 "research walk-forward cache reproduced": (m.get("research_cache") or {}).get("same training sizes, META and predicted rows", "n/a (new panel)"),
                 "max |p - p_cache|": (lambda v: "n/a" if v is None else f"{v:.1e}")((m.get("research_cache") or {}).get("max |p - p_cache|"))})
display(pd.DataFrame(rows).set_index("model set").T)
lf = REG["spot_long_flat"].summary()
display(lf[lf["valid_from"] >= pd.Timestamp("2024-03-01", tz="UTC")][["vintage", "combo", "training trades", "inputs", "training win rate", "p_be", "vol median", "refit_due"]])
print("META choice counts, spot long/flat:", lf["combo"].value_counts().to_dict(), "| directional:", REG["directional"].summary()["combo"].value_counts().to_dict())
""")

md(r"""
**Two forms of the track record.** The study's panel holds closed trades only and orders simultaneous exits with an
unstable sort; neither can be known at a decision (a trade that an outage later censors, or that is still open at the
data end, is in nobody's "closed" list yet; the order of exits sharing a timestamp depends on rows that do not exist
yet). The point-in-time form counts every trade as it stood at the decision and orders simultaneous exits by a stable
key. On 4h bars most exits share their timestamp with others, so the "last 30 / 100 closed trades" windows differ in
many rows. The `directional` set keeps the study's form (it has to reproduce the study); the `spot_long_flat` set is
trained on the point-in-time form, the one the live engine computes.
""")

code(r"""
pan_d = P.load_meta_panel(R.meta_recipe("directional"), verbose=False)
pan_l = P.load_meta_panel(R.meta_recipe("spot_long_flat"), verbose=False)
TRD = pd.DataFrame({"directional panel": P.track_record_difference(pan_d), "spot long/flat panel": P.track_record_difference(pan_l)})
TRD.loc["columns that differ"] = TRD.loc["columns that differ"].map(lambda c: ", ".join(c))
display(TRD)
print("trade status in the event panels:", {"directional": pan_d.events["trade_status"].value_counts().to_dict(),
                                            "spot long/flat": pan_l.events["trade_status"].value_counts().to_dict()})
""")

md(r"""
### 5.2 Spot conversion of SuperTrend: a regenerated path, not a filtered ledger

Removing the short rows from the long/short ledger would keep the longs of the directional strategy. The long/flat
strategy has other longs: a short entry starts a cooldown the long/flat strategy never has, and a short signal closes a
long instead of reversing it.
""")

code(r"""
d = pan_d.closed[pan_d.closed["strategy"] == "SUPERTREND"]
l = pan_l.events[(pan_l.events["strategy"] == "SUPERTREND") & (pan_l.events["trade_status"] == "closed")]
key = ["asset", "decision_time"]
dl, ll = d[d["side"] == 1], l
both = dl.merge(ll, on=key, suffixes=("_dir", "_lf"))
rows = []
for scope, f in (("40 assets, full history", lambda x: x), ("7 traded assets, from 2024-03-20",
                 lambda x: x[x["asset"].isin(pt.load_named("b_research").assets) & (x["decision_time"] >= pd.Timestamp("2024-03-20", tz="UTC"))])):
    a, b, c = f(d), f(ll), f(both)
    rows.append({"scope": scope, "directional trades": len(a), "of which long": int((a["side"] == 1).sum()),
                 "long/flat trades": len(b), "long/flat entries not among the directional longs": len(b) - len(c),
                 "directional longs not in long/flat": int((a["side"] == 1).sum()) - len(c),
                 "common entries with a different exit": int((c["exit_time_dir"] != c["exit_time_lf"]).sum()),
                 "win rate directional (all) %": 100 * a["y"].mean(), "win rate long/flat %": 100 * b["y"].mean(),
                 "mean net return directional bps": 1e4 * a["trade_return"].mean(), "mean net return long/flat bps": 1e4 * b["trade_return"].mean()})
display(pd.DataFrame(rows).set_index("scope").T.style.format(precision=2))
cfg_b = RUN["b_research"]["config"]
hist_b = pt.load_market_history(cfg_b)
PAR_B = V.strategy_parity((cfg_b, RUN["b_research"]["ledger"]), hist_b)
print("Engine's virtual trades (40 assets x 4 strategies, built bar by bar) vs the batch strategy runs:")
display(PAR_B)
""")

md("### 5.3 Results on history (research conventions of family A, then paper policies)")

code(r"""
for n in ("b_research", "b_paper_replay"):
    r = RUN[n]
    perf = RP.performance_table(r["tables"], r["config"])
    print(f"\n{n} ({r['config'].mode}): " + r["config"].labels[0][:160])
    display(perf[["days", "starting balance", "final equity", "net PnL", "return %", "Sharpe (daily)", "max drawdown % of peak equity",
                  "max drawdown / budget", "min cash", "days cash < 0", "mean exposure (gross / equity)", "turnover (x mean equity / yr)",
                  "fees", "modelled book cost", "slippage in fill prices", "execution cost bps of traded value"]].T.style.format(precision=3, thousands=","))
    display(RP.opportunity_table(r["tables"], r["config"]).T)
display(RP.model_coverage(RUN["b_research"]["tables"], RUN["b_research"]["config"]))
CMP_B = V.compare_runs(RUN["b_research"]["tables"], RUN["b_paper_replay"]["tables"], names=("research", "paper"))
display(CMP_B["portfolios"].T.style.format(precision=4, thousands=","))
""")

md(r"""
The same ladder as in section 4, for family B (each step a full causal replay; cached after the first run): what
affordability, book execution and instrument rules change when 28 strategy slots share K = 14 units.
""")

code(r"""
bb, bp = pt.load_named("b_research"), pt.load_named("b_paper_replay")
t1 = bb.replace(name="b_ladder_affordability",
                portfolios=tuple(dataclasses.replace(p, cash="available") for p in bb.portfolios),
                execution=dataclasses.replace(bb.execution, allocation="after_exits"))
t2 = t1.replace(name="b_ladder_book_execution", cost=bp.cost,
                execution=dataclasses.replace(bp.execution, enforce_instrument_rules=False, instruments={},
                                              min_order_quote=0.0))
LADDER_B = V.ladder(bb, {"1 + affordability": t1, "2 + book execution": t2, "3 + instrument rules (b_paper_replay)": bp})
display(LADDER_B.style.format({"entry notional": "{:,.0f}", "net PnL": "{:,.0f}", "Sharpe": "{:.4f}", "min cash": "{:,.0f}",
                               "fees + book + slippage": "{:,.0f}", "Δ Sharpe vs previous step": "{:+.4f}",
                               "Δ net PnL vs previous step": "{:+,.0f}"}, na_rep=""))
""")

md(r"""
### 5.4 Source and target outcomes; execution venue and fees

For the opportunities `B-D` traded and closed: the strategy's own return on Binance (the virtual trade; gross, and net
at the 5 bps label convention) next to what the portfolio realised on OKX `X-EUR` under the research conventions
(10 bps + hour-matched book cost, EUR opens). `label agreement` is the share of trades whose Binance label equals the
sign of the realised OKX outcome - the size of the source / target gap the model never saw.
""")

code(r"""
VEN = V.venue_attribution(RUN["b_research"], "B-D")
display(VEN.style.format(precision=3))
VEN_P = V.venue_attribution(RUN["b_paper_replay"], "B-D")
print("the same under the paper policies (bid / ask fills, fee in the received currency):")
display(VEN_P.style.format(precision=3))
# point-in-time track record on real data: the engine's ledger cut at sampled decisions vs the batch event panel
led = RUN["b_research"]["ledger"]
ev = pan_l.events.set_index(["strategy", "asset", "decision_time"])
dec = RUN["b_research"]["tables"]["events"].sample(40, random_state=0)
TOL = 1e-12                                                    # the tolerance of probabilities and units in section 3
bad, bit, n, mx = 0, 0, 0, 0.0
from quant_forge.paper_trading.features import S_COLUMNS, virtual_track_record
for r in dec.itertuples():
    t = r.decision_time
    cut = led[led["decision_time"] <= t].copy()
    later = cut["exit_time"] > t                               # exits after t have not happened yet
    tab = pd.DataFrame({"strategy": cut["label"], "asset": cut["asset"], "decision_time": cut["decision_time"],
                        "entry_time": cut["entry_time"].where(cut["entry_time"] <= t, cut["decision_time"]),
                        "exit_time": cut["exit_time"].where(~later), "trade_return": cut["trade_return"].where(~later),
                        "y": cut["y"].where(~later).fillna(0.0), "closed": (cut["status"].eq("closed") & ~later)})
    tab = tab.sort_values(["decision_time", "strategy", "asset"], kind="stable").reset_index(drop=True)
    if (r.sleeve, r.asset, t) not in ev.index:
        continue
    ref = ev.loc[(r.sleeve, r.asset, t)]
    got = virtual_track_record(tab, r.sleeve, r.asset, t, float(ref["m_n_assets"]))
    n += 1
    for c in S_COLUMNS:
        if np.isnan(got[c]) and np.isnan(ref[c]):
            continue
        dlt = abs(got[c] - ref[c])
        bit += int(got[c] != ref[c]); bad += int(not dlt <= TOL); mx = max(mx, dlt if dlt == dlt else np.inf)
print(f"track record from the ledger as it stood at the decision vs the batch event panel: {n} sampled decisions x {len(S_COLUMNS)} features: "
      f"{bad} differences above {TOL:g}; {bit} values differ in the last bits (largest {mx:.1e})")
lr = RUN["b_research"]["ledger"].set_index(["label", "asset", "decision_time"])["trade_return"]
pr = pan_l.events.set_index(["strategy", "asset", "decision_time"])["trade_return"].reindex(lr.index)
dd = (lr - pr).abs()
print(f"cause: the virtual trades' net returns, engine vs batch panel: {int((dd > 0).sum()):,} of {len(dd):,} differ in the last bits "
      f"(largest {dd.max():.1e}) - pnl / notional evaluated at another position size (the batch run compounds its equity through the "
      "whole history, the engine re-simulates from an anchor); labels y are identical:",
      bool((RUN["b_research"]["ledger"].set_index(["label", "asset", "decision_time"])["y"].fillna(-1)
            == pan_l.events.set_index(["strategy", "asset", "decision_time"])["y"].reindex(lr.index).fillna(-1)).all()))
""")

md(r"""
### 5.5 Live sources against replay sources on real data

The replays above read precomputed point-in-time signal rows and batch feature rows. The live service has neither: it
evaluates signals, model inputs and the track record at each decision from its own bar buffers and virtual ledger.
`validation.live_sources_check` sends one window of real history through the engine twice - once with each kind of
source, from a flat start - and compares every opportunity, position and portfolio-day (tolerance fixed in the
library before the first run: non-numeric columns identical, numeric ones relative 1e-9; `inputs_sha` is the hash of
the input vector, so a last-bit difference in one input changes it without changing anything else). Family A over
six and a half months; family B (160 strategy instances per barrier on the 40-asset panel) over five weeks.
""")

code(r"""
LIVE = {}
for name, (w0, w1) in {"a_paper_replay": ("2026-05-01", "2026-11-19"), "b_paper_replay": ("2026-08-17", "2026-09-21")}.items():
    LIVE[name] = V.live_sources_check(pt.load_named(name), w0, w1)
    i = LIVE[name]["info"]
    print(f"{name}: {i['start'][:10]} .. {i['end'][:10]}, {i['inputs processed (live, replay)'][0]:,} inputs, {i['opportunities']} opportunities {i['by sleeve']}, "
          f"{i['with a probability']} with a probability, {i['entries filled (all portfolios)']} entries filled -> identical within tolerance: {LIVE[name]['ok']}")
    display(LIVE[name]["summary"])
""")

md(r"""
## 6. Research reference R: the shared-capital study through the engine

`r_research` replays the original four-strategy Binance 4h experiment (SuperTrend long and short, SEEN / NEW as
separate portfolios of 400,000 USDT, K = 40, unit = value / 40, gross exposure ≤ 100 % of value, 5 bps per fill)
chronologically through the engine, with the frozen `directional` vintages. The reference was produced by executing
the notebook's own code cells (`build_portfolio_reference.py`). **Research simulation: hypothetical shorts at spot
prices, not executable OKX spot performance.**
""")

code(r"""
if "r_research" in RUN:
    R_REC = V.reconcile_portfolio_reference(RUN["r_research"]["tables"], RUN["r_research"]["config"])
    display(R_REC["sharpe"].style.format({"Sharpe (engine)": "{:.6f}", "Sharpe (reference)": "{:.6f}", "abs diff": "{:.1e}"}))
    s = R_REC["summary"]
    display(s[["table", "check", "kind", "tolerance", "compared", "mismatches", "max difference"]])
    print("reconciled:", R_REC["ok"], "| first divergence:", "none" if R_REC["first_divergence"] is None else dict(R_REC["first_divergence"]))
    sh = R_REC["sharpe"]["Sharpe (engine)"]
    print(f"D×P − D: NEW {sh['R-NEW-M'] - sh['R-NEW-D']:+.3f}, SEEN {sh['R-SEEN-M'] - sh['R-SEEN-D']:+.3f} "
          "(the notebook's +0.171 / +0.288; the earlier capital-constrained +0.07 was a different, superseded measurement)")
    pos = RUN["r_research"]["tables"]["positions"]
    print("opportunities by reason:", pos[pos["reason"] != "NOT_IN_PORTFOLIO"].groupby("policy")["reason"].value_counts().unstack(fill_value=0).to_dict("index"))
    hist_r = pt.load_market_history(RUN["r_research"]["config"])
    PAR_R = V.strategy_parity((RUN["r_research"]["config"], RUN["r_research"]["ledger"]), hist_r)
    print("Engine's virtual trades (40 assets x 4 directional strategies, built bar by bar) vs the batch strategy runs:")
    display(PAR_R)
else:
    print("run r_research is missing")
""")

code(r"""
if "r_research_causal" in RUN and "r_research" in RUN:
    rows = []
    for n in ("r_research", "r_research_causal"):
        perf = RP.performance_table(RUN[n]["tables"], RUN[n]["config"])
        for k in perf.index:
            rows.append({"run": n, "portfolio": k, "Sharpe (daily returns)": perf.loc[k, "Sharpe (daily)"], "final value": perf.loc[k, "final equity"],
                         "entries": int(RUN[n]["tables"]["positions"].query("policy == @k")["entry_time"].notna().sum()),
                         "max drawdown % of peak": perf.loc[k, "max drawdown % of peak equity"]})
    RC = pd.DataFrame(rows).pivot(index="portfolio", columns="run")
    display(RC.style.format(precision=4, thousands=","))
    print("r_research_causal drops the study's closed-trades-only trade list (positions that a Binance outage later censors, "
          "or that are still open at the data end, are traded as they arise) and reads point-in-time inputs throughout: the "
          "directional vintages were fitted on the study's closed-panel track record, which no causal system can compute.")
    dm = {g: RC[("Sharpe (daily returns)", "r_research_causal")][f"R-{g}-M"] - RC[("Sharpe (daily returns)", "r_research_causal")][f"R-{g}-D"] for g in ("NEW", "SEEN")}
    da = {g: RC[("Sharpe (daily returns)", "r_research")][f"R-{g}-M"] - RC[("Sharpe (daily returns)", "r_research")][f"R-{g}-D"] for g in ("NEW", "SEEN")}
    print(f"D×P − D: study trade list and inputs NEW {da['NEW']:+.3f}, SEEN {da['SEEN']:+.3f}; causal NEW {dm['NEW']:+.3f}, SEEN {dm['SEEN']:+.3f}")
""")

md(r"""
### 6.1 Continuation beyond the model set's training data

`r_research_causal` is the configuration that continues: `replay --config r_research_causal --end <date> --update`.
The vintages and every constant stay frozen; the event panel is rebuilt on the longer kline history and the inputs of
all entries the model set's panel already held are verified unchanged before anything is replayed. The cell shows the
mechanics on whatever newer klines the local cache holds, from a flat start three weeks before the model set's data
end: a demonstration that new decisions get inputs, probabilities and sizes - **not a result**.
""")

code(r"""
from quant_forge.paper_trading.config import derive_fresh_start

c0 = pt.load_named("r_research_causal")
kl = qd.load_binance_bars(list(c0.data.panels["binance_usdt"]), end=pd.Timestamp.now(tz="UTC"), interval="4h", update=False)
last = min(f.index.max() for f in kl.values())
if last > c0.data_end:
    cont = derive_fresh_start(c0, "2026-11-01", name="r_research_causal_continuation").replace(data_end=last)
    crun = RT.run_replay(cont, pit="none")
    ev = crun.tables["events"]
    new = ev[ev["decision_time"] >= c0.data_end]
    pos = crun.tables["positions"].merge(ev[["event_id", "decision_time"]], on="event_id")
    pos = pos[(pos["decision_time"] >= c0.data_end) & (pos["reason"] != "NOT_IN_PORTFOLIO")]
    print(f"klines in the local cache end {last}; model set data end {c0.data_end}: {len(new)} opportunities decided after it, "
          f"{int(new['p'].notna().sum())} with a probability, vintages {sorted(new['model_vintage'].dropna().unique())}")
    print("reasons after the data end:", pos.groupby("policy")["reason"].value_counts().unstack(fill_value=0).to_dict("index"))
    display(new[["sleeve", "asset", "side", "decision_time", "model_vintage", "p", "p_be", "block"]].head(10))
else:
    print("the local Binance klines end with the model set's data: nothing to continue yet "
          "(python -m quant_forge.paper_trading replay --config r_research_causal --end <date> --update --pit none --state-dir <dir>)")
""")

md(r"""
## 7. Comparisons on common windows

Paired differences inside one run (same opportunities, same days): `A-M − A-D`, `A-D − A-U`, `B-M − B-D`, with a
paired monthly block bootstrap of the daily series. **Families A and B are not differenced**: they differ in
strategies, timeframes, signal venue and model, so a side-by-side is not a controlled timeframe experiment. These
histories were already used by the research that selected the strategies and models; none of this is fresh evidence.
""")

code(r"""
rows = []
for n in ("a_research", "a_paper_replay", "b_research", "b_paper_replay", "r_research"):
    if n not in RUN:
        continue
    c = RP.comparison_table(RUN[n]["tables"], RUN[n]["config"], n_boot=2000)
    rows.append(c.assign(run=n).reset_index())
CMP = pd.concat(rows).set_index(["run", "comparison"])
display(CMP[["common days", "months", "opportunities", "Sharpe a", "Sharpe b", "Δ Sharpe", "CI low", "CI high", "P(Δ > 0)", "reading"]]
        .style.format({"Sharpe a": "{:.3f}", "Sharpe b": "{:.3f}", "Δ Sharpe": "{:+.3f}", "CI low": "{:+.2f}", "CI high": "{:+.2f}", "P(Δ > 0)": "{:.2f}"}))
""")

md("## 8. Live path: what was observed on public data")

code(r"""
for d in sorted(RUNS.glob("smoke_*")):
    f = d / "smoke_result.json"
    if not f.exists():
        continue
    s = json.loads(f.read_text())
    print(f"{d.name}: config {s['config']}, ok {s['ok']}, failures {s['failures']}, {s['recorded_events']} observations recorded, "
          f"round trip {s['round_trip_ok']}, started {s['started_utc'][:19]} UTC")
    print("  exchange clocks:", {k: (v['local_minus_server_s'], f"{v['round_trip_ms']} ms") for k, v in s["clock"].items()})
    display(pd.DataFrame(s["books"]).drop(columns=["configured rules"]).set_index("instrument"))
    print("  instrument rules different from the configuration:", s["instrument_rules"]["different_from_configuration"] or "none")
LIVE_RUNS = {}
for d in sorted(RUNS.glob("*_live*")):
    if not (d / "status.json").exists():
        continue
    st = json.loads((d / "status.json").read_text())
    recs = pt.Journal.read(d / "journal.jsonl")
    kinds = pd.Series([r["type"] for r in recs]).value_counts()
    inputs = pd.Series([json.loads(l).get("k") for l in (d / "inputs.jsonl").read_text().splitlines() if l.strip()]).value_counts()
    barriers = int(inputs.get("barrier", 0))
    LIVE_RUNS[d.name] = barriers
    print(f"\n{d.name} ({st['fingerprint']}): engine clock {st['clock']}, last complete barrier {st['last_barrier']}, "
          f"missing streams {len(st['missing_streams'])}, accounting failures {len(st['accounting_failures'])}, halted: {st['halted'] or 'no'}")
    print("  inputs logged:", inputs.to_dict())
    print("  journal:", {k: int(v) for k, v in kinds.items()})
    print("  service starts / stops:", int(kinds.get("service_start", 0)), "/", int(kinds.get("service_stop", 0)),
          "| feed errors:", int(kinds.get("feed_error", 0)), "| opportunities:", int(kinds.get("decision_entry", 0)),
          "| fills:", int(kinds.get("fill", 0)))
    print("  models:", {k: f"{m['vintage']} (refit due {str(m['refit_due'])[:10]})" for k, m in (st.get("models") or {}).items()})
    print("  balances:", {k: round(p["equity"], 2) for k, p in st["portfolios"].items()})
""")

md(r"""
## 9. Readiness matrix

`implemented` = code exists in the library; `tested` = deterministic tests on synthetic data (`pytest tests/paper_trading`);
`historically reconciled` = replayed on real history against an independent reference; `live-observed` = seen working on
live public data in this validation.
""")

code(r"""
a_ok = bool(A_REC.get("primary", {}).get("ok")) and bool(A_REC.get("stress", {}).get("ok"))
r_ok = (bool(globals().get("R_REC", {}).get("ok")) and PAR_R[["mismatching trades", "missing in engine", "extra in engine"]].to_numpy().sum() == 0) if "r_research" in RUN else False
b_par = bool((PAR_B[["mismatching trades", "missing in engine", "extra in engine"]].to_numpy().sum() == 0))
live_a, live_b = LIVE["a_paper_replay"], LIVE["b_paper_replay"]
smoke_ok = any(json.loads((d / "smoke_result.json").read_text())["ok"] for d in RUNS.glob("smoke_*") if (d / "smoke_result.json").exists())
Y, N, P_ = "yes", "no", "partly"
READY = pd.DataFrame([
 ("family A research reproduction (U, D, D×P)", Y, Y, Y if a_ok else "NOT RECONCILED", "n/a (replay)", "sections 3; 306 events, both fee scenarios"),
 ("family A paper_spot policies", Y, Y, P_, N, "re-run on synthetic books (section 4); no real historical books exist"),
 ("family B strategies and virtual state (long/flat SuperTrend)", Y, Y, Y if b_par else "MISMATCH", N, "engine ledger = batch runs on 40 assets (section 5.2)"),
 ("family B META model set (spot long/flat)", Y, Y, P_, N, "recipe reproduces the directional study's cache; the long/flat set is new (no reference to reconcile with)"),
 ("live sources (signals, inputs, track record) = replay sources", Y, Y,
  f"A: {'yes' if live_a['ok'] else 'DIFFERENT'} ({live_a['info']['opportunities']} opportunities); B: {'yes' if live_b['ok'] else 'DIFFERENT'} ({live_b['info']['opportunities']} opportunities)", N,
  "exact on a synthetic panel (test_binance_panel); real history through both kinds of source (5.5); not yet on data the service collected itself"),
 ("family B portfolio results on OKX EUR", Y, Y, N, N, "adaptation: no earlier result exists; research-convention and paper-policy replays only"),
 ("research reference R (D, D×P; SEEN, NEW)", Y, Y, Y if r_ok else ("NOT RECONCILED" if "r_research" in RUN else "run missing"), "n/a (replay)", "section 6"),
 ("affordability, reservations, precision, partial fills, expiry", Y, Y, "n/a", N, "hand-derived fixtures (test_paper_spot)"),
 ("stops / targets: causal live trigger, replay conventions", Y, Y, P_, N, "strategy parity incl. stops on real data; the live monitor (range observations from 1-minute candles) on synthetic ticks, its feeds verified against the public endpoints; a last-price poll would have missed 10.9 % of the 53 historical stop / target exits until their bar closed (docs/paper_trading.md)"),
 ("journal, input log, checkpoint generations, crash recovery", Y, Y, "n/a", N, "test_service_recovery (crash at arbitrary inputs, every cut point); test_checkpoint_recovery (real processes killed before every file-system operation of a checkpoint; failed inputs)"),
 ("one owner per run directory (lock before recovery)", Y, Y, "n/a", N, "test_run_lock (real processes through the run command: refused second start, simultaneous starts, killed owner)"),
 ("order timeline (signal, inputs, funding, sizing, eligibility; no cached book)", Y, Y, "n/a", N, "test_execution_timeline (service on scripted books); replays unchanged record for record"),
 ("public OKX / Binance data adapters", Y, Y, "n/a", Y if smoke_ok else N, "smoke test on real endpoints (section 8)"),
 ("live service loop (init / run / stop / resume / status / report)", Y, Y, "n/a", Y if LIVE_RUNS else N,
  "fake feeds in tests; bounded runs on public endpoints (section 8): " + (", ".join(f"{k}: {v} barriers" for k, v in LIVE_RUNS.items()) or "none") + " - hours, not weeks; no paper order has been filled live yet"),
 ("OKX demo adapter", Y, P_, "n/a", N, "switches, headers and signature tested; never exercised against the exchange (no credentials)"),
 ("account-specific fees and tradable instruments", Y, N, "n/a", N, "needs credentials; public instrument rules verified, fee tier is a configured assumption"),
 ("model refit at the next cut-off (A: 2027-01-01, B / R: 2027-03-01)", P_, P_, "n/a", N, "B / R: prepare-models; A: research scripts (build_paper_trading_artifacts.py) - not a CLI command"),
], columns=["capability", "implemented", "tested", "historically reconciled", "live-observed", "evidence / limit"]).set_index("capability")
display(READY.style.set_properties(**{"text-align": "left", "white-space": "pre-wrap"}))
print(f"notebook runtime {(time.time() - T0) / 60:.1f} min")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                 "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("notebook ->", OUT, f"({len(cells)} cells)")
