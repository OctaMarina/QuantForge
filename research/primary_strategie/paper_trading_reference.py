"""Full-precision research reference for paper_trading_replay_validation.ipynb.

Rebuilds, with the meta-label transfer study's own code (meta_transfer.py, its frozen config and its caches), exactly
what binance_okx_meta_label_transfer.ipynb computed for the two main configurations: the OKX events of Donchian 4h
(signals OKX X-USDT) and RSI 1d (signals OKX X-EUR) on the EUR books, the Binance training trades, the walk-forward
predictions (read from the study's walk-forward cache: nothing is refitted here), the local calibration, the requested
and budget-allocated sizes of U / D / D x P(B) and the daily mark-to-market PnL of the shared Donchian + RSI portfolio.
The cells it mirrors are named in each step.  Nothing downloads data.

    import paper_trading_reference as R
    REF = R.build()           # dict of frames and arrays (full float64 precision)
    R.check_against_artifacts(REF)   # == okx_meta_label_oos_predictions.csv (6 significant digits) and the decision JSON
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import quant_forge
from quant_forge import data as qd
from quant_forge import evaluation as qe
from quant_forge import metalabeling as ml
from quant_forge.utils import DiskCache, frame_fingerprint
from quant_forge.validation import calendar_windows

import meta_transfer as T
import meta_transfer_config as M
import transfer_extended as X

MAIN = ("DONCHIAN", "RSI")
DAY = pd.Timedelta(days=1)
OHLCV = ["open", "high", "low", "close", "volume", "quote_volume"]


def build(verbose: bool = True) -> dict:
    R: dict = {}
    # §2 universe -------------------------------------------------------------------------------------------------
    ART = T.transfer_artifact()
    XD = X.run_all(list(dict.fromkeys(c.strategy for c in M.CONFIGS)), verbose=False)
    UNIV = T.evaluation_universe(XD)
    ELIG = ART["transfer_study_all_strategies"]["strategies"][M.CONFIGS[0].strategy]["eligible"]
    EVAL = [a for a in qd.ALL_ASSETS if a in set(UNIV.loc[UNIV["in_matched_comparison"], "asset"])]
    assert len(ELIG) == 8 and len(EVAL) == 7
    WINDOWS = calendar_windows(M.WF_START, end=M.DATA_END, months=M.WF_MONTHS)
    # §4 data and features (feature cache of the study) ----------------------------------------------------------
    BB = {iv: T.binance_bars(iv, qd.ALL_ASSETS) for iv in ("4h", "1d")}
    OKX_USDT = {b: T.okx_bars("USDT", b, qd.ALL_ASSETS) for b in ("4H", "1Dutc")}
    OKX_EUR = {b: T.okx_bars("EUR", b, ELIG) for b in ("4H", "1Dutc")}
    FCACHE = DiskCache(M.CACHE_DIR / "features", key={"end": str(M.DATA_END), "qf": quant_forge.__version__,
                                                      "panel_from": str(M.PANEL_FROM), "version": "feat-v1"})

    def _binance_feats(bars):
        from quant_forge import features as qf
        f = qf.elapsed_bar_features(bars, n_jobs=M.N_JOBS)
        return {a: x.astype({c: np.float32 for c in x.columns if c != "raw_close"}) for a, x in f.items()}

    def _okx_feats(usdt, eur):
        f = T.okx_features(usdt, eur)
        return {q: {a: x.astype({c: np.float32 for c in x.columns if c != "raw_close"}) for a, x in d.items()}
                for q, d in f.items()}

    for iv in BB:
        name = f"binance_{iv}_{frame_fingerprint(BB[iv], columns=OHLCV)}"
        assert name in FCACHE, f"study feature cache missing {name}"
    BF = {iv: FCACHE.get_or_compute(f"binance_{iv}_{frame_fingerprint(BB[iv], columns=OHLCV)}", _binance_feats, BB[iv])
          for iv in BB}
    OF = {}
    for b in OKX_USDT:
        name = (f"okx_{b}_{frame_fingerprint(OKX_USDT[b], columns=OHLCV)}_"
                f"{frame_fingerprint(OKX_EUR[b], columns=OHLCV)}")
        assert name in FCACHE, f"study feature cache missing {name}"
        OF[b] = FCACHE.get_or_compute(name, _okx_feats, OKX_USDT[b], OKX_EUR[b])
    CANDS = {}
    for m, (s, iv) in M.MODELS.items():
        CANDS[m], _ = T.candidate_columns(BF[iv]["BTC"], s)
    # §5 events ---------------------------------------------------------------------------------------------------
    COST_BIN = T.binance_book_costs()
    HOURLY, INSTMED, _ = T.okx_book_costs(ELIG)
    BEV = {}
    for m in MAIN:
        s, iv = M.MODELS[m]
        parts = [T.build_events(s, BB[iv][a], BB[iv][a], BF[iv][a], asset=a, cross_venue=False,
                                book_cost=lambda t, a=a: np.full(len(t), COST_BIN.get(a, M.BINANCE_FALLBACK_SLIP_BPS)))
                 for a in M.TRAIN_ASSETS]
        ev = T.add_costs(pd.concat(parts, ignore_index=True), {"binance": M.BINANCE_FEE_BPS})
        BEV[m] = ev.assign(venue="Binance", config="BINANCE", model=m, strategy_name=s, model_asset=ev["asset"],
                           signal_instrument=ev["asset"] + "USDT (Binance)",
                           execution_instrument=ev["asset"] + "USDT (Binance)",
                           cost_assumption=f"Binance {M.BINANCE_FEE_BPS:g} bps fee + current-book cost")
    OEV = {}
    for k in MAIN:
        c = M.CFG[k]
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
        OEV[k] = ev.assign(venue="OKX", config=c.key, model=c.model, strategy_name=c.strategy,
                           model_asset=c.key + "|" + ev["asset"], signal_instrument=ev["asset"] + f"-{c.signal_quote}",
                           execution_instrument=ev["asset"] + f"-{c.exec_quote}",
                           cost_assumption="OKX EUR: fee 10 (primary) / 35 (stress) bps + hour-matched 10k book cost")
    # §7 same-bar Binance twins (a column of the table, not a model input) ---------------------------------------
    for k in MAIN:
        c = M.CFG[k]
        tw = BEV[c.model][["asset", "decision_time"]].assign(_twin=True).drop_duplicates(["asset", "decision_time"])
        e = OEV[k].merge(tw, on=["asset", "decision_time"], how="left")
        OEV[k] = e.assign(matched_binance_same_bar=e.pop("_twin").fillna(False).astype(bool))
    # §8 B: walk-forward predictions from the study's cache (asserted to be cache hits) --------------------------
    TAB, RES, PRED = {}, {}, {}
    for m in MAIN:
        b = BEV[m].assign(y=BEV[m]["y_binance"], trade_return=BEV[m]["net_binance"])
        o = pd.concat([OEV[c.key] for c in M.CONFIGS if c.model == m], ignore_index=True)
        o = o.assign(y=o["y_primary"], trade_return=o["net_primary"])
        tab = pd.concat([b, o], ignore_index=True)
        tab["strategy"] = m
        TAB[m] = tab
        need = list(dict.fromkeys(M.MLCFG.required_columns() + ["strategy"] + list(CANDS[m])))
        cache = DiskCache(M.CACHE_DIR / "walk_forward", key={
            "model": m, "config": M.MLCFG.cache_key(), "windows": [str(w) for w in WINDOWS],
            "candidates": list(CANDS[m]), "data": frame_fingerprint(tab[need])})
        missing = [w0 for w0, _ in WINDOWS if ml.window_key(m, w0) not in cache]
        assert not missing, f"{m}: walk-forward cache misses {missing} (the table differs from the study's)"
        RES[m] = T.walk_forward(m, tab, WINDOWS, CANDS[m])
        pr = pd.concat([r.predictions for r in RES[m].values()], ignore_index=True)
        PRED[m] = pr[["row", "p", "p_LR-FULL_raw", "prior", "window"]].join(tab, on="row")
    CONSTS = {m: {k: r.diagnostics["constants"] for k, r in RES[m].items()} for m in RES}
    # §9 C: local calibration -------------------------------------------------------------------------------------
    PC, C_START = {}, {}
    for k in MAIN:
        c = M.CFG[k]
        P = PRED[c.model]
        P = P[(P["config"] == c.key) & P["in_test"].eq(True)].sort_values(["decision_time", "asset"]).reset_index(drop=True)
        P = P.astype({"in_test": bool, "matched_binance_same_bar": bool})
        pc, el, tb = T.local_calibration(P, WINDOWS)
        P["p_C"], P["c_eligible"] = pc.to_numpy(), el.to_numpy()
        P["p_be"] = [CONSTS[c.model][(c.model, w)].p_be for w in P["window"]]
        P["fold"] = [next(i for i, w in enumerate(WINDOWS) if w[0] == x) for x in P["window"]]
        P["label_month"] = P["label_time"].dt.strftime("%Y-%m")
        P["decision_month"] = P["decision_time"].dt.strftime("%Y-%m")
        PC[k] = P
        C_START[k] = P.loc[P["c_eligible"], "window"].min() if P["c_eligible"].any() else None
    # §11 / §15 sizes, budget and daily PnL ----------------------------------------------------------------------
    CAL_START = UNIV.loc[UNIV["in_matched_comparison"], "window_start"].min().normalize()
    CAL = pd.date_range(CAL_START, M.DATA_END - DAY, freq="D")
    CLOSE_EUR = qe.daily_close_panel({a: OKX_EUR["1Dutc"][a] for a in EVAL}, CAL)
    SCEN = list(M.OKX_FEE_SCENARIOS)
    K1 = M.UNITS_PER_ASSET * len(EVAL)

    def requested(P, model):
        sb, sc = T.rule_sizes(P, CONSTS[model], "p"), T.rule_sizes(P, CONSTS[model], "p_C")
        return pd.DataFrame({"U": sb["U"], "D": sb["D"], "DxF_B": sb["DxF"], "DxP_B": sb["DxP"], "DxF_C": sc["DxF"],
                             "DxP_C": sc["DxP"], "DxS": sb["DxS"]})

    REQ = {k: requested(PC[k], M.CFG[k].model) for k in MAIN}
    PCOMB = pd.concat([PC[k].assign(config=k) for k in MAIN], ignore_index=True)
    RCOMB = pd.concat([REQ[k] for k in MAIN], ignore_index=True)
    C_START["DONCHIAN+RSI"] = max(C_START[k] for k in MAIN)
    book, alloc, daily = T.replay(PCOMB, RCOMB, CLOSE_EUR, CAL, K1 * len(MAIN), SCEN)
    R.update(ART=ART, UNIV=UNIV, ELIG=ELIG, EVAL=EVAL, WINDOWS=WINDOWS, OKX_USDT=OKX_USDT, OKX_EUR=OKX_EUR, OF=OF,
             BF=BF, CANDS=CANDS, HOURLY=HOURLY, INSTMED=INSTMED, BEV=BEV, OEV=OEV, TAB=TAB, RES=RES, PRED=PRED,
             CONSTS=CONSTS, PC=PC, C_START=C_START, CAL=CAL, CLOSE_EUR=CLOSE_EUR, K1=K1, REQ=REQ, PCOMB=PCOMB,
             RCOMB=RCOMB, BOOK=book, ALLOC=alloc, DAILY=daily, SCEN=SCEN, MONTHS=qe.month_labels(CAL))
    return R


# ======================================================================================================= checks
def portfolio_stats(R: dict, policy: str, scenario: str = "primary") -> dict:
    return T.portfolio_row(R["DAILY"][(scenario, policy)], R["ALLOC"][policy], R["RCOMB"][policy].to_numpy(),
                           R["PCOMB"], R["K1"] * len(MAIN))


def check_against_artifacts(R: dict) -> pd.DataFrame:
    """The rebuilt reference against the study's saved outputs: the predictions CSV (written with 6 significant
    digits) and the decision JSON (Sharpe values at full precision)."""
    oos = pd.read_csv(M.PREDICTIONS_OUT, parse_dates=["decision_time", "entry_time", "exit_time"])
    rows = []
    for k in MAIN:
        P, req = R["PC"][k], R["REQ"][k]
        o = oos[oos["configuration"] == k].reset_index(drop=True)
        assert len(o) == len(P)
        same_t = all(pd.Series(pd.to_datetime(o[c], utc=True).values).equals(pd.Series(pd.to_datetime(P[c], utc=True).values))
                     for c in ("decision_time", "entry_time", "exit_time"))
        rel = lambda a, b: float(np.nanmax(np.abs(np.asarray(a, float) - np.asarray(b, float)) /     # noqa: E731
                                           np.maximum(np.abs(np.asarray(b, float)), 1e-12)))
        rows.append({"configuration": k, "events": len(P), "timestamps identical": same_t,
                     "max rel diff p_B": rel(o["p_B"], P["p"]), "max rel diff req_D": rel(o["req_D"], req["D"]),
                     "max rel diff req_DxP_B": rel(o["req_DxP_B"], req["DxP_B"]),
                     "max rel diff gross_return": rel(o["gross_return"], P["gross_return"]),
                     "max rel diff net_primary": rel(o["net_primary"], P["net_primary"]),
                     "max abs diff book cost entry (bps)": float(np.max(np.abs(o["book_cost_entry_bps"] - P["book_in_bps"])))})
    dec = {d["configuration"]: d for d in json.loads(M.DECISION_OUT.read_text())["decisions"]}["DONCHIAN+RSI"]
    for pol, name in (("U", "Sharpe U"), ("D", "Sharpe D"), ("DxP_B", "Sharpe D×P (B)")):
        s = T.sharpe(R["DAILY"][("primary", pol)])
        rows.append({"configuration": f"DONCHIAN+RSI {pol}", "Sharpe (rebuilt)": s, "Sharpe (decision JSON)": dec[name],
                     "abs diff": abs(s - dec[name])})
    return pd.DataFrame(rows).set_index("configuration")


def combined_c_vs_b_logloss(R: dict) -> dict:
    """Section 18 correction: the combined portfolio's C-versus-B log-loss comparison on the common eligibility
    window (decisions from the first window where C runs for BOTH strategies), i.e. the events of its economic
    comparison.  Returns the original (as published) and the corrected count and value."""
    L = pd.concat([R["PC"][x][R["PC"][x]["y_primary"].notna()] for x in MAIN])
    c0 = R["C_START"]["DONCHIAN+RSI"]

    def cmp(sub):
        y = sub["y_primary"].to_numpy(float)
        dl = T.log_loss(sub["p_C"], y) - T.log_loss(sub["p"], y)
        m, lo, hi = T.block_mean_ci(dl, sub["label_month"])
        return {"labelled events": int(len(sub)), "Δ log loss C − B": m, "CI low": lo, "CI high": hi}

    orig = cmp(L[L["c_eligible"]])
    corr = cmp(L[(L["decision_time"] >= c0) & L["c_eligible"]])
    econ_events = int((R["PCOMB"]["decision_time"] >= c0).sum())
    return {"common window start": c0, "economic comparison events": econ_events, "original": orig, "corrected": corr}
