"""SUPERSEDED - record of the first engine version (commit 91f3821).

This module targets the API of the first paper-trading engine (family A only).  The engine was generalised afterwards
(configuration schema 2, several experiments, paper_spot policies); the notebook this file belongs to,
paper_trading_replay_validation.ipynb, is kept with its outputs as the record of that version and is not re-run.  Its
checks live on in quant_forge.paper_trading.validation, tests/paper_trading and
paper_trading_system_validation.ipynb (build_paper_trading_system_notebook.py).
"""
"""Study helpers of paper_trading_replay_validation.ipynb (the engine itself lives in quant_forge.paper_trading).

* research reference tables keyed like the engine's (event, event x portfolio, day x portfolio);
* point-in-time audits: signal rows against one full-history evaluation, feature rows recomputed from histories
  truncated at every replayed decision;
* the restart test and the fresh-start dress rehearsal.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from quant_forge import paper_trading as pt
from quant_forge.utils import DiskCache, frame_fingerprint

import meta_transfer_config as M

BAR_TD = {"4H": pd.Timedelta(hours=4), "1Dutc": pd.Timedelta(days=1)}
PT_CACHE = Path("~/.cache/quantforge/paper_trading").expanduser()
POL_REF = {"U": "U", "D": "D", "DxP": "DxP_B"}


# ======================================================================================================= reference
def reference_events(REF: dict, cfg: pt.EngineConfig) -> pd.DataFrame:
    P, Q = REF["PCOMB"], REF["RCOMB"]
    bar = {s.key: s.bar for s in cfg.sleeves}
    out = pd.DataFrame({
        "sleeve": P["config"].to_numpy(), "asset": P["asset"].to_numpy(),
        "decision_time": pd.to_datetime(P["decision_time"], utc=True).to_numpy(),
        "ref_signal_bar_start": (pd.to_datetime(P["decision_time"], utc=True)
                                 - pd.to_timedelta([BAR_TD[bar[c]] for c in P["config"]])).to_numpy(),
        "ref_side": P["side"].astype(int).to_numpy(),
        "ref_entry_time": pd.to_datetime(P["entry_time"], utc=True).to_numpy(),
        "ref_entry_price": P["entry_price"].to_numpy(float),
        "ref_exit_decision_time": pd.to_datetime(P["exit_decision_time"], utc=True).to_numpy(),
        "ref_exit_time": pd.to_datetime(P["exit_time"], utc=True).to_numpy(),
        "ref_exit_price": P["exit_eval_price"].to_numpy(float), "ref_exit_reason": P["exit_reason"].to_numpy(),
        "ref_p": P["p"].to_numpy(float), "ref_p_be": P["p_be"].to_numpy(float),
        "ref_vol": P["v_rvol_30d"].to_numpy(float),
        "ref_model_vintage": [f"{m}@{w:%Y-%m-%d}" for m, w in zip(P["model"], P["window"])],
        "ref_book_in_bps": P["book_in_bps"].to_numpy(float), "ref_book_out_bps": P["book_out_bps"].to_numpy(float),
        "ref_req_U": Q["U"].to_numpy(float), "ref_req_D": Q["D"].to_numpy(float), "ref_req_DxP": Q["DxP_B"].to_numpy(float)})
    for c in ("decision_time", "ref_signal_bar_start", "ref_entry_time", "ref_exit_decision_time", "ref_exit_time"):
        out[c] = pd.to_datetime(out[c], utc=True)
    return out


def reference_positions(REF: dict, cfg: pt.EngineConfig) -> pd.DataFrame:
    P = REF["PCOMB"]
    fee = cfg.cost.fee_bps / 1e4
    rows = []
    for pol, rp in POL_REF.items():
        a = np.asarray(REF["ALLOC"][rp], float)
        n = a * cfg.unit_notional_eur
        pe, px = P["entry_price"].to_numpy(float), P["exit_eval_price"].to_numpy(float)
        qty = n / pe
        val = qty * px
        taken = a > cfg.min_alloc_units           # research float dust (<= 1e-9 units) is not a position
        nan = lambda x: np.where(taken, x, np.nan)          # noqa: E731
        rows.append(pd.DataFrame({
            "sleeve": P["config"].to_numpy(), "asset": P["asset"].to_numpy(),
            "decision_time": pd.to_datetime(P["decision_time"], utc=True), "policy": pol,
            "ref_requested": REF["RCOMB"][rp].to_numpy(float), "ref_allocated": a, "ref_notional": nan(n),
            "ref_qty": nan(qty), "ref_entry_time": pd.to_datetime(P["entry_time"], utc=True).where(taken),
            "ref_entry_price": nan(pe), "ref_entry_fee": nan(fee * n),
            "ref_entry_book": nan(P["book_in_bps"].to_numpy(float) / 1e4 * n),
            "ref_exit_time": pd.to_datetime(P["exit_time"], utc=True).where(taken), "ref_exit_price": nan(px),
            "ref_exit_value": nan(val), "ref_exit_fee": nan(fee * val),
            "ref_exit_book": nan(P["book_out_bps"].to_numpy(float) / 1e4 * val),
            "ref_trade_pnl": nan(n * P["net_primary"].to_numpy(float))}))
    return pd.concat(rows, ignore_index=True)


def reference_daily(REF: dict, cfg: pt.EngineConfig, scenario: str = "primary") -> pd.DataFrame:
    """Equity = capital + cumulative research daily PnL; cash and open positions rebuilt from the research events
    (entries and exits filled up to each day's end); drawdown from the equity path."""
    P, cal = REF["PCOMB"], REF["CAL"]
    fee = (M.OKX_FEE_SCENARIOS[scenario]) / 1e4
    cap = cfg.capital_eur
    day_end = cal + pd.Timedelta(days=1)
    rows = []
    for pol, rp in POL_REF.items():
        a = np.asarray(REF["ALLOC"][rp], float)
        n = a * cfg.unit_notional_eur
        rel = 1 + P["side"].to_numpy(float) * P["gross_return"].to_numpy(float)
        c_in = fee + P["book_in_bps"].to_numpy(float) / 1e4
        c_out = fee + P["book_out_bps"].to_numpy(float) / 1e4
        et = pd.to_datetime(P["entry_time"], utc=True).to_numpy()
        xt = pd.to_datetime(P["exit_time"], utc=True).to_numpy()
        de = np.searchsorted(day_end.to_numpy(), et, side="right")      # first day whose end is after the fill
        dx = np.searchsorted(day_end.to_numpy(), xt, side="right")
        flow = np.zeros(len(cal) + 1)
        np.add.at(flow, np.minimum(de, len(cal)), -n * (1 + c_in))
        np.add.at(flow, np.minimum(dx, len(cal)), n * rel * (1 - c_out))
        cash = cap + np.cumsum(flow)[:len(cal)]
        taken = a > cfg.min_alloc_units
        opn = np.zeros(len(cal) + 1)
        np.add.at(opn, np.minimum(de[taken], len(cal)), 1)
        np.add.at(opn, np.minimum(dx[taken], len(cal)), -1)
        d = np.asarray(REF["DAILY"][(scenario, rp)], float)
        eq = cap + np.cumsum(d)
        peak = np.maximum.accumulate(np.r_[cap, eq])[1:]
        rows.append(pd.DataFrame({"policy": pol, "day": cal, "ref_equity": eq, "ref_daily_pnl": d, "ref_cash": cash,
                                  "ref_open_positions": np.cumsum(opn)[:len(cal)].astype(int),
                                  "ref_drawdown": eq - peak}))
    return pd.concat(rows, ignore_index=True)


def engine_keyed(tables: dict) -> dict:
    ev = tables["events"].rename(columns=lambda c: c if c in ("sleeve", "asset", "decision_time", "event_id") else f"eng_{c}")
    pos = tables["positions"].merge(tables["events"][["event_id", "sleeve", "asset", "decision_time"]], on="event_id")
    pos = pos.rename(columns=lambda c: c if c in ("sleeve", "asset", "decision_time", "policy", "event_id") else f"eng_{c}")
    day = tables["daily"].rename(columns=lambda c: c if c in ("policy", "day") else f"eng_{c}")
    return {"events": ev, "positions": pos, "daily": day}


# ======================================================================================================= audits
def signal_causality_audit(cfg: pt.EngineConfig, signal_frames: dict, rows: dict) -> pd.DataFrame:
    """Point-in-time rows (each from its truncated history) against ONE evaluation on the full history."""
    out = []
    for (sk, a), df in rows.items():
        st, scfg = pt.signals.strategy_for(cfg.sleeve(sk))
        arr = pt.signal_arrays(st, scfg, signal_frames[(sk, a)])
        pos = {int(s): i for i, s in enumerate(arr["start_us"])}
        idx = np.array([pos[int(s)] for s in df["bar_start_us"]])
        bad = 0
        bad += int((arr["entry_side"][idx] != df["entry_side"].to_numpy()).sum())
        for k, v in arr["extras"].items():
            x, y = np.asarray(v)[idx], df[f"x:{k}"].to_numpy()
            bad += int(sum(not ((xi == yi) or (xi is None and (yi is None or (isinstance(yi, float) and np.isnan(yi)))))
                           for xi, yi in zip(x, y)))
        fmax = 0.0
        for k, v in arr["features"].items():
            x, y = np.asarray(v, float)[idx], df[f"f:{k}"].to_numpy(float)
            neq = ~((x == y) | (np.isnan(x) & np.isnan(y)))
            bad += int(neq.sum())
        out.append({"sleeve": sk, "asset": a, "bars checked": len(df), "entry candidates": int((df["entry_side"] != 0).sum()),
                    "mismatching values": bad,
                    "first bar": pd.Timestamp(int(df["bar_end_us"].iloc[0]), unit="us", tz="UTC"),
                    "last bar": pd.Timestamp(int(df["bar_end_us"].iloc[-1]), unit="us", tz="UTC")})
    return pd.DataFrame(out)


def _pit_feature_worker(bar, usdt, eur, jobs, panel_from):
    cache: dict = {}
    res = []
    for t, asset, quote in jobs:
        r = pt.okx_meta_features_at(t, asset, quote, usdt, eur.get(asset), panel_from=panel_from, own_cache=cache)
        res.append((t, asset, quote, r))
    return bar, res


def pit_feature_audit(cfg: pt.EngineConfig, decisions: pd.DataFrame, panel: dict, eur: dict, batch: dict, *,
                      n_jobs: int = 8, cache: bool = True) -> pd.DataFrame:
    """Feature rows recomputed from histories truncated at every decision (the live path) against the batch rows the
    replay used.  ``decisions``: sleeve, asset, decision_time."""
    from joblib import Parallel, delayed

    jobs: dict = {}
    for r in decisions.itertuples(index=False):
        s = cfg.sleeve(r.sleeve)
        jobs.setdefault(s.bar, []).append((pd.Timestamp(r.decision_time), r.asset, s.signal_quote))
    key = {"v": "pit-feat-v1", "panel": {b: frame_fingerprint(panel[b]) for b in panel},
           "eur": {b: frame_fingerprint(eur[b]) for b in eur}, "jobs": {b: [str(j) for j in v] for b, v in jobs.items()}}
    dc = DiskCache(PT_CACHE / "pit_features", key=key)
    if cache and "rows" in dc:
        rows = dc.load("rows")
    else:
        tasks = []
        for b, js in jobs.items():
            js = sorted(js)
            k = max(1, int(np.ceil(len(js) / n_jobs)))
            tasks += [(b, js[i:i + k]) for i in range(0, len(js), k)]
        res = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_pit_feature_worker)(b, panel[b], eur[b], js, cfg.panel_from) for b, js in tasks)
        rows = [(b, t, a, q, r) for b, rr in res for (t, a, q, r) in rr]
        if cache:
            dc.save("rows", rows)
    out = []
    for b, t, a, q, r in rows:
        ref = batch[b][q][a].loc[t]
        cols = [c for c in ref.index if not c.startswith("_")]
        x, y = r[cols].to_numpy(float), ref[cols].to_numpy(float)
        eq = (x == y) | (np.isnan(x) & np.isnan(y))
        out.append({"bar": b, "decision_time": t, "asset": a, "signal quote": q, "columns": len(cols),
                    "mismatching columns": int((~eq).sum()),
                    "max |diff|": float(np.nanmax(np.abs(x - y))) if (~np.isnan(x - y)).any() else 0.0})
    return pd.DataFrame(out)


# ======================================================================================================= restart
def comparable(records, kinds=("decision_entry", "decision_exit", "allocation", "order", "fill", "snapshot",
                               "order_cancelled", "shadow_entry")) -> list:
    out = []
    for r in records:
        if r["type"] in kinds:
            out.append({k: v for k, v in r.items() if k != "seq"})
    return out


def _norm(v):
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    return v


def records_equal(a: list, b: list) -> tuple[bool, int | None]:
    if len(a) != len(b):
        n = min(len(a), len(b))
    else:
        n = len(a)
    for i in range(n):
        if _norm(a[i]) != _norm(b[i]):
            return False, i
    return len(a) == len(b), (None if len(a) == len(b) else n)
