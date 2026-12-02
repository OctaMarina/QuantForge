"""Reconciliation of an engine run with frozen reference tables, and the audits used by tests and the notebook.

* :func:`load_reference` - the frozen research reference of family A (``paper_trading/okx_eur/reference``, written by
  ``research/primary_strategie/build_paper_trading_reference.py`` from the study's own code, independent of this
  package);
* :func:`reconcile_reference` - event, position and day level comparison with the tolerances below; returns the
  summary, the mismatching rows and the **first divergence** (earliest mismatch in time);
* :func:`signal_causality_audit` - point-in-time signal rows against one evaluation on the full history;
* :func:`strategy_parity` - the engine's virtual trades against the strategies' own batch runs;
* :func:`compare_runs` - what changed between two runs of the same opportunities (allocations, trades, performance).

Tolerances (fixed with the first engine version, before any comparison was run; they follow from the arithmetic, not
from observed differences): times, sides, reasons and vintages must be identical; prices and quantities agree to
1e-12 relative (one division by a price); probabilities and unit sizes to 1e-12 absolute (a logistic pipeline and a
normalisation evaluated row by row instead of in a batch); money to EUR 1e-6 (sums of ~1e3 terms of ~1e4 EUR in
different orders: ~1e-9 expected).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_ARTIFACT_DIR
from .reconcile import Check, compare, first_divergence

__all__ = ["load_reference", "reconcile_reference", "EVENT_CHECKS", "POSITION_CHECKS", "DAILY_CHECKS", "keyed",
           "signal_causality_audit", "strategy_parity", "compare_runs", "daily_sharpe", "REFERENCE_DIR",
           "reconcile_portfolio_reference", "load_run", "ladder", "venue_attribution", "live_sources_check"]

REFERENCE_DIR = DEFAULT_ARTIFACT_DIR / "reference"

C = Check
EVENT_CHECKS = [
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
    C("requested units D×P", "ref_req_DxP", "eng_req_DxP", "abs", 1e-12)]
POSITION_CHECKS = [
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
    C("trade PnL EUR", "ref_trade_pnl", "eng_exit_trade_pnl", "abs", 1e-6)]
DAILY_CHECKS = [
    C("equity EUR", "ref_equity", "eng_equity", "abs", 1e-6),
    C("daily PnL EUR", "ref_daily_pnl", "eng_daily_pnl", "abs", 1e-6),
    C("cash EUR", "ref_cash", "eng_cash", "abs", 1e-6),
    C("open positions", "ref_open_positions", "eng_open_positions", "exact"),
    C("drawdown EUR", "ref_drawdown", "eng_drawdown", "abs", 1e-6)]


def load_reference(scenario: str = "primary", directory=REFERENCE_DIR) -> dict:
    """``{"events", "positions", "daily", "meta"}`` of the frozen family A reference (``scenario``: ``primary`` =
    10 bps, ``stress`` = 35 bps: the same decisions re-priced)."""
    d = Path(directory)
    return {"events": pd.read_parquet(d / "events.parquet"),
            "positions": pd.read_parquet(d / f"positions_{scenario}.parquet"),
            "daily": pd.read_parquet(d / f"daily_{scenario}.parquet"),
            "meta": json.loads((d / "reference.json").read_text())}


def keyed(tables: dict, policy_names: dict | None = None) -> dict:
    """Engine tables with ``eng_`` prefixed value columns, keyed like the reference; ``policy_names`` maps the run's
    portfolio keys to the reference's (e.g. ``{"A-U": "U"}``)."""
    ren = policy_names or {}
    ev = tables["events"].rename(columns={f"req_{k}": f"req_{v}" for k, v in ren.items()})
    ev = ev.rename(columns=lambda c: c if c in ("sleeve", "asset", "decision_time", "event_id") else f"eng_{c}")
    pos = tables["positions"].merge(tables["events"][["event_id", "sleeve", "asset", "decision_time"]], on="event_id")
    pos = pos.assign(policy=pos["policy"].map(lambda p: ren.get(p, p)))
    pos = pos.rename(columns=lambda c: c if c in ("sleeve", "asset", "decision_time", "policy", "event_id") else f"eng_{c}")
    day = tables["daily"].assign(policy=tables["daily"]["policy"].map(lambda p: ren.get(p, p)))
    day = day.rename(columns=lambda c: c if c in ("policy", "day") else f"eng_{c}")
    return {"events": ev, "positions": pos, "daily": day}


def reconcile_reference(tables: dict, ref: dict, *, policy_names: dict | None = None,
                        dust_units: float = 1e-9) -> dict:
    """Compare an engine run with a reference: ``{"summary", "mismatches", "first_divergence", "ok"}``.

    Reference allocations at or below ``dust_units`` are float dust of the research replay (documented in the
    reference): the engine does not trade them and reports an allocation of that size without fills.
    """
    k = keyed(tables, policy_names)
    s1, m1 = compare(ref["events"], k["events"], ["sleeve", "asset", "decision_time"], EVENT_CHECKS,
                     time_col="decision_time", label="events")
    rp = ref["positions"]
    s2, m2 = compare(rp, k["positions"], ["sleeve", "asset", "decision_time", "policy"], POSITION_CHECKS,
                     time_col="decision_time", label="positions")
    s3, m3 = compare(ref["daily"], k["daily"], ["policy", "day"], DAILY_CHECKS, time_col="day", label="daily")
    summary = pd.concat([s1, s2, s3], ignore_index=True)
    mism = [m1, m2, m3]
    fd = first_divergence(mism)
    return {"summary": summary, "mismatches": pd.concat([m for m in mism if len(m)], ignore_index=True)
            if any(len(m) for m in mism) else pd.DataFrame(), "first_divergence": fd,
            "ok": bool(summary["mismatches"].sum() == 0)}


def daily_sharpe(daily: pd.DataFrame, column: str = "daily_pnl", days_per_year: float = 365.0) -> dict:
    out = {}
    for p, g in daily.groupby("policy", sort=False):
        x = g[column].to_numpy(float)
        sd = x.std(ddof=1) if len(x) > 1 else 0.0
        out[p] = float(x.mean() / sd * np.sqrt(days_per_year)) if sd > 0 else float("nan")
    return out


# ====================================================================================================== audits
def signal_causality_audit(cfg, signal_frames: dict, rows: dict) -> pd.DataFrame:
    """Point-in-time rows (each from its truncated history) against ONE evaluation on the full history."""
    from .signals import signal_arrays, strategy_for

    out = []
    for (sk, a), df in rows.items():
        st, scfg = strategy_for(cfg.sleeve(sk))
        arr = signal_arrays(st, scfg, signal_frames[(sk, a)])
        pos = {int(s): i for i, s in enumerate(arr["start_us"])}
        if not len(df):
            continue
        idx = np.array([pos[int(s)] for s in df["bar_start_us"]])
        bad = int((arr["entry_side"][idx] != df["entry_side"].to_numpy()).sum())
        for k, v in arr["extras"].items():
            x, y = np.asarray(v)[idx], df[f"x:{k}"].to_numpy()
            bad += int(sum(not ((xi == yi) or (xi is None and (yi is None or (isinstance(yi, float) and np.isnan(yi)))))
                           for xi, yi in zip(x, y)))
        for k, v in arr["features"].items():
            x, y = np.asarray(v, float)[idx], df[f"f:{k}"].to_numpy(float)
            bad += int((~((x == y) | (np.isnan(x) & np.isnan(y)))).sum())
        out.append({"sleeve": sk, "asset": a, "bars checked": len(df),
                    "entry candidates": int((df["entry_side"] != 0).sum()), "mismatching values": bad,
                    "first bar": pd.Timestamp(int(df["bar_end_us"].iloc[0]), unit="us", tz="UTC"),
                    "last bar": pd.Timestamp(int(df["bar_end_us"].iloc[-1]), unit="us", tz="UTC")})
    return pd.DataFrame(out)


def strategy_parity(engine, history: dict, *, since=None, traded_only: bool = False) -> pd.DataFrame:
    """The engine's virtual trades (its ledger: every sleeve and asset, built bar by bar from anchored re-simulations)
    against the strategies' own batch runs on the full history (``run_strategy`` for the ``signal_bars`` contract,
    ``cross_venue_run`` for ``exec_bars``).  One row per sleeve: trades compared and the mismatches in entry time,
    entry price, exit time, exit price, exit reason and return.  ``engine``: an engine, or ``(config, ledger frame)``
    of a persisted run (``load_run``)."""
    import quant_forge.strategies as qs
    from ..strategy_testing import cross_venue_run

    if isinstance(engine, tuple):                  # (configuration, ledger frame) of a persisted run
        cfg, led = engine
    else:
        cfg, led = engine.config, engine.ledger.frame()
    rows = []
    for s in cfg.sleeves:
        n = bad = miss = extra = 0
        first = None
        for a in (cfg.assets if traded_only else cfg.all_assets):
            sig = history.get(s.signal_stream(a))
            if sig is None:
                continue
            if s.contract == "signal_bars":
                tr = qs.run_strategy(sig, s.strategy, **s.params).trades
            else:
                exe = history.get(s.exec_stream(a))
                if exe is None:
                    continue
                tr = cross_venue_run(s.strategy, sig, exe, **s.params).trades
            tr = tr.assign(decision_time=pd.to_datetime(tr["decision_time"], utc=True))
            mine = led[(led["sleeve"] == s.key) & (led["asset"] == a) & (led["status"] != "pending")]
            if since is not None:
                tr = tr[tr["decision_time"] >= since]
                mine = mine[mine["decision_time"] >= since]
            j = tr.merge(mine, on="decision_time", how="outer", suffixes=("_ref", "_eng"), indicator=True)
            miss += int((j["_merge"] == "left_only").sum())
            extra += int((j["_merge"] == "right_only").sum())
            b = j[j["_merge"] == "both"]
            n += len(b)
            closed = b["trade_status"].eq("closed")
            d = (pd.to_datetime(b["entry_time_ref"], utc=True) != b["entry_time_eng"]) | \
                (b["entry_price_ref"].to_numpy(float) != b["entry_price_eng"].to_numpy(float))
            dc = closed & ((pd.to_datetime(b["exit_time_ref"], utc=True) != b["exit_time_eng"])
                           | (b["exit_price_ref"].to_numpy(float) != b["exit_price_eng"].to_numpy(float))
                           | (b["exit_reason_ref"].astype(object) != b["exit_reason_eng"].astype(object))
                           | (b["trade_status"] != b["status"]))
            wrong = d | dc
            if wrong.any() or miss or extra:
                t = j.loc[(j["_merge"] != "both") | wrong.reindex(j.index, fill_value=False), "decision_time"].min()
                first = t if first is None or t < first else first
            bad += int(wrong.sum())
        rows.append({"sleeve": s.key, "strategy": s.strategy, "contract": s.contract, "trades compared": n,
                     "mismatching trades": bad, "missing in engine": miss, "extra in engine": extra,
                     "first mismatch": first})
    return pd.DataFrame(rows)


def compare_runs(a: dict, b: dict, *, names=("a", "b"), policy_map: dict | None = None) -> dict:
    """Two runs of the same opportunities (engine tables): per portfolio, how allocations, trades and results differ.

    ``policy_map``: portfolio key of ``b`` for each key of ``a`` (default: same keys).  Returns ``{"portfolios":
    frame, "events": frame}`` - the first with entries taken, entries of different size, notional, PnL, Sharpe of
    daily PnL, lowest cash; the second with one row per (event, portfolio) whose allocation differs.
    """
    na, nb = names
    pa, pb = a["positions"], b["positions"]
    keys = sorted(pa["policy"].unique())
    pm = policy_map or {k: k for k in keys}
    ea = a["events"][["event_id", "sleeve", "asset", "decision_time"]]
    eb = b["events"][["event_id", "sleeve", "asset", "decision_time"]]
    rows, diffs = [], []
    for k in keys:
        x = pa[pa["policy"] == k].merge(ea, on="event_id")
        y = pb[pb["policy"] == pm[k]].merge(eb, on="event_id")
        j = x.merge(y, on=["sleeve", "asset", "decision_time"], how="outer", suffixes=(f"_{na}", f"_{nb}"))
        ta, tb = j[f"entry_order_{na}"].notna(), j[f"entry_order_{nb}"].notna()
        da = a["daily"][a["daily"]["policy"] == k]
        db = b["daily"][b["daily"]["policy"] == pm[k]]
        cd = da.merge(db, on="day", suffixes=("_a", "_b"))
        sa, sb = daily_sharpe(cd.assign(policy=k, daily_pnl=cd["daily_pnl_a"])), daily_sharpe(cd.assign(policy=k, daily_pnl=cd["daily_pnl_b"]))
        na_, nb_ = j[f"entry_notional_{na}"].fillna(0.0), j[f"entry_notional_{nb}"].fillna(0.0)
        differs = (ta != tb) | ((na_ - nb_).abs() > 1e-6 * np.maximum(na_.abs(), 1.0))
        rows.append({"portfolio": k, f"entries {na}": int(ta.sum()), f"entries {nb}": int(tb.sum()),
                     f"only in {na}": int((ta & ~tb).sum()), f"only in {nb}": int((tb & ~ta).sum()),
                     "different size": int((ta & tb & differs).sum()),
                     f"entry notional {na}": float(na_.sum()), f"entry notional {nb}": float(nb_.sum()),
                     f"net PnL {na}": float(cd["daily_pnl_a"].sum()), f"net PnL {nb}": float(cd["daily_pnl_b"].sum()),
                     f"Sharpe {na}": sa[k], f"Sharpe {nb}": sb[k], "Δ Sharpe": sb[k] - sa[k],
                     f"min cash {na}": float(da["cash"].min()), f"min cash {nb}": float(db["cash"].min()),
                     f"days cash < 0 {na}": int((da["cash"] < -1e-9).sum()),
                     f"days cash < 0 {nb}": int((db["cash"] < -1e-9).sum()), "common days": int(len(cd))})
        d = j.loc[differs, ["sleeve", "asset", "decision_time", f"allocated_{na}", f"allocated_{nb}",
                            f"entry_notional_{na}", f"entry_notional_{nb}", f"reason_{na}", f"reason_{nb}"]]
        diffs.append(d.assign(portfolio=k))
    return {"portfolios": pd.DataFrame(rows).set_index("portfolio"),
            "events": pd.concat(diffs, ignore_index=True).sort_values("decision_time") if diffs else pd.DataFrame()}


# ====================================================================================================== research reference R
R_REFERENCE_DIR = DEFAULT_ARTIFACT_DIR.parent / "reference" / "r_research"

R_CHECKS = [
    C("requested units w", "ref_w", "eng_requested", "abs", 1e-12),
    C("entry fill time", "entry_time", "eng_entry_time", "exact"),
    C("entry fill price", "entry_price", "eng_entry_price", "rel", 1e-12),
    C("portfolio value at the decision", "ref_value_at_decision", "eng_value", "rel", 1e-9),
    C("allocated notional", "ref_notional", "eng_notional", "rel", 1e-9),
    C("exit fill time", "exit_time", "eng_exit_time", "exact"),
    C("trade PnL / notional (net return)", "trade_return", "eng_exit_net_return", "abs", 1e-12)]
R_DAILY_CHECKS = [C("portfolio value at 00:00 UTC", "ref_value", "eng_equity", "rel", 1e-9),
                  C("daily return", "ref_return", "eng_daily_return", "abs", 1e-12)]


def reconcile_portfolio_reference(tables: dict, cfg, directory=R_REFERENCE_DIR) -> dict:
    """The research-reference run against the frozen tables of the portfolio-validation notebook's own simulator
    (``research/meta-labeling/solid/build_portfolio_reference.py``): per trade the requested units, the portfolio
    value at the decision and the allocated notional; per day the portfolio value and return; the Sharpe ratios.

    Tolerances: units and returns 1e-12 absolute; values and notionals 1e-9 relative - the engine accumulates cash and
    marks positions (``cash + sum qty x price``) where the simulator sums per-trade PnL, so the two values differ by
    floating-point summation order, compounded through ``unit = value / K``.
    """
    d = Path(directory)
    meta = json.loads((d / "reference.json").read_text())
    ev = tables["events"][["event_id", "sleeve", "asset", "decision_time"]]
    summaries, mism, sharpe = [], [], []
    for p in cfg.portfolios:
        g = p.group.split("-")[-1]
        rule = {"D": "D", "DxP": "DxP"}[p.rule]
        ref = pd.read_parquet(d / f"trades_{g}_{rule}.parquet").rename(columns={"strategy": "sleeve"})
        pos = tables["positions"][tables["positions"]["policy"] == p.key].merge(ev, on="event_id")
        pos = pos[~pos["reason"].isin(["NOT_IN_PORTFOLIO", "MODEL_UNAVAILABLE", "RESEARCH_UNIVERSE"])]
        eng = pd.DataFrame({"sleeve": pos["sleeve"], "asset": pos["asset"], "decision_time": pos["decision_time"],
                            "eng_requested": pos["requested"], "eng_value": pos["value"],
                            "eng_notional": (pos["allocated"] * pos["unit"]).where(pos["entry_order"].notna(), 0.0),
                            "eng_entry_time": pos["entry_time"], "eng_entry_price": pos["entry_price"],
                            "eng_exit_time": pos["exit_time"], "eng_exit_net_return": pos["exit_net_return"]})
        taken = ref["ref_notional"] > 0
        r = ref.assign(entry_time=ref["entry_time"].where(taken), entry_price=ref["entry_price"].where(taken),
                       exit_time=ref["exit_time"].where(taken), trade_return=ref["trade_return"].where(taken),
                       ref_value_at_decision=ref["ref_value_at_decision"])
        s, m = compare(r, eng, ["sleeve", "asset", "decision_time"], R_CHECKS, time_col="decision_time", label=p.key)
        day = tables["daily"][tables["daily"]["policy"] == p.key]
        rd = pd.read_parquet(d / f"daily_{g}_{rule}.parquet")
        s2, m2 = compare(rd, day.rename(columns=lambda c: c if c == "day" else f"eng_{c}"), ["day"], R_DAILY_CHECKS,
                         time_col="day", label=f"{p.key} daily")
        summaries += [s, s2]
        mism += [m, m2]
        x = day["daily_return"].to_numpy(float)
        sh = float(x.mean() / x.std(ddof=1) * np.sqrt(365.0)) if len(x) > 1 else float("nan")
        sharpe.append({"portfolio": p.key, "Sharpe (engine)": sh, "Sharpe (reference)": meta["portfolios"][p.key]["sharpe"],
                       "abs diff": abs(sh - meta["portfolios"][p.key]["sharpe"]),
                       "entries (engine)": int(pos["entry_order"].notna().sum()),
                       "entries (reference)": meta["portfolios"][p.key]["trades"]})
    summary = pd.concat(summaries, ignore_index=True)
    sh = pd.DataFrame(sharpe).set_index("portfolio")
    ok = bool(summary["mismatches"].sum() == 0 and (sh["abs diff"] < 1e-9).all()
              and (sh["entries (engine)"] == sh["entries (reference)"]).all())
    return {"summary": summary, "sharpe": sh, "first_divergence": first_divergence(mism), "ok": ok,
            "mismatches": pd.concat([m for m in mism if len(m)], ignore_index=True) if any(len(m) for m in mism) else pd.DataFrame()}


# ====================================================================================================== persisted runs
def load_run(state_dir) -> dict:
    """A persisted run directory (``replay --state-dir`` / ``init`` + ``run``): its configuration, journal tables
    and virtual trade ledger."""
    from .config import load_config
    from .engine import Journal
    from .reconcile import engine_tables

    from .storage import checkpoint_dir

    d = Path(state_dir)
    cfg = load_config(d / "config.json")
    records = Journal.read(d / "journal.jsonl")
    ck = checkpoint_dir(d)                       # the committed generation (the directory itself for old runs)
    led = pd.read_parquet(ck / "ledger.parquet") if ck is not None and (ck / "ledger.parquet").exists() \
        else pd.DataFrame()
    return {"config": cfg, "records": records, "tables": engine_tables(records), "ledger": led, "dir": d,
            "checkpoint": ck}


def ladder(base, steps: dict, *, n_jobs: int = 8, pit: str = "traded", cache_dir=None) -> pd.DataFrame:
    """Replay ``base`` and then each configuration of ``steps`` (``{label: config}``, each changing one more policy)
    and tabulate, per portfolio rule, what every step changes: entries, entry notional, net PnL, Sharpe of daily PnL,
    lowest cash and days with negative cash.  Results are cached by configuration fingerprint."""
    from ..utils import DiskCache
    from . import runtime as RT

    cache = DiskCache(cache_dir or (RT.CACHE / "ladders"))
    rows = []
    prev = None
    for label, cfg in {"reference": base, **steps}.items():
        key = f"{cfg.name}_{cfg.fingerprint()}"
        if key in cache:
            tab = cache.load(key)
        else:
            run = RT.run_replay(cfg, n_jobs=n_jobs, pit=pit)
            tab = {"daily": run.tables["daily"], "positions": run.tables["positions"]}
            cache.save(key, tab)
        for p in cfg.portfolios:
            d = tab["daily"][tab["daily"]["policy"] == p.key]
            pos = tab["positions"][tab["positions"]["policy"] == p.key]
            x = d["daily_pnl"].to_numpy(float)
            row = {"step": label, "rule": p.rule, "portfolio": p.key, "entries": int(pos["entry_time"].notna().sum()),
                   "entry notional": float(pos["entry_notional"].sum()), "net PnL": float(x.sum()),
                   "Sharpe": float(x.mean() / x.std(ddof=1) * np.sqrt(365.0)) if len(x) > 1 and x.std() > 0 else np.nan,
                   "min cash": float(d["cash"].min()), "days cash < 0": int((d["cash"] < -1e-9).sum()),
                   "fees + book + slippage": float(d["fees"].iloc[-1] + d["book_costs"].iloc[-1] + d["slippage"].iloc[-1])}
            rows.append(row)
    out = pd.DataFrame(rows)
    out["Δ Sharpe vs previous step"] = out.groupby("rule")["Sharpe"].diff()
    out["Δ net PnL vs previous step"] = out.groupby("rule")["net PnL"].diff()
    return out.set_index(["rule", "step"]).sort_index(level=0, sort_remaining=False)


LIVE_SOURCES_TOLERANCE = 1e-9     # relative (floor 1 in the denominator): double-precision noise only


def live_sources_check(cfg, start, end, *, n_jobs: int = 8, cache_dir=None) -> dict:
    """One window of real history through the engine twice, from a flat start at ``start``:

    * ``live``   - the sources of the live service: signal rows, model inputs and the track record are evaluated at
      each decision from the engine's own bar buffers and virtual ledger;
    * ``replay`` - the sources of a historical replay: precomputed point-in-time signal rows and batch feature rows.

    Every opportunity, position and portfolio-day of the two runs is compared: non-numeric columns must be identical,
    numeric ones agree within ``LIVE_SOURCES_TOLERANCE`` (relative).  ``inputs_sha`` (the hash of a model input
    vector) is reported separately: a last-bit difference of one input changes it without changing anything else.
    Returns ``{"summary": frame, "ok": bool, "info": dict}``; cached by configuration fingerprint and window.
    """
    from ..utils import DiskCache
    from . import runtime as RT
    from .config import derive_fresh_start
    from .reconcile import engine_tables
    from .replay import historical_events, load_market_history, run_events

    start, end = pd.Timestamp(start), pd.Timestamp(end)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    c = derive_fresh_start(cfg, start, name=f"{cfg.name}_live_sources").replace(data_end=end)
    cache = DiskCache(cache_dir or (RT.CACHE / "live_sources"))
    key = f"{c.name}_{c.fingerprint()}_{start:%Y%m%d%H}_{end:%Y%m%d%H}"
    if key in cache:
        out = cache.load(key)
    else:
        history = load_market_history(c, end=end, include_panel=True)
        out = {}
        for mode in ("live", "replay"):
            eng, _ = RT.build_engine(c, mode=mode, history=history, pit="traded", n_jobs=n_jobs)
            res = run_events(eng, historical_events(history, c, start=start, end=end, include_panel=(mode == "live")))
            out[mode] = {"tables": engine_tables(eng.journal.records), "inputs": res["processed"]}
        cache.save(key, out)
    a, b = out["live"]["tables"], out["replay"]["tables"]
    keys = {"events": ["event_id"], "positions": ["event_id", "policy"], "daily": ["day", "policy"]}
    rows, ok = [], True
    for name, k in keys.items():
        x, y = a[name], b[name]
        if not len(x) and not len(y):
            rows.append({"table": name, "column": "(rows)", "rows live": 0, "rows replay": 0, "different": 0,
                         "max abs difference": 0.0})
            continue
        j = x.merge(y, on=k, how="outer", suffixes=("_live", "_replay"), indicator=True)
        only = int((j["_merge"] != "both").sum())
        ok &= only == 0
        rows.append({"table": name, "column": "(rows)", "rows live": len(x), "rows replay": len(y), "different": only,
                     "max abs difference": np.nan})
        j = j[j["_merge"] == "both"]
        for col in [c_ for c_ in x.columns if c_ not in k and c_ in y.columns]:
            u, v = j[f"{col}_live"], j[f"{col}_replay"]
            if pd.api.types.is_numeric_dtype(u) and pd.api.types.is_numeric_dtype(v):
                uu, vv = u.to_numpy(float), v.to_numpy(float)
                both_nan = np.isnan(uu) & np.isnan(vv)
                d = np.where(both_nan, 0.0, np.abs(uu - vv))
                bad = ~both_nan & ~(d <= LIVE_SOURCES_TOLERANCE * np.maximum(1.0, np.maximum(np.abs(uu), np.abs(vv))))
                n_bad, mx = int(bad.sum()), float(np.nanmax(d, initial=0.0))
            else:
                bad = ~((u.astype(str) == v.astype(str)).to_numpy())
                n_bad, mx = int(bad.sum()), np.nan
            if col != "inputs_sha":
                ok &= n_bad == 0
            if n_bad or (mx == mx and mx > 0) or col in ("p", "inputs_sha"):
                rows.append({"table": name, "column": col + (" (bitwise identity of the input vector; informative)"
                                                             if col == "inputs_sha" else ""),
                             "rows live": len(j), "rows replay": len(j), "different": n_bad, "max abs difference": mx})
    ev = a["events"]
    info = {"configuration": c.name, "fingerprint": c.fingerprint(), "start": str(start), "end": str(end),
            "inputs processed (live, replay)": (out["live"]["inputs"], out["replay"]["inputs"]),
            "opportunities": int(len(ev)),
            "by sleeve": ev["sleeve"].value_counts().to_dict() if len(ev) else {},
            "with a probability": int(ev["p"].notna().sum()) if len(ev) else 0,
            "entries filled (all portfolios)": int(a["positions"]["entry_time"].notna().sum()) if len(a["positions"]) else 0,
            "tolerance": f"non-numeric identical; numeric relative {LIVE_SOURCES_TOLERANCE:g}"}
    return {"summary": pd.DataFrame(rows), "ok": bool(ok), "info": info}


def venue_attribution(run: dict, portfolio: str) -> pd.DataFrame:
    """Per sleeve, for the opportunities ``portfolio`` traded and closed: the strategy's own return on the signal
    venue (the virtual trade: its fills, its label cost convention) next to the return the portfolio realised on the
    execution venue (its fills and costs), per unit of entry notional."""
    t, led = run["tables"], run["ledger"]
    pos = t["positions"][(t["positions"]["policy"] == portfolio) & t["positions"]["exit_trade_pnl"].notna()]
    j = pos.merge(led[["event_id", "sleeve", "gross_return", "trade_return", "status"]], on="event_id")
    j = j[j["status"] == "closed"]
    rows = []
    for sk, g in j.groupby("sleeve", sort=False):
        w = g["entry_notional"].to_numpy(float)
        real = g["exit_trade_pnl"].to_numpy(float) / w
        rows.append({"sleeve": sk, "closed trades": int(len(g)),
                     "signal venue: mean gross return %": 100 * float(g["gross_return"].mean()),
                     "signal venue: mean net return % (label convention)": 100 * float(g["trade_return"].mean()),
                     "execution venue: mean realised net return %": 100 * float(real.mean()),
                     "difference (pp)": 100 * float(real.mean() - g["trade_return"].mean()),
                     "win rate signal venue %": 100 * float((g["trade_return"] > 0).mean()),
                     "win rate realised %": 100 * float((real > 0).mean()),
                     "label agreement %": 100 * float(((g["trade_return"] > 0) == (real > 0)).mean())})
    return pd.DataFrame(rows).set_index("sleeve")
