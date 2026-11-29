"""Tables from the engine journal and tolerance-based comparison with research outputs.

* :func:`engine_tables` - one row per traded event (decision, probability, requested sizes, strategy-side fills,
  exit), one row per (event, portfolio) (allocation, fills, costs, trade PnL) and one row per (day, portfolio)
  (equity, cash, positions, drawdown) from the journal records;
* :func:`compare` - column-by-column comparison with an explicit tolerance per check (``exact`` / ``abs`` / ``rel``),
  returning a summary (count, mismatches, max difference, first mismatching key) and the mismatching rows;
* :func:`first_divergence` - the earliest mismatch over several comparisons (by a time column).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

__all__ = ["engine_tables", "Check", "compare", "first_divergence"]


def _ts(x):
    return pd.to_datetime(x, utc=True) if x is not None else pd.NaT


def engine_tables(records: Sequence[dict]) -> dict:
    J = pd.DataFrame(records)
    by = {k: g for k, g in J.groupby("type")} if len(J) else {}

    def recs(kind):
        return by[kind].to_dict("records") if kind in by else []

    ev = pd.DataFrame([{"event_id": r["event_id"], "sleeve": r["sleeve"], "asset": r["asset"], "side": r["side"],
                        "signal_bar_start": _ts(r["signal_bar_start"]), "decision_time": _ts(r["decision_time"]),
                        "model_vintage": r["model_vintage"], "p": r["p"], "p_be": r["p_be"], "vol": r["vol"],
                        **{f"req_{k}": v for k, v in r["requested"].items()}} for r in recs("decision_entry")])
    sv_in = {r["event_id"]: r for r in recs("strategy_entry_fill")}
    sv_out = {r["event_id"]: r for r in recs("strategy_exit_fill")}
    dx = {r["event_id"]: r for r in recs("decision_exit")}
    if len(ev):
        ev["strategy_entry_time"] = [_ts(sv_in[e]["time"]) if e in sv_in else pd.NaT for e in ev["event_id"]]
        ev["strategy_entry_price"] = [sv_in[e]["entry_price"] if e in sv_in else np.nan for e in ev["event_id"]]
        ev["exit_decision_time"] = [_ts(dx[e]["decision_time"]) if e in dx else pd.NaT for e in ev["event_id"]]
        ev["exit_reason"] = [dx[e]["reason"] if e in dx else None for e in ev["event_id"]]
        ev["strategy_exit_time"] = [_ts(sv_out[e]["time"]) if e in sv_out else pd.NaT for e in ev["event_id"]]
        ev["strategy_exit_price"] = [sv_out[e]["exit_price"] if e in sv_out else np.nan for e in ev["event_id"]]
    orders = {r["order_id"]: r for r in recs("order")}
    fills = {r["order_id"]: r for r in recs("fill")}
    rows = []
    for a in recs("allocation"):
        for e in a["entries"]:
            rows.append({"event_id": e["event_id"], "policy": a["policy"], "allocation_time": _ts(a["clock"]),
                         "requested": e["requested"], "allocated": float(e["allocated"]), "scale": a["scale"],
                         "committed_before": a["committed_before"], "room": a["room"],
                         "group_requested_total": a["requested_total"], "entry_order": e["order_id"]})
    pos = pd.DataFrame(rows)
    exit_orders = {(o["portfolio"], o["event_id"]): oid for oid, o in orders.items() if o["action"] == "exit"}
    if len(pos):
        def fcol(oids, key):
            return [fills[o][key] if isinstance(o, str) and o in fills else np.nan for o in oids]
        pos["entry_time"] = [_ts(fills[o]["time"]) if isinstance(o, str) and o in fills else pd.NaT for o in pos["entry_order"]]
        for k in ("price", "qty", "notional", "fee", "book", "fee_bps", "book_bps", "cash_after"):
            pos[f"entry_{k}"] = fcol(pos["entry_order"], k)
        pos["exit_order"] = [exit_orders.get((p, e)) for p, e in zip(pos["policy"], pos["event_id"])]
        pos["exit_time"] = [_ts(fills[o]["time"]) if isinstance(o, str) and o in fills else pd.NaT for o in pos["exit_order"]]
        for k in ("price", "qty", "value", "fee", "book", "fee_bps", "book_bps", "cash_after", "trade_pnl", "net_return"):
            pos[f"exit_{k}"] = fcol(pos["exit_order"], k)
    snaps = pd.DataFrame(recs("snapshot"))
    if len(snaps):
        snaps["day"] = pd.to_datetime(snaps["day"], utc=True)
        snaps = snaps[["policy", "day", "equity", "cash", "positions_value", "daily_pnl", "open_positions",
                       "committed_units", "drawdown", "drawdown_on_budget", "fees", "book_costs"]]
    return {"events": ev, "positions": pos, "daily": snaps,
            "warnings": J[J["type"].isin(["gap", "conflicting_bar_ignored", "order_cancelled", "cash_negative"])] if len(J) else J}


@dataclass(frozen=True)
class Check:
    name: str
    ref: str            # column in the reference frame
    got: str            # column in the engine frame
    kind: str           # "exact" | "abs" | "rel"
    tol: float = 0.0
    unit: str = ""


def _diff(a: pd.Series, b: pd.Series, kind: str, tol: float):
    if kind == "exact":
        if pd.api.types.is_datetime64_any_dtype(a) or pd.api.types.is_datetime64_any_dtype(b):
            aa, bb = pd.to_datetime(a, utc=True), pd.to_datetime(b, utc=True)
            ok = (aa == bb) | (aa.isna() & bb.isna())
            d = (aa - bb).abs().dt.total_seconds().fillna(0.0)
        else:
            ok = (a.astype(object) == b.astype(object)) | (a.isna() & b.isna())
            d = pd.Series(np.where(ok, 0.0, 1.0), index=a.index)
        return ok.to_numpy(bool), d.to_numpy(float)
    x, y = a.to_numpy(float), b.to_numpy(float)
    both_nan = np.isnan(x) & np.isnan(y)
    d = np.abs(x - y)
    if kind == "rel":
        d = d / np.maximum(np.abs(x), 1e-300)
    d = np.where(both_nan, 0.0, d)
    ok = both_nan | (d <= tol)
    return ok, np.where(np.isnan(d), np.inf, d)


def compare(ref: pd.DataFrame, got: pd.DataFrame, on: Sequence[str], checks: Sequence[Check], *,
            time_col: str | None = None, label: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Outer-join ``ref`` and ``got`` on ``on`` and evaluate every check.

    Returns ``(summary, mismatches)``; rows present on one side only are reported as the check ``"row present"``.
    """
    on = list(on)
    m = ref.merge(got, on=on, how="outer", suffixes=("__ref", "__got"), indicator=True)
    rows, bad = [], []
    present = m["_merge"].eq("both").to_numpy()
    rows.append({"table": label, "check": "row present on both sides", "kind": "exact", "tolerance": 0.0,
                 "compared": int(len(m)), "mismatches": int((~present).sum()), "max difference": float((~present).sum()),
                 "first mismatch": None if present.all() else str(m.loc[~present, on].iloc[0].to_dict())})
    if (~present).any():
        b0 = m.loc[~present, on + ["_merge"]].copy()
        if time_col and time_col in m:
            b0["time"] = m.loc[~present, time_col].to_numpy()
        bad.append(b0.assign(check="row present on both sides").reset_index(drop=True))
    mm = m[present].reset_index(drop=True)
    for c in checks:
        rc = c.ref if c.ref in mm else f"{c.ref}__ref"
        gc = c.got if c.got in mm else f"{c.got}__got"
        if c.ref == c.got:
            rc, gc = f"{c.ref}__ref", f"{c.got}__got"
        ok, d = _diff(mm[rc], mm[gc], c.kind, c.tol)
        first = None
        if (~ok).any():
            sub = mm.loc[~ok]
            if time_col:
                tc = time_col if time_col in mm else f"{time_col}__ref"
                sub = sub.sort_values(tc)
            first = str(sub[on].iloc[0].to_dict())
            b = sub[on].copy()
            if time_col:
                b["time"] = sub[tc].to_numpy()
            b["check"], b["reference"], b["engine"] = c.name, sub[rc].to_numpy(), sub[gc].to_numpy()
            bad.append(b.reset_index(drop=True))
        rows.append({"table": label, "check": c.name, "kind": c.kind, "tolerance": c.tol, "compared": int(len(mm)),
                     "mismatches": int((~ok).sum()), "max difference": float(np.max(d)) if len(d) else 0.0,
                     "first mismatch": first})
    summ = pd.DataFrame(rows)
    return summ, (pd.concat(bad, ignore_index=True) if bad else pd.DataFrame())


def first_divergence(mismatch_frames: Sequence[pd.DataFrame]) -> pd.Series | None:
    """The earliest mismatch (by ``time``) over several mismatch tables of :func:`compare`, or None."""
    fr = [f for f in mismatch_frames if f is not None and len(f)]
    if not fr:
        return None
    allm = pd.concat(fr, ignore_index=True)
    if "time" in allm:
        allm = allm.sort_values("time", na_position="first")
    return allm.iloc[0]
