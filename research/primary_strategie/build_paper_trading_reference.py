"""Freeze the full-precision research reference of family A (Donchian 4h + RSI 1d on OKX EUR, U / D / D x P).

    python build_paper_trading_reference.py        # writes paper_trading/okx_eur/reference/*.parquet + reference.json

The tables are produced by the meta-label transfer study's own code (paper_trading_reference.R.build: meta_transfer.py,
its frozen protocol and its caches) and by nothing of quant_forge.paper_trading, so a bug shared by the engine and its
helpers cannot validate itself: events (decision, strategy fills, model vintage, probability, requested units),
positions (per event and portfolio: allocation, notional, quantity, costs, trade PnL) and daily series (equity, cash,
open positions, drawdown) for the primary fee scenario (10 bps) and the stress scenario (35 bps: the same decisions
re-priced).  Values are float64 as computed; nothing is rounded.  Portfolio keys are the research names U, D, DxP.

The reference follows the research conventions it documents: fixed unit EUR 10,000, budget 14 units on entry notional
(cash is not a constraint), next-candle-open fills of each sleeve's own bar series, fee + hour-matched book cost on the
traded value, daily mark-to-market at the EUR 1Dutc closes.  Allocations at or below 1e-9 units are research float dust
(two D x P entries of ~1e-15 units) and are reported as not traded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import meta_transfer as T  # noqa: E402
import meta_transfer_config as M  # noqa: E402
import paper_trading_reference as R  # noqa: E402

OUT = ROOT / "paper_trading" / "okx_eur" / "reference"
BAR_TD = {"4H": pd.Timedelta(hours=4), "1Dutc": pd.Timedelta(days=1)}
POL_REF = {"U": "U", "D": "D", "DxP": "DxP_B"}
DUST_UNITS = 1e-9
UNIT = M.NOTIONAL


def events(REF: dict) -> pd.DataFrame:
    P, Q = REF["PCOMB"], REF["RCOMB"]
    bar = {c.key: c.okx_bar for c in M.CONFIGS}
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
        "ref_trade_status": P["trade_status"].to_numpy(),
        "ref_p": P["p"].to_numpy(float), "ref_p_be": P["p_be"].to_numpy(float),
        "ref_vol": P["v_rvol_30d"].to_numpy(float),
        "ref_model_vintage": [f"{m}@{w:%Y-%m-%d}" for m, w in zip(P["model"], P["window"])],
        "ref_book_in_bps": P["book_in_bps"].to_numpy(float), "ref_book_out_bps": P["book_out_bps"].to_numpy(float),
        "ref_gross_return": P["gross_return"].to_numpy(float),
        "ref_req_U": Q["U"].to_numpy(float), "ref_req_D": Q["D"].to_numpy(float), "ref_req_DxP": Q["DxP_B"].to_numpy(float)})
    for c in ("decision_time", "ref_signal_bar_start", "ref_entry_time", "ref_exit_decision_time", "ref_exit_time"):
        out[c] = pd.to_datetime(out[c], utc=True)
    return out


def positions(REF: dict, scenario: str) -> pd.DataFrame:
    P = REF["PCOMB"]
    fee = M.OKX_FEE_SCENARIOS[scenario] / 1e4
    rows = []
    for pol, rp in POL_REF.items():
        a = np.asarray(REF["ALLOC"][rp], float)
        n = a * UNIT
        pe, px = P["entry_price"].to_numpy(float), P["exit_eval_price"].to_numpy(float)
        qty = n / pe
        val = qty * px
        taken = a > DUST_UNITS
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
            "ref_trade_pnl": nan(n * P[f"net_{scenario}"].to_numpy(float))}))
    return pd.concat(rows, ignore_index=True)


def daily(REF: dict, scenario: str) -> pd.DataFrame:
    """Equity = capital + cumulative research daily PnL; cash and open positions rebuilt from the research events
    (entries and exits filled up to each day's end); drawdown from the equity path."""
    P, cal = REF["PCOMB"], REF["CAL"]
    fee = M.OKX_FEE_SCENARIOS[scenario] / 1e4
    cap = UNIT * REF["K1"] * len(R.MAIN)
    day_end = cal + pd.Timedelta(days=1)
    rows = []
    for pol, rp in POL_REF.items():
        a = np.asarray(REF["ALLOC"][rp], float)
        n = a * UNIT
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
        taken = a > DUST_UNITS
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


def main():
    REF = R.build()
    chk = R.check_against_artifacts(REF)
    print(chk.to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    ev = events(REF)
    ev.to_parquet(OUT / "events.parquet", index=False)
    summary = {"source": "research/primary_strategie/build_paper_trading_reference.py",
               "study": "binance_okx_meta_label_transfer.ipynb (sections 5, 8, 11, 15), rebuilt at float64 by "
                        "paper_trading_reference.py from the study's caches (walk-forward cache hits asserted)",
               "protocol": "meta_transfer_config.py", "data_end": str(M.DATA_END), "events": int(len(ev)),
               "events_by_sleeve": ev["sleeve"].value_counts().to_dict(), "unit_eur": UNIT,
               "budget_units": int(REF["K1"] * len(R.MAIN)), "capital_eur": UNIT * REF["K1"] * len(R.MAIN),
               "calendar": [str(REF["CAL"][0]), str(REF["CAL"][-1]), int(len(REF["CAL"]))],
               "dust_rule_units": DUST_UNITS, "scenarios": {}, "study_artifacts_check": json.loads(chk.to_json())}
    for scen in REF["SCEN"]:
        positions(REF, scen).to_parquet(OUT / f"positions_{scen}.parquet", index=False)
        dd = daily(REF, scen)
        dd.to_parquet(OUT / f"daily_{scen}.parquet", index=False)
        summary["scenarios"][scen] = {
            "fee_bps": M.OKX_FEE_SCENARIOS[scen],
            "sharpe": {pol: T.sharpe(REF["DAILY"][(scen, rp)]) for pol, rp in POL_REF.items()},
            "net_pnl_eur": {pol: float(np.sum(REF["DAILY"][(scen, rp)])) for pol, rp in POL_REF.items()},
            "min_cash_eur": {pol: float(dd.loc[dd["policy"] == pol, "ref_cash"].min()) for pol in POL_REF},
            "days_cash_negative": {pol: int((dd.loc[dd["policy"] == pol, "ref_cash"] < 0).sum()) for pol in POL_REF}}
    (OUT / "reference.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary["scenarios"], indent=1))
    print("reference ->", OUT)


if __name__ == "__main__":
    main()
