"""Freeze the full-precision reference of the shared-capital portfolio study (the research reference "R").

    python build_portfolio_reference.py      # writes paper_trading/reference/r_research/*.parquet + reference.json

The reference is produced by **the notebook's own code**: the code cells of
``meta_labeling_portfolio_validation.ipynb`` that define its configuration, load the trades and the cached
out-of-sample predictions, reproduce the source comparison (with its assertions), derive the ex-ante budget and define
the simulator are executed verbatim (cells 3, 5, 7, 10, 12); nothing of quant_forge.paper_trading is imported, so the
paper engine is compared with an independent implementation.  For the two portfolio variants the paper engine
continues (``D`` and ``DxP``) and both asset groups it stores, at float64:

* per trade: requested units ``w``, the notional the simulator allocated ``N``, the portfolio value at the decision
  ``V_dec`` and the pro-rata scale;
* per day: the portfolio value at 00:00 UTC and the daily return (the series the notebook's Sharpe ratios use).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import nbformat  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NOTEBOOK = HERE / "meta_labeling_portfolio_validation.ipynb"
OUT = ROOT / "paper_trading" / "reference" / "r_research"
CELLS = (3, 5, 7, 10, 12)
RULES = {"D": "D", "DxP": "DxP"}


def main():
    os.chdir(HERE)
    nb = nbformat.read(NOTEBOOK, as_version=4)
    ns: dict = {"__name__": "__portfolio_reference__"}
    for i in CELLS:
        cell = nb.cells[i]
        assert cell.cell_type == "code", i
        exec(compile(cell.source, f"{NOTEBOOK.name}[cell {i}]", "exec"), ns)
    BOOKS, simulate, metrics, sharpe = ns["BOOKS"], ns["simulate"], ns["metrics"], ns["sharpe"]
    CAL, K = ns["CAL"], ns["K_BUDGET"]
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"source": "research/meta-labeling/solid/build_portfolio_reference.py",
               "notebook": NOTEBOOK.name, "cells_executed": list(CELLS), "K_budget_units": int(K),
               "notional": ns["NOTIONAL"], "fee_bps": ns["FEE_BPS"], "gross_limit": ns["GROSS_LIMIT"],
               "calendar": [str(CAL[0]), str(CAL[-1]), int(len(CAL))], "pooled_ffd_order": float(ns["D_STAR"]),
               "walk_forward_cache": str(ns["CACHE"].root), "portfolios": {}}
    for g, bk in BOOKS.items():
        for name, rule in RULES.items():
            res = simulate(bk, bk.sizes(rule))
            d = bk.df
            tr = pd.DataFrame({"strategy": d["strategy"].to_numpy(), "asset": d["asset"].to_numpy(),
                               "decision_time": pd.to_datetime(d["decision_time"], utc=True).to_numpy(),
                               "side": d["side"].astype(int).to_numpy(),
                               "entry_time": pd.to_datetime(d["entry_time"], utc=True).to_numpy(),
                               "exit_time": pd.to_datetime(d["exit_time"], utc=True).to_numpy(),
                               "entry_price": d["entry_price"].to_numpy(float),
                               "trade_return_gross": d["trade_return_gross"].to_numpy(float),
                               "trade_return": d["trade_return"].to_numpy(float), "p": d["p"].to_numpy(float),
                               "window": pd.to_datetime(d["window"], utc=True).to_numpy(),
                               "ref_w": res["w"], "ref_notional": res["N"], "ref_value_at_decision": res["V_dec"],
                               "ref_scale": res["scale"]})
            for c in ("decision_time", "entry_time", "exit_time", "window"):
                tr[c] = pd.to_datetime(tr[c], utc=True)
            tr.to_parquet(OUT / f"trades_{g}_{name}.parquet", index=False)
            dd = pd.DataFrame({"day": CAL, "ref_value": res["v_day"][1:], "ref_return": res["ret"],
                               "ref_pnl": res["pnl_day"].sum(1)})
            dd.to_parquet(OUT / f"daily_{g}_{name}.parquet", index=False)
            m = metrics(res)
            summary["portfolios"][f"R-{g}-{'M' if name == 'DxP' else name}"] = {
                "group": g, "rule": rule, "sharpe": sharpe(res["ret"]), "final_value": float(res["v_day"][-1]),
                "trades": int((res["N"] > 0).sum()), "signals": int(len(res["N"])),
                **{k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in m.items()}}
    (OUT / "reference.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: {x: v[x] for x in ("sharpe", "trades", "final_value")} for k, v in summary["portfolios"].items()}, indent=1))
    print("reference ->", OUT)


if __name__ == "__main__":
    main()
