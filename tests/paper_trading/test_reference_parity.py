"""Reconciliation with the frozen research references.

Always run (no market data needed): the frozen reference tables are internally consistent and carry the numbers the
studies saved - they were produced by the studies' own code (``research/primary_strategie/
build_paper_trading_reference.py`` and ``research/meta-labeling/solid/build_portfolio_reference.py``), not by the
engine, so they are an independent oracle.

Opt-in (they replay real history from the local caches of the research machine):

``QF_REFERENCE=1``  family A - ``a_research`` against the reference, event by event, position by position, day by
                    day, for the 10 bps and the 35 bps fee scenario (about 3 minutes).
``QF_REFERENCE=2``  additionally the research reference ``r_research`` against the portfolio-validation notebook's
                    simulator, family B's strategy parity, and real history through the live sources against the
                    replay sources (families A and B) - about an hour.
"""

import dataclasses
import json
import os

import numpy as np
import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge.paper_trading import validation as V

LEVEL = int(os.environ.get("QF_REFERENCE", "0") or 0)
A_REF = V.REFERENCE_DIR
R_REF = V.R_REFERENCE_DIR
needs_a = pytest.mark.skipif(not (A_REF / "reference.json").exists(), reason="family A reference files absent")
needs_r = pytest.mark.skipif(not (R_REF / "reference.json").exists(), reason="research reference files absent")


def _sharpe(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(365.0))


# ------------------------------------------------------------------------------------------------ frozen files
@needs_a
def test_family_a_reference_is_the_saved_study_result():
    """306 events (217 Donchian, 89 RSI); Sharpe U / D / D x P as saved by the meta-label transfer study, for both
    fee scenarios; the stress scenario re-prices the *same* decisions."""
    ref, stress = V.load_reference("primary"), V.load_reference("stress")
    ev = ref["events"]
    assert len(ev) == 306 and ev["sleeve"].value_counts().to_dict() == {"DONCHIAN": 217, "RSI": 89}
    assert ref["meta"]["events"] == 306 and ref["meta"]["budget_units"] == 14 and ref["meta"]["unit_eur"] == 10_000.0
    want = {"primary": {"U": 1.114138, "D": 1.257820, "DxP": 1.246546},
            "stress": {"U": 0.915608, "D": 1.048922, "DxP": 1.020431}}
    for scen, r in (("primary", ref), ("stress", stress)):
        for pol, g in r["daily"].groupby("policy"):
            s = _sharpe(g["ref_daily_pnl"])
            assert s == pytest.approx(r["meta"]["scenarios"][scen]["sharpe"][pol], abs=1e-12)     # file consistency
            assert s == pytest.approx(want[scen][pol], abs=5e-7)                                  # the saved figures
            assert len(g) == 974 and g["day"].is_monotonic_increasing
            assert np.allclose(g["ref_equity"], 140_000 + g["ref_daily_pnl"].cumsum(), atol=1e-6)
    a, b = ref["positions"], stress["positions"]
    assert a["ref_allocated"].equals(b["ref_allocated"]) and a["ref_qty"].equals(b["ref_qty"])   # same decisions
    assert (b["ref_entry_fee"].dropna() / a["ref_entry_fee"].dropna()).round(9).eq(3.5).all()
    # the research replay let cash go negative for D and D x P (it budgets notional, not cash)
    neg = ref["meta"]["scenarios"]["primary"]["days_cash_negative"]
    assert neg["U"] == 0 and neg["D"] > 0 and neg["DxP"] > 0
    assert ref["meta"]["scenarios"]["primary"]["min_cash_eur"]["D"] == pytest.approx(-1036.17, abs=0.01)
    # the study's own saved artifacts were checked when the reference was frozen
    chk = ref["meta"]["study_artifacts_check"]
    assert max(chk["abs diff"][k] for k in chk["abs diff"] if chk["abs diff"][k] is not None) < 1e-9
    # two D x P allocations of ~1e-15 units are float dust of the research replay: not positions
    dust = a[(a["ref_allocated"] > 0) & (a["ref_allocated"] <= 1e-9)]
    assert len(dust) == 2 and dust["ref_notional"].isna().all()


@needs_r
def test_research_reference_is_the_notebook_result():
    meta = json.loads((R_REF / "reference.json").read_text())
    assert meta["K_budget_units"] == 40 and meta["fee_bps"] == 5.0 and meta["cells_executed"] == [3, 5, 7, 10, 12]
    want = {"R-NEW-D": (0.758, 9435), "R-NEW-M": (0.929, 7940), "R-SEEN-D": (1.242, 10550), "R-SEEN-M": (1.530, 9006)}
    for key, (sharpe, trades) in want.items():
        p = meta["portfolios"][key]
        assert round(p["sharpe"], 3) == sharpe and p["trades"] == trades          # the notebook's printed table
        g, rule = p["group"], p["rule"]
        d = pd.read_parquet(R_REF / f"daily_{g}_{rule}.parquet")
        assert _sharpe(d["ref_return"]) == pytest.approx(p["sharpe"], abs=1e-12) and len(d) == 2820
        t = pd.read_parquet(R_REF / f"trades_{g}_{rule}.parquet")
        assert int((t["ref_notional"] > 0).sum()) == trades and (t["ref_scale"] <= 1.0).all()
    new = meta["portfolios"]["R-NEW-M"]["sharpe"] - meta["portfolios"]["R-NEW-D"]["sharpe"]
    seen = meta["portfolios"]["R-SEEN-M"]["sharpe"] - meta["portfolios"]["R-SEEN-D"]["sharpe"]
    assert round(new, 3) == 0.171 and round(seen, 3) == 0.288       # the corrected shared-portfolio result, not +0.07


# ------------------------------------------------------------------------------------------------ real replays
@pytest.mark.skipif(LEVEL < 1, reason="replays real history from the local caches: set QF_REFERENCE=1")
@pytest.mark.parametrize("fee, scenario", [(10.0, "primary"), (35.0, "stress")])
def test_family_a_replay_reconciles_with_the_reference(fee, scenario):
    from quant_forge.paper_trading import runtime as RT

    cfg = pt.load_named("a_research")
    if fee != cfg.cost.fee_bps:
        # in research mode the budget is on notional, so another fee re-prices the same decisions (as the study's
        # stress test did); under paper_spot the same change is a different causal run
        cfg = cfg.replace(name="a_research_fee35", cost=dataclasses.replace(cfg.cost, fee_bps=fee))
    run = RT.run_replay(cfg, n_jobs=8)
    names = {"A-U": "U", "A-D": "D", "A-M": "DxP"}
    rec = V.reconcile_reference(run.tables, V.load_reference(scenario), policy_names=names)
    s = rec["summary"]
    assert rec["ok"], f"first divergence:\n{rec['first_divergence']}\n{s[s['mismatches'] > 0].to_string()}"
    assert len(s) == 37 and int(s.loc[s["check"] == "row present on both sides", "compared"].sum()) == 306 + 918 + 2922
    ref_sh = V.load_reference(scenario)["meta"]["scenarios"][scenario]["sharpe"]
    for k, v in run.sharpe().items():
        assert v == pytest.approx(ref_sh[names[k]], abs=1e-9)
    par = V.strategy_parity(run.engine, run.history, traded_only=True)
    assert par[["mismatching trades", "missing in engine", "extra in engine"]].to_numpy().sum() == 0


@pytest.mark.skipif(LEVEL < 2, reason="long replays of real history: set QF_REFERENCE=2")
def test_research_reference_replay_reconciles_with_the_notebook_simulator():
    from quant_forge.paper_trading import runtime as RT

    cfg = pt.load_named("r_research")
    run = RT.run_replay(cfg, n_jobs=8, pit="none")
    rec = V.reconcile_portfolio_reference(run.tables, cfg)
    assert rec["ok"], f"{rec['sharpe'].to_string()}\nfirst divergence:\n{rec['first_divergence']}"
    par = V.strategy_parity(run.engine, run.history)
    assert par[["mismatching trades", "missing in engine", "extra in engine"]].to_numpy().sum() == 0, par.to_string()


@pytest.mark.skipif(LEVEL < 2, reason="long replays of real history: set QF_REFERENCE=2")
def test_family_b_virtual_trades_equal_the_batch_strategies_on_real_data():
    from quant_forge.paper_trading import runtime as RT

    cfg = pt.load_named("b_research")
    run = RT.run_replay(cfg, n_jobs=8)
    par = V.strategy_parity(run.engine, run.history)
    assert par["trades compared"].sum() > 15_000
    assert par[["mismatching trades", "missing in engine", "extra in engine"]].to_numpy().sum() == 0, par.to_string()


@pytest.mark.skipif(LEVEL < 2, reason="long replays of real history: set QF_REFERENCE=2")
@pytest.mark.parametrize("name, start, end, at_least", [("a_paper_replay", "2026-08-01", "2026-11-19", 20),
                                                        ("b_paper_replay", "2026-09-14", "2026-09-21", 15)])
def test_live_sources_equal_replay_sources_on_real_history(name, start, end, at_least, tmp_path):
    """Signals, model inputs and the track record evaluated at each decision from the engine's own buffers and
    ledger (the live service) give the opportunities, orders, fills and days of the precomputed replay sources."""
    res = V.live_sources_check(pt.load_named(name), start, end, cache_dir=tmp_path)
    assert res["info"]["opportunities"] >= at_least and res["info"]["with a probability"] >= at_least, res["info"]
    assert res["ok"], res["summary"].to_string()
