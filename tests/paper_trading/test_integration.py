"""Deterministic end-to-end scenario: several portfolios with scarce capital, a 4-hour and a daily sleeve deciding
together at 00:00 UTC, a model-vintage boundary, a restart in the middle, and the reports - under the paper_spot
policies on synthetic books.  Then the same opportunities under the research conventions, and what differs."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge.paper_trading import reports as RP
from quant_forge.paper_trading import runtime as RT
from quant_forge.paper_trading import validation as V

from .helpers import StubFeatures, comparable, make_engine, okx_random, research_config, same_records, stub_registry

INCEPTION = pd.Timestamp("2024-08-01", tz="UTC")
BOUNDARY = pd.Timestamp("2024-11-01", tz="UTC")
ASSETS = ("AAA", "BBB", "CCC")
SCARCE = {"BUDGET_FULL", "BUDGET_CUT", "CASH_LIMITED", "CASH_NONE"}


@pytest.fixture(scope="module")
def market():
    out = {}
    for i, a in enumerate(ASSETS):
        out[("okx", f"{a}-USDT", "4H")] = okx_random(2600, "4h", "4H", 100 + i)
        e = okx_random(2600, "4h", "4H", 100 + i, scale=0.92)
        e["open"] *= 1.0005
        out[("okx", f"{a}-EUR", "4H")] = e
        out[("okx", f"{a}-EUR", "1Dutc")] = okx_random(433, "1D", "1Dutc", 200 + i, scale=0.92)
    return out


def registry():
    return stub_registry(vintages=(("2024-01-01", BOUNDARY.isoformat()), (BOUNDARY.isoformat(), "2030-01-01")),
                         slopes=[0.05, 0.6])


def paper_cfg():
    base = research_config(INCEPTION, assets=ASSETS)
    ports = tuple(pt.PortfolioConfig(k, r, 20_000.0, budget_units=2.0, cash="available", group=g)
                  for k, r, g in (("X-U", "U", "X"), ("X-D", "D", "X"), ("X-M", "DxP", "X"), ("Y-D", "D", "Y")))
    rules = {f"{a}-EUR": {"lot": 1e-4, "min_size": 1e-2, "tick": 0.01, "max_market_quote": 1e9} for a in ASSETS}
    return base.replace(
        name="integration_paper", mode="paper_spot", portfolios=ports,
        cost=dataclasses.replace(base.cost, book_cost="in_price", fee_mode="received_currency"),
        execution=pt.ExecutionConfig(fill_source="book", allocation="after_exits", max_entry_delay="15min",
                                     enforce_instrument_rules=True, instruments=rules, reserve_pct=5.0,
                                     min_order_quote=5.0),
        models={"stub": pt.ModelSetConfig("stub", recipe="lr_frequency_v1", policy="latest")})


def research_cfg():
    c = paper_cfg()
    ports = tuple(dataclasses.replace(p, cash="unconstrained") for p in c.portfolios)
    return c.replace(name="integration_research", mode="research_reproduction", portfolios=ports,
                     cost=dataclasses.replace(c.cost, book_cost="hourly_table", fee_mode="quote_on_notional"),
                     execution=pt.ExecutionConfig(fill_source="candle_open", allocation="at_decision"))


def run(cfg, market, journal=None, stop=None):
    eng = make_engine(cfg, market, models={"stub": registry()}, features={"okx_elapsed_v1": StubFeatures()},
                      journal=journal)
    ev = list(pt.historical_events(market, cfg, start=cfg.inception))
    pt.run_events(eng, ev, stop=stop)
    return eng, ev


@pytest.fixture(scope="module")
def paper(market, tmp_path_factory):
    state = tmp_path_factory.mktemp("paper")
    eng, ev = run(paper_cfg(), market, journal=state / "journal.jsonl")
    RT.write_run_files(eng, state)
    return eng, ev, state


def test_scenario_is_what_it_claims_to_be(paper):
    eng, ev, _ = paper
    recs = eng.journal.records
    al = [r for r in recs if r["type"] == "allocation"]
    reasons = {e["reason"] for r in al for e in r["entries"]}
    assert "ACCEPTED" in reasons and (SCARCE & reasons)                                    # capital is scarce
    mixed = [r for r in al if {e["sleeve"] for e in r["entries"]} == {"DONCHIAN", "RSI"}]
    assert mixed and all(pd.Timestamp(r["clock"]).hour == 0 for r in mixed)                 # 4h + daily at 00:00 UTC
    vint = {r["model_vintage"] for r in recs if r["type"] == "decision_entry"}
    assert vint == {"M@2024-01-01", f"M@{BOUNDARY:%Y-%m-%d}"}                              # both sides of the boundary
    before = [r for r in recs if r["type"] == "decision_entry" and pd.Timestamp(r["decision_time"]) < BOUNDARY]
    assert all(r["model_vintage"] == "M@2024-01-01" for r in before)
    assert len({r["event_id"] for r in recs if r["type"] == "decision_entry"}) >= 60


def test_accounting_invariants_hold_for_every_portfolio(paper):
    eng, _, _ = paper
    t = pt.engine_tables(eng.journal.records)
    assert eng.health["accounting"] == [] and not len(t["warnings"][t["warnings"]["type"] == "accounting_failure"])
    for key, p in eng.portfolios.items():
        assert p.check() == []
        d = t["daily"][t["daily"]["policy"] == key]
        assert (d["cash"] >= -1e-9).all() and (d["reserved"] >= 0).all()
        # equity = starting balance + cumulative daily PnL; the last equity = cash + positions at the last marks
        assert np.allclose(d["equity"].to_numpy(), p.capital + d["daily_pnl"].cumsum().to_numpy(), atol=1e-6)
        assert np.allclose(d["equity"], d["cash"] + d["positions_value"], atol=1e-9)
        # realised PnL = sum of the closed trades' PnL; fees and slippage are positive and separate
        pos = t["positions"][(t["positions"]["policy"] == key) & t["positions"]["exit_trade_pnl"].notna()]
        assert p.realized == pytest.approx(pos["exit_trade_pnl"].sum(), abs=1e-6)
        assert p.fees > 0 and p.slippage > 0 and p.book_costs == 0.0
        # exposure never exceeds what the budget allows: K = 2 units of 10,000 on entry notional
        assert d["committed_units"].max() <= p.budget + 1e-9
        fills = t["fills"][t["fills"]["portfolio"] == key]
        buys = fills[fills["action"] == "entry"]
        assert (buys["price"] >= buys["mid"]).all() and (fills.loc[fills["action"] == "exit", "price"]
                                                         <= fills.loc[fills["action"] == "exit", "mid"]).all()
    # portfolios of one group saw the same opportunities
    pos = t["positions"]
    for a, b in (("X-U", "X-D"), ("X-D", "X-M"), ("X-D", "Y-D")):
        assert set(pos.loc[pos["policy"] == a, "event_id"]) == set(pos.loc[pos["policy"] == b, "event_id"])
    # two portfolios with the same rule and capital are the same portfolio, although they are separate accounts
    x, y = eng.portfolios["X-D"], eng.portfolios["Y-D"]
    assert (x.cash, x.realized, x.fees) == (y.cash, y.realized, y.fees) and x is not y


def test_restart_at_the_model_boundary_reproduces_the_uninterrupted_run(market, paper, tmp_path):
    full, ev, _ = paper
    cfg = paper_cfg()
    k = next(i for i, e in enumerate(ev) if e[0] == "barrier" and e[1] >= BOUNDARY - pd.Timedelta(hours=4))
    b, _ = run(cfg, market, stop=lambda i, e, eng: i == k)
    assert any(p.positions for p in b.portfolios.values())
    n = len(b.journal.records)
    b.save_state(tmp_path / "s")
    c = pt.PaperTradingEngine.load_state(tmp_path / "s", cfg, {"stub": registry()}, pt.LiveSignalSource(cfg),
                                         {"okx_elapsed_v1": StubFeatures()})
    pt.run_events(c, ev[k + 1:])
    assert same_records(comparable(full.journal.records[n:]), comparable(c.journal.records[n:]))
    assert {k_: p.cash for k_, p in full.portfolios.items()} == {k_: p.cash for k_, p in c.portfolios.items()}
    after = [r for r in c.journal.records[n:] if r["type"] == "decision_entry"]
    assert after and {r["model_vintage"] for r in after} == {f"M@{BOUNDARY:%Y-%m-%d}"}


def test_reports_from_the_persisted_run(paper):
    eng, _, state = paper
    out = RP.write_report(state, n_boot=200)
    for f in ("report.md", "summary.json", "performance.csv", "opportunities.csv", "model_coverage.csv",
              "comparisons.csv", "by_sleeve.csv", "by_asset.csv", "by_month.csv", "daily.csv"):
        assert (out / f).exists(), f
    rep = RP.build_report(pt.Journal.read(state / "journal.jsonl"), paper_cfg(), n_boot=200)
    perf = rep["performance"]
    assert list(perf.index) == ["X-U", "X-D", "X-M", "Y-D"]
    for key, p in eng.portfolios.items():
        r = perf.loc[key]
        assert r["final equity"] == pytest.approx(p.snapshots[-1]["equity"]) and r["net PnL"] == pytest.approx(
            p.snapshots[-1]["equity"] - p.capital)
        last = p.snapshots[-1]                           # the report is as of the last daily mark
        assert r["days cash < 0"] == 0 and r["fees"] == pytest.approx(last["fees"]) and r["modelled book cost"] == 0.0
        assert r["execution cost total"] == pytest.approx(last["fees"] + last["slippage"])
        assert 0 < last["fees"] <= p.fees
        assert r["max drawdown % of peak equity"] <= 0 and r["max drawdown / budget"] <= 0
        # the two drawdowns are different numbers: % of the equity peak vs currency over the fixed budget
        assert r["max drawdown % of peak equity"] / 100 != pytest.approx(r["max drawdown / budget"], rel=1e-3)
    opp = rep["opportunities"]
    assert (opp["opportunities"] == opp["opportunities"].iloc[0]).all()                 # shared opportunity set
    assert opp.loc["X-U", [c for c in opp.columns if c in SCARCE]].sum() > 0 and "ACCEPTED" in opp.columns
    assert (opp[[c for c in opp.columns if c in ("ACCEPTED", "BUDGET_CUT", "CASH_LIMITED")]].sum(axis=1)
            == opp["entry orders"]).all()
    cov = rep["model_coverage"]
    assert (cov["coverage %"] == 100).all() and "M@2024-01-01" in cov.loc["RSI", "vintages used"]
    cmp = rep["comparisons"]
    assert list(cmp.index) == ["X-M − X-D", "X-D − X-U"]                                 # never across groups
    assert cmp["reading"].str.startswith("inadequate sample").all()                     # ~220 days: no conclusion
    assert np.isfinite(cmp["CI low"]).all() and (cmp["common days"] == cmp["common days"].iloc[0]).all()
    by = rep["by_sleeve"]
    for key, p in eng.portfolios.items():
        assert by.loc["(closed trades total)", key] == pytest.approx(p.realized, abs=1e-6)
        assert by.loc["(net PnL)", key] == pytest.approx(p.snapshots[-1]["equity"] - p.capital)
        assert by.loc[["DONCHIAN", "RSI"], key].sum() == pytest.approx(p.realized, abs=1e-6)
    assert rep["by_asset"].loc[list(ASSETS), "X-D"].sum() == pytest.approx(eng.portfolios["X-D"].realized, abs=1e-6)
    md = (out / "report.md").read_text()
    assert "inadequate sample" in md and "max drawdown % of peak equity" in md and "X-M − X-D" in md
    assert json.loads((out / "summary.json").read_text())["fingerprint"] == paper_cfg().fingerprint()


def test_the_open_order_index_is_only_an_index(market, paper, monkeypatch):
    """The engine keeps an index of pending and partly filled orders instead of scanning every order ever created on
    each quote.  The scenario replayed with the plain scan gives the same journal, record for record."""
    eng, _, _ = paper
    assert len(eng.orders) > 200 and len(eng._open_idx) <= len(eng.pending_orders()) + 50
    monkeypatch.setattr(pt.PaperTradingEngine, "_open_orders",
                        lambda self: [o for o in self.orders.values() if o.open])
    scan, _ = run(paper_cfg(), market)
    kinds = ("decision_entry", "decision_exit", "allocation", "order", "fill", "snapshot", "order_expired",
             "order_rejected", "order_cancelled", "order_remainder_dropped")
    a, b = comparable(eng.journal.records, kinds), comparable(scan.journal.records, kinds)
    assert len(a) == len(b) > 1000 and same_records(a, b)


@pytest.mark.parametrize("n_inputs", [0, 3])
def test_report_of_a_run_younger_than_one_day(market, tmp_path, n_inputs):
    """`report` on the first day of a paper run - initialised, perhaps a few inputs, no daily snapshot yet - writes a
    report that says so instead of failing."""
    cfg = paper_cfg()
    eng, _ = run(cfg, market, journal=tmp_path / "journal.jsonl", stop=lambda i, ev, e: i + 1 >= n_inputs)
    if n_inputs == 0:                                    # `stop` is consulted after an input: start a fresh engine
        (tmp_path / "journal.jsonl").unlink()
        eng = make_engine(cfg, market, models={"stub": registry()}, features={"okx_elapsed_v1": StubFeatures()},
                          journal=tmp_path / "journal.jsonl")
    assert all(not p.snapshots for p in eng.portfolios.values())
    RT.write_run_files(eng, tmp_path)
    out = RP.write_report(tmp_path, n_boot=50)
    md = (out / "report.md").read_text()
    assert "No daily snapshot yet" in md and "integration_paper" in md
    summ = json.loads((out / "summary.json").read_text())
    assert {k: v["days"] for k, v in summ["performance"].items()} == {p.key: 0 for p in cfg.portfolios}
    assert all(v["starting balance"] == 20_000.0 for v in summ["performance"].values())
    rep = RP.build_report(pt.Journal.read(tmp_path / "journal.jsonl"), cfg, n_boot=50)
    assert rep["comparisons"]["reading"].str.startswith("inadequate sample (0 days").all()


def test_paper_policies_against_the_research_conventions_on_the_same_opportunities(market, paper):
    """The research run of the same opportunities lets cash go negative; the paper run does not, and the difference
    in allocations is reported per opportunity - never hidden in a tolerance."""
    p_eng, _, _ = paper
    r_eng, _ = run(research_cfg(), market)
    tp, tr = pt.engine_tables(p_eng.journal.records), pt.engine_tables(r_eng.journal.records)
    # same primary opportunities, same model inputs and probabilities
    ep, er = tp["events"].set_index("event_id"), tr["events"].set_index("event_id")
    assert list(ep.index) == list(er.index)
    assert ep["p"].equals(er["p"]) and ep["inputs_sha"].equals(er["inputs_sha"]) and ep["req_X-D"].equals(er["req_X-D"])
    assert V.strategy_parity(p_eng, market, traded_only=True)["mismatching trades"].sum() == 0
    cmp = V.compare_runs(tr, tp, names=("research", "paper"))
    assert (cmp["portfolios"]["days cash < 0 paper"] == 0).all()
    assert (cmp["portfolios"]["days cash < 0 research"] > 0).any()                     # the unrealistic assumption
    assert (cmp["portfolios"][["only in research", "only in paper", "different size"]].sum(axis=1) > 0).all()
    assert len(cmp["events"]) > 0 and {"allocated_research", "allocated_paper", "reason_paper"} <= set(cmp["events"].columns)
    assert (cmp["portfolios"]["min cash paper"] >= -1e-9).all()
