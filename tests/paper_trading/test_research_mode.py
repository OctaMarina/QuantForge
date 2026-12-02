"""research_reproduction mode on synthetic OKX-format bars: the chronological engine against the batch strategy runs,
the research cost and budget conventions, restart, and data-quality events (no market data, no artifacts needed)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge.strategy_testing import cross_venue_run

from .helpers import (START, StubFeatures, comparable, make_engine, okx_random, random_market, research_config,
                      same_records, stub_registry)


@pytest.fixture(scope="module")
def market():
    return random_market()


def _events(cfg, market, **kw):
    return list(pt.historical_events(market, cfg, start=cfg.inception, **kw))


@pytest.fixture(scope="module")
def replayed(market):
    cfg = research_config(pd.Timestamp("2024-08-01", tz="UTC"))
    eng = make_engine(cfg, market)
    pt.run_events(eng, _events(cfg, market))
    return cfg, eng


# ------------------------------------------------------------------------------------------------ strategy parity
@pytest.mark.parametrize("sleeve", ["DONCHIAN", "RSI"])
def test_engine_decisions_equal_cross_venue_run(market, replayed, sleeve):
    """Bar-by-bar decisions (anchored re-simulation on point-in-time rows) = one batch run on the full history."""
    cfg, eng = replayed
    s = cfg.sleeve(sleeve)
    ref = cross_venue_run(s.strategy, market[s.signal_stream("AAA")], market[s.exec_stream("AAA")], **s.params).trades
    ref = ref[ref["decision_time"] >= cfg.inception]
    tab = pt.engine_tables(eng.journal.records)["events"]
    tab = tab[tab["sleeve"] == sleeve]
    tab = tab[tab["strategy_entry_time"].notna()]      # an entry decided on the last bar never fills (as in the run)
    assert len(ref) > 3 and len(tab) == len(ref)
    assert list(tab["decision_time"]) == list(pd.to_datetime(ref["decision_time"], utc=True))
    assert list(tab["strategy_entry_price"]) == list(ref["entry_price"])
    closed = ref["trade_status"].eq("closed").to_numpy()
    assert list(tab["exit_decision_time"][closed]) == list(pd.to_datetime(ref["exit_decision_time"], utc=True)[closed])
    assert np.array_equal(tab["strategy_exit_price"][closed].to_numpy(), ref["exit_price"][closed].to_numpy())
    assert list(tab["exit_reason"][closed]) == list(ref["exit_reason"][closed])
    pos = pt.engine_tables(eng.journal.records)["positions"]
    u = pos[(pos["policy"] == "U") & pos["event_id"].isin(tab["event_id"])]
    assert np.array_equal(u["entry_price"].to_numpy(), tab["strategy_entry_price"].to_numpy())


def test_virtual_ledger_holds_every_strategy_trade_with_its_outcome(market, replayed):
    cfg, eng = replayed
    led = eng.ledger.frame()
    for s in cfg.sleeves:
        ref = cross_venue_run(s.strategy, market[s.signal_stream("AAA")], market[s.exec_stream("AAA")], **s.params).trades
        mine = led[(led["sleeve"] == s.key) & led["status"].ne("pending")]
        assert len(mine) == len(ref) > 5                       # history before the inception included
        closed = ref[ref["trade_status"] == "closed"]
        got = mine[mine["status"] == "closed"]
        assert np.array_equal(got["exit_price"].to_numpy(), closed["exit_price"].to_numpy())
        assert np.allclose(got["trade_return"].to_numpy(), closed["trade_return"].to_numpy(), rtol=0, atol=1e-15)
    assert led["historical"].any() and (~led["historical"]).any()


def test_fills_costs_and_cash(replayed):
    cfg, eng = replayed
    for f in eng.journal.frame("fill").to_dict("records"):
        hour = pd.Timestamp(f["time"]).hour
        assert f["book_bps"] == 3.0 + hour % 5 and f["fee_bps"] == 10.0
        base = f["notional"] if f["action"] == "entry" else f["value"]
        assert abs(f["fee"] - 1e-3 * base) < 1e-9
        assert abs(f["book"] - f["book_bps"] / 1e4 * base) < 1e-9
    for p in eng.portfolios.values():          # cash identity: capital + realised PnL - cash in open positions
        assert p.check() == []


def test_research_budget_can_drive_cash_negative_and_it_is_reported():
    """The research budget limits entry notional, not cash: after a loss the same units cost more than what is left."""
    from .helpers import ENTER, EXIT, H4, bar, okx_frame, scripted_config

    cfg = scripted_config(mode="research_reproduction", capital=1_000.0, K=1.0, fee_bps=0.0)
    hist = {("okx", "AAA-EUR", "4H"): okx_frame([100, 100], [100, 100])}
    eng = make_engine(cfg, hist)
    t0 = START + 2 * H4
    feed = [(t0, 100, 100, ENTER), (t0 + H4, 100, 50, EXIT), (t0 + 2 * H4, 50, 50, ENTER), (t0 + 3 * H4, 50, 50, 1.0)]
    for start, o, c, code in feed:
        eng.process(("bar", bar("AAA-EUR", start, o, c, code)))
        eng.process(("barrier", start + H4))
        eng.process(("quote", pt.Quote("AAA-EUR", start + H4, c, source="candle_open:4H")))
    p = eng.portfolios["P"]
    # 1 unit = EUR 1,000 bought at 100, sold at 50 (cash 500), then 1 unit = EUR 1,000 bought again: cash -500
    assert p.cash == pytest.approx(-500.0)
    neg = [r for r in eng.journal.records if r["type"] == "cash_negative"]
    assert len(neg) == 1 and neg[0]["cash_after"] == pytest.approx(-500.0)
    # the same decisions under paper_spot: the second entry is cut to the cash that exists
    cfg2 = scripted_config(capital=1_000.0, K=1.0, fee_bps=0.0)
    eng2 = make_engine(cfg2, hist)
    for start, o, c, code in feed:
        eng2.process(("bar", bar("AAA-EUR", start, o, c, code)))
        eng2.process(("barrier", start + H4))
        eng2.process(("quote", pt.Quote("AAA-EUR", start + H4, c, source="book", bid=c, ask=c, bids=[(c, 1e9)],
                                        asks=[(c, 1e9)])))
        eng2.process(("settle", start + H4))
        eng2.process(("quote", pt.Quote("AAA-EUR", start + H4, c, source="book", bid=c, ask=c, bids=[(c, 1e9)],
                                        asks=[(c, 1e9)])))
    q = eng2.portfolios["P"]
    assert q.cash == pytest.approx(0.0, abs=1e-9) and q.cash >= 0
    last = [r for r in eng2.journal.records if r["type"] == "allocation"][-1]
    assert last["binding"] == "CASH" and last["entries"][0]["reason"] == "CASH_LIMITED"
    assert last["entries"][0]["allocated"] == pytest.approx(0.5)


def test_available_cash_covers_the_modelled_costs_of_reference_price_fills():
    """``cash: available`` holds whatever the fill convention.  With reference-price fills the fee and the modelled
    book cost are charged on top of the notional, so an entry is sized to notional x (1 + cost rate) <= cash - the
    step between the research replay and ``paper_spot`` in the validation ladder."""
    import dataclasses

    from .helpers import ENTER, H4, bar, okx_frame, scripted_config

    cfg = scripted_config(mode="research_reproduction", capital=1_000.0, K=1.0, fee_bps=10.0)
    cost = dataclasses.replace(cfg.cost, book_cost="hourly_table", hourly_bps={"AAA": {str(h): 20.0 for h in range(24)}},
                               instrument_bps={"AAA": 20.0})
    hist = {("okx", "AAA-EUR", "4H"): okx_frame([100, 100], [100, 100])}
    t0 = START + 2 * H4
    out = {}
    for cash in ("unconstrained", "available"):
        c = cfg.replace(cost=cost, portfolios=tuple(dataclasses.replace(p, cash=cash) for p in cfg.portfolios))
        eng = make_engine(c, hist)
        eng.process(("bar", bar("AAA-EUR", t0, 100, 100, ENTER)))
        eng.process(("barrier", t0 + H4))
        eng.process(("quote", pt.Quote("AAA-EUR", t0 + H4, 100.0, source="candle_open:4H")))
        out[cash] = eng
    rate = (10.0 + out["available"].cost.book_bps("AAA", t0 + H4)[0]) / 1e4
    assert rate == pytest.approx(30e-4)
    # the research budget buys the whole unit and pays its costs with cash it does not have
    assert out["unconstrained"].portfolios["P"].cash == pytest.approx(-1_000.0 * rate)
    p = out["available"].portfolios["P"]
    al = [r for r in out["available"].journal.records if r["type"] == "allocation"][-1]
    assert al["binding"] == "CASH" and al["entries"][0]["reason"] == "CASH_LIMITED"
    assert al["entries"][0]["allocated"] == pytest.approx(1.0 / (1.0 + rate), rel=1e-12)
    pos = next(iter(p.positions.values()))
    assert pos.notional == pytest.approx(1_000.0 / (1.0 + rate), rel=1e-12)
    assert p.cash == pytest.approx(0.0, abs=1e-9) and p.reserved() == 0.0
    assert not [r for r in out["available"].journal.records if r["type"] == "cash_negative"]


def test_allocation_pro_rata():
    sc, room, tot, w = pt.allocate_group([1.0, 3.0], committed=12.0, budget=14.0)
    assert room == 2.0 and tot == 4.0 and sc == 0.5 and w == [0.5, 1.5]
    assert pt.allocate_group([1.0], 14.0, 14.0)[3] == [0.0]
    assert pt.allocate_group([1.0, 1.0], 0.0, 14.0)[0] == 1.0


def test_daily_and_4h_entries_at_midnight_share_one_allocation(market, replayed):
    """A daily RSI entry and a 4h Donchian entry decided at the same 00:00 UTC are one pro-rata group."""
    cfg, eng = replayed
    groups = [r for r in eng.journal.records if r["type"] == "allocation" and r["policy"] == "U"]
    mixed = [g for g in groups if {e["sleeve"] for e in g["entries"]} == {"DONCHIAN", "RSI"}]
    daily = [g for g in groups if any(e["sleeve"] == "RSI" for e in g["entries"])]
    assert daily and all(pd.Timestamp(g["clock"]).hour == 0 for g in daily)
    if mixed:                                    # both sleeves at one barrier: one record, one scale
        g = mixed[0]
        assert len({e["event_id"] for e in g["entries"]}) == len(g["entries"]) >= 2
    # each sleeve fills at the open of its own bar series (they differ at 00:00 on thin books)
    fills = eng.journal.frame("fill")
    assert set(fills["source"]) == {"candle_open:4H", "candle_open:1Dutc"}
    rsi = fills[(fills["sleeve"] == "RSI")]
    assert (rsi["source"] == "candle_open:1Dutc").all()


# ------------------------------------------------------------------------------------------------ restart
def test_restart_and_duplicates_reproduce_uninterrupted_run(market, tmp_path):
    cfg = research_config(pd.Timestamp("2024-12-01", tz="UTC"))
    ev = _events(cfg, market)
    a = make_engine(cfg, market)
    pt.run_events(a, ev)
    # stop right after a barrier that created orders: they are pending when the state is saved
    t_stop = next(pd.Timestamp(r["clock"]) for r in a.journal.records
                  if r["type"] == "order" and pd.Timestamp(r["clock"]) >= pd.Timestamp("2025-01-15", tz="UTC"))
    k = next(i for i, e in enumerate(ev) if e[0] == "barrier" and e[1] == t_stop)
    b = make_engine(cfg, market)
    pt.run_events(b, ev[:k + 1])
    assert b.pending_orders()                     # stopped between a decision and its fill
    n = len(b.journal.records)
    b.save_state(tmp_path / "state")
    c = pt.PaperTradingEngine.load_state(tmp_path / "state", cfg, {"stub": stub_registry()}, pt.LiveSignalSource(cfg),
                                         {"okx_elapsed_v1": StubFeatures()})
    bar = next(e[1] for e in reversed(ev[:k]) if e[0] == "bar")
    assert c.on_bar(bar) == "duplicate"
    assert c.on_barrier(ev[k][1]) == []
    pt.run_events(c, ev[k + 1:])
    assert same_records(comparable(a.journal.records[n:]), comparable(c.journal.records[n:]))
    assert len(comparable(a.journal.records[n:])) > 0
    for p in a.portfolios:
        assert a.portfolios[p].cash == c.portfolios[p].cash
    assert a.ledger.frame().astype(str).equals(c.ledger.frame().astype(str))


def test_state_refuses_another_configuration_or_model(market, tmp_path):
    cfg = research_config(pd.Timestamp("2025-03-01", tz="UTC"))
    eng = make_engine(cfg, market)
    eng.save_state(tmp_path / "s")
    other = cfg.replace(cost=dataclasses.replace(cfg.cost, fee_bps=35.0))
    with pytest.raises(ValueError, match="new experiment"):
        pt.PaperTradingEngine.load_state(tmp_path / "s", other, {"stub": stub_registry()}, pt.LiveSignalSource(other),
                                         {"okx_elapsed_v1": StubFeatures()})
    with pytest.raises(ValueError, match="different model file"):
        pt.PaperTradingEngine.load_state(tmp_path / "s", cfg, {"stub": stub_registry(seed=9)}, pt.LiveSignalSource(cfg),
                                         {"okx_elapsed_v1": StubFeatures()})


# ------------------------------------------------------------------------------------------------ data quality
def test_duplicate_conflicting_and_out_of_order_bars(market):
    cfg = research_config(pd.Timestamp("2025-03-01", tz="UTC"))
    eng = make_engine(cfg, market)
    bars = [e[1] for e in _events(cfg, market) if e[0] == "bar" and e[1].key == ("okx", "AAA-EUR", "4H")]
    assert eng.on_bar(bars[0]) == "appended"
    assert eng.on_bar(bars[0]) == "duplicate"
    assert eng.on_bar(dataclasses.replace(bars[0], close=bars[0].close * 1.01)) == "conflict"
    assert eng.on_bar(bars[2]) == "gap"                       # bars[1] was skipped
    assert eng.on_bar(bars[1]) == "out_of_order"              # history is append-only: a late candle is refused
    buf = eng.streams[("okx", "AAA-EUR", "4H")]
    assert buf.close_at_end(int(bars[0].end.value // 1000)) == bars[0].close
    kinds = [r["type"] for r in eng.journal.records]
    for k in ("duplicate_bar_ignored", "conflicting_bar_ignored", "gap", "out_of_order_bar_ignored"):
        assert kinds.count(k) == 1
    assert eng.counters["bars"] == 5


def test_gap_policy_raise(market):
    cfg = research_config(pd.Timestamp("2025-03-01", tz="UTC"))
    cfg = cfg.replace(data=dataclasses.replace(cfg.data, gap_policy="raise"))
    eng = make_engine(cfg, market)
    bars = [e[1] for e in _events(cfg, market) if e[0] == "bar" and e[1].key == ("okx", "AAA-EUR", "4H")]
    eng.on_bar(bars[0])
    with pytest.raises(pt.GapError):
        eng.on_bar(bars[2])


def test_gap_restarts_the_indicator_segment_like_the_batch_run(market):
    """A candle missing in the execution stream splits the strategies' segments exactly as in the batch data."""
    cfg = research_config(pd.Timestamp("2024-10-01", tz="UTC"))
    hole = pd.Timestamp("2024-11-05 08:00", tz="UTC")
    eur = market[("okx", "AAA-EUR", "4H")]
    cut = {**market, ("okx", "AAA-EUR", "4H"): eur[eur["bar_start"] != hole]}
    eng = make_engine(cfg, cut)
    pt.run_events(eng, _events(cfg, cut))
    assert eng.counters["gaps"] == 1
    s = cfg.sleeve("DONCHIAN")
    ref = cross_venue_run(s.strategy, cut[s.signal_stream("AAA")], cut[s.exec_stream("AAA")], **s.params).trades
    ref = ref[ref["decision_time"] >= cfg.inception]
    led = eng.ledger.frame()
    mine = led[(led["sleeve"] == "DONCHIAN") & (led["decision_time"] >= cfg.inception) & led["status"].ne("pending")]
    assert list(mine["decision_time"]) == list(pd.to_datetime(ref["decision_time"], utc=True))
    assert list(mine["status"].replace({"exit_decided": "closed", "open": "open_at_end", "censored": "censored_data_break"})) \
        == list(ref["trade_status"])


def test_duplicate_barrier_makes_no_second_decision(market):
    cfg = research_config(pd.Timestamp("2025-01-01", tz="UTC"))
    ev = _events(cfg, market)
    eng = make_engine(cfg, market)
    k = None
    for i, e in enumerate(ev[:4000]):
        eng.process(e)
        if e[0] == "barrier" and any(r["type"] == "decision_entry" and r["clock"] == e[1].isoformat()
                                     for r in eng.journal.records[-12:]):
            k = i
            break
    assert k is not None
    n_orders, n_rec = len(eng.orders), sum(r["type"] == "decision_entry" for r in eng.journal.records)
    assert eng.process(ev[k]) == []
    assert len(eng.orders) == n_orders
    assert sum(r["type"] == "decision_entry" for r in eng.journal.records) == n_rec
    assert eng.journal.records[-1]["type"] == "duplicate_barrier_ignored"


# ------------------------------------------------------------------------------------------------ features / costs
def test_book_walk_and_cost_model():
    assert pt.book_walk_bps([(100.0, 1000.0)], 10_000, 99.95) == pytest.approx((100 / 99.95 - 1) * 1e4)
    assert pt.book_walk_bps([(100.0, 1.0)], 10_000, 99.95) == np.inf
    cm = pt.CostModel(pt.CostConfig(fee_bps=10, book_cost="hourly_table", hourly_bps={"AAA": {"3": 7.0}},
                                    instrument_bps={"AAA": 4.0}, cap_bps=6.0))
    assert cm.book_bps("AAA", START) == (4.0, "hourly_table")                       # fallback: instrument median
    assert cm.book_bps("AAA", START + pd.Timedelta(hours=3)) == (6.0, "hourly_table")   # capped
    assert pt.CostModel(pt.CostConfig(book_cost="in_price")).book_bps("AAA", START) == (0.0, "in_price")


def test_live_feature_cache_separates_bar_types_at_midnight():
    """A 1Dutc (RSI) and a 4H (Donchian) decision at the same 00:00 must not share cached own-family features."""
    t = pd.Timestamp("2024-06-01", tz="UTC")
    usdt4 = {"AAA": okx_random(1500, "4h", "4H", 3), "BTC": okx_random(1500, "4h", "4H", 4)}
    usdt1 = {"AAA": okx_random(250, "1D", "1Dutc", 5), "BTC": okx_random(250, "1D", "1Dutc", 6)}
    cache: dict = {}
    r4 = pt.okx_meta_features_at(t, "AAA", "USDT", usdt4, None, panel_from=START, own_cache=cache, cache_tag="okx|4H")
    r1 = pt.okx_meta_features_at(t, "AAA", "USDT", usdt1, None, panel_from=START, own_cache=cache, cache_tag="okx|1Dutc")
    r1_fresh = pt.okx_meta_features_at(t, "AAA", "USDT", usdt1, None, panel_from=START)
    assert len(cache) == 4 and {k[0] for k in cache} == {"okx|4H", "okx|1Dutc"}
    assert r1.equals(r1_fresh) and not r1.equals(r4)
    # the live source builds its tag from venue and bar: the engine path cannot collide either
    cfg = research_config(pd.Timestamp("2024-06-02", tz="UTC"), assets=("AAA",))
    cfg = cfg.replace(data=dataclasses.replace(cfg.data, panels={"okx_usdt": ("AAA", "BTC")}))
    live = pt.OkxElapsedLive(cfg)

    class Mkt:
        clock = t
        streams = {("okx", "AAA-USDT", "4H"): pt.BarBuffer(("okx", "AAA-USDT", "4H"), usdt4["AAA"]),
                   ("okx", "BTC-USDT", "4H"): pt.BarBuffer(("okx", "BTC-USDT", "4H"), usdt4["BTC"]),
                   ("okx", "AAA-USDT", "1Dutc"): pt.BarBuffer(("okx", "AAA-USDT", "1Dutc"), usdt1["AAA"]),
                   ("okx", "BTC-USDT", "1Dutc"): pt.BarBuffer(("okx", "BTC-USDT", "1Dutc"), usdt1["BTC"])}

    a = live.row("AAA", "USDT", "4H", t, Mkt)
    b = live.row("AAA", "USDT", "1Dutc", t, Mkt)
    assert a.equals(r4) and b.equals(r1)
