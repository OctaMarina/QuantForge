"""paper_spot policies on scripted decisions: every number below is derived by hand in the test, not by the engine.

Set-up of most tests: one instrument ``AAA-EUR`` on 4H bars, starting balance EUR 1,000, K = 4 (fixed unit EUR 250),
taker fee 10 bps charged in the received currency, lot 0.001, minimum size 0.01.  A bar whose volume is ``ENTER`` /
``EXIT`` is the scripted strategy's entry / exit signal; orders are filled from the books the test delivers.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from quant_forge import paper_trading as pt

from .helpers import ENTER, EXIT, H4, START, bar, book, make_engine, okx_frame, scripted_config

T0 = START + 2 * H4          # inception: two warm-up bars before it


def warm(assets=("AAA",), codes=(1.0, 1.0), px=100.0):
    return {("okx", f"{a}-EUR", "4H"): okx_frame([px] * len(codes), [px] * len(codes), codes) for a in assets}


def step(eng, t, bars, *, settle=True, available_at=None):
    """Deliver the bars closing at ``t``, the barrier and (optionally) the settle."""
    for b in bars:
        eng.process(("bar", b))
    eng.process(("barrier", t, available_at) if available_at is not None else ("barrier", t))
    if settle:
        eng.process(("settle", t))


def fills(eng, portfolio=None):
    return [r for r in eng.journal.records if r["type"] == "fill" and (portfolio is None or r["portfolio"] == portfolio)]


def reasons(eng, portfolio="P"):
    return [e["reason"] for r in eng.journal.records if r["type"] == "allocation" and r["policy"] == portfolio
            for e in r["entries"]]


# ------------------------------------------------------------------------------------------------ one round trip
def test_round_trip_cash_fee_and_lot_rounding_by_hand():
    cfg = scripted_config()
    eng = make_engine(cfg, warm())
    p = eng.portfolios["P"]
    # entry signal on the bar 08:00-12:00, decided at 12:00
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    (o,) = eng.pending_orders()
    assert (o.action, o.notional, o.reserved, p.available_cash()) == ("entry", 250.0, 250.0, 750.0)
    eng.process(("quote", book("AAA-EUR", T0 + H4 + pd.Timedelta(seconds=5), 99.5, 100.5)))
    # buy EUR 250 at the ask 100.5: 2.48756.. -> lot 0.001 -> 2.487 AAA for 249.9435; fee 0.1 % in AAA
    f = fills(eng)[-1]
    assert f["price"] == 100.5 and f["qty"] == pytest.approx(2.487, abs=1e-12)
    assert f["notional"] == pytest.approx(249.9435, abs=1e-9) and f["fee_ccy"] == "base"
    assert f["fee_base"] == pytest.approx(0.002487, abs=1e-12)
    pos = p.positions[o.event_id]
    assert pos.qty == pytest.approx(2.484513, abs=1e-12)
    assert p.cash == pytest.approx(1000 - 249.9435, abs=1e-9) and p.reserved() == 0.0
    # the spread is in the price and is not charged again: cost vs mid 100 = 0.5 % of 249.9435
    assert f["book_bps"] == 0.0 and f["slippage"] == pytest.approx(249.9435 * 0.005, abs=1e-9)
    # exit signal on the next bar, decided at 16:00; sell 2.484 (lot) at the bid 110, fee 0.1 % in EUR
    step(eng, T0 + 2 * H4, [bar("AAA-EUR", T0 + H4, 100, 110, EXIT)])
    eng.process(("quote", book("AAA-EUR", T0 + 2 * H4 + pd.Timedelta(seconds=3), 110.0, 111.0)))
    x = fills(eng)[-1]
    assert x["action"] == "exit" and x["qty"] == pytest.approx(2.484, abs=1e-12)
    assert x["value"] == pytest.approx(273.24, abs=1e-9) and x["fee"] == pytest.approx(0.27324, abs=1e-9)
    assert p.cash == pytest.approx(1000 - 249.9435 + 273.24 - 0.27324, abs=1e-9)
    assert p.realized == pytest.approx(273.24 - 0.27324 - 249.9435, abs=1e-9)
    assert p.dust == {"AAA-EUR": pytest.approx(0.000513, abs=1e-12)} and not p.positions
    assert p.check() == [] and eng.health["accounting"] == []


def test_fee_in_quote_mode_is_charged_on_top_and_reserved():
    cfg = scripted_config()
    cfg = cfg.replace(cost=dataclasses.replace(cfg.cost, fee_mode="quote_on_notional"))
    eng = make_engine(cfg, warm())
    p = eng.portfolios["P"]
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    (o,) = eng.pending_orders()
    assert o.reserved == pytest.approx(250 * 1.001)
    eng.process(("quote", book("AAA-EUR", T0 + H4, 99.5, 100.0)))
    pos = p.positions[o.event_id]
    assert pos.qty == pytest.approx(2.5) and p.cash == pytest.approx(1000 - 250 - 0.25)


# ------------------------------------------------------------------------------------------------ affordability
def test_simultaneous_entries_are_cut_pro_rata_by_available_cash():
    """Four entries of EUR 250 with a 5 % exchange reservation need 1,050 > 1,000: one common scale."""
    assets = ("AAA", "BBB", "CCC", "DDD")
    cfg = scripted_config(assets=assets)
    cfg = cfg.replace(execution=dataclasses.replace(cfg.execution, reserve_pct=5.0))
    eng = make_engine(cfg, warm(assets))
    step(eng, T0 + H4, [bar(f"{a}-EUR", T0, 100, 100, ENTER) for a in assets])
    al = [r for r in eng.journal.records if r["type"] == "allocation"][-1]
    assert al["binding"] == "CASH" and al["scale"] == pytest.approx(1000 / 1050)
    assert [e["reason"] for e in al["entries"]] == ["CASH_LIMITED"] * 4
    assert [e["allocated"] for e in al["entries"]] == pytest.approx([1000 / 1050] * 4)
    p = eng.portfolios["P"]
    assert p.reserved() == pytest.approx(1000.0) and p.available_cash() == pytest.approx(0.0, abs=1e-9)
    for a in assets:
        eng.process(("quote", book(f"{a}-EUR", T0 + H4, 99.0, 100.0)))
    assert p.cash >= 0 and len(p.positions) == 4
    assert p.cash == pytest.approx(1000 - 4 * 238.0, abs=1e-6)          # 238.095.. -> 2.380 AAA at 100 each


def test_allocation_does_not_depend_on_the_order_of_assets_or_events():
    assets = ("AAA", "BBB", "CCC", "DDD", "EEE")

    def run(order):
        cfg = scripted_config(assets=tuple(order), capital=1_000.0, K=4.0)
        eng = make_engine(cfg, warm(order))
        step(eng, T0 + H4, [bar(f"{a}-EUR", T0, 100, 100, ENTER) for a in order])
        for a in order:
            eng.process(("quote", book(f"{a}-EUR", T0 + H4, 99.0, 100.0)))
        p = eng.portfolios["P"]
        return {x.asset: (x.units, x.notional, x.qty) for x in p.positions.values()}, p.cash

    a, cash_a = run(assets)
    b, cash_b = run(assets[::-1])
    c, cash_c = run(("CCC", "AAA", "EEE", "BBB", "DDD"))
    assert a == b == c and cash_a == cash_b == cash_c
    assert all(u == pytest.approx(0.8) for u, _, _ in a.values())        # 5 requests of 1 unit, budget K = 4


def test_price_change_after_the_decision_changes_quantity_never_cash_and_can_fall_below_the_minimum():
    cfg = scripted_config()
    eng = make_engine(cfg, warm())
    p = eng.portfolios["P"]
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    # the ask doubled between the decision and the fill: the order still spends at most EUR 250
    eng.process(("quote", book("AAA-EUR", T0 + H4, 199.0, 200.0)))
    f = fills(eng)[-1]
    assert f["qty"] == pytest.approx(1.25) and p.cash == pytest.approx(750.0)
    # second asset-less scenario: the price is so high that EUR 250 buys less than the minimum size 0.01
    eng2 = make_engine(cfg, warm())
    step(eng2, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    eng2.process(("quote", book("AAA-EUR", T0 + H4, 29_990.0, 30_000.0)))
    q = eng2.portfolios["P"]
    assert not fills(eng2) and q.cash == 1000.0 and q.reserved() == 0.0 and not q.pending_entry_units
    rej = [r for r in eng2.journal.records if r["type"] == "order_rejected"]
    assert len(rej) == 1 and "minimum size" in rej[0]["reason"] and rej[0]["released_cash"] == 250.0


def test_entry_below_the_minimum_at_the_decision_is_not_ordered():
    cfg = scripted_config(capital=100.0, K=4.0)             # unit EUR 25; at a mark of 30,000 that is 0.00083 < 0.01
    eng = make_engine(cfg, warm(px=30_000.0))
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 30_000, 30_000, ENTER)])
    assert reasons(eng) == ["MIN_SIZE"] and not eng.pending_orders() and eng.portfolios["P"].reserved() == 0.0


# ------------------------------------------------------------------------------------------------ depth, partial fills
def test_partial_fills_reservation_release_and_expiry():
    cfg = scripted_config()
    eng = make_engine(cfg, warm())
    p = eng.portfolios["P"]
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    (o,) = eng.pending_orders()
    t = T0 + H4
    eng.process(("quote", book("AAA-EUR", t + pd.Timedelta(seconds=1), 99.0, 100.0, ask_sz=1.0)))   # only 1 AAA offered
    assert o.status == "partial" and o.filled_notional == pytest.approx(100.0)
    assert p.cash == pytest.approx(900.0) and p.reserved() == pytest.approx(150.0)
    assert p.committed_units() == pytest.approx(1.0)        # 0.4 units held + 0.6 still waiting
    eng.process(("quote", book("AAA-EUR", t + pd.Timedelta(minutes=5), 100.0, 101.0, ask_sz=0.5)))  # 0.5 more at 101
    assert o.status == "partial" and o.filled_notional == pytest.approx(150.5) and o.n_fills == 2
    pos = p.positions[o.event_id]
    assert pos.qty == pytest.approx(1.5 * 0.999) and pos.entry_price == pytest.approx(150.5 / 1.5)
    # 20 minutes after the decision the rest (EUR 99.5) expires: reservation and units are released
    eng.process(("quote", book("AAA-EUR", t + pd.Timedelta(minutes=20), 100.0, 101.0)))
    assert o.status == "expired" and p.reserved() == 0.0 and p.cash == pytest.approx(849.5)
    assert p.committed_units() == pytest.approx(150.5 / 250)
    assert [r["type"] for r in eng.journal.records if r["type"].startswith("order_")] == ["order_expired"]
    assert p.check() == []


def test_depth_policy_reject_trades_nothing():
    cfg = scripted_config()
    cfg = cfg.replace(execution=dataclasses.replace(cfg.execution, on_insufficient_depth="reject"))
    eng = make_engine(cfg, warm())
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    eng.process(("quote", book("AAA-EUR", T0 + H4, 99.0, 100.0, ask_sz=1.0)))
    p = eng.portfolios["P"]
    assert not fills(eng) and p.cash == 1000.0 and p.reserved() == 0.0 and not eng.pending_orders()
    assert [r["type"] for r in eng.journal.records if r["type"].startswith("order_")] == ["order_rejected"]


def _reject_cfg(sleeves=("S1", "S2", "S3"), portfolios=(("P", "U"),), rules=None, K=4.0, capital=1_000.0):
    cfg = scripted_config(sleeves=sleeves, portfolios=portfolios, rules=rules, K=K, capital=capital)
    return cfg.replace(execution=dataclasses.replace(cfg.execution, on_insufficient_depth="reject"))


def test_rejected_order_gives_back_only_its_own_depth():
    """Policy ``reject``, one observed ask ladder of 4 AAA at 100, three orders of EUR 250 (2.5 AAA each) of one
    portfolio.  The first is filled (1.5 AAA left), the second cannot be filled completely and is rejected, and the
    third finds the 1.5 AAA the first one left - not the 4 AAA of the untouched book - and is rejected as well.
    A portfolio can never buy more from one observation than the observation held."""
    eng = make_engine(_reject_cfg(portfolios=(("P", "U"), ("Q", "U"))), warm())
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    assert sorted(o.sleeve for o in eng.pending_orders() if o.portfolio == "P") == ["S1", "S2", "S3"]
    eng.process(("quote", book("AAA-EUR", T0 + H4, 99.0, 100.0, asks=[(100.0, 4.0)])))
    for key in ("P", "Q"):                                    # each portfolio has its own copy of the book
        f = fills(eng, key)
        assert [r["sleeve"] for r in f] == ["S1"] and f[0]["qty"] == pytest.approx(2.5) and f[0]["price"] == 100.0
        assert sum(r["qty"] for r in f) <= 4.0
        rej = [r for r in eng.journal.records if r["type"] == "order_rejected" and r["portfolio"] == key]
        assert len(rej) == 2 and all("depth" in r["reason"] for r in rej)
        p = eng.portfolios[key]
        assert p.cash == pytest.approx(750.0) and p.reserved() == 0.0 and len(p.positions) == 1
        assert p.committed_units() == pytest.approx(1.0) and p.check() == []
    assert not eng.pending_orders()


def test_rejected_order_gives_back_every_child_slice_and_nothing_else():
    """The same with a maximum market amount of EUR 100: every order is three child orders.  The rejected attempt
    had already taken 1.0 + 0.5 AAA with its first two children; all of that - and only that - returns to the
    book, so a later order that fits into what the first order left is filled from exactly that remainder."""
    rules = {"lot": 0.001, "min_size": 0.01, "tick": 0.01, "max_market_quote": 100.0}
    cfg = _reject_cfg(sleeves=("S1", "S2"), rules=rules)
    eng = make_engine(cfg, warm())
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    t = T0 + H4 + pd.Timedelta(seconds=1)
    q = book("AAA-EUR", t, 99.0, 100.0, asks=[(100.0, 4.0), (120.0, 0.2)])     # 4.2 AAA in two levels
    eng.process(("quote", q))
    a, b = sorted(eng.orders.values(), key=lambda o: o.order_id)
    assert a.status == "filled" and a.fill["child_orders"] == 3 and a.fill["qty"] == pytest.approx(2.5)
    assert b.status == "rejected" and b.filled_notional == 0.0               # 1.5 @ 100 + 0.2 @ 120 < EUR 250
    # what the observation still holds for this portfolio: 1.5 AAA at 100 and 0.2 at 120, exactly
    left = eng._depth_book("P", q)
    assert list(left.remaining("asks")) == [(100.0, pytest.approx(1.5)), (120.0, pytest.approx(0.2))]
    p = eng.portfolios["P"]
    assert p.cash == pytest.approx(750.0) and p.reserved() == 0.0 and p.check() == []


def test_exit_waits_for_depth_and_is_filled_in_parts():
    cfg = scripted_config()
    eng = make_engine(cfg, warm())
    p = eng.portfolios["P"]
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    eng.process(("quote", book("AAA-EUR", T0 + H4, 99.0, 100.0)))            # 2.5 AAA, 2.4975 net of the fee
    step(eng, T0 + 2 * H4, [bar("AAA-EUR", T0 + H4, 100, 100, EXIT)])
    t = T0 + 2 * H4
    eng.process(("quote", book("AAA-EUR", t, 100.0, 101.0, bid_sz=1.0)))     # only 1 AAA bid
    (x,) = [o for o in eng.pending_orders() if o.action == "exit"]
    assert x.status == "partial" and next(iter(p.positions.values())).qty == pytest.approx(1.4975)
    assert p.realized == pytest.approx(100 * 0.999 - 250 * 1.0 / 2.4975, abs=1e-9)
    eng.process(("quote", book("AAA-EUR", t + pd.Timedelta(hours=3), 90.0, 91.0)))       # hours later: still valid
    assert x.status == "filled" and not p.positions and p.dust["AAA-EUR"] == pytest.approx(0.0005)
    assert p.cash == pytest.approx(750 + 99.9 + 1.497 * 90 * 0.999, abs=1e-9) and p.check() == []


def test_orders_of_one_portfolio_share_depth_and_portfolios_do_not():
    """Two sleeves buy the same instrument at the same barrier: inside a portfolio the second order gets what the
    first left; another portfolio sees the untouched book."""
    cfg = scripted_config(sleeves=("S1", "S2"), portfolios=(("P", "U"), ("Q", "U")))
    eng = make_engine(cfg, warm())
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    asks = [(100.0, 3.0), (110.0, 100.0)]
    eng.process(("quote", book("AAA-EUR", T0 + H4, 99.0, 100.0, asks=asks)))
    for key in ("P", "Q"):
        f = sorted(fills(eng, key), key=lambda r: r["order_id"])
        assert [r["sleeve"] for r in f] == ["S1", "S2"]
        assert f[0]["price"] == 100.0 and f[0]["qty"] == pytest.approx(2.5)                 # 250 at 100
        # 0.5 left at 100, the rest at 110: 50 + 200 -> 0.5 + 1.818 (lot) = 2.318
        assert f[1]["qty"] == pytest.approx(2.318) and f[1]["notional"] == pytest.approx(50 + 1.818 * 110)
    assert eng.portfolios["P"].cash == eng.portfolios["Q"].cash


def test_changing_one_portfolio_does_not_change_another():
    def run(q_capital):
        cfg = scripted_config(sleeves=("S1", "S2"), portfolios=(("P", "U"), ("Q", "U")))
        ports = (cfg.portfolios[0], dataclasses.replace(cfg.portfolios[1], capital=q_capital, group="other"))
        eng = make_engine(cfg.replace(portfolios=ports), warm())
        step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
        eng.process(("quote", book("AAA-EUR", T0 + H4, 99.0, 100.0, asks=[(100.0, 3.0), (110.0, 100.0)])))
        step(eng, T0 + 2 * H4, [bar("AAA-EUR", T0 + H4, 100, 105, EXIT)])
        eng.process(("quote", book("AAA-EUR", T0 + 2 * H4, 104.0, 105.0, bids=[(104.0, 2.0), (90.0, 100.0)])))
        p = eng.portfolios["P"]
        return p.cash, p.realized, [(f["order_id"][0], f["price"], f["qty"]) for f in fills(eng, "P")]

    assert run(1_000.0) == run(50_000.0) == run(40.0)


# ------------------------------------------------------------------------------------------------ time
def test_delayed_availability_cannot_produce_an_earlier_fill_and_stale_books_are_ignored():
    cfg = scripted_config()
    cfg = cfg.replace(execution=dataclasses.replace(cfg.execution, max_quote_age="10s", min_latency="2s"))
    eng = make_engine(cfg, warm())
    t = T0 + H4
    late = t + pd.Timedelta(seconds=40)                      # the candle arrived 40 s after its close
    step(eng, t, [bar("AAA-EUR", T0, 100, 100, ENTER, received=late)], available_at=late)
    (o,) = eng.pending_orders()
    assert o.available_at == late + pd.Timedelta(seconds=2)
    # a book observed before the decision was available does not fill, even if it is delivered afterwards
    eng.process(("quote", book("AAA-EUR", t + pd.Timedelta(seconds=10), 99.0, 100.0)))
    assert o.status == "pending" and not fills(eng)
    # a stale book (received 30 s after its event time) is not used
    ts = late + pd.Timedelta(seconds=5)
    eng.process(("quote", book("AAA-EUR", ts, 99.0, 100.0, received=ts + pd.Timedelta(seconds=30))))
    assert o.status == "pending" and eng.counters["stale_quotes"] == 1
    eng.process(("quote", book("AAA-EUR", ts, 99.0, 100.0, received=ts + pd.Timedelta(seconds=1))))
    assert o.status == "filled" and pd.Timestamp(fills(eng)[-1]["time"]) >= o.available_at


def test_a_decision_that_arrives_too_late_is_recorded_but_not_traded():
    cfg = scripted_config()
    cfg = cfg.replace(execution=dataclasses.replace(cfg.execution, max_decision_age="30min"))
    eng = make_engine(cfg, warm())
    t = T0 + H4
    step(eng, t, [bar("AAA-EUR", T0, 100, 100, ENTER)], available_at=t + pd.Timedelta(hours=2))
    assert reasons(eng) == ["LATE_DATA"] and not eng.pending_orders()
    assert eng.ledger.rows and next(iter(eng.ledger.rows.values()))["status"] == "pending"   # the strategy's own trade


def test_exit_decided_before_the_entry_filled_cancels_the_entry():
    cfg = scripted_config()
    eng = make_engine(cfg, warm())
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    step(eng, T0 + 2 * H4, [bar("AAA-EUR", T0 + H4, 100, 100, EXIT)])          # no book was ever delivered
    p = eng.portfolios["P"]
    kinds = [r["type"] for r in eng.journal.records if r["type"].startswith("order_")]
    assert kinds in (["order_expired"], ["order_cancelled"]) and p.cash == 1000.0 and p.reserved() == 0.0
    assert not eng.pending_orders() and not p.positions


# ------------------------------------------------------------------------------------------------ strategy vs portfolio
def test_strategy_state_does_not_depend_on_what_portfolios_accept():
    """The strategy's own trades are the same whether a portfolio fills fully, partly or not at all."""
    codes = [1, ENTER, 1, EXIT, ENTER, 1, 1, EXIT, 1, ENTER, EXIT, 1]
    closes = [100, 101, 103, 102, 104, 108, 107, 109, 108, 110, 111, 110]

    def run(capital, ask_sz):
        cfg = scripted_config(capital=capital)
        eng = make_engine(cfg, warm())
        for i, (c, k) in enumerate(zip(closes, codes)):
            t = T0 + (i + 1) * H4
            step(eng, t, [bar("AAA-EUR", t - H4, closes[i - 1] if i else 100, c, k)])
            eng.process(("quote", book("AAA-EUR", t, c - 0.5, c + 0.5, ask_sz=ask_sz)))
        led = eng.ledger.frame()[["event_id", "decision_time", "entry_time", "entry_price", "exit_time", "exit_price",
                                  "status", "trade_return"]].reset_index(drop=True)
        return led, eng

    full, e1 = run(1_000.0, 1e9)
    part, e2 = run(1_000.0, 0.7)             # thin book: partial entries, expiries
    none, e3 = run(1.0, 1e9)                 # too little capital: every entry is below the minimum
    pd.testing.assert_frame_equal(full, part)
    pd.testing.assert_frame_equal(full, none)
    assert len(full) == 3 and list(full["status"]) == ["closed", "closed", "closed"]
    assert len(fills(e1)) == 6 and 0 < len(fills(e2)) and not fills(e3)
    assert set(reasons(e3)) == {"MIN_SIZE"}
    # the counterfactual outcome of a rejected opportunity is on record
    assert e3.ledger.frame()["trade_return"].notna().all()


def test_portfolios_start_flat_and_never_buy_a_position_the_strategy_already_holds():
    history = warm(codes=(ENTER, 1.0))               # the strategy entered before the inception
    cfg = scripted_config()
    eng = make_engine(cfg, history)
    start = [r for r in eng.journal.records if r["type"] == "engine_start"][0]
    assert list(start["virtual_positions_at_start"]) == ["S1|AAA"] and start["initialization"] == "flat"
    p = eng.portfolios["P"]
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 120, 1.0)])
    eng.process(("quote", book("AAA-EUR", T0 + H4, 119.0, 121.0)))
    assert not eng.orders and p.cash == 1000.0 and not p.positions
    step(eng, T0 + 2 * H4, [bar("AAA-EUR", T0 + H4, 120, 130, EXIT)])          # the virtual position exits
    eng.process(("quote", book("AAA-EUR", T0 + 2 * H4, 129.0, 131.0)))
    assert not eng.orders and p.cash == 1000.0
    row = next(iter(eng.ledger.rows.values()))
    assert row["historical"] and row["status"] == "exit_decided"
    # the next signal after the start is traded
    step(eng, T0 + 3 * H4, [bar("AAA-EUR", T0 + 2 * H4, 130, 130, ENTER)])
    eng.process(("quote", book("AAA-EUR", T0 + 3 * H4, 129.0, 131.0)))
    assert len(p.positions) == 1


def test_unknown_initialization_policy_is_refused():
    cfg = scripted_config().replace(initialization="adopt_virtual_positions")
    with pytest.raises(pt.ConfigError, match="not implemented"):
        make_engine(cfg, warm())


def test_max_market_amount_is_sliced_into_child_orders_on_the_same_book():
    rules = {"lot": 0.001, "min_size": 0.01, "tick": 0.01, "max_market_quote": 100.0}
    cfg = scripted_config(rules=rules)
    eng = make_engine(cfg, warm())
    step(eng, T0 + H4, [bar("AAA-EUR", T0, 100, 100, ENTER)])
    eng.process(("quote", book("AAA-EUR", T0 + H4, 99.0, 100.0, asks=[(100.0, 1.5), (102.0, 10.0)])))
    f = fills(eng)[-1]
    # three child orders of at most EUR 100: 1 @ 100, 0.5 @ 100 + 0.490 @ 102 (lot), 0.490 @ 102
    assert f["child_orders"] == 3 and f["qty"] == pytest.approx(1.0 + 0.5 + 0.490 + 0.490)
    assert f["notional"] <= 250.0 and eng.portfolios["P"].cash >= 750.0 - 1e-9
    assert np.isclose(f["notional"], 150 + 0.98 * 102)
