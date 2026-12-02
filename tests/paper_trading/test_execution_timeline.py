"""The causal timeline of an order: nothing fills before the decision, the allocation and the cash behind it exist.

Times kept apart (and asserted here with values the tests choose themselves):

* signal time            the close of the signal bar (``decision_time``);
* input availability     when the barrier's last candle was received;
* allocation completion  when the entries of the barrier were sized - after the barrier's exits filled (or the
                         exit wait passed), on the cash that existed then;
* order eligibility      allocation completion + ``min_latency``;
* quote event / receive  when the exchange produced the book and when this process had it;
* fill time              the event time of the book that filled the order.

Set-up of the service tests: instruments ``AAA-EUR`` and ``BBB-EUR`` on 4H bars; sleeve ``S1`` (script channel 0) and
sleeve ``S2`` (channel 1) in one portfolio with EUR 1,000 and K = 2 (unit EUR 500), fee 10 bps in the received
currency, lot 0.001.  ``S1`` buys both instruments at ``T1``; at ``T2`` it sells both while ``S2`` buys ``BBB``.
The books are scripted per instrument and wall-clock second, so every expected price is known in advance.
"""

import dataclasses

import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge.paper_trading import runtime as RT
from quant_forge.paper_trading.service import InputLog, PaperService

from .helpers import ENTER, EXIT, H4, START, SWAP, bar, book, make_engine, okx_frame, scripted_config
from .test_service_recovery import Clock

T0 = START + 2 * H4          # two warm-up bars; the bar starting here is the first one delivered live
T1 = T0 + H4                 # S1 enters AAA and BBB
T2 = T1 + H4                 # S1 exits AAA and BBB, S2 enters BBB
ASSETS = ("AAA", "BBB")


def sec(n: float) -> pd.Timedelta:
    return pd.Timedelta(seconds=n)


def frames():
    codes = {"AAA": [1, 1, ENTER, EXIT, 1, 1, 1, 1], "BBB": [1, 1, ENTER, SWAP, 1, 1, 1, 1]}
    return {("okx", f"{a}-EUR", "4H"): okx_frame([100.0] * 8, [100.0] * 8, c) for a, c in codes.items()}


def config(**execution):
    c = scripted_config(assets=ASSETS, sleeves=("S1", "S2"), channels={"S2": 1}, capital=1_000.0, K=2.0)
    ex = dict(max_decision_age="30min", exit_wait="120s", max_quote_age="10s", max_entry_delay="15min")
    ex.update(execution)
    return c.replace(execution=dataclasses.replace(c.execution, **ex),
                     data=dataclasses.replace(c.data, barrier_grace="120s", gap_policy="raise"))


class ScriptedBooks:
    """Confirmed candles four seconds after their close; books from ``script[instrument](now) -> (bid, bid size,
    ask, ask size)`` with event time ``now - 0.5 s`` and receive time ``now``."""

    venue = "okx"

    def __init__(self, bars, clock, script):
        self.bars, self.clock, self.script, self.served = bars, clock, script, []

    def candles(self, inst, bar_code, since=None, limit=100):
        f = self.bars[("okx", inst, bar_code)]
        now = self.clock.now()
        ok = f[f["bar_end"] + sec(4) <= now]
        if since is not None:
            ok = ok[ok["bar_start"] > since]
        return [pt.Bar(inst, bar_code, r.bar_start, r.open, r.high, r.low, r.close, r.volume, r.quote_volume,
                       received=now) for r in ok.tail(limit).itertuples()]

    def book(self, inst, depth=50):
        now = self.clock.now()
        bid, bid_sz, ask, ask_sz = self.script[inst](now)
        q = pt.Quote(inst, now - sec(0.5), (bid + ask) / 2, source="book", bid=bid, ask=ask, bids=[(bid, bid_sz)],
                     asks=[(ask, ask_sz)], received=now)
        self.served.append(q)
        return q

    def tick(self, inst):
        raise AssertionError("no trigger instrument in this configuration")


def start(tmp_path, cfg, script, name="run"):
    state = tmp_path / name
    fr = frames()
    eng = pt.PaperTradingEngine(cfg, {}, pt.LiveSignalSource(cfg), {"none": pt.NoFeatures()},
                                journal_path=state / "journal.jsonl", durable=True)
    eng.warm_start({k: f[f["bar_end"] <= T0] for k, f in fr.items()})
    RT.write_run_files(eng, state)
    clock = Clock(T0 + sec(60))
    return state, fr, clock, service(state, cfg, fr, clock, script)


def service(state, cfg, fr, clock, script):
    eng = pt.PaperTradingEngine.load_state(state, cfg, {}, pt.LiveSignalSource(cfg), {"none": pt.NoFeatures()},
                                           durable=True)
    return PaperService(eng, state, {"okx": ScriptedBooks(fr, clock, script)}, now=clock.now, sleep=clock.sleep,
                        poll_s=5.0, log=lambda *_: None)


def drive(svc, clock, times, seen=None):
    """One service iteration at each wall time; ``seen`` records the wall time at which each allocation appeared."""
    seen = {} if seen is None else seen
    for t in times:
        clock.t = pd.Timestamp(t)
        svc.step()
        for r in svc.engine.journal.records:
            if r["type"] == "allocation":
                seen.setdefault((r["clock"], r["policy"]), clock.t)
    return seen


def fills(eng, action=None, event=None):
    return [r for r in eng.journal.records if r["type"] == "fill" and (action is None or r["action"] == action)
            and (event is None or event in r["event_id"])]


def buy_at_t1(svc, clock):
    """S1 buys AAA and BBB at T1: EUR 500 each at the ask 100 -> 5.000, 4.995 net of the fee; cash 0."""
    drive(svc, clock, [T1 + sec(4), T1 + sec(10)])
    p = svc.engine.portfolios["P"]
    assert len(p.positions) == 2 and p.cash == pytest.approx(0.0, abs=1e-9)
    assert all(x.qty == pytest.approx(4.995) for x in p.positions.values())
    return p


BEFORE_T2 = (99.5, 1e6, 100.0, 1e6)                 # every instrument until T2: bid 99.5 / ask 100, deep


def bbb_book(now):
    """BBB from T2 on: bid 80 / ask 80.5 for 30 s, then bid 89.5 / ask 90 (deep)."""
    if now < T2:
        return BEFORE_T2
    return (80.0, 1e6, 80.5, 1e6) if now < T2 + sec(30) else (89.5, 1e6, 90.0, 1e6)


def aaa_unsellable(now):
    """AAA from T2 on: the bids hold less than the minimum order size."""
    return BEFORE_T2 if now < T2 else (100.0, 0.005, 100.5, 1e6)


# ------------------------------------------------------------------------------------------------ the reported case
def test_entry_funded_by_a_later_exit_is_not_filled_by_a_book_cached_before_that_exit(tmp_path):
    """The exit of AAA needs four books and completes 40 s after the barrier; its proceeds fund the entry on BBB.
    The only BBB book the service holds at that moment was observed 30 s earlier (when BBB's own exit filled)."""
    def aaa_book(now):                               # from T2: one AAA bid per book until T2 + 40 s, then deep
        return BEFORE_T2 if now < T2 else (100.0, 1.0 if now < T2 + sec(40) else 1e6, 100.5, 1e6)

    script = {"AAA-EUR": aaa_book, "BBB-EUR": bbb_book}
    state, fr, clock, svc = start(tmp_path, config(), script)
    p = buy_at_t1(svc, clock)
    seen = drive(svc, clock, [T2 + sec(n) for n in (4, 10, 20, 30, 40, 45, 50, 55)])
    eng = svc.engine
    # exits: BBB in one book at the bid 80; AAA in four books at the bid 100, the last one received at T2 + 40 s
    x_bbb, x_aaa = fills(eng, "exit", "BBB"), fills(eng, "exit", "AAA")
    assert [f["qty"] for f in x_aaa] == pytest.approx([1.0, 1.0, 1.0, 1.995]) and len(x_bbb) == 1
    funded = max(pd.Timestamp(f["quote_received"]) for f in x_aaa + x_bbb)
    assert funded == T2 + sec(40)
    cash_after_exits = 4.995 * 80.0 * 0.999 + 4.995 * 100.0 * 0.999
    alloc_at = seen[(T2.isoformat(), "P")]
    al = [r for r in eng.journal.records if r["type"] == "allocation" and r["clock"] == T2.isoformat()][0]
    assert alloc_at == T2 + sec(40) and al["cash_available"] == pytest.approx(cash_after_exits, abs=1e-9)
    assert [e["reason"] for e in al["entries"]] == ["ACCEPTED"]            # EUR 500 needs the proceeds of AAA
    # the entry: a book observed after the allocation (ask 90), never the cached book of T2 + 9.5 s (ask 80.5)
    (f,) = fills(eng, "entry", "S2|BBB")
    assert pd.Timestamp(f["time"]) >= alloc_at and pd.Timestamp(f["quote_received"]) > alloc_at
    assert f["price"] == 90.0 and f["qty"] == pytest.approx(5.555, abs=1e-12)        # floor(500 / 90, lot 0.001)
    o = eng.orders[f["order_id"]]
    assert o.decision_time == T2 and o.available_at >= funded
    assert p.cash == pytest.approx(cash_after_exits - 5.555 * 90.0, abs=1e-9) and p.check() == []
    assert eng.health["accounting"] == []


def test_entry_sized_when_the_exit_wait_ends_is_filled_by_a_book_observed_after_that(tmp_path):
    """AAA cannot be sold (bids below the minimum size).  After ``exit_wait`` the entry is sized on the cash that
    exists - the proceeds of BBB - and must be filled by a book observed after that moment, not by the BBB book
    the service saw two minutes earlier."""
    script = {"AAA-EUR": aaa_unsellable, "BBB-EUR": bbb_book}
    state, fr, clock, svc = start(tmp_path, config(), script)
    buy_at_t1(svc, clock)
    seen = drive(svc, clock, [T2 + sec(n) for n in (4, 10, 60, 110, 125, 130, 135, 140)])
    eng = svc.engine
    alloc_at = seen[(T2.isoformat(), "P")]
    assert alloc_at == T2 + sec(125)                                       # barrier available at T2 + 4 s, wait 120 s
    cash = 4.995 * 80.0 * 0.999                                            # BBB sold at 80; AAA still held
    al = [r for r in eng.journal.records if r["type"] == "allocation" and r["clock"] == T2.isoformat()][0]
    assert [e["reason"] for e in al["entries"]] == ["CASH_LIMITED"] and al["cash_available"] == pytest.approx(cash)
    (f,) = fills(eng, "entry", "S2|BBB")
    assert pd.Timestamp(f["time"]) >= alloc_at and pd.Timestamp(f["quote_received"]) > alloc_at
    assert f["price"] == 90.0 and f["qty"] == pytest.approx(4.435, abs=1e-12)        # floor(399.2004 / 90)
    assert pd.Timestamp(f["quote_received"]) - pd.Timestamp(f["time"]) <= pd.Timedelta("10s")
    assert not fills(eng, "exit", "AAA") and eng.portfolios["P"].check() == []


def test_entry_left_unsized_by_a_stopped_service_is_not_filled_by_a_book_from_before_the_restart(tmp_path):
    """The service stops between the barrier and the sizing of its entries; the checkpoint holds the BBB book of
    T2 + 9.5 s.  Ten minutes later a new process sizes the entry (still inside ``max_entry_delay``): the fill is a
    book observed after the restart - a fill dated ten minutes back at the old price would be a look-back."""
    script = {"AAA-EUR": aaa_unsellable, "BBB-EUR": bbb_book}
    cfg = config()
    state, fr, clock, svc = start(tmp_path, cfg, script)
    buy_at_t1(svc, clock)
    drive(svc, clock, [T2 + sec(4), T2 + sec(10)])
    assert svc.engine.pending_groups and len(fills(svc.engine, "exit", "BBB")) == 1
    svc.checkpoint()                                                       # the process ends here
    restart = T2 + pd.Timedelta(minutes=10)
    clock.t = restart
    svc2 = service(state, cfg, fr, clock, script)
    assert svc2.engine.pending_groups                                      # the unsized entry was restored
    drive(svc2, clock, [restart + sec(n) for n in (0, 5, 10, 15)])
    (f,) = fills(svc2.engine, "entry", "S2|BBB")
    assert pd.Timestamp(f["time"]) >= restart and pd.Timestamp(f["quote_received"]) > restart
    assert f["price"] == 90.0 and f["qty"] == pytest.approx(4.435, abs=1e-12)
    assert svc2.engine.orders[f["order_id"]].available_at >= restart


def test_entry_whose_window_passed_before_it_could_be_sized_is_not_traded(tmp_path):
    """The same stop, but the new process starts 20 minutes after the decision: ``max_entry_delay`` (15 min) is
    over, so the entry expires unfilled whatever books exist."""
    script = {"AAA-EUR": aaa_unsellable, "BBB-EUR": bbb_book}
    cfg = config()
    state, fr, clock, svc = start(tmp_path, cfg, script)
    buy_at_t1(svc, clock)
    drive(svc, clock, [T2 + sec(4), T2 + sec(10)])
    svc.checkpoint()
    restart = T2 + pd.Timedelta(minutes=20)
    clock.t = restart
    svc2 = service(state, cfg, fr, clock, script)
    drive(svc2, clock, [restart + sec(n) for n in (0, 5, 10, 15)])
    eng = svc2.engine
    assert not fills(eng, "entry", "S2|BBB") and not [o for o in eng.pending_orders() if o.action == "entry"]
    p = eng.portfolios["P"]
    assert p.reserved() == 0.0 and not p.pending_entry_units and p.check() == []
    assert "order_expired" in [r["type"] for r in eng.journal.records]


# ------------------------------------------------------------------------------------------------ engine level
def test_rejected_books_are_followed_by_the_first_valid_one_and_every_time_is_recorded(tmp_path):
    """One instrument, explicit events.  The barrier is available 4 s after the bar, the exit fills on a book
    received at +10.4 s, the entries are sized at +40 s with 2 s latency.  Books that are too early, stale or late
    for the entry are refused; the first valid one fills it."""
    cfg = scripted_config(sleeves=("S1", "S2"), channels={"S2": 1}, capital=1_000.0, K=1.0)
    cfg = cfg.replace(execution=dataclasses.replace(cfg.execution, max_quote_age="10s", min_latency="2s",
                                                    max_entry_delay="15min"))
    hist = {("okx", "AAA-EUR", "4H"): okx_frame([100, 100], [100, 100])}
    eng = make_engine(cfg, hist)
    p = eng.portfolios["P"]
    for ev in (("bar", bar("AAA-EUR", T0, 100, 100, ENTER)), ("barrier", T1), ("settle", T1),
               ("quote", book("AAA-EUR", T1 + sec(3), 99.5, 100.0)),
               ("bar", bar("AAA-EUR", T1, 100, 100, SWAP)), ("barrier", T2, T2 + sec(4))):
        eng.process(ev)
    assert p.cash == pytest.approx(0.0, abs=1e-9) and len(eng.pending_groups) == 1
    (x,) = eng.pending_orders()
    assert x.action == "exit" and x.available_at == T2 + sec(6)            # input availability + latency
    eng.process(("quote", book("AAA-EUR", T2 + sec(10), 100.0, 101.0, received=T2 + sec(10.4))))
    assert x.status == "filled" and p.cash == pytest.approx(9.99 * 100 * 0.999)       # sold 9.990 at the bid 100
    eng.process(("settle", T2, T2 + sec(40)))                              # sized 40 s after the barrier
    (o,) = eng.pending_orders()
    assert o.action == "entry" and o.status == "pending" and not fills(eng, "entry", "S2|AAA")
    assert o.decision_time == T2 and o.available_at == T2 + sec(42) and o.expires_at == T2 + sec(4) + pd.Timedelta("15min")
    n_stale = eng.counters["stale_quotes"]
    eng.process(("quote", book("AAA-EUR", T2 + sec(41), 100.0, 101.0, received=T2 + sec(43))))    # event time too early
    assert o.status == "pending"
    eng.process(("quote", book("AAA-EUR", T2 + sec(43), 100.0, 102.0, received=T2 + sec(60))))    # 17 s old: stale
    assert o.status == "pending" and eng.counters["stale_quotes"] == n_stale + 1
    eng.process(("quote", book("AAA-EUR", T2 + sec(62), 100.0, 104.0, received=T2 + sec(62.3))))  # valid
    assert o.status == "filled"
    (f,) = fills(eng, "entry", "S2|AAA")
    assert pd.Timestamp(f["time"]) == T2 + sec(62) and pd.Timestamp(f["quote_received"]) == T2 + sec(62.3)
    assert f["price"] == 104.0 and f["qty"] == pytest.approx(9.596, abs=1e-12)        # floor(998.001 / 104)
    # the order record carries the whole timeline
    rec = [r for r in eng.journal.records if r["type"] == "order" and r["order_id"] == o.order_id][0]
    assert pd.Timestamp(rec["decision_time"]) == T2                                    # signal time
    assert pd.Timestamp(rec["inputs_at"]) == T2 + sec(4)                               # input availability
    assert pd.Timestamp(rec["funded_at"]) == T2 + sec(10.4)                            # the exit's cash existed
    assert pd.Timestamp(rec["allocated_at"]) == T2 + sec(40)                           # sizing completed
    assert pd.Timestamp(rec["available_at"]) == T2 + sec(42)                           # eligibility
    # and survives a checkpoint taken before the fill
    eng2 = make_engine(cfg, hist)
    for ev in InputLog.read(_log(tmp_path)):
        eng2.process(ev)
    eng2.save_state(tmp_path / "s")
    back = pt.PaperTradingEngine.load_state(tmp_path / "s", cfg, {}, pt.LiveSignalSource(cfg), {"none": pt.NoFeatures()})
    (o2,) = back.pending_orders()
    assert (o2.available_at, o2.allocated_at, o2.funded_at, o2.inputs_at) == (T2 + sec(42), T2 + sec(40),
                                                                              T2 + sec(10.4), T2 + sec(4))
    back.process(("quote", book("AAA-EUR", T2 + sec(41), 100.0, 101.0, received=T2 + sec(43))))
    assert back.pending_orders()[0].status == "pending"
    back.process(("quote", book("AAA-EUR", T2 + sec(62), 100.0, 104.0, received=T2 + sec(62.3))))
    assert not back.pending_orders() and back.portfolios["P"].cash == pytest.approx(p.cash)


def _log(tmp_path):
    """The inputs of the scenario above up to the sizing of the entry, as an input log."""
    path = tmp_path / "inputs.jsonl"
    log = InputLog(path)
    for ev in (("bar", bar("AAA-EUR", T0, 100, 100, ENTER)), ("barrier", T1), ("settle", T1),
               ("quote", book("AAA-EUR", T1 + sec(3), 99.5, 100.0)),
               ("bar", bar("AAA-EUR", T1, 100, 100, SWAP)), ("barrier", T2, T2 + sec(4)),
               ("quote", book("AAA-EUR", T2 + sec(10), 100.0, 101.0, received=T2 + sec(10.4))),
               ("settle", T2, T2 + sec(40))):
        log.append(ev)
    log.close()
    return path


def test_out_of_order_and_repeated_books_cannot_fill_twice_or_out_of_sequence():
    """A book older than the last one of its instrument is refused; the same book delivered again does not give
    its depth a second time."""
    cfg = scripted_config(sleeves=("S1", "S2"), capital=1_000.0, K=4.0)
    eng = make_engine(cfg, {("okx", "AAA-EUR", "4H"): okx_frame([100, 100], [100, 100])})
    eng.process(("bar", bar("AAA-EUR", T0, 100, 100, ENTER)))
    eng.process(("barrier", T1))
    eng.process(("settle", T1))
    thin = book("AAA-EUR", T1 + sec(20), 99.0, 100.0, ask_sz=3.0)          # 3 units for two orders of 2.5
    eng.process(("quote", thin))
    a, b = sorted(eng.orders.values(), key=lambda o: o.order_id)
    assert (a.status, b.status) == ("filled", "partial") and b.filled_notional == pytest.approx(50.0)
    eng.process(("quote", thin))                                           # the same observation again
    assert b.status == "partial" and b.filled_notional == pytest.approx(50.0)
    eng.process(("quote", book("AAA-EUR", T1 + sec(10), 99.0, 100.0)))     # an older observation arriving late
    assert b.status == "partial" and b.filled_notional == pytest.approx(50.0)
    assert any(r["type"] == "out_of_order_quote_ignored" for r in eng.journal.records)
    eng.process(("quote", book("AAA-EUR", T1 + sec(30), 99.0, 100.0)))     # a newer one fills the rest
    assert b.status == "filled" and eng.portfolios["P"].check() == []


# ------------------------------------------------------------------------------------------------ replay convention
def test_replay_feed_keeps_its_declared_same_timestamp_convention():
    """A historical replay has no wall clock: every event of a barrier carries the barrier's timestamp, and the
    exits and the entries they fund fill at the synthetic book of that timestamp.  That convention is a property of
    the replay feed (``("settle", T)`` without a wall time) and stays what it was."""
    cfg = scripted_config(sleeves=("S1", "S2"), channels={"S2": 1}, capital=1_000.0, K=1.0)
    cfg = cfg.replace(data_end=T0 + 6 * H4, cost=dataclasses.replace(cfg.cost, instrument_bps={"AAA": 10.0}))
    full = {("okx", "AAA-EUR", "4H"): okx_frame([100] * 8, [100] * 8, [1, 1, ENTER, SWAP, 1, 1, 1, 1])}
    eng = make_engine(cfg, {k: f[f["bar_end"] <= T0] for k, f in full.items()})
    events = list(pt.historical_events(full, cfg, start=cfg.inception, end=cfg.data_end))
    assert all(len(e) == 2 for e in events if e[0] == "settle")
    pt.run_events(eng, events)
    x, = fills(eng, "exit", "S1|AAA")
    f, = fills(eng, "entry", "S2|AAA")
    assert pd.Timestamp(x["time"]) == T2 == pd.Timestamp(f["time"])        # one observation: the open at T2
    assert x["price"] == pytest.approx(100 * (1 - 0.001)) and f["price"] == pytest.approx(100 * (1 + 0.001))
    assert eng.portfolios["P"].check() == []
