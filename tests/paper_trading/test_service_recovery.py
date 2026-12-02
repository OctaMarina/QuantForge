"""The live service on fake public feeds and a fake clock: barriers, book fills, checkpoints, crash recovery,
catch-up after downtime and late or missing candles.  No network: the feeds serve synthetic candles and books."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge.paper_trading import runtime as RT
from quant_forge.paper_trading.service import InputLog, PaperService, event_from_json, event_to_json, recover

from .helpers import ENTER, EXIT, H4, START, comparable, okx_frame, same_records, scripted_config

ASSETS = ("AAA", "BBB")
N = 60
T0 = START + 2 * H4


def market(seed=0):
    """Two instruments, 60 4H bars; scripted entries / exits at fixed bars (overlapping positions, scarce cash)."""
    rng = np.random.default_rng(seed)
    out = {}
    for j, a in enumerate(ASSETS):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, N)))
        o = np.r_[100.0, c[:-1]]
        codes = np.ones(N)
        for k in range(4 + 3 * j, N - 6, 11):
            codes[k], codes[k + 4 + j] = ENTER, EXIT
        out[("okx", f"{a}-EUR", "4H")] = okx_frame(o, c, codes)
    return out


class Clock:
    def __init__(self, t):
        self.t = pd.Timestamp(t)

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += pd.Timedelta(seconds=max(float(seconds), 1.0))


class FakeOkx:
    """Serves confirmed candles (closed before the clock) and a book around the last close of the instrument."""

    venue = "okx"

    def __init__(self, frames, clock, *, hold=(), delay_s=4.0):
        self.frames, self.clock, self.hold, self.delay = frames, clock, set(hold), pd.Timedelta(seconds=delay_s)
        self.calls = {"candles": 0, "book": 0}

    def candles(self, inst, bar, since=None, limit=100):
        self.calls["candles"] += 1
        f = self.frames[("okx", inst, bar)]
        now = self.clock.now()
        ok = f[(f["bar_end"] + self.delay <= now)]
        if since is not None:
            ok = ok[ok["bar_start"] > since]
        if inst in self.hold:
            return []
        return [pt.Bar(inst, bar, r.bar_start, r.open, r.high, r.low, r.close, r.volume, r.quote_volume, received=now)
                for r in ok.tail(limit).itertuples()]

    def book(self, inst, depth=50):
        self.calls["book"] += 1
        f = self.frames[("okx", inst, "4H")]
        now = self.clock.now()
        px = float(f.loc[f["bar_end"] <= now, "close"].iloc[-1])
        return pt.Quote(inst, now - pd.Timedelta(seconds=1), px, source="book", bid=px * 0.999, ask=px * 1.001,
                        bids=[(px * 0.999, 1e6)], asks=[(px * 1.001, 1e6)], received=now)

    def tick(self, inst):
        raise AssertionError("no trigger instrument in this configuration")


def cfg_():
    c = scripted_config(assets=ASSETS, capital=1_000.0, K=2.0, portfolios=(("P", "U"), ("Q", "U")))
    import dataclasses
    return c.replace(execution=dataclasses.replace(c.execution, max_decision_age="30min", exit_wait="0s"),
                     data=dataclasses.replace(c.data, barrier_grace="120s", gap_policy="raise"))


def init(tmp_path, frames, name="run"):
    state = tmp_path / name
    cfg = cfg_()
    hist = {k: f[f["bar_end"] <= T0] for k, f in frames.items()}
    eng = pt.PaperTradingEngine(cfg, {}, pt.LiveSignalSource(cfg), {"none": pt.NoFeatures()},
                                journal_path=state / "journal.jsonl", durable=True)
    eng.warm_start(hist)
    RT.write_run_files(eng, state)
    return state, cfg


def service(state, frames, clock, **kw):
    cfg = pt.load_config(state / "config.json")
    eng = pt.PaperTradingEngine.load_state(state, cfg, {}, pt.LiveSignalSource(cfg), {"none": pt.NoFeatures()},
                                           durable=True)
    feeds = {"okx": FakeOkx(frames, clock, **kw)}
    return PaperService(eng, state, feeds, now=clock.now, sleep=clock.sleep, poll_s=5.0, log=lambda *_: None), feeds


def run_steps(svc, clock, until):
    while clock.now() < until:
        if svc.step() != "barrier":
            clock.sleep(30)


def money(eng):
    return {k: (round(p.cash, 9), round(p.realized, 9), len(p.positions), round(p.reserved(), 9))
            for k, p in eng.portfolios.items()}


# ------------------------------------------------------------------------------------------------ normal operation
def test_service_runs_barriers_fills_from_books_and_checkpoints(tmp_path):
    frames = market()
    state, cfg = init(tmp_path, frames)
    clock = Clock(T0 + pd.Timedelta(minutes=1))
    svc, feeds = service(state, frames, clock)
    res = svc.run(max_barriers=30, idle_sleep=30)
    eng = svc.engine
    assert res["reason"] == "barrier limit" and res["barriers"] == 30 and res["errors"] == 0
    fills = [r for r in eng.journal.records if r["type"] == "fill"]
    assert len(fills) >= 12 and {f["action"] for f in fills} == {"entry", "exit"}
    for f in fills:                                  # every fill is a book observed after the decision was available
        o = eng.orders[f["order_id"]]
        assert f["source"] == "book" and pd.Timestamp(f["time"]) >= o.available_at > o.decision_time
        assert f["price"] in (pytest.approx(f["ask"]), pytest.approx(f["bid"]))
    assert all(p.check() == [] and p.cash >= 0 for p in eng.portfolios.values())
    for name in ("status.json", "heartbeat.json", "config.json", "config.sha256", "journal.jsonl", "inputs.jsonl"):
        assert (state / name).exists()
    # the checkpoint is one committed generation (the previous one is kept), not loose files in the run directory
    store = pt.CheckpointStore(state)
    gen = store.committed()
    assert gen.parent == state / "checkpoints" and store.verify(gen) == [] and not (state / "state.json").exists()
    assert {p.name for p in gen.iterdir()} == {"MANIFEST.json", "state.json", "streams", "runners", "ledger.parquet"}
    assert len(store.generations()) == 2
    st = json.loads((state / "status.json").read_text())
    assert st["clock"] == eng.clock.isoformat() and st["service"]["barriers"] == 30 and st["accounting_failures"] == []
    assert (state / "config.sha256").read_text().strip() == cfg.sha256()
    assert pt.RunLock.owner(state) is None                # released (the lock is held, it is not a file's existence)
    # the input log holds exactly what the engine consumed
    assert len(InputLog.read(state / "inputs.jsonl")) == eng.counters["inputs"]


def test_a_decision_is_available_only_after_its_last_candle_was_received(tmp_path):
    """Fetching candles takes time.  The availability time recorded with a barrier - which every later fill is
    measured against - is the wall clock after the last candle of that barrier arrived, never the moment the service
    started asking for them."""
    frames = market()
    state, cfg = init(tmp_path, frames)
    clock = Clock(T0 + pd.Timedelta(minutes=1))

    class SlowOkx(FakeOkx):
        def candles(self, inst, bar, since=None, limit=100):
            out = super().candles(inst, bar, since=since, limit=limit)
            self.clock.sleep(2)                          # two seconds per request
            return out

    cfg2 = pt.load_config(state / "config.json")
    eng = pt.PaperTradingEngine.load_state(state, cfg2, {}, pt.LiveSignalSource(cfg2), {"none": pt.NoFeatures()},
                                           durable=True)
    svc = PaperService(eng, state, {"okx": SlowOkx(frames, clock)}, now=clock.now, sleep=clock.sleep, poll_s=5.0,
                       log=lambda *_: None)
    svc.run(max_barriers=12, idle_sleep=30)
    events = InputLog.read(state / "inputs.jsonl")
    last_received, checked = None, 0
    for ev in events:
        if ev[0] == "bar":
            last_received = ev[1].received if last_received is None else max(last_received, ev[1].received)
        elif ev[0] == "barrier":
            assert len(ev) == 3 and ev[2] > last_received >= ev[1], (ev, last_received)
            assert ev[2] - last_received == pd.Timedelta(seconds=2)       # the request that returned the last candle
            checked += 1
    assert checked == 12
    orders = [o for o in eng.orders.values() if o.action == "entry"]
    assert orders and all(o.available_at >= o.decision_time + pd.Timedelta(seconds=2 * len(ASSETS)) for o in orders)
    for f in (r for r in eng.journal.records if r["type"] == "fill"):
        assert pd.Timestamp(f["quote_received"]) >= eng.orders[f["order_id"]].available_at


def test_event_round_trip_and_torn_lines(tmp_path):
    t = T0
    events = [("bar", pt.Bar("AAA-EUR", "4H", t, 1.0, 2.0, 0.5, 1.5, 10.0, 15.0, received=t + H4)),
              ("bar", pt.Bar("BTCUSDT", "4h", t, 1.0, 2.0, 0.5, 1.5, 10.0, 15.0, venue="binance", n_trades=7.0,
                             taker_buy_base=4.0)),
              ("barrier", t + H4, t + H4 + pd.Timedelta(seconds=3)), ("barrier", t + H4),
              ("tick", pt.Tick("BTCUSDT", t, 3.25, "open", venue="binance")),
              ("quote", pt.Quote("AAA-EUR", t, 1.0, "book", 0.9, 1.1, [(0.9, 5.0), (0.8, 7.0)], [(1.1, 2.0)],
                                 received=t + pd.Timedelta(seconds=1))),
              ("settle", t + H4)]
    log = InputLog(tmp_path / "in.jsonl")
    for e in events:
        log.append(e)
    log.close()
    back = InputLog.read(tmp_path / "in.jsonl")
    assert [json.dumps(event_to_json(e), sort_keys=True) for e in back] == \
        [json.dumps(event_to_json(e), sort_keys=True) for e in events]             # (NaN fields compare as text)
    assert back[0][1].end == t + H4 and np.isnan(back[0][1].n_trades) and back[1][1].n_trades == 7.0
    assert back[2][2] == t + H4 + pd.Timedelta(seconds=3) and back[3][2] is None
    with open(tmp_path / "in.jsonl", "a") as fh:
        fh.write('{"k": "bar", "venue": "okx", "inst": "AAA-EU')            # a crash in the middle of a write
    assert len(InputLog.read(tmp_path / "in.jsonl")) == len(events)
    assert InputLog.repair(tmp_path / "in.jsonl") == len(events)
    assert (tmp_path / "in.jsonl").read_text().endswith("\n")
    assert event_from_json(event_to_json(events[5]))[1].bids == [(0.9, 5.0), (0.8, 7.0)]
    j = pt.Journal(tmp_path / "j.jsonl", durable=True)
    j.write("a", t, x=1)
    j.write("b", t, x=2)
    j.close()
    with open(tmp_path / "j.jsonl", "a") as fh:
        fh.write('{"seq": 2, "type": "fill", "pri')
    assert [r["type"] for r in pt.Journal.read(tmp_path / "j.jsonl")] == ["a", "b"]


# ------------------------------------------------------------------------------------------------ crash recovery
class Crash(Exception):
    pass


def _load(state, cfg):
    return pt.PaperTradingEngine.load_state(state, cfg, {}, pt.LiveSignalSource(cfg), {"none": pt.NoFeatures()},
                                            durable=True)


def _what_happened(eng):
    """Decisions and money of a run without the times of the observations that filled the orders."""
    out = []
    for r in eng.journal.records:
        if r["type"] == "fill":
            out.append(("fill", r["order_id"], r["portfolio"], r["event_id"], r["action"], round(r["price"], 9),
                        round(r["qty"], 9), round(r["cash_after"], 6)))
        elif r["type"] == "allocation":
            out.append(("allocation", r["clock"], r["policy"], tuple((e["event_id"], e["reason"], round(e["allocated"], 12))
                                                                     for e in r["entries"])))
        elif r["type"] in ("decision_entry", "decision_exit"):
            out.append((r["type"], r["clock"], r["event_id"], r.get("reason")))
    return out


@pytest.mark.parametrize("crash_at, where", [(37, "before"), (58, "after"), (91, "before"), (120, "after"),
                                              (121, "before")])
def test_crash_and_recovery_reproduce_the_uninterrupted_run(tmp_path, monkeypatch, crash_at, where):
    """Kill the process at an arbitrary input - after it was logged but before the engine saw it, or after the engine
    acted on it but before any checkpoint - and recover.

    1. The recovered engine is *exactly* the engine that processed the same logged inputs without interruption:
       same journal, balances, orders and virtual trades; the torn journal line and everything written after the
       last checkpoint were replaced, not duplicated.
    2. Continued on the same market it ends with the decisions, fills and balances of a run that never stopped."""
    frames = market()
    end = T0 + 40 * H4
    s_a, _ = init(tmp_path, frames, "a")
    ca = Clock(T0 + pd.Timedelta(minutes=1))
    a, _ = service(s_a, frames, ca)
    run_steps(a, ca, end)

    s_b, cfg = init(tmp_path, frames, "b")
    s_0, _ = init(tmp_path, frames, "pristine")              # the same initial checkpoint, never run
    cb = Clock(T0 + pd.Timedelta(minutes=1))
    b, _ = service(s_b, frames, cb)
    plain = b.feed
    count = {"n": 0}

    def crashing_feed(event):
        count["n"] += 1
        if count["n"] == crash_at:
            if where == "before":
                b.inputs.append(event)             # logged durably, then the process dies
                raise Crash
            plain(event)                           # processed (journal written), then the process dies
            raise Crash
        return plain(event)

    b.feed = crashing_feed
    with pytest.raises(Crash):
        run_steps(b, cb, end)
    logged = InputLog.read(s_b / "inputs.jsonl")
    assert len(logged) == crash_at
    with open(s_b / "journal.jsonl", "a") as fh:    # and the last journal line is torn
        fh.write('{"seq": 99999, "type": "fill", "portfolio": "P", "pri')
    # --- a new process ---
    monkeypatch.setattr(RT, "resume", lambda state, artifact_root=None: _load(state, cfg))
    eng, redone = recover(s_b)
    assert redone >= 1 and eng.counters["inputs"] == crash_at
    # 1. exactly the uninterrupted processing of the same inputs
    ref = _load(s_0, cfg)
    for ev in logged:
        ref.process(ev)
    assert same_records(comparable(ref.journal.records), comparable(eng.journal.records))
    assert money(ref) == money(eng) and ref.clock == eng.clock
    assert [o.to_dict() for o in ref.orders.values()] == [o.to_dict() for o in eng.orders.values()]
    assert ref.ledger.frame().astype(str).equals(eng.ledger.frame().astype(str))
    on_disk = pt.Journal.read(s_b / "journal.jsonl")
    assert [r["seq"] for r in on_disk] == list(range(len(on_disk)))        # the torn line and stale tail are gone
    # 2. the continuation ends where the run that never stopped ends
    c = PaperService(eng, s_b, {"okx": FakeOkx(frames, cb)}, now=cb.now, sleep=cb.sleep, poll_s=5.0,
                     log=lambda *_: None)
    run_steps(c, cb, end)
    assert _what_happened(a.engine) == _what_happened(eng) and len(_what_happened(eng)) > 40
    assert money(a.engine) == money(eng)
    fills = [(r["order_id"], r["time"], r.get("qty")) for r in eng.journal.records if r["type"] == "fill"]
    assert len(fills) == len(set(fills))                                   # no fill twice
    dec = [r["event_id"] for r in eng.journal.records if r["type"] == "decision_entry"]
    assert len(dec) == len(set(dec))                                       # no decision twice
    assert a.engine.ledger.frame().astype(str).equals(eng.ledger.frame().astype(str))


def test_stop_and_resume_of_the_service_changes_nothing(tmp_path):
    frames = market()
    s_a, _ = init(tmp_path, frames, "a")
    ca = Clock(T0 + pd.Timedelta(minutes=1))
    a, _ = service(s_a, frames, ca)
    a.run(max_barriers=36, idle_sleep=30)
    s_b, _ = init(tmp_path, frames, "b")
    cb = Clock(T0 + pd.Timedelta(minutes=1))
    done = 0
    for n in (5, 1, 9, 2, 19):                       # five processes, each resumed from the previous checkpoint
        b, _ = service(s_b, frames, cb)
        if done:
            assert b.engine.journal.records[-1]["type"] == "engine_restart"
        assert b.run(max_barriers=n, idle_sleep=30)["barriers"] == n
        done += n
    assert _what_happened(a.engine) == _what_happened(b.engine) and money(a.engine) == money(b.engine)
    assert len(_what_happened(b.engine)) > 40 and sum(r[0] == "fill" for r in _what_happened(b.engine)) >= 16
    assert a.engine.ledger.frame().astype(str).equals(b.engine.ledger.frame().astype(str))


def test_checkpoint_at_any_point_with_pending_and_partial_orders_resumes_identically(tmp_path):
    """Engine level, every cut point: save and restore the state between any two inputs of a scenario with entries
    waiting for their sizing, partially filled entries, a partially filled exit, an expiry and open positions - the
    continuation writes exactly the records of the uninterrupted run."""
    from .helpers import bar, book, make_engine

    cfg = scripted_config(assets=ASSETS, capital=1_000.0, K=2.0, portfolios=(("P", "U"), ("Q", "U")))
    hist = {("okx", f"{a}-EUR", "4H"): okx_frame([100, 100], [100, 100]) for a in ASSETS}
    t = [T0 + i * H4 for i in range(8)]
    s5, m5, m20 = pd.Timedelta(seconds=5), pd.Timedelta(minutes=5), pd.Timedelta(minutes=20)
    ev = [("bar", bar("AAA-EUR", t[0], 100, 100, ENTER)), ("bar", bar("BBB-EUR", t[0], 100, 100, ENTER)),
          ("barrier", t[1]), ("settle", t[1]),
          ("quote", book("AAA-EUR", t[1] + s5, 99.0, 100.0, ask_sz=1.5)),            # partial entry
          ("quote", book("BBB-EUR", t[1] + s5, 99.0, 100.0)),
          ("quote", book("AAA-EUR", t[1] + m5, 99.0, 101.0, ask_sz=0.4)),            # second part
          ("quote", book("AAA-EUR", t[1] + m20, 99.0, 101.0)),                       # the rest has expired
          ("bar", bar("AAA-EUR", t[1], 100, 104, 1.0)), ("bar", bar("BBB-EUR", t[1], 100, 103, EXIT)),
          ("barrier", t[2]), ("quote", book("BBB-EUR", t[2] + s5, 103.0, 104.0, bid_sz=1.0)),   # partial exit
          ("settle", t[2]), ("quote", book("BBB-EUR", t[2] + m5, 102.0, 104.0)),
          ("bar", bar("AAA-EUR", t[2], 104, 106, EXIT)), ("bar", bar("BBB-EUR", t[2], 103, 103, ENTER)),
          ("barrier", t[3]), ("quote", book("AAA-EUR", t[3] + s5, 105.0, 107.0)), ("settle", t[3]),
          ("quote", book("BBB-EUR", t[3] + s5, 102.0, 103.0, ask_sz=2.0)),
          ("bar", bar("AAA-EUR", t[3], 106, 106, ENTER)), ("bar", bar("BBB-EUR", t[3], 103, 105, 1.0)),
          ("barrier", t[4]), ("settle", t[4]), ("quote", book("AAA-EUR", t[4] + s5, 105.0, 106.0)),
          ("quote", book("BBB-EUR", t[4] + s5, 104.0, 105.0))]
    full = make_engine(cfg, hist)
    for e in ev:
        full.process(e)
    kinds = [r["type"] for r in full.journal.records]
    assert "order_expired" in kinds and sum(r["type"] == "fill" and r["partial"] for r in full.journal.records) >= 3
    ref = comparable(full.journal.records)
    for k in range(1, len(ev)):
        b = make_engine(cfg, hist)
        for e in ev[:k]:
            b.process(e)
        b.save_state(tmp_path / f"s{k}")
        c = pt.PaperTradingEngine.load_state(tmp_path / f"s{k}", cfg, {}, pt.LiveSignalSource(cfg),
                                             {"none": pt.NoFeatures()})
        assert money(c) == money(b) and len(c.pending_orders()) == len(b.pending_orders())
        assert len(c.pending_groups) == len(b.pending_groups)
        if k > 2:                                # a re-delivered barrier or candle after a restart is ignored
            assert c.process(ev[2]) == [] and c.process(ev[0]) in ("duplicate", "out_of_order")
        for e in ev[k:]:
            c.process(e)
        assert same_records(ref, comparable(c.journal.records)), f"cut after input {k} ({ev[k - 1][0]})"
        assert money(c) == money(full)


def test_a_running_state_directory_is_locked(tmp_path):
    """The owner here is another *process* that holds the directory's lock (the multi-process start-up, recovery
    and crash cases are in ``test_run_lock.py``)."""
    import subprocess
    import sys

    frames = market()
    state, _ = init(tmp_path, frames)
    clock = Clock(T0 + pd.Timedelta(minutes=1))
    svc, _ = service(state, frames, clock)
    holder = subprocess.Popen([sys.executable, "-c", "import sys, time\n"
                               "from quant_forge.paper_trading.storage import RunLock\n"
                               "RunLock(sys.argv[1], 'test').acquire(); print('held', flush=True); time.sleep(60)",
                               str(state)], stdout=subprocess.PIPE, text=True,
                              cwd=str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    try:
        assert holder.stdout.readline().strip() == "held"
        journal = (state / "journal.jsonl").read_bytes()
        with pytest.raises(pt.RunLocked, match=f"already being run by process {holder.pid}"):
            svc.run(max_barriers=1)
        assert (state / "journal.jsonl").read_bytes() == journal            # refused before anything was written
    finally:
        holder.kill()
        holder.wait()
    assert svc.run(max_barriers=1, idle_sleep=30)["barriers"] == 1          # the lock died with its owner
    (state / "STOP").write_text("x")                             # an explicit stop request is honoured and consumed
    svc2, _ = service(state, frames, clock)
    (state / "STOP").write_text("x")
    res = svc2.run(max_barriers=5, idle_sleep=30)
    assert res["barriers"] in (0, 5) and not (state / "STOP").exists()


# ------------------------------------------------------------------------------------------------ downtime, late data
def test_catch_up_after_downtime_trades_no_stale_entry_and_backdates_no_fill(tmp_path):
    frames = market()
    state, _ = init(tmp_path, frames)
    clock = Clock(T0 + pd.Timedelta(minutes=1))
    svc, _ = service(state, frames, clock)
    run_steps(svc, clock, T0 + 6 * H4)
    held = {k: set(p.positions) for k, p in svc.engine.portfolios.items()}
    assert any(held.values())
    svc.checkpoint()
    down_from = clock.now()
    clock.t += pd.Timedelta(hours=44)                            # the process was down for 11 bars
    svc2, _ = service(state, frames, clock)
    n0 = len(svc2.engine.journal.records)
    resumed_at = clock.now()
    run_steps(svc2, clock, resumed_at + pd.Timedelta(hours=1))
    new = svc2.engine.journal.records[n0:]
    barriers = {r["clock"] for r in new if r["type"] in ("decision_entry", "decision_exit", "allocation")}
    assert len(barriers) >= 3
    late = [e for r in new if r["type"] == "allocation" for e in r["entries"]
            if pd.Timestamp(r["clock"]) < resumed_at - pd.Timedelta(minutes=30)]
    assert late and all(e["reason"] == "LATE_DATA" and e["order_id"] is None for e in late)
    # exits that were decided during the downtime are executed - now, at a book observed now
    fills = [r for r in new if r["type"] == "fill"]
    assert any(f["action"] == "exit" for f in fills)
    assert all(pd.Timestamp(f["time"]) >= resumed_at - pd.Timedelta(seconds=2) for f in fills)
    assert all(f["action"] == "exit" or pd.Timestamp(svc2.engine.orders[f["order_id"]].decision_time)
               >= resumed_at - pd.Timedelta(minutes=30) for f in fills)
    # the strategies' own trades during the downtime exist (virtual), duplicates do not
    led = svc2.engine.ledger.frame()
    assert ((led["decision_time"] > down_from) & (led["decision_time"] < resumed_at)).any()
    ids = [r["event_id"] for r in svc2.engine.journal.records if r["type"] == "decision_entry"]
    assert len(ids) == len(set(ids))


def test_a_stream_that_does_not_arrive_delays_the_barrier_only_until_the_grace_period(tmp_path):
    frames = market()
    state, _ = init(tmp_path, frames)
    clock = Clock(T0 + pd.Timedelta(minutes=1))
    svc, feeds = service(state, frames, clock, hold=("BBB-EUR",))
    t = svc.next_barrier()
    clock.t = t + pd.Timedelta(seconds=10)
    assert svc.step() == "waiting_for_candles" and svc.engine.clock < t
    clock.t = t + pd.Timedelta(seconds=130)                      # grace (120 s) is over
    assert svc.step() == "barrier" and svc.engine.clock == t
    miss = [r for r in svc.engine.journal.records if r["type"] == "missing_streams"]
    assert miss and miss[-1]["streams"] == [["okx", "BBB-EUR", "4H"]]
    assert svc.engine.runners[("S1", "AAA")].n == svc.engine.runners[("S1", "BBB")].n + 1
    # when the candles arrive they are delivered in order; the late barrier of BBB makes no stale entry
    feeds["okx"].hold.clear()
    run_steps(svc, clock, t + 3 * H4)
    assert svc.engine.runners[("S1", "AAA")].n == svc.engine.runners[("S1", "BBB")].n
    assert svc.engine.counters["gaps"] == 0 and svc.engine.counters["out_of_order"] == 0
