"""Faults around the live service: exchange data with holes, feed errors, a copied run directory, a directory written
by the first service version, consumed depth across a restart, and an accounting invariant that breaks.

Everything runs on fake feeds and a fake clock; the directories and files are real.
"""

import json
import os
import shutil

import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge.paper_trading.__main__ import main
from quant_forge.paper_trading.service import InputLog, PaperService, recover

from .helpers import ENTER, H4, bar, book, make_engine, okx_frame, scripted_config
from .test_service_recovery import T0, Clock, FakeOkx, _what_happened, init, market, money, run_steps, service


def close(svc) -> None:
    """Release the files of a service that has finished."""
    svc.inputs.close()
    svc.engine.journal.close()


# ------------------------------------------------------------------------------------------------ holes in the feed
class HolesOkx(FakeOkx):
    """An exchange that does not return some candles (``missing``: set of ``(instrument, bar start)``)."""

    def __init__(self, frames, clock, missing=(), **kw):
        super().__init__(frames, clock, **kw)
        self.missing = set(missing)

    def candles(self, inst, bar_code, since=None, limit=100):
        return [b for b in super().candles(inst, bar_code, since=since, limit=limit)
                if (inst, pd.Timestamp(b.start)) not in self.missing]


def test_a_hole_in_the_exchange_candles_is_withheld_and_never_appended(tmp_path, capsys):
    """``gap_policy: raise``.  The exchange omits one BBB candle for three bars and then publishes it.  While it is
    missing nothing after the hole is delivered - the buffer never gets a candle it could not put the missing one in
    front of - the stream is reported as missing, the other instrument trades on, and when the candle appears the
    stream catches up in order without a gap, an out-of-order candle or a stale entry."""
    frames = market()
    state, _ = init(tmp_path, frames)
    clock = Clock(T0 + pd.Timedelta(minutes=1))
    hole = T0 + 5 * H4                                      # start of the candle that is not returned
    eng = pt.PaperTradingEngine.load_state(state, pt.load_config(state / "config.json"), {},
                                           pt.LiveSignalSource(pt.load_config(state / "config.json")),
                                           {"none": pt.NoFeatures()}, durable=True)
    feed = HolesOkx(frames, clock, missing={("BBB-EUR", hole)})
    svc = PaperService(eng, state, {"okx": feed}, now=clock.now, sleep=clock.sleep, poll_s=5.0, log=lambda *_: None)
    run_steps(svc, clock, T0 + 9 * H4)                      # three barriers pass without the candle
    bbb, aaa = eng.streams[("okx", "BBB-EUR", "4H")], eng.streams[("okx", "AAA-EUR", "4H")]
    assert pd.Timestamp(bbb.last_start_us, unit="us", tz="UTC") == hole - H4            # nothing after the hole
    assert pd.Timestamp(aaa.last_end_us, unit="us", tz="UTC") == eng.clock              # AAA is complete
    assert eng.counters["gaps"] == 0 and eng.counters["out_of_order"] == 0
    gaps = [r for r in eng.journal.records if r["type"] == "feed_gap"]
    assert len(gaps) == 1 and gaps[0]["stream"] == ["okx", "BBB-EUR", "4H"] and gaps[0]["missing_start"] == hole
    miss = [r for r in eng.journal.records if r["type"] == "missing_streams"]
    assert len(miss) >= 3 and all(r["streams"] == [["okx", "BBB-EUR", "4H"]] for r in miss)
    svc.heartbeat("test", force=True)
    hb = json.loads((state / "heartbeat.json").read_text())
    assert hb["withheld_gaps"] == {"okx|BBB-EUR|4H": str(hole)} and hb["missing_streams"] == 1
    main(["status", "--state-dir", str(state)])
    assert "waiting for a candle" in capsys.readouterr().out
    n_before = eng.runners[("S1", "BBB")].n
    # the candle appears: BBB catches up in order
    feed.missing.clear()
    run_steps(svc, clock, T0 + 12 * H4)
    assert pd.Timestamp(bbb.last_end_us, unit="us", tz="UTC") == eng.clock
    assert eng.counters["gaps"] == 0 and eng.counters["out_of_order"] == 0 and eng.counters["conflicts"] == 0
    assert eng.runners[("S1", "BBB")].n == eng.runners[("S1", "AAA")].n > n_before
    # the BBB entry whose signal bar was held back (decided at T0 + 8 * H4, known three bars late) was not traded
    late = [e for r in eng.journal.records if r["type"] == "allocation" for e in r["entries"]
            if "BBB" in e["event_id"] and pd.Timestamp(r["clock"]) > T0 + 8 * H4 + pd.Timedelta(minutes=30)
            and pd.Timestamp(r["clock"]) <= T0 + 12 * H4]
    stale = [r for r in eng.journal.records if r["type"] == "decision_entry" and r["asset"] == "BBB" and r["late"]]
    assert stale and all(r["block"] == "LATE_DATA" for r in stale)
    assert all(e["reason"] == "LATE_DATA" and e["order_id"] is None for e in late if e["event_id"] in
               {r["event_id"] for r in stale})
    assert all(p.check() == [] for p in eng.portfolios.values())
    assert json.loads((state / "heartbeat.json").read_text()) is not None
    svc.heartbeat("test", force=True)
    assert json.loads((state / "heartbeat.json").read_text())["withheld_gaps"] == {}


def test_the_engine_refuses_a_candle_after_a_hole_without_changing_anything():
    """Should an adapter deliver past a hole anyway (``gap_policy: raise``): the candle is refused before it enters
    the buffer, and the input counts as failed - not as consumed."""
    cfg = scripted_config()
    cfg = cfg.replace(data=__import__("dataclasses").replace(cfg.data, gap_policy="raise"))
    eng = make_engine(cfg, {("okx", "AAA-EUR", "4H"): okx_frame([100, 100], [100, 100])})
    n = len(eng.streams[("okx", "AAA-EUR", "4H")])
    with pytest.raises(pt.GapError):
        eng.process(("bar", bar("AAA-EUR", T0 + H4, 100, 100)))            # the candle starting at T0 is missing
    assert len(eng.streams[("okx", "AAA-EUR", "4H")]) == n and eng.counters["inputs"] == 0
    assert eng.failure is not None and eng.failure["error"].startswith("GapError")
    with pytest.raises(pt.EngineFailure):
        eng.process(("bar", bar("AAA-EUR", T0, 100, 100)))


def test_feed_errors_are_counted_journalled_and_shown(tmp_path, capsys):
    frames = market()
    state, _ = init(tmp_path, frames)
    clock = Clock(T0 + pd.Timedelta(minutes=1))

    class FlakyBooks(FakeOkx):
        def book(self, inst, depth=50):
            if self.calls["book"] % 3 == 0:
                self.calls["book"] += 1
                raise ConnectionError("HTTP 503 from the exchange")
            return super().book(inst, depth)

    cfg = pt.load_config(state / "config.json")
    eng = pt.PaperTradingEngine.load_state(state, cfg, {}, pt.LiveSignalSource(cfg), {"none": pt.NoFeatures()},
                                           durable=True)
    svc = PaperService(eng, state, {"okx": FlakyBooks(frames, clock)}, now=clock.now, sleep=clock.sleep, poll_s=5.0,
                       log=lambda *_: None)
    res = svc.run(max_barriers=12, idle_sleep=30)
    assert res["errors"] >= 2 and res["last_error"]["error"] == "HTTP 503 from the exchange"
    assert sum(r["type"] == "feed_error" for r in eng.journal.records) == res["errors"]
    hb = json.loads((state / "heartbeat.json").read_text())
    assert hb["feed_errors"] == res["errors"] and hb["state"].startswith("stopped") and hb["pid"] == os.getpid()
    assert hb["next_barrier"] == svc.next_barrier().isoformat()
    main(["status", "--state-dir", str(state)])
    out = capsys.readouterr().out
    assert "last feed error" in out and "HTTP 503" in out and "not running" in out
    # the orders the failed polls delayed were filled by later books: nothing was lost or doubled
    assert all(p.check() == [] and p.cash >= 0 for p in eng.portfolios.values())


def test_a_daily_snapshot_taken_without_the_days_closing_candle_says_so():
    """The daily mark of a held instrument is the close of the candle that ends at 00:00 UTC.  When that candle has
    not arrived the snapshot is still booked - with the last close it has - and the journal names the instruments
    (the report lists it among the warnings); with the candle there is nothing to say."""
    cfg = scripted_config()
    hist = {("okx", "AAA-EUR", "4H"): okx_frame([100, 100], [100, 100])}
    midnight = (T0 + 4 * H4)
    assert midnight == midnight.normalize()

    def run(deliver_last):
        eng = make_engine(cfg, hist)
        eng.process(("bar", bar("AAA-EUR", T0, 100, 100, ENTER)))
        eng.process(("barrier", T0 + H4))
        eng.process(("settle", T0 + H4))
        eng.process(("quote", book("AAA-EUR", T0 + H4 + pd.Timedelta(seconds=5), 99.5, 100.0)))
        for k in (1, 2, 3):
            if k < 3 or deliver_last:
                eng.process(("bar", bar("AAA-EUR", T0 + k * H4, 100, 100 + 10 * k)))
            eng.process(("barrier", T0 + (k + 1) * H4))
        snap = [r for r in eng.journal.records if r["type"] == "snapshot"]
        return eng, snap, [r for r in eng.journal.records if r["type"] == "stale_marks"]

    eng, snap, stale = run(deliver_last=False)
    assert len(snap) == 1 and len(eng.portfolios["P"].positions) == 1
    assert len(stale) == 1 and stale[0]["instruments"] == ["AAA-EUR"] and stale[0]["policy"] == "P"
    assert snap[0]["positions_value"] == pytest.approx(2.4975 * 120.0)      # the 20:00 close, not the day's
    assert "stale_marks" in set(pt.engine_tables(eng.journal.records)["warnings"]["type"])
    eng2, snap2, stale2 = run(deliver_last=True)
    assert len(snap2) == 1 and not stale2 and snap2[0]["positions_value"] == pytest.approx(2.4975 * 130.0)


# ------------------------------------------------------------------------------------------------ directories
def test_a_copied_run_directory_recovers_with_its_own_journal(tmp_path):
    """A run directory is self-contained: a copy (a backup, a moved disk) recovers from its own files and leaves the
    original alone."""
    frames = market()
    s_a, cfg = init(tmp_path, frames, "a")
    ca = Clock(T0 + pd.Timedelta(minutes=1))
    a, _ = service(s_a, frames, ca)
    a.run(max_barriers=10, idle_sleep=30)
    close(a)
    original = {n: (s_a / n).read_bytes() for n in ("journal.jsonl", "inputs.jsonl")}
    s_b = tmp_path / "copy"
    shutil.copytree(s_a, s_b)
    eng, redone = recover(s_b)
    assert redone == 0 and eng.journal.path == s_b / "journal.jsonl"
    cb = Clock(ca.now())
    b = PaperService(eng, s_b, {"okx": FakeOkx(frames, cb)}, now=cb.now, sleep=cb.sleep, poll_s=5.0,
                     log=lambda *_: None)
    b.run(max_barriers=6, idle_sleep=30)
    close(b)
    assert {n: (s_a / n).read_bytes() for n in original} == original                   # the original is untouched
    assert len(pt.Journal.read(s_b / "journal.jsonl")) > len(pt.Journal.read(s_a / "journal.jsonl"))
    # the copy continued exactly like the original does when it continues
    a2, _ = service(s_a, frames, ca)
    a2.run(max_barriers=6, idle_sleep=30)
    assert _what_happened(a2.engine) == _what_happened(eng) and money(a2.engine) == money(eng)


def test_a_directory_of_the_first_service_version_is_resumed_and_migrated(tmp_path):
    """Before checkpoint generations the checkpoint lay in the run directory itself (``state.json``, ``streams/``,
    ``runners/``, ``ledger.parquet``) and recorded the journal's path.  Such a directory still resumes; its next
    checkpoint is a generation and the old files are moved aside."""
    frames = market()
    s_a, cfg = init(tmp_path, frames, "a")
    ca = Clock(T0 + pd.Timedelta(minutes=1))
    a, _ = service(s_a, frames, ca)
    a.run(max_barriers=10, idle_sleep=30)
    close(a)
    s_b = tmp_path / "old"
    shutil.copytree(s_a, s_b)
    gen = pt.CheckpointStore(s_b).committed()
    for name in ("streams", "runners", "ledger.parquet"):
        shutil.move(str(gen / name), str(s_b / name))
    st = json.loads((gen / "state.json").read_text())
    st["version"] = 2
    st["journal_path"] = str(s_a / "journal.jsonl")          # version 2 kept the path it was started with
    del st["journal"], st["depth"], st["seen"]
    for o in st["orders"]:
        for k in ("inputs_at", "funded_at", "allocated_at"):
            o.pop(k, None)
    (s_b / "state.json").write_text(json.dumps(st))
    shutil.rmtree(s_b / "checkpoints")
    for n in ("heartbeat.json", "run.lock"):
        (s_b / n).unlink(missing_ok=True)
    assert pt.checkpoint_dir(s_b) == s_b
    before_a = (s_a / "journal.jsonl").read_bytes()
    eng, redone = recover(s_b)
    assert redone == 0 and money(eng) == money(a.engine) and eng.journal.path == s_b / "journal.jsonl"
    assert (s_a / "journal.jsonl").read_bytes() == before_a                            # not the recorded path
    cb = Clock(ca.now())
    b = PaperService(eng, s_b, {"okx": FakeOkx(frames, cb)}, now=cb.now, sleep=cb.sleep, poll_s=5.0,
                     log=lambda *_: None)
    b.run(max_barriers=6, idle_sleep=30)
    close(b)
    new = pt.checkpoint_dir(s_b)
    assert new.parent.name == "checkpoints" and pt.CheckpointStore(s_b).verify(new) == []
    assert not (s_b / "state.json").exists() and (s_b / "checkpoints" / "legacy" / "state.json").exists()
    a2, _ = service(s_a, frames, ca)
    a2.run(max_barriers=6, idle_sleep=30)
    assert _what_happened(a2.engine) == _what_happened(eng) and money(a2.engine) == money(eng)


def test_the_input_log_is_repaired_in_place_and_read_from_where_recovery_starts(tmp_path):
    path = tmp_path / "inputs.jsonl"
    log = InputLog(path)
    events = [("barrier", T0 + i * H4, T0 + i * H4 + pd.Timedelta(seconds=3)) for i in range(50)]
    for e in events:
        log.append(e)
    log.close()
    identity = os.stat(path).st_ino
    with open(path, "a") as fh:
        fh.write('{"k": "barrier", "t": "2024-01')                         # a crash in the middle of a write
    assert InputLog.repair(path) == 50 and os.stat(path).st_ino == identity
    assert path.read_bytes().endswith(b"\n")
    # the records a checkpoint already covers are not parsed again: a damaged old line is of no consequence
    lines = path.read_text().splitlines(keepends=True)
    lines[10] = "this line is not JSON\n"
    path.write_text("".join(lines))
    assert [i for i, _ in InputLog.iter(path, skip=40)] == list(range(40, 50))
    assert [e[1] for e in InputLog.read(path, skip=45)] == [e[1] for e in events[45:]]
    assert len(InputLog.read(path)) == 10                                  # read from the start it stops there


# ------------------------------------------------------------------------------------------------ consumed depth
def test_depth_consumed_before_a_restart_is_not_available_again(tmp_path):
    """Two orders of EUR 250 meet one book of 3 AAA at 100: the second is filled for EUR 50 and waits.  The process
    restarts and the exchange returns the same book again (same event time): its depth is still used up."""
    cfg = scripted_config(sleeves=("S1", "S2"), capital=1_000.0, K=4.0)
    hist = {("okx", "AAA-EUR", "4H"): okx_frame([100, 100], [100, 100])}
    eng = make_engine(cfg, hist)
    for ev in (("bar", bar("AAA-EUR", T0, 100, 100, ENTER)), ("barrier", T0 + H4), ("settle", T0 + H4)):
        eng.process(ev)
    thin = book("AAA-EUR", T0 + H4 + pd.Timedelta(seconds=20), 99.0, 100.0, ask_sz=3.0)
    eng.process(("quote", thin))
    assert sorted(o.filled_notional for o in eng.orders.values()) == pytest.approx([50.0, 250.0])
    eng.save_state(tmp_path / "s")
    back = pt.PaperTradingEngine.load_state(tmp_path / "s", cfg, {}, pt.LiveSignalSource(cfg),
                                            {"none": pt.NoFeatures()})
    back.process(("quote", thin))                                          # the same observation after the restart
    assert sorted(o.filled_notional for o in back.orders.values()) == pytest.approx([50.0, 250.0])
    assert back.portfolios["P"].cash == pytest.approx(700.0)
    back.process(("quote", book("AAA-EUR", T0 + H4 + pd.Timedelta(seconds=30), 99.0, 100.0, ask_sz=3.0)))
    assert sorted(o.filled_notional for o in back.orders.values()) == pytest.approx([250.0, 250.0])
    assert back.portfolios["P"].cash == pytest.approx(500.0) and back.portfolios["P"].check() == []


# ------------------------------------------------------------------------------------------------ accounting
def test_an_accounting_failure_halts_the_service_at_the_next_barrier(tmp_path, monkeypatch, capsys):
    """A broken accounting invariant means the books are wrong.  The input in progress completes, the failure is
    journalled, and the engine takes no further barrier: the service stops and says why."""
    frames = market()
    state, _ = init(tmp_path, frames)
    clock = Clock(T0 + pd.Timedelta(minutes=1))
    svc, _ = service(state, frames, clock)
    plain = pt.Portfolio.check
    n = {"fills": 0}

    def check(self, marks=None):
        n["fills"] += 1
        return plain(self, marks) + ([f"{self.key}: injected invariant failure"] if n["fills"] == 3 else [])

    monkeypatch.setattr(pt.Portfolio, "check", check)
    res = svc.run(max_barriers=30, idle_sleep=30)
    eng = svc.engine
    assert res["reason"].startswith("engine halted: accounting failure") and res["barriers"] < 30
    kinds = [r["type"] for r in eng.journal.records]
    assert kinds.count("accounting_failure") == 1 and "engine_halt" in kinds
    halted_at = eng.clock
    with pytest.raises(pt.EngineHalt):
        eng.on_barrier(halted_at + H4)
    main(["status", "--state-dir", str(state)])
    out = capsys.readouterr().out
    assert "HALTED: accounting failure" in out and "accounting failures: 1" in out
    # a restart does not make it go away
    monkeypatch.setattr(pt.Portfolio, "check", plain)
    svc2, _ = service(state, frames, clock)
    assert svc2.run(max_barriers=3, idle_sleep=30)["reason"].startswith("engine halted: accounting failure")
    assert svc2.engine.clock == halted_at
