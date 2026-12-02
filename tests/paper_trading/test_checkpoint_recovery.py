"""A checkpoint is one generation of several files that depend on each other (bar buffers, strategy arrays, the
virtual ledger, the state with its input and journal counters).  Recovery must load exactly one complete, committed
generation - whatever the process was doing when it died - and an input whose processing failed must never be
recorded as consumed.

The crashes here are real: a child process (``service_child.py``) recovers the directory with the production
recovery path, processes logged inputs and dies with ``os._exit`` immediately before a chosen file-system operation
of its checkpoint (no ``finally``, no clean-up - what ``kill -9`` or a power cut leaves behind).  The expectation is
independent of the engine: a pristine engine that processed the same logged inputs without any interruption.
"""

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge.paper_trading.service import InputLog, PaperService, event_to_json, recover

from .helpers import H4, comparable, same_records
from .test_service_recovery import (T0, Clock, FakeOkx, _load, _what_happened, init, market, money, run_steps,
                                    service)

REPO = Path(__file__).resolve().parents[2]


def child(*args, timeout=180):
    return subprocess.run([sys.executable, "-m", "tests.paper_trading.service_child", *map(str, args)], cwd=REPO,
                          capture_output=True, text=True, timeout=timeout)


def runner_state(eng):
    """The strategies' aligned arrays and counters - what a mixed generation corrupts first."""
    out = {}
    for key, r in eng.runners.items():
        f = r.arrays_frame()
        out[key] = (r.n, r.sim_start, r.keep_from, r.open_event, r.pending_event, len(r.exe),
                    f.to_json(), int(r.side.n), {k: (len(v) if isinstance(v, list) else int(v.n))
                                                 for k, v in r.extras.items()})
    return out


def assert_same_engine(ref, eng, what):
    assert same_records(comparable(ref.journal.records), comparable(eng.journal.records)), what
    assert money(ref) == money(eng) and ref.clock == eng.clock, what
    assert [o.to_dict() for o in ref.orders.values()] == [o.to_dict() for o in eng.orders.values()], what
    assert ref.ledger.frame().astype(str).equals(eng.ledger.frame().astype(str)), what
    assert runner_state(ref) == runner_state(eng), what
    assert ref.counters["inputs"] == eng.counters["inputs"], what


@pytest.fixture(scope="module")
def scenario(tmp_path_factory):
    """A reference service run (its input log is the script), a template directory checkpointed after the first
    ``n1`` inputs - with a pending order and an entry waiting for its sizing - and the inputs ``n1 .. n2`` the child
    processes before the checkpoint it dies in."""
    tmp = tmp_path_factory.mktemp("ckpt")
    frames = market()
    s_ref, cfg = init(tmp, frames, "ref")
    clock = Clock(T0 + pd.Timedelta(minutes=1))
    ref, _ = service(s_ref, frames, clock)
    run_steps(ref, clock, T0 + 34 * H4)
    events = InputLog.read(s_ref / "inputs.jsonl")
    barriers = [i for i, e in enumerate(events) if e[0] == "barrier"]
    pristine, _ = init(tmp, frames, "pristine")
    # the checkpoint the child dies in is taken right after a barrier that left an entry waiting for its sizing
    # (or an exit waiting for a book) while a position of the other instrument is open
    probe, n2 = _load(pristine, cfg), None
    for i, ev in enumerate(events):
        probe.process(ev)
        if ev[0] == "barrier" and i > barriers[16] and (probe.pending_groups or probe.pending_orders()) \
                and any(p.positions for p in probe.portfolios.values()):
            n2 = i + 1
            break
    n1 = barriers[10] + 1
    assert n2 is not None and n2 > n1 + 20
    tpl, _ = init(tmp, frames, "template")
    svc = PaperService(_load(tpl, cfg), tpl, {}, now=clock.now, log=lambda *_: None)
    for ev in events[:n1]:
        svc.feed(ev)
    svc.checkpoint()
    assert svc.engine.pending_groups or svc.engine.pending_orders()
    svc.inputs.close()
    svc.engine.journal.close()
    ev_file = tmp / "events.jsonl"
    ev_file.write_text("".join(json.dumps(event_to_json(e)) + "\n" for e in events[n1:n2]))
    return {"tmp": tmp, "cfg": cfg, "events": events, "n1": n1, "n2": n2, "template": tpl, "ev_file": ev_file,
            "pristine": pristine}


def _reference(sc, n):
    eng = _load(sc["pristine"], sc["cfg"])
    for ev in sc["events"][:n]:
        eng.process(ev)
    return eng


def test_a_process_killed_at_any_point_of_a_checkpoint_recovers_one_complete_generation(scenario, tmp_path):
    sc = scenario
    dry = tmp_path / "dry"
    shutil.copytree(sc["template"], dry)
    res = child("checkpoint", "--state-dir", dry, "--events", sc["ev_file"], "--count-file", tmp_path / "count")
    assert res.returncode == 0, res.stderr[-2000:]
    n_ops = int((tmp_path / "count").read_text())
    assert n_ops >= 8                                    # several files, several steps: there is something to tear

    def killed(k):
        d = tmp_path / f"k{k}"
        shutil.copytree(sc["template"], d)
        r = child("checkpoint", "--state-dir", d, "--events", sc["ev_file"], "--kill-at", k,
                  "--count-file", tmp_path / f"count{k}")
        return k, d, r

    with ThreadPoolExecutor(max_workers=6) as pool:
        runs = list(pool.map(killed, range(1, n_ops + 1)))
    ref_n2 = _reference(sc, sc["n2"])
    ref_end = _reference(sc, len(sc["events"]))
    # what the checkpoint that is being killed holds: open positions, an entry waiting for its sizing or an order
    # waiting for a book, strategies in a position, a virtual ledger with history
    assert any(p.positions for p in ref_n2.portfolios.values())
    assert ref_n2.pending_groups or ref_n2.pending_orders()
    assert any(r.open_event for r in ref_n2.runners.values()) and len(ref_n2.ledger) >= 4
    covered = set()
    for k, d, r in runs:
        assert r.returncode == 99, f"kill point {k}: {r.stderr[-800:]}"
        assert len(InputLog.read(d / "inputs.jsonl")) == sc["n2"]         # every input was logged before the crash
        eng, redone = recover(d)                                           # the production recovery path
        covered.add(redone)
        assert redone in (0, sc["n2"] - sc["n1"]), f"kill point {k}: neither the old nor the new generation"
        assert_same_engine(ref_n2, eng, f"kill point {k} of {n_ops}: recovered state")
        on_disk = pt.Journal.read(d / "journal.jsonl")
        assert [x["seq"] for x in on_disk] == list(range(len(on_disk))), f"kill point {k}"
        for ev in sc["events"][sc["n2"]:]:                                 # and it keeps working: 14 more barriers
            eng.process(ev)
        assert_same_engine(ref_end, eng, f"kill point {k} of {n_ops}: continuation")
        assert all(p.check() == [] for p in eng.portfolios.values())
        eng.journal.close()
    assert covered == {0, sc["n2"] - sc["n1"]}           # early kills resume the old generation, late ones the new


def test_leftovers_of_a_killed_checkpoint_are_ignored_and_removed_by_the_next_one(scenario, tmp_path):
    sc = scenario
    d = tmp_path / "run"
    shutil.copytree(sc["template"], d)
    r = child("checkpoint", "--state-dir", d, "--events", sc["ev_file"], "--kill-at", 9,
              "--count-file", tmp_path / "count")
    assert r.returncode == 99
    store = pt.CheckpointStore(d)
    before = store.committed()
    left = [p.name for p in (d / "checkpoints").iterdir() if p.name not in (before.name, "CURRENT")]
    assert left, "the killed checkpoint left nothing behind: choose another kill point"
    eng, _ = recover(d)
    assert_same_engine(_reference(sc, sc["n2"]), eng, "recovered next to the leftovers")
    eng.save_state(d)
    after = store.committed()
    assert after != before and store.verify(after) == []
    names = sorted(p.name for p in (d / "checkpoints").iterdir())
    assert names == sorted(["CURRENT", before.name, after.name]), names    # the previous generation is kept, no debris
    eng.save_state(d)
    assert before.name not in [p.name for p in (d / "checkpoints").iterdir()]          # only the newest two remain
    assert not any(p.name.endswith(".tmp") for p in d.rglob("*"))


def test_a_damaged_current_generation_falls_back_to_the_previous_complete_one(scenario, tmp_path):
    sc = scenario
    d = tmp_path / "run"
    shutil.copytree(sc["template"], d)
    svc = PaperService(recover(d)[0], d, {}, now=lambda: T0, log=lambda *_: None)
    for ev in sc["events"][sc["n1"]:sc["n2"]]:
        svc.feed(ev)
    svc.checkpoint()
    svc.inputs.close()
    svc.engine.journal.close()
    store = pt.CheckpointStore(d)
    cur = store.committed()
    victim = sorted((cur / "runners").glob("*.parquet"))[0]
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0xFF                                           # one flipped byte, same size
    victim.write_bytes(bytes(data))
    assert store.verify(cur) and "sha256" in store.verify(cur)[0]
    eng, redone = recover(d)
    assert redone == sc["n2"] - sc["n1"]                                   # the older generation + the input log
    assert_same_engine(_reference(sc, sc["n2"]), eng, "fallback generation")
    warn = [r for r in eng.journal.records if r["type"] == "checkpoint_fallback"]
    assert len(warn) == 1 and warn[0]["damaged"] == cur.name and victim.name in warn[0]["problems"][0]
    # the damaged generation is set aside and the pointer names the one that was loaded: the next checkpoint
    # continues from there and keeps a fallback that is complete
    assert (d / "checkpoints" / f"{cur.name}.damaged").is_dir() and not cur.exists()
    loaded = store.committed()
    assert loaded.name == warn[0]["loaded"] and store.verify(loaded) == []
    eng.save_state(d)
    assert store.committed().name == cur.name and [g.name for g in store.generations()] == [loaded.name, cur.name]
    assert all(store.verify(g) == [] for g in store.generations())
    eng.journal.close()
    # with no complete generation left, recovery refuses instead of guessing
    for g in (d / "checkpoints").glob("gen-*"):
        (g / "state.json").unlink()
    with pytest.raises(pt.CheckpointError, match="no complete checkpoint generation"):
        recover(d)


def test_an_input_log_shorter_than_the_checkpoint_is_refused(scenario, tmp_path):
    """A checkpoint that says it consumed more inputs than the log holds means inputs were lost: stop."""
    d = tmp_path / "run"
    shutil.copytree(scenario["template"], d)
    lines = (d / "inputs.jsonl").read_text().splitlines(keepends=True)
    (d / "inputs.jsonl").write_text("".join(lines[:-3]))
    with pytest.raises(pt.CheckpointError, match="input log"):
        recover(d)


# ------------------------------------------------------------------------------------------------ failed inputs
def test_an_input_whose_processing_failed_is_not_checkpointed_and_is_processed_again(tmp_path):
    """An exception in the middle of a barrier (here: while the second entry opportunity is evaluated) leaves the
    engine with part of the barrier's effects.  The service must not checkpoint that state, must leave a record of
    the failure, and a new process must process the logged barrier again - ending exactly where a run without the
    fault ends."""
    frames = market()
    end = T0 + 30 * H4
    s_a, _ = init(tmp_path, frames, "a")
    ca = Clock(T0 + pd.Timedelta(minutes=1))
    a, _ = service(s_a, frames, ca)
    a.run(until=end, idle_sleep=30)

    s_b, cfg = init(tmp_path, frames, "b")
    cb = Clock(T0 + pd.Timedelta(minutes=1))
    b, _ = service(s_b, frames, cb)
    plain, calls = b.engine._opportunity, {"n": 0}

    def flaky(d, t, avail):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom: transient fault while evaluating an entry")
        return plain(d, t, avail)

    b.engine._opportunity = flaky
    with pytest.raises(RuntimeError, match="boom"):
        b.run(until=end, idle_sleep=30)
    logged = InputLog.read(s_b / "inputs.jsonl")
    assert logged[-1][0] == "barrier"                                      # the input that failed is in the log
    failed_barrier = logged[-1][1]
    # nothing on disk says the barrier was consumed: a new process processes it again ...
    eng, redone = recover(s_b)
    assert redone >= 1 and eng.clock == failed_barrier and eng.counters["inputs"] == len(logged)
    # ... and the continuation of the recovered run = the run that never failed
    c = PaperService(eng, s_b, {"okx": FakeOkx(frames, cb)}, now=cb.now, sleep=cb.sleep, poll_s=5.0,
                     log=lambda *_: None)
    c.run(until=end, idle_sleep=30)
    assert _what_happened(a.engine) == _what_happened(eng) and money(a.engine) == money(eng)
    ids = [r["event_id"] for r in eng.journal.records if r["type"] == "decision_entry"]
    assert len(ids) == len(set(ids)) and len(ids) >= 4
    # the failed engine object refuses to be saved (its state is partial) and did not count the input as consumed
    with pytest.raises(pt.EngineFailure, match="partial"):
        b.engine.save_state(tmp_path / "elsewhere")
    assert b.engine.counters["inputs"] == len(logged) - 1
    # the failure is on record for the operator, and a healthy run clears it from the status
    err = [json.loads(line) for line in (s_b / "errors.jsonl").read_text().splitlines()]
    assert len(err) == 1 and err[0]["error"].startswith("RuntimeError: boom") and err[0]["input"]["k"] == "barrier"
    assert err[0]["input_index"] == len(logged) - 1 and "Traceback" in err[0]["traceback"]
    assert "failure" not in json.loads((s_b / "status.json").read_text())["service"]


def test_a_failed_input_is_visible_in_the_status_until_a_healthy_run(tmp_path, capsys):
    from quant_forge.paper_trading.__main__ import main

    frames = market()
    s_b, cfg = init(tmp_path, frames, "b")
    cb = Clock(T0 + pd.Timedelta(minutes=1))
    b, _ = service(s_b, frames, cb)
    b.engine.on_barrier = lambda t, available_at=None: (_ for _ in ()).throw(KeyError("unexpected"))
    with pytest.raises(KeyError):
        b.run(until=T0 + 3 * H4, idle_sleep=30)
    status = json.loads((s_b / "status.json").read_text())
    assert status["service"]["failure"]["error"].startswith("KeyError") and status["clock"] is not None
    main(["status", "--state-dir", str(s_b)])
    out = capsys.readouterr().out
    assert "FAILED" in out and "KeyError" in out and "not running" in out


def test_a_failing_input_stops_recovery_every_time_until_it_is_understood(tmp_path, monkeypatch):
    """A deterministic failure is not skipped: recovery raises again on the same input and changes nothing."""
    frames = market()
    s_b, cfg = init(tmp_path, frames, "b")
    cb = Clock(T0 + pd.Timedelta(minutes=1))
    b, _ = service(s_b, frames, cb)
    run_steps(b, cb, T0 + 3 * H4)
    b.checkpoint()
    committed = pt.CheckpointStore(s_b).committed()
    b.inputs.append(("quote", pt.Quote("AAA-EUR", cb.now(), 100.0, source="book", bid=99.0, ask=101.0,
                                       bids=[(99.0, 1.0)], asks=[(101.0, 1.0)])))

    def broken(self, q):
        raise ZeroDivisionError("bug in the fill path")

    monkeypatch.setattr(pt.PaperTradingEngine, "on_quote", broken)
    for _ in range(2):
        with pytest.raises(ZeroDivisionError):
            recover(s_b)
        assert pt.CheckpointStore(s_b).committed() == committed
    assert len((s_b / "errors.jsonl").read_text().splitlines()) == 2
