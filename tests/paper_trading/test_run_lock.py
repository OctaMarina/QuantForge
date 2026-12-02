"""One process owns a run directory - from before its recovery until it exits.

These tests start real processes through the service's command line (``service_child.py run``: the production
``main(["run", ...])`` with synthetic feeds and an accelerated clock).  A mocked PID check cannot show what matters
here: what a second process does to the files of the first one *before* it finds out that it may not run.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge.paper_trading.__main__ import main
from quant_forge.paper_trading.service import InputLog, recover

from .test_service_recovery import T0, init, market

REPO = Path(__file__).resolve().parents[2]
SPEED = 14_400 / 0.25                 # one 4-hour bar every 0.25 s of real time


def vclock(tmp_path) -> Path:
    """The virtual clock every process of a test shares: it starts one minute after the warm-up bars."""
    p = tmp_path / "vclock.json"
    p.write_text(json.dumps({"t0": time.time(), "base": str(T0 + pd.Timedelta(minutes=1)), "speed": SPEED}))
    return p


def spawn(state, clock, *extra):
    return subprocess.Popen([sys.executable, "-m", "tests.paper_trading.service_child", "run", "--state-dir",
                             str(state), "--vclock", str(clock), *map(str, extra)], cwd=REPO,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def barriers_done(state) -> int:
    try:
        return int(json.loads((state / "status.json").read_text()).get("service", {}).get("barriers", 0))
    except (OSError, ValueError):
        return 0


def wait_for(cond, timeout=60.0, what="condition"):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def identity(path):
    st = os.stat(path)
    return (st.st_dev, st.st_ino)


def assert_complete_and_recoverable(state):
    """The directory holds one coherent record: a journal without holes that is as long as the last checkpoint says,
    an input log as long as the checkpoint consumed, and a recovery that has nothing to repair."""
    on_disk = pt.Journal.read(state / "journal.jsonl")
    assert [r["seq"] for r in on_disk] == list(range(len(on_disk)))
    status = json.loads((state / "status.json").read_text())
    assert status["journal_records"] == len(on_disk)
    assert status["counters"]["inputs"] == len(InputLog.read(state / "inputs.jsonl"))
    eng, redone = recover(state)
    try:
        assert redone == 0 and eng.counters["inputs"] == status["counters"]["inputs"]
        assert all(p.check() == [] and p.cash >= 0 for p in eng.portfolios.values())
        fills = [(r["order_id"], r["time"], r.get("qty")) for r in eng.journal.records if r["type"] == "fill"]
        assert len(fills) == len(set(fills))
        return eng
    finally:
        eng.journal.close()


def finish(proc, timeout=120):
    out, err = proc.communicate(timeout=timeout)
    return proc.returncode, out, err


# ------------------------------------------------------------------------------------------------ a running owner
def test_a_second_process_is_refused_before_it_touches_the_files_of_the_running_one(tmp_path, capsys):
    state, _ = init(tmp_path, market())
    clock = vclock(tmp_path)
    owner = spawn(state, clock)                         # runs until it is told to stop
    try:
        wait_for(lambda: barriers_done(state) >= 12, what="the owner to process 12 barriers")
        before = {n: identity(state / n) for n in ("inputs.jsonl", "journal.jsonl")}
        main(["status", "--state-dir", str(state)])
        assert f"RUNNING (pid {owner.pid})" in capsys.readouterr().out
        # three contenders, one after the other, while the owner keeps writing
        for _ in range(3):
            code, out, err = finish(spawn(state, clock, "--max-barriers", 3))
            assert code != 0 and "already" in (out + err) and str(owner.pid) in (out + err)
            assert "resumed" not in out                                    # it never recovered anything
            assert owner.poll() is None, "the owner died"
            assert {n: identity(state / n) for n in before} == before      # same files: nothing replaced under it
        n_mid = barriers_done(state)
    finally:
        if owner.poll() is None:
            (state / "STOP").write_text("x")                               # `stop`: checkpoint and exit
        code, out, err = finish(owner)
    assert code == 0, err[-2000:]
    res = json.loads(out[out.index("{"):])
    assert res["reason"] == "stop requested" and res["barriers"] >= n_mid >= 12
    assert {n: identity(state / n) for n in before} == before
    eng = assert_complete_and_recoverable(state)
    assert sum(r["type"] == "service_start" for r in eng.journal.records) == 1         # one owner, one start
    main(["status", "--state-dir", str(state)])
    assert "not running" in capsys.readouterr().out


def test_processes_started_together_leave_exactly_one_owner(tmp_path):
    state, _ = init(tmp_path, market())
    clock = vclock(tmp_path)
    procs = [spawn(state, clock, "--max-barriers", 28) for _ in range(5)]
    results = [finish(p) for p in procs]
    winners = [r for r in results if r[0] == 0]
    losers = [r for r in results if r[0] != 0]
    assert len(winners) == 1, [(c, e[-300:]) for c, _, e in results]
    assert all("already" in (o + e) for _, o, e in losers)
    assert json.loads(winners[0][1][winners[0][1].index("{"):])["barriers"] == 28
    eng = assert_complete_and_recoverable(state)
    assert sum(r["type"] == "service_start" for r in eng.journal.records) == 1
    assert eng.clock >= T0 + 28 * pd.Timedelta(hours=4)


# ------------------------------------------------------------------------------------------------ a dead owner
def test_the_lock_dies_with_its_owner_and_the_next_process_recovers(tmp_path, capsys):
    state, _ = init(tmp_path, market())
    clock = vclock(tmp_path)
    owner = spawn(state, clock, "--max-barriers", 44)
    wait_for(lambda: barriers_done(state) >= 10, what="the owner to process 10 barriers")
    owner.send_signal(signal.SIGKILL)                                      # no clean-up of any kind
    owner.wait(timeout=30)
    assert (state / "run.lock").exists()                                   # the file is still there ...
    main(["status", "--state-dir", str(state)])
    assert "not running" in capsys.readouterr().out                        # ... but nobody holds it
    code, out, err = finish(spawn(state, clock, "--max-barriers", 6))
    assert code == 0, err[-2000:]
    assert "resumed" in out and json.loads(out[out.index("{"):])["barriers"] == 6
    eng = assert_complete_and_recoverable(state)
    assert sum(r["type"] == "service_start" for r in eng.journal.records) == 2
    ids = [r["event_id"] for r in eng.journal.records if r["type"] == "decision_entry"]
    assert len(ids) == len(set(ids))


def test_a_lock_file_left_by_a_dead_owner_does_not_block_even_if_its_pid_is_alive_again(tmp_path):
    """Process ids are reused.  A lock that is a file holding a pid would mistake any live process with that id for
    the owner; here the stale file names this very test process and the service starts regardless."""
    from .test_service_recovery import Clock, service

    frames = market()
    state, _ = init(tmp_path, frames)
    (state / "run.lock").write_text(str(os.getpid()))
    svc, _ = service(state, frames, Clock(T0 + pd.Timedelta(minutes=1)))
    assert svc.run(max_barriers=1, idle_sleep=30)["barriers"] == 1


def test_other_commands_that_write_the_directory_respect_the_owner(tmp_path):
    """``init`` and ``replay`` rewrite a state directory: both refuse one that a service owns."""
    from quant_forge.paper_trading import runtime as RT

    from .test_service_recovery import cfg_

    state, _ = init(tmp_path, market())
    clock = vclock(tmp_path)
    owner = spawn(state, clock)
    try:
        wait_for(lambda: barriers_done(state) >= 4, what="the owner to process 4 barriers")
        journal = identity(state / "journal.jsonl")
        with pytest.raises(pt.RunLocked, match="already"):
            RT.run_replay(cfg_().replace(data_end=T0 + pd.Timedelta(days=5)), state_dir=state)
        with pytest.raises(pt.RunLocked, match="already"):
            RT.init_paper(cfg_(), state, update=False, history={})
        with pytest.raises(pt.RunLocked, match="already"):
            recover(state)
        assert identity(state / "journal.jsonl") == journal and owner.poll() is None
    finally:
        (state / "STOP").write_text("x")
        code, _, err = finish(owner)
    assert code == 0, err[-2000:]
    assert_complete_and_recoverable(state)
