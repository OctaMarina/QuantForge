"""Child processes of the crash and locking tests: real processes on a real state directory.

    python -m tests.paper_trading.service_child run --state-dir D --vclock F [--max-barriers N] [--until T]
    python -m tests.paper_trading.service_child checkpoint --state-dir D --events E --kill-at K --count-file C

``run`` is the command line of the paper service itself (``python -m quant_forge.paper_trading run``) - the same
``main`` the operator calls, so recovery, locking and the service loop are the production path.  Only two things are
replaced, because a test has neither an exchange nor four hours per bar: the public adapters (synthetic candles and
books of ``test_service_recovery.market``) and the service's clock (a *virtual* clock: real time multiplied by a
speed, shared by every process of a test through a small file, so a restarted process finds the time that passed).

``checkpoint`` recovers the directory, feeds the logged-and-processed inputs of ``--events`` and writes a checkpoint.
With ``--kill-at K`` the process dies (``os._exit``: no clean-up of any kind, as after ``kill -9`` or a power cut)
immediately before the K-th file-system operation of that checkpoint; with ``K = 0`` it completes and writes the
number of operations to ``--count-file``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd


class VirtualClock:
    """``now = base + (real seconds since t0) x speed``; ``sleep`` waits the corresponding real time."""

    def __init__(self, path):
        d = json.loads(open(path).read())
        self.t0, self.base, self.speed = float(d["t0"]), pd.Timestamp(d["base"]), float(d["speed"])

    def now(self) -> pd.Timestamp:
        return self.base + pd.Timedelta(seconds=(time.time() - self.t0) * self.speed)

    def sleep(self, seconds: float) -> None:
        time.sleep(max(float(seconds) / self.speed, 0.0005))


def cmd_run(a) -> int:
    from quant_forge.paper_trading import adapters, service
    from quant_forge.paper_trading.__main__ import main

    from . import helpers
    from .test_service_recovery import FakeOkx, market

    helpers.install_scripted()
    clock = VirtualClock(a.vclock)
    frames = market()
    adapters.OkxPublic = lambda *args, **kw: FakeOkx(frames, clock)        # what cmd_run constructs
    adapters.BinancePublic = lambda *args, **kw: None
    plain_init = service.PaperService.__init__

    def init(self, *args, **kw):
        kw.setdefault("now", clock.now)
        kw.setdefault("sleep", clock.sleep)
        kw.setdefault("log", lambda *_: None)
        plain_init(self, *args, **kw)

    service.PaperService.__init__ = init
    argv = ["run", "--state-dir", a.state_dir]
    if a.max_barriers is not None:
        argv += ["--max-barriers", str(a.max_barriers)]
    if a.until is not None:
        argv += ["--until", a.until]
    return main(argv)


def cmd_checkpoint(a) -> int:
    from quant_forge.paper_trading.service import PaperService, event_from_json, recover

    from . import helpers

    helpers.install_scripted()
    eng, _ = recover(a.state_dir)
    now = pd.Timestamp("2024-06-01", tz="UTC")
    svc = PaperService(eng, a.state_dir, {}, now=lambda: now, log=lambda *_: None)
    with open(a.events) as fh:
        for line in fh:
            svc.feed(event_from_json(json.loads(line)))
    count = {"n": 0}

    def counted(fn):
        def wrapper(*args, **kw):
            count["n"] += 1
            if count["n"] == a.kill_at:
                os._exit(99)                         # the process is gone: nothing below this line runs
            return fn(*args, **kw)
        return wrapper

    os.replace, os.rename, os.fsync = counted(os.replace), counted(os.rename), counted(os.fsync)
    pd.DataFrame.to_parquet = counted(pd.DataFrame.to_parquet)
    svc.checkpoint()
    with open(a.count_file, "w") as fh:
        fh.write(str(count["n"]))
    return 0


def main_(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--state-dir", required=True)
    r.add_argument("--vclock", required=True)
    r.add_argument("--max-barriers", type=int, default=None)
    r.add_argument("--until", default=None)
    c = sub.add_parser("checkpoint")
    c.add_argument("--state-dir", required=True)
    c.add_argument("--events", required=True)
    c.add_argument("--kill-at", type=int, default=0)
    c.add_argument("--count-file", required=True)
    a = ap.parse_args(argv)
    return {"run": cmd_run, "checkpoint": cmd_checkpoint}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main_())
