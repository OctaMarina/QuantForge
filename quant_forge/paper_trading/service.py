"""The live paper service: a single process that turns public market data into engine inputs.

    engine  <-  PaperService  <-  OkxPublic / BinancePublic (REST polling, no credentials, no orders)

One iteration (:meth:`PaperService.step`):

1. **monitor** - for strategies with an active stop / target the trigger instrument is polled (``tick_poll_s``); for
   instruments with open paper orders the order book is polled (``poll_s``); when the exits of the last barrier
   have filled (or ``execution.exit_wait`` passed) the barrier's entries are sized: ``("settle", T, wall time)``.
   The orders of that settle are eligible from that wall time on - a book polled before it (the one that filled
   the exit, or any older one) cannot fill them;
2. **barrier** - when the next bar boundary has passed, the confirmed candles that close at it are fetched for every
   required stream, in order and without holes (a hole in what the exchange returns is not delivered: the stream
   stays missing until the candle exists); the barrier is processed with the time the last candle was received as
   its availability, or - after ``data.barrier_grace`` - without the streams that did not arrive (journalled; only
   the strategies that need them skip the barrier, exits of the others still run);
3. **checkpoint** - one generation of state (:mod:`.storage`), then the status.

Ownership.  A run directory has one owner: :func:`serve` (the ``run`` command) takes the directory's
:class:`~.storage.RunLock` *before* recovery and keeps it until the process ends; :func:`recover` and
:meth:`PaperService.run` take it too when called on their own.  A second process is refused before it reads or
writes anything of the run.

Durability and recovery.  Every input is appended to ``inputs.jsonl`` and fsynced **before** the engine sees it; the
journal is fsynced per record; a checkpoint records how many inputs it covers and how long the journal was.  After a
crash :func:`recover` restores the last committed checkpoint generation, cuts the journal back to it and processes
the logged inputs after it again - the engine is deterministic in its inputs, so the same decisions and fills are
re-derived once, not twice.  A candle or barrier delivered again is ignored by the engine itself.  (This is paper
trading: there is no external execution whose exactly-once delivery would have to be reconciled.)

Failures.  An input that raises while it is processed leaves the engine with part of its effects.  The service
then writes **no** checkpoint: it records the failure (``errors.jsonl``, ``status.json``) and ends; the next start
recovers from the last checkpoint and processes the logged input again - and fails again, visibly, if the cause is
still there.  Nothing is ever skipped silently.

Bounded by design: polling intervals, at most ``max_candles`` per request, one book per instrument and poll.
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import pandas as pd

from .adapters import RANGE
from .config import bar_timedelta, utc
from .engine import EngineHalt, PaperTradingEngine
from .market import Bar, Quote, Tick
from .storage import (ERRORS_FILE, CheckpointError, RunLock, append_jsonl, error_record, trim_jsonl,
                      write_atomic)

__all__ = ["PaperService", "InputLog", "event_to_json", "event_from_json", "recover", "serve", "EPOCH",
           "INPUTS_FILE", "HEARTBEAT_FILE"]

EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
INPUTS_FILE = "inputs.jsonl"
HEARTBEAT_FILE = "heartbeat.json"


def _iso(t) -> str | None:
    return utc(t).isoformat() if t is not None else None


def _ts(s) -> pd.Timestamp | None:
    return pd.Timestamp(s) if s else None


def event_to_json(ev) -> dict:
    kind, x = ev[0], ev[1]
    if kind == "bar":
        return {"k": "bar", "venue": x.venue, "inst": x.instrument, "bar": x.bar, "start": _iso(x.start),
                "o": x.open, "h": x.high, "l": x.low, "c": x.close, "v": x.volume, "qv": x.quote_volume,
                "nt": x.n_trades, "tb": x.taker_buy_base, "recv": _iso(x.received)}
    if kind == "barrier":
        return {"k": "barrier", "t": _iso(x), "avail": _iso(ev[2]) if len(ev) > 2 and ev[2] is not None else None}
    if kind == "settle":
        return {"k": "settle", "t": _iso(x), "at": _iso(ev[2]) if len(ev) > 2 and ev[2] is not None else None}
    if kind == "tick":
        d = {"k": "tick", "venue": x.venue, "inst": x.instrument, "ts": _iso(x.ts), "px": x.price, "kind": x.kind,
             "recv": _iso(x.received)}
        if x.kind == "range":
            d.update(lo=x.low, hi=x.high, since=_iso(x.since))
        return d
    if kind == "quote":
        return {"k": "quote", "venue": x.venue, "inst": x.instrument, "ts": _iso(x.ts), "px": x.price,
                "src": x.source, "bid": x.bid, "ask": x.ask, "bids": [[float(p), float(s)] for p, s, *_ in x.bids],
                "asks": [[float(p), float(s)] for p, s, *_ in x.asks], "recv": _iso(x.received)}
    raise ValueError(f"unknown event {kind!r}")


def event_from_json(d: dict) -> tuple:
    k = d["k"]
    nan = float("nan")
    if k == "bar":
        return ("bar", Bar(d["inst"], d["bar"], pd.Timestamp(d["start"]), d["o"], d["h"], d["l"], d["c"], d["v"],
                           d["qv"], received=_ts(d.get("recv")), venue=d["venue"],
                           n_trades=nan if d.get("nt") is None else d["nt"],
                           taker_buy_base=nan if d.get("tb") is None else d["tb"]))
    if k == "barrier":
        return ("barrier", pd.Timestamp(d["t"]), _ts(d.get("avail")))
    if k == "settle":
        return ("settle", pd.Timestamp(d["t"]), _ts(d["at"])) if d.get("at") else ("settle", pd.Timestamp(d["t"]))
    if k == "tick":
        return ("tick", Tick(d["inst"], pd.Timestamp(d["ts"]), d["px"], d.get("kind", "trade"), _ts(d.get("recv")),
                             d["venue"], nan if d.get("lo") is None else d["lo"],
                             nan if d.get("hi") is None else d["hi"], _ts(d.get("since"))))
    if k == "quote":
        return ("quote", Quote(d["inst"], pd.Timestamp(d["ts"]), d["px"], d.get("src", "book"), d.get("bid"),
                               d.get("ask"), [tuple(b) for b in d.get("bids", [])], [tuple(a) for a in d.get("asks", [])],
                               _ts(d.get("recv")), d["venue"]))
    raise ValueError(f"unknown input record {k!r}")


def _dumps(d: dict) -> str:
    return json.dumps(d, allow_nan=True)


class InputLog:
    """Append-only, fsynced log of the engine's inputs (JSON lines)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a")

    def append(self, event) -> None:
        self._fh.write(_dumps(event_to_json(event)) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    @staticmethod
    def iter(path, skip: int = 0):
        """``(index, event)`` of the complete records after the first ``skip`` (those are counted, not parsed: a
        long-running log is read in time and memory proportional to what has to be processed again)."""
        p = Path(path)
        if not p.exists():
            return
        with open(p) as fh:
            for i, line in enumerate(fh):
                if not line.endswith("\n"):
                    return                                 # a torn last line
                if i < skip:
                    continue
                try:
                    yield i, event_from_json(json.loads(line))
                except (json.JSONDecodeError, KeyError):
                    return

    @staticmethod
    def read(path, skip: int = 0) -> list:
        """Events of an input log after the first ``skip`` (a torn last line is dropped)."""
        return [ev for _, ev in InputLog.iter(path, skip)]

    @staticmethod
    def repair(path) -> int:
        """Drop a torn last line **in place** (the file is truncated, never replaced); returns the number of
        complete records."""
        return trim_jsonl(path)


def recover(state_dir, *, artifact_root=None) -> tuple[PaperTradingEngine, int]:
    """Restore the last committed checkpoint of ``state_dir`` and re-process the logged inputs it does not cover.

    Returns ``(engine, inputs re-processed)``.  The journal is cut back to the checkpoint first, so the records the
    re-processing writes replace (never duplicate) whatever a crashed process had written after the checkpoint.

    Recovery changes the directory, so it holds the directory's :class:`~.storage.RunLock` while it works and
    raises :class:`~.storage.RunLocked` - before touching anything - when another process owns it.  An input that
    raises is recorded in ``errors.jsonl`` and the exception propagates: recovery never skips an input."""
    from . import runtime as RT
    from .config import ARTIFACT_ROOT

    state = Path(state_dir)
    if not state.is_dir():
        raise CheckpointError(f"{state} is not a run directory (initialise one with `init`)")
    with RunLock(state, purpose="recover"):
        logged = InputLog.repair(state / INPUTS_FILE)
        eng = RT.resume(state, artifact_root=artifact_root or ARTIFACT_ROOT)
        done = int(eng.counters.get("inputs", 0))
        if logged < done:
            eng.journal.close()
            raise CheckpointError(f"the input log {state / INPUTS_FILE} holds {logged} complete records, the "
                                  f"checkpoint consumed {done}: inputs were lost - the run cannot be continued")
        redone = 0
        for i, ev in InputLog.iter(state / INPUTS_FILE, skip=done):
            try:
                eng.process(ev)
            except EngineHalt:                           # the declared stop the first run made at this input
                redone += 1
                break
            except Exception as exc:
                append_jsonl(state / ERRORS_FILE, error_record(exc, input_index=i, event=event_to_json(ev),
                                                               during="recovery"))
                eng.journal.close()
                raise
            redone += 1
        if redone:
            eng.journal.write("recovery", eng.clock, inputs_reprocessed=redone, inputs_total=done + redone)
        return eng, redone


def serve(state_dir, feeds: dict, *, until=None, max_barriers: int | None = None, max_seconds: float | None = None,
          log=print, **service_options) -> dict:
    """Own ``state_dir`` and run its paper service: lock, recover, loop, final checkpoint, release.

    This is what the ``run`` command does.  The lock is taken before recovery reads or changes anything and is
    held until the loop has ended, so two processes can never work on one run - neither one after the other during
    start-up, nor at the same time."""
    if not Path(state_dir).is_dir():
        raise CheckpointError(f"{state_dir} is not a run directory (initialise one with `init`)")
    with RunLock(state_dir, purpose="run"):
        eng, redone = recover(state_dir)
        log(f"resumed {eng.config.name} v{eng.config.version} at clock {eng.clock} "
            f"({redone} logged inputs re-processed after the last checkpoint)")
        svc = PaperService(eng, state_dir, feeds, **service_options)
        try:
            return svc.run(until=until, max_barriers=max_barriers, max_seconds=max_seconds)
        finally:
            svc.close()


class PaperService:
    def __init__(self, engine: PaperTradingEngine, state_dir, feeds: dict, *, now=None, sleep=time.sleep,
                 poll_s: float = 5.0, tick_poll_s: float = 30.0, book_depth: int = 50, max_candles: int = 100,
                 heartbeat_s: float = 60.0, trigger_feed: str = "range", max_clock_offset_s: float = 2.0,
                 log=print):
        if trigger_feed not in ("range", "last"):
            raise ValueError("trigger_feed must be 'range' or 'last'")
        self.engine, self.state = engine, Path(state_dir)
        self.feeds = feeds                               # venue -> adapter (candles / book / tick)
        self.now = now or (lambda: pd.Timestamp.now(tz="UTC"))
        self.sleep, self.log = sleep, log
        self.poll_s, self.tick_poll_s, self.book_depth, self.max_candles = poll_s, tick_poll_s, book_depth, max_candles
        self.heartbeat_s, self.trigger_feed = heartbeat_s, trigger_feed
        self.max_clock_offset_s = max_clock_offset_s
        self._tick_cursor: dict = {}                     # (venue, instrument) -> end of the last closed minute seen
        self.inputs = InputLog(self.state / INPUTS_FILE)
        self.stop_requested = False
        self.failure: dict | None = None                 # an input raised: no checkpoint after this
        self._last_tick_poll = self._last_book_poll = self._last_heartbeat = None
        self._barrier_at: pd.Timestamp | None = None     # when the last barrier was processed (wall clock)
        self._checkpoint_utc: str | None = None
        self._gaps: dict = {}                            # stream -> start of the candle the exchange did not return
        self.stats = {"barriers": 0, "bars": 0, "quotes": 0, "ticks": 0, "errors": 0, "started": _iso(self.now()),
                      "last_error": None, "clock_offset_s": {}}

    def close(self) -> None:
        self.inputs.close()
        self.engine.journal.close()

    # ---------------------------------------------------------------- inputs
    def feed(self, event):
        """Log the input durably, then give it to the engine.  If the engine raises, the failure is recorded for
        the operator and the service is marked failed (it will not checkpoint the partial state)."""
        self.inputs.append(event)
        try:
            return self.engine.process(event)
        except EngineHalt:
            raise
        except Exception as exc:
            self._record_failure(event, exc)
            raise

    def _record_failure(self, event, exc) -> None:
        f = self.engine.failure or {}
        rec = error_record(exc, input_index=f.get("input_index", self.engine.counters.get("inputs")),
                           event=event_to_json(event))
        self.failure = {k: rec[k] for k in ("utc", "input_index", "error")}
        try:
            append_jsonl(self.state / ERRORS_FILE, rec)
        finally:
            self._write_status()

    def _feed_error(self, what: dict, exc) -> None:
        """A request to an exchange failed: counted, journalled, and kept as the last error of the heartbeat."""
        self.stats["errors"] += 1
        err = str(exc)[:200]
        self.stats["last_error"] = {"utc": _iso(self.now()), **{k: str(v) for k, v in what.items()}, "error": err}
        self.engine.journal.write("feed_error", self.engine.clock, error=err, **what)

    def check_clocks(self) -> dict:
        """Exchange clock minus this machine's clock, per venue (seconds, measured at the middle of the request).

        Every freshness and eligibility rule compares an exchange timestamp (a book's event time) with a local one
        (when a decision became available, when a book was received): a local clock that is off makes books look
        stale or fresh when they are not.  An offset beyond ``max_clock_offset_s`` is journalled and shown by
        `status`; the service keeps running (books are then rejected as stale rather than misused)."""
        out = {}
        for venue, feed in self.feeds.items():
            fn = getattr(feed, "server_time", None)
            if fn is None:
                continue
            try:
                t0 = utc(self.now())
                srv = utc(fn())
                t1 = utc(self.now())
            except Exception as exc:
                self._feed_error({"venue": venue, "request": "server_time"}, exc)
                continue
            out[venue] = round((srv - (t0 + (t1 - t0) / 2)).total_seconds(), 3)
        self.stats["clock_offset_s"] = out
        bad = {v: o for v, o in out.items() if abs(o) > self.max_clock_offset_s}
        if bad:
            self.stats["last_error"] = {"utc": _iso(self.now()), "error": f"clock offset {bad} s (exchange - local)"}
            self.engine.journal.write("clock_offset", self.engine.clock, offsets=out, limit_s=self.max_clock_offset_s,
                                      note="synchronise this machine's clock (NTP): book freshness and order "
                                           "eligibility compare exchange times with local times")
        return out

    def next_barrier(self) -> pd.Timestamp:
        eng = self.engine
        clock = eng.clock if eng.clock is not None else eng.config.inception - pd.Timedelta(microseconds=1)
        tds = sorted({bar_timedelta(k[0], k[2]) for k in eng.required_streams()})
        return min((((clock - EPOCH) // td) + 1) * td + EPOCH for td in tds)

    def collect_bars(self, t: pd.Timestamp) -> int:
        """Fetch and deliver, per required stream, the confirmed candles after its buffer up to ``t`` - in order.

        With ``data.gap_policy == "raise"`` a hole in what the exchange returned is never delivered: the candles
        before it are, the ones after it wait, and the stream counts as missing at the barrier (journalled as
        ``feed_gap``, retried at every collection) until the missing candle exists.  A candle is therefore never
        appended after a hole it could no longer be put in front of."""
        eng, n = self.engine, 0
        t_us = int(t.value // 1000)
        hold_gaps = eng.config.data.gap_policy == "raise"
        for key in eng.required_streams():
            venue, inst, bar = key
            buf = eng.streams[key]
            td = bar_timedelta(venue, bar)
            if buf.last_end_us is not None and buf.last_end_us >= t_us:
                continue
            if (t - EPOCH) % td != pd.Timedelta(0) and buf.last_end_us is not None \
                    and buf.last_end_us >= int((t.floor(td)).value // 1000):
                continue                                 # not due at t and already complete up to its own grid
            since = pd.Timestamp(buf.last_start_us, unit="us", tz="UTC") if buf.last_start_us is not None else None
            try:
                bars = self.feeds[venue].candles(inst, bar, since=since, limit=self.max_candles)
            except Exception as exc:                      # network / exchange error: the stream stays missing
                self._feed_error({"stream": list(key)}, exc)
                continue
            td_us = int(td.value // 1000)
            for b in sorted(bars, key=lambda b: b.start):
                start_us = int(utc(b.start).value // 1000)
                if b.end > t or (buf.last_start_us is not None and start_us <= buf.last_start_us):
                    continue
                if hold_gaps and buf.last_start_us is not None and start_us != buf.last_start_us + td_us:
                    expected = pd.Timestamp(buf.last_start_us + td_us, unit="us", tz="UTC")
                    if self._gaps.get(key) != expected:
                        self._gaps[key] = expected
                        self.stats["errors"] += 1
                        self.stats["last_error"] = {"utc": _iso(self.now()), "stream": str(list(key)),
                                                    "error": f"candle starting {expected} is missing"}
                        eng.journal.write("feed_gap", eng.clock, stream=list(key), missing_start=expected,
                                          next_returned=b.start,
                                          note="not delivered: the stream waits for the missing candle")
                    break
                self._gaps.pop(key, None)
                self.feed(("bar", b))
                n += 1
        self.stats["bars"] += n
        return n

    def poll_books(self) -> int:
        eng, n = self.engine, 0
        for venue, inst in sorted({(o.venue, o.instrument) for o in eng.pending_orders() if o.source == "book"}):
            try:
                q = self.feeds[venue].book(inst, self.book_depth)
            except Exception as exc:
                self._feed_error({"instrument": inst}, exc)
                continue
            self.feed(("quote", q))
            n += 1
        self.stats["quotes"] += n
        return n

    def poll_ticks(self) -> int:
        """Observe the trigger instruments whose stop / target concerns a portfolio (a held position or a waiting
        entry).

        ``trigger_feed == "range"`` (default, when the adapter offers ``trigger_ticks``): the 1-minute candles of
        the instrument since the bracket's activation, the last barrier or the last poll - whichever is latest -
        so every trade since then is covered: a level crossed and left again between two polls triggers at the next
        poll.  Closed minutes are delivered once, the forming one at every poll.  After downtime the window
        reaches back to the last barrier (bounded by what one request returns): a level crossed meanwhile is acted
        on now, at the book observed now.  ``"last"``: the last traded price only (a crossing shorter than the
        polling interval is then seen only when its 4-hour candle has closed)."""
        eng, n = self.engine, 0
        for (venue, inst), active_from in sorted(eng.watched_triggers().items()):
            feed = self.feeds[venue]
            try:
                if self.trigger_feed == "range" and hasattr(feed, "trigger_ticks"):
                    start = max(t for t in (active_from, eng.clock, self._tick_cursor.get((venue, inst)))
                                if t is not None)
                    ticks = [tk for tk in feed.trigger_ticks(inst, since=start) if tk.since >= start.floor("1min")]
                else:
                    ticks = [feed.tick(inst)]
            except Exception as exc:
                self._feed_error({"instrument": inst}, exc)
                continue
            for tk in ticks:
                self.feed(("tick", tk))
                n += 1
                if tk.kind == "range" and tk.since is not None and utc(tk.ts) - utc(tk.since) >= RANGE:
                    self._tick_cursor[(venue, inst)] = utc(tk.since) + RANGE      # a closed minute: never again
        self.stats["ticks"] += n
        return n

    # ---------------------------------------------------------------- one iteration
    def settle(self, t) -> None:
        """Size the entries of barrier ``t`` now.  The wall time is read here - after every book that filled an
        exit was received - and goes into the input log with the event, so a replay of the log sizes them at the
        same moment; the books polled next are the first ones that can fill the new orders."""
        self.feed(("settle", t, utc(self.now())))

    def monitor(self, now: pd.Timestamp) -> None:
        eng = self.engine
        if self._last_tick_poll is None or (now - self._last_tick_poll).total_seconds() >= self.tick_poll_s:
            self._last_tick_poll = now
            self.poll_ticks()
        if eng.pending_orders() and (self._last_book_poll is None
                                     or (now - self._last_book_poll).total_seconds() >= self.poll_s):
            self._last_book_poll = now
            self.poll_books()
        if eng.pending_groups:
            wait = eng.config.execution.td("exit_wait") or pd.Timedelta(0)
            exits_open = any(o.action == "exit" for o in eng.pending_orders())
            waited = self._barrier_at is None or now - self._barrier_at >= wait
            if not exits_open or waited:
                self.settle(eng.clock)
                self.poll_books()
                self._last_book_poll = now

    def step(self) -> str:
        now = utc(self.now())
        eng = self.engine
        self.monitor(now)
        t = self.next_barrier()
        if now < t:
            return "wait"
        self.collect_bars(t)
        ready = utc(self.now())                          # decisions are available once their last candle is received
        grace = pd.Timedelta(eng.config.data.barrier_grace)
        missing = eng.missing_streams(t)
        if missing and ready < t + grace:
            return "waiting_for_candles"
        self.feed(("barrier", t, ready))
        self._barrier_at = ready
        self.stats["barriers"] += 1
        self.poll_ticks()
        self.poll_books()
        self._last_book_poll = self._last_tick_poll = now
        if eng.pending_groups and not any(o.action == "exit" for o in eng.pending_orders()):
            self.settle(t)
            self.poll_books()
        self.check_clocks()
        self.checkpoint()
        return "barrier"

    def checkpoint(self) -> None:
        from .runtime import write_run_files

        write_run_files(self.engine, self.state)
        self._checkpoint_utc = _iso(self.now())
        self._write_status()

    def _write_status(self) -> None:
        """``status.json``: the engine's view plus the service block.  Not part of the state; after a failed input
        it is written without a checkpoint and carries the failure."""
        try:
            st = self.engine.status()
        except Exception as exc:                          # a partial state may not even describe itself
            st = {"config": self.engine.config.name, "fingerprint": self.engine.config.fingerprint(),
                  "clock": _iso(self.engine.clock), "portfolios": {}, "status_error": str(exc)[:200]}
        svc = {**self.stats, "checkpoint_utc": self._checkpoint_utc, "pid": os.getpid()}
        try:
            svc["next_barrier"] = _iso(self.next_barrier())
        except Exception:
            svc["next_barrier"] = None
        if self.failure is not None:
            svc["failure"] = self.failure
        write_atomic(self.state / "status.json", json.dumps({**st, "service": svc}, indent=1, default=str),
                     durable=False)

    def heartbeat(self, what: str, *, force: bool = False) -> None:
        """``heartbeat.json`` every ``heartbeat_s``: that the loop is alive and what it is doing between
        checkpoints (which happen only at barriers), its feed errors and what it is waiting for."""
        now = utc(self.now())
        if not force and self._last_heartbeat is not None \
                and (now - self._last_heartbeat).total_seconds() < self.heartbeat_s:
            return
        self._last_heartbeat = now
        eng = self.engine
        hb = {"utc": _iso(now), "wall_utc": str(pd.Timestamp.now(tz="UTC")), "pid": os.getpid(), "state": what,
              "clock": _iso(eng.clock), "next_barrier": _iso(self.next_barrier()),
              "pending_orders": len(eng.pending_orders()), "unsized_entry_groups": len(eng.pending_groups),
              "missing_streams": len(eng.health.get("missing_streams", [])),
              "withheld_gaps": {"|".join(k): str(v) for k, v in self._gaps.items()},
              "feed_errors": self.stats["errors"], "last_error": self.stats["last_error"],
              "clock_offset_s": self.stats["clock_offset_s"], "max_clock_offset_s": self.max_clock_offset_s,
              "barriers": self.stats["barriers"], "halted": eng.health.get("halted", ""),
              "interval_s": self.heartbeat_s}
        write_atomic(self.state / HEARTBEAT_FILE, json.dumps(hb, indent=1, default=str), durable=False)

    # ---------------------------------------------------------------- loop
    def run(self, *, until=None, max_barriers: int | None = None, max_seconds: float | None = None,
            idle_sleep: float = 2.0) -> dict:
        """Run until ``until`` (UTC), ``max_barriers`` barriers, ``max_seconds`` of wall time, a ``STOP`` file in the
        state directory, or SIGINT / SIGTERM.  The directory's lock is held for the whole call.  A final checkpoint
        is written unless an input failed (then the last checkpoint and the input log stay the state)."""
        until = utc(until) if until is not None else None
        t0, done = time.time(), 0
        lock = RunLock(self.state, purpose="run").acquire()
        old = {}
        try:
            stop_file = self.state / "STOP"
            if stop_file.exists():
                stop_file.unlink()

            def handler(signum, frame):
                self.stop_requested = True

            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    old[sig] = signal.signal(sig, handler)
                except ValueError:                       # not the main thread
                    pass
            self.engine.journal.write("service_start", self.engine.clock, pid=os.getpid(), until=_iso(until),
                                      max_barriers=max_barriers, trigger_feed=self.trigger_feed)
            self.check_clocks()
            self.checkpoint()                            # status.json names this process from its first second
            self.heartbeat("starting", force=True)
            reason = "stopped"
            try:
                while True:
                    if self.stop_requested or stop_file.exists():
                        reason = "stop requested"
                        break
                    if until is not None and utc(self.now()) >= until:
                        reason = "until reached"
                        break
                    if max_seconds is not None and time.time() - t0 >= max_seconds:
                        reason = "time limit"
                        break
                    try:
                        what = self.step()
                    except EngineHalt as exc:
                        reason = f"engine halted: {exc}"
                        break
                    self.heartbeat(what, force=(what == "barrier"))
                    if what == "barrier":
                        done += 1
                        self.log(f"[{utc(self.now()):%Y-%m-%d %H:%M:%S}] barrier {self.engine.clock} processed: "
                                 f"{len(self.engine.pending_orders())} open orders, "
                                 f"{len(self.engine.health['missing_streams'])} missing streams")
                        if max_barriers is not None and done >= max_barriers:
                            reason = "barrier limit"
                            break
                    else:
                        self.sleep(idle_sleep)
            finally:
                if self.engine.failure is None:
                    self.engine.journal.write("service_stop", self.engine.clock, reason=reason, barriers=done)
                    self.checkpoint()
                    self.heartbeat(f"stopped: {reason}", force=True)
                else:                                    # partial state: nothing is checkpointed
                    self._write_status()
                if stop_file.exists():
                    stop_file.unlink()
        finally:
            for sig, h in old.items():
                signal.signal(sig, h)
            lock.release()
        return {"reason": reason, "barriers": done, **self.stats}
