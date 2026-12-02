"""The paper-trading engine: closed bars, ticks and book observations in; decisions, orders, fills and equity out.

One engine runs one experiment (:class:`~.config.EngineConfig`): its strategy sleeves on every traded and virtual-only
asset, and its alternative portfolios.  The same call sequence drives a historical replay and a live process::

    eng = PaperTradingEngine(config, models, signal_source, feature_sources, journal_path=...)
    eng.warm_start(history)                 # bars before the inception: indicators, virtual strategy state
    eng.on_bar(bar)                         # every confirmed candle of every stream
    eng.on_barrier(T, available_at)         # once every stream closing at T delivered: decisions and exit orders
    eng.on_tick(tick)                       # price observations of trigger instruments (stops / targets)
    eng.on_quote(quote)                     # book observations of execution instruments: fills
    eng.settle(T, at)                       # size the entries of the barrier (after its exits filled)
    eng.save_state(dir) / PaperTradingEngine.load_state(dir, ...)

Time.  The engine never reads a clock: every time it uses arrives with an input (candle receive times, the barrier's
availability, event and receive times of ticks and books, the wall time of a settle), so a logged input sequence
reproduces a run exactly.  ``seen`` is the latest of those times - what the engine can know "now" is.  An order is
never eligible before the moment it was created (``available_at``, see :mod:`.execution`): an entry sized at a
settle cannot be filled by an observation that was received before that settle.  A historical replay has no wall
clock; its feed stamps every event of a barrier with the barrier's time and issues ``("settle", T)`` without a wall
time - the declared *same-timestamp* replay convention, under which the exits of a barrier and the entries they fund
fill at the one observation of that timestamp.

At a barrier ``T`` the engine, in this order:

1. expires entry orders that waited too long;
2. books the daily snapshot of the UTC day that ended at ``T`` (``valuation.snapshot == "at_barrier"``);
3. advances every strategy whose bar closed at ``T`` (its own ``simulate`` on point-in-time signal rows) - also the
   virtual-only assets - and updates the virtual trade ledger; a stream without its bar is journalled and only the
   strategies that need it are skipped;
4. turns exit decisions into exit orders of every portfolio that holds the trade (an exit never waits for a feature
   panel or a model);
5. turns the entry decisions of traded assets into *opportunities*: decision-time model inputs, the model vintage in
   force, its probability and sizing constants, the units every portfolio's rule requests - recorded for every
   portfolio whether or not it takes the trade, with a reason code;
6. sizes the entries (``allocation == "at_decision"``) or leaves them for :meth:`settle`.

Sizing is joint and pro rata per portfolio (:meth:`~.portfolio.Portfolio.allocate`): all entries decided at the
barrier, in a canonical order, one common scale - so the result does not depend on the order in which sleeves or
assets are visited.  Portfolios never share state: each has its own cash, reservations, orders, positions and its
own copy of every observed order book.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .. import sizing as qz
from .config import MODEL_RULES, POLICY_RULES, VOL_RULES, ConfigError, EngineConfig, bar_timedelta, utc, validate
from .execution import CostModel, DepthBook, Order, fill_buy, fill_sell, sliced
from .features import FeatureError, NotInResearchUniverse, feature_set_streams
from .ledger import VirtualLedger
from .market import Bar, BarBuffer, InstrumentRules, Quote, Tick
from .models import ModelError
from .portfolio import Portfolio
from .signals import Decision, StrategyRunner
from .storage import CheckpointError, CheckpointStore, fsync_dir, trim_jsonl

__all__ = ["PaperTradingEngine", "Journal", "GapError", "EngineHalt", "EngineFailure", "REASONS",
           "feature_columns_of"]

STATE_VERSION = 3
STATE_VERSIONS = (2, 3)                  # version 2: before order timelines, generations and persisted depth
JOURNAL_FILE = "journal.jsonl"
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")

#: reason codes of an opportunity in a portfolio
REASONS = {
    "ACCEPTED": "entry order created for the requested size",
    "BUDGET_CUT": "entry order created, scaled down pro rata by the unit / gross budget",
    "CASH_LIMITED": "entry order created, scaled down pro rata by available cash",
    "ML_ZERO": "the sizing rule requested no position (meta-model probability at or below break-even)",
    "BUDGET_FULL": "no free budget",
    "CASH_NONE": "no available cash",
    "MIN_SIZE": "allocation below the minimum order (units, quote amount or the instrument's minimum size)",
    "DATA_MISSING": "model inputs could not be computed from data available at the decision",
    "MODEL_UNAVAILABLE": "no model vintage for the decision",
    "MODEL_STALE": "the model vintage's refit is due and the policy rejects entries",
    "LATE_DATA": "the decision became known after its own barrier (backfill) or too long after its bar: not traded",
    "RESEARCH_UNIVERSE": "not in the research trade list that a reproduction audits (never closed in the study's data)",
    "RISK_ASSET_LIMIT": "cut by the per-asset unit limit",
    "RISK_DRAWDOWN_HALT": "no new entries while the drawdown halt is active",
    "SHADOW_BEFORE_START": "decided before the sleeve's trading start: the strategy's own position only",
    "NOT_IN_PORTFOLIO": "the portfolio does not trade this sleeve / asset",
}


class GapError(RuntimeError):
    """A candle is missing in a stream (live adapters must backfill before delivering)."""


class EngineHalt(RuntimeError):
    """A declared policy stops the engine (model missing or stale under ``halt``, accounting failure)."""


class EngineFailure(RuntimeError):
    """An input raised while it was processed: the engine holds part of that input's effects.  Such an engine
    processes nothing more and cannot be saved - the last checkpoint and the input log are the state."""


def _json_default(o):
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, set):
        return sorted(o)
    return str(o)


class Journal:
    """Append-only record of everything the engine did (JSON lines on disk when ``path`` is given).

    ``durable=True`` flushes and ``fsync``s after every record, so nothing the engine decided can be lost with the
    process.  A torn last line (a crash in the middle of a write) is dropped by :meth:`read`."""

    def __init__(self, path=None, records: list | None = None, durable: bool = False):
        self.records: list[dict] = list(records or [])
        self.path = Path(path) if path else None
        self.durable = durable
        self._fh = None

    def write(self, kind: str, clock, **data) -> dict:
        rec = {"seq": len(self.records), "type": kind, "clock": clock.isoformat() if clock is not None else None}
        rec.update(data)
        self.records.append(rec)
        if self.path is not None:
            if self._fh is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                new = not self.path.exists()
                self._fh = open(self.path, "a")
                if new and self.durable:
                    fsync_dir(self.path.parent)
            self._fh.write(json.dumps(rec, default=_json_default) + "\n")
            if self.durable:
                self._fh.flush()
                os.fsync(self._fh.fileno())
        return rec

    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        if self._fh is not None:
            self.flush()
            self._fh.close()
            self._fh = None

    def frame(self, kind: str | None = None) -> pd.DataFrame:
        recs = self.records if kind is None else [r for r in self.records if r["type"] == kind]
        return pd.DataFrame(recs)

    @classmethod
    def read(cls, path, upto: int | None = None) -> list[dict]:
        """Records of a journal file; a last line that is not complete JSON (torn write) is ignored."""
        out = []
        with open(path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                if not line.endswith("\n"):
                    break
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    break
        return out[:upto] if upto is not None else out

    @staticmethod
    def rewrite(path, records) -> None:
        """Atomically replace a journal file by ``records`` (recovery: drop what a checkpoint does not cover)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w") as fh:
            for r in records:
                fh.write(json.dumps(r, default=_json_default) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)


def feature_columns_of(cfg: EngineConfig, sleeve, registry=None) -> list | None:
    """Columns the sleeve's feature set produces (model inputs must be among them), or ``None`` if unknown."""
    from .features import feature_set_columns

    return feature_set_columns(sleeve.feature_set, sleeve.strategy, cfg, registry)


class PaperTradingEngine:
    def __init__(self, config: EngineConfig, models, signal_source, feature_sources, *, journal_path=None,
                 journal: Journal | None = None, durable: bool = False, check: bool = True):
        if check:
            problems = validate(config)
            if problems:
                raise ConfigError(f"configuration {config.name!r} cannot run:\n  - " + "\n  - ".join(problems))
        self.config = config
        self.models = dict(models) if isinstance(models, Mapping) else (
            {k: models for k in config.models} if models is not None else {})
        self.signals = signal_source
        if isinstance(feature_sources, Mapping):
            self.features = dict(feature_sources)
        elif feature_sources is None:
            self.features = {}
        else:
            self.features = {getattr(feature_sources, "feature_set", s.feature_set): feature_sources
                             for s in config.sleeves}
            for s in config.sleeves:
                self.features.setdefault(s.feature_set, feature_sources)
        for s in config.sleeves:
            if s.feature_set != "none" and s.feature_set not in self.features and any(
                    p.rule in VOL_RULES for p in config.portfolios):
                raise ConfigError(f"sleeve {s.key}: no feature source for feature set {s.feature_set!r}")
            if s.model and s.model_set not in self.models:
                raise ConfigError(f"sleeve {s.key}: model set {s.model_set!r} was not loaded")
        self.journal = journal or Journal(journal_path, durable=durable)
        self.cost = CostModel(config.cost)
        self.clock: pd.Timestamp | None = None
        self.streams: dict = {k: BarBuffer(k) for k in config.streams()}
        self.stream_roles = config.streams()
        self.runners: dict = {(s.key, a): StrategyRunner(s, a, self.streams[s.runner_stream(a)])
                              for s in config.sleeves for a in config.all_assets}
        self.portfolios: dict = {p.key: Portfolio(p) for p in config.portfolios}
        self.orders: dict[str, Order] = {}
        self._open_idx: dict[str, Order] = {}             # the pending / partly filled ones, in creation order
        self.events: dict[str, dict] = {}          # tradable entry opportunities: inputs, probability, requests
        self.ledger = VirtualLedger()
        self.marks: dict[str, float] = {}          # daily valuation marks (instrument -> price)
        self.exec_marks: dict[str, float] = {}     # last execution-bar close per execution instrument
        self.pending_groups: list = []             # [(barrier, [event ids])] waiting for settle()
        self.last_quotes: dict = {}                # (venue, instrument, source) -> Quote
        self._depth: dict = {}                     # (portfolio, quote uid) -> DepthBook
        self.rules = {inst: InstrumentRules.from_mapping(r) for inst, r in config.execution.instruments.items()}
        self.counters = _counters()
        self.seen: pd.Timestamp | None = None      # the latest time any input carried (what "now" is at least)
        self.failure: dict | None = None           # set when an input raised: the state is partial (EngineFailure)
        self.timing = {"barrier_s": 0.0, "features_s": 0.0, "signals_s": 0.0}
        self.health = {"last_barrier": None, "missing_streams": [], "never_delivered": [], "accounting": [],
                       "models": {}, "halted": ""}
        self._order_asset: dict[str, str] = {}
        self._tick_index: dict = {}
        for (sk, a), r in self.runners.items():
            if r.profile.brackets is not None:
                v, inst, _ = r.sleeve.runner_stream(a)
                self._tick_index.setdefault((v, inst), []).append((sk, a))

    # ================================================================================================ warm start
    def warm_start(self, history: Mapping, until=None) -> dict:
        """Load the bars that ended before ``until`` (default: the inception) and bring every strategy to its state at
        that time.  Portfolios stay flat: decisions found in the history are virtual (the ledger is seeded with the
        strategies' own trades) and a position a strategy holds at the start is never bought late."""
        until = utc(until if until is not None else self.config.inception)
        u_us = int(until.value // 1000)
        info = {}
        for key, frame in history.items():
            if key not in self.streams:
                continue
            f = frame[frame["bar_end_us"] < u_us]
            self.streams[key] = BarBuffer(key, f)
            info[key] = len(f)
        self._refresh_marks(until - pd.Timedelta(microseconds=1))
        held = {}
        for (sk, a), r in self.runners.items():
            s = r.sleeve
            r.exe = self.streams[s.runner_stream(a)]
            sig = self.streams[s.signal_stream(a)]
            t0 = time.time()
            arr = self.signals.warmup_arrays(sk, a, sig.frame()) if len(sig) else _empty_arrays()
            dec = r.warm_start(arr, len(r.exe))
            self._ledger_update(dec, tradable=False, historical=True)
            if r.open_event:
                held[f"{sk}|{a}"] = r.open_event
            if a in self.config.assets:
                self.journal.write("warm_start", None, sleeve=sk, asset=a, signal_bars=len(sig), runner_bars=r.n,
                                   strategy_position=r.open_event, pending_entry=r.pending_event,
                                   last_bar_end=str(_ts(r.exe.last_end_us)) if r.n else None,
                                   seconds=round(time.time() - t0, 3))
        self.clock = until - pd.Timedelta(microseconds=1)
        self.journal.write("engine_start", None, config=self.config.name, version=self.config.version,
                           mode=self.config.mode, fingerprint=self.config.fingerprint(),
                           config_sha256=self.config.sha256(), inception=self.config.inception,
                           models={k: m.manifest.get("sha256") for k, m in self.models.items()},
                           signal_source=getattr(self.signals, "mode", "?"),
                           feature_sources={k: getattr(v, "mode", "?") for k, v in self.features.items()},
                           virtual_positions_at_start=held, virtual_trades_in_history=len(self.ledger),
                           initialization=self.config.initialization)
        return info

    # ================================================================================================ dispatch
    def process(self, event) -> object:
        """One input event ``("bar", Bar) | ("barrier", T[, available_at]) | ("tick", Tick) | ("quote", Quote) |
        ("settle", T[, wall time])`` - the form inputs are logged in and replayed from.

        The input counts as consumed only when it was processed completely.  If it raises, the engine keeps the
        partial effects in memory but is marked failed: it refuses further inputs and cannot be saved, so the
        partial state can never become a checkpoint (a declared :class:`EngineHalt` is a completed input)."""
        if self.failure is not None:
            raise EngineFailure(f"the engine failed on input {self.failure['input_index']} "
                                f"({self.failure['error']}): its state is partial - restore the last checkpoint")
        try:
            out = self._dispatch(event)
        except EngineHalt:
            self.counters["inputs"] += 1
            raise
        except BaseException as exc:
            self.failure = {"input_index": int(self.counters["inputs"]), "kind": event[0],
                            "error": f"{type(exc).__name__}: {exc}"[:500]}
            raise
        self.counters["inputs"] += 1
        return out

    def _dispatch(self, event) -> object:
        kind = event[0]
        if kind == "bar":
            return self.on_bar(event[1])
        if kind == "barrier":
            return self.on_barrier(event[1], event[2] if len(event) > 2 else None)
        if kind == "tick":
            return self.on_tick(event[1])
        if kind == "quote":
            return self.on_quote(event[1])
        if kind == "settle":
            return self.settle(event[1] if len(event) > 1 else None, event[2] if len(event) > 2 else None)
        raise ValueError(f"unknown input event {kind!r}")

    def _see(self, *times) -> None:
        for t in times:
            if t is not None:
                t = utc(t)
                if self.seen is None or t > self.seen:
                    self.seen = t

    # ================================================================================================ market events
    def on_bar(self, bar: Bar) -> str:
        key = bar.key
        self._see(bar.received if bar.received is not None else bar.end)
        if key not in self.streams:
            return "ignored"
        d = self.config.data
        row = bar.as_row(seq_origin=d.seq_origin, empty_bars=d.empty_bars)
        if d.gap_policy == "raise" and self.streams[key].status_of(row) == "gap":
            # refused before anything changes: the candle is not in the buffer and can still be delivered in order
            self.counters["gaps"] += 1
            self.journal.write("gap_refused", self.clock, stream=list(key), start=bar.start)
            raise GapError(f"missing candle(s) before {bar.start} in {key}: backfill before delivering")
        status = self.streams[key].append(row)
        self.counters["bars"] += 1
        if status == "duplicate":
            self.counters["duplicates"] += 1
            self.journal.write("duplicate_bar_ignored", self.clock, stream=list(key), start=bar.start)
        elif status == "conflict":
            self.counters["conflicts"] += 1
            self.journal.write("conflicting_bar_ignored", self.clock, stream=list(key), start=bar.start,
                               close=bar.close)
        elif status == "out_of_order":
            self.counters["out_of_order"] += 1
            self.journal.write("out_of_order_bar_ignored", self.clock, stream=list(key), start=bar.start)
        elif status == "gap":
            self.counters["gaps"] += 1
            self.journal.write("gap", self.clock, stream=list(key), start=bar.start)
        return status

    def _refresh_marks(self, t: pd.Timestamp) -> None:
        t_us = int(t.value // 1000)
        v = self.config.valuation
        for a in self.config.assets:
            key = v.stream(a)
            buf = self.streams.get(key)
            if buf is not None and len(buf):
                c = buf.last_close_upto(t_us)
                if c is not None:
                    self.marks[key[1]] = float(c)
        for s in self.config.sleeves:
            for a in self.config.assets:
                key = s.exec_stream(a)
                buf = self.streams.get(key)
                if buf is not None and len(buf):
                    c = buf.last_close_upto(t_us)
                    if c is not None:
                        self.exec_marks[key[1]] = float(c)

    def due_streams(self, t) -> list:
        """Streams whose candle closes at ``t`` (what a live adapter waits for before calling the barrier)."""
        t = utc(t)
        return [k for k in self.streams if (t - EPOCH) % bar_timedelta(k[0], k[2]) == pd.Timedelta(0)]

    def required_streams(self) -> list:
        """Streams the engine must be fed: runner, signal, execution and mark streams always; feature-panel streams
        only when their feature source computes from the buffers (a batch source carries its own history)."""
        live = {fs for fs, src in self.features.items() if getattr(src, "mode", "") == "live"}
        need_panel = {b for s in self.config.sleeves if s.feature_set in live
                      for a in self.config.assets for b in feature_set_streams(self.config, s, a)}
        return [k for k, roles in self.stream_roles.items() if roles != ("feature_panel",) or k in need_panel]

    def missing_streams(self, t) -> list:
        t = utc(t)
        t_us = int(t.value // 1000)
        req = set(self.required_streams())
        return [k for k in self.due_streams(t) if k in req and (self.streams[k].last_end_us is None
                                                                 or self.streams[k].last_end_us < t_us)]

    # ================================================================================================ barrier
    def on_barrier(self, t, available_at=None) -> list[Order]:
        t = utc(t)
        if self.health["halted"]:
            raise EngineHalt(self.health["halted"])
        if self.clock is not None and t <= self.clock:
            self.journal.write("duplicate_barrier_ignored", self.clock, barrier=t)
            return []
        t0 = time.time()
        if self.pending_groups:                       # entries of an earlier barrier that were never settled
            self.settle(self.clock)
        self.clock = t
        avail = max(t, utc(available_at)) if available_at is not None else t
        self._see(avail)
        self._expire(avail)
        self._refresh_marks(t)
        if self.config.valuation.snapshot == "at_barrier":
            self._daily_snapshot(t)
        missing = self.missing_streams(t)
        self.health.update(last_barrier=t.isoformat(), missing_streams=[list(k) for k in missing])
        # a stream that never delivered a candle (an instrument not listed yet) is reported when that set changes,
        # a stream that delivered before and has no candle for this barrier at every barrier it misses
        absent = sorted(list(k) for k in missing if not len(self.streams[k]))
        late = [k for k in missing if len(self.streams[k])]
        if late or absent != self.health.get("never_delivered", []):
            self.journal.write("missing_streams", t, streams=[list(k) for k in late],
                               never_delivered=absent,
                               roles={"|".join(k): list(self.stream_roles[tuple(k)]) for k in (late + absent)[:20]})
        self.health["never_delivered"] = absent
        ts = time.time()
        decisions = self._step_runners(t)
        self.timing["signals_s"] += time.time() - ts
        self._ledger_update(decisions, historical=False)
        new_orders: list[Order] = []
        for d in decisions:
            if d.kind in ("strategy_entry_fill", "strategy_exit_fill") and d.asset in self.config.assets:
                v = {k: v for k, v in d.strategy_view.items() if k != "signal_row"}
                self.journal.write(d.kind, t, sleeve=d.sleeve, asset=d.asset, event_id=d.event_id,
                                   time=d.decision_time, reason=d.reason, **v)
        # exits (and censored / dropped strategy positions) - never blocked by entry data
        for d in decisions:
            if d.kind in ("exit", "censor"):
                new_orders += self._on_exit_decision(d, t, avail)
            elif d.kind == "entry_dropped":
                self._cancel_entries(d.event_id, "the strategy's entry order was discarded by a data break")
        # entries: opportunities of traded assets
        entries = []
        for d in decisions:
            if d.kind != "entry" or d.asset not in self.config.assets:
                continue
            start = self.config.start_of(d.sleeve, d.asset)
            if d.decision_time < start:
                self.journal.write("shadow_entry", t, sleeve=d.sleeve, asset=d.asset, event_id=d.event_id,
                                   decision_time=d.decision_time, trading_start=start, reason="SHADOW_BEFORE_START")
                continue
            tf = time.time()
            ev = self._opportunity(d, t, avail)
            self.timing["features_s"] += time.time() - tf
            entries.append(ev["event_id"])
        if entries:
            order = {s.key: i for i, s in enumerate(self.config.sleeves)}
            entries.sort(key=lambda e: (order[self.events[e]["sleeve"]], self.events[e]["asset"]))
            if self.config.execution.allocation == "at_decision":
                new_orders += self._allocate(t, entries, avail, avail)
            else:
                self.pending_groups.append((t, entries, avail))
        self.timing["barrier_s"] += time.time() - t0
        return new_orders

    def _step_runners(self, t: pd.Timestamp) -> list:
        t_us = int(t.value // 1000)
        out = []
        for (sk, a), r in self.runners.items():
            s = r.sleeve
            buf = r.exe
            ends = buf.cols["bar_end_us"]
            if r.n >= len(buf) or ends.a[r.n] > t_us:
                continue
            sig_buf = buf if s.contract == "signal_bars" else self.streams[s.signal_stream(a)]
            while r.n < len(buf) and ends.a[r.n] <= t_us:
                if s.contract == "signal_bars":
                    k = r.n
                else:
                    k = sig_buf.index_of_start(int(buf.cols["bar_start_us"].a[r.n]))
                    if k is None and a in self.config.assets:
                        self.journal.write("signal_bar_missing", t, sleeve=sk, asset=a,
                                           bar_start=_ts(buf.cols["bar_start_us"].a[r.n]))
                srow = self.signals.row(sk, a, _View(sig_buf, k + 1)) if k is not None else None
                r.advance(srow)
                for d in r.step():
                    d.strategy_view["signal_row"] = srow
                    out.append(d)
        return out

    def _ledger_update(self, decisions, *, historical: bool, tradable: bool | None = None) -> None:
        led = self.ledger
        for d in decisions:
            if d.kind == "entry":
                s = self.config.sleeve(d.sleeve)
                tr = (d.asset in self.config.assets) if tradable is None else tradable
                led.decided(d.event_id, d.sleeve, s.model or s.key, d.asset, d.side, d.decision_time, tradable=tr,
                            historical=historical)
            elif d.kind == "strategy_entry_fill":
                if d.event_id not in led.rows:          # a trade of the warm-up history: decided at its signal bar's close
                    s = self.config.sleeve(d.sleeve)
                    tr = (d.asset in self.config.assets) if tradable is None else tradable
                    led.decided(d.event_id, d.sleeve, s.model or s.key, d.asset, d.side,
                                d.signal_bar_start + bar_timedelta(*self._runner_bar(d)), tradable=tr,
                                historical=historical)
                led.filled(d.event_id, d.decision_time, d.strategy_view["entry_price"])
            elif d.kind == "exit":
                led.exit_decided(d.event_id, d.trigger["time"] if d.trigger else d.decision_time)
            elif d.kind == "strategy_exit_fill":
                v = d.strategy_view
                led.closed(d.event_id, d.decision_time, v["exit_price"], v["gross_return"], v["net_return"], d.reason)
            elif d.kind == "censor":
                led.censored(d.event_id, d.decision_time)
            elif d.kind == "entry_dropped":
                led.dropped(d.event_id)

    def _runner_bar(self, d) -> tuple:
        v, _, bar = self.config.sleeve(d.sleeve).runner_stream(d.asset)
        return v, bar

    # ------------------------------------------------------------------------------------------------ exits
    def _on_exit_decision(self, d, t: pd.Timestamp, avail: pd.Timestamp) -> list[Order]:
        late = bool(d.decision_time < t)
        if d.asset in self.config.assets:
            self.journal.write("decision_exit", t, sleeve=d.sleeve, asset=d.asset, event_id=d.event_id,
                               decision_time=d.decision_time, reason=d.reason, late=late,
                               trigger=_trigger_json(d.trigger))
        out = []
        if d.kind == "exit" or d.kind == "censor":
            self._cancel_entries(d.event_id, "exit decided before entry fill")
        for p in self.portfolios.values():
            pos = p.positions.get(d.event_id)
            if pos is None or pos.exit_order is not None:
                continue
            out.append(self._exit_order(p, d, avail))
        return out

    def _open_orders(self) -> list[Order]:
        """Orders that are pending or partly filled, in creation order.  An order never reopens, so the index only
        loses entries; scanning every order ever created on each quote makes a long replay quadratic."""
        idx = self._open_idx
        done = [k for k, o in idx.items() if not o.open]
        for k in done:
            del idx[k]
        return list(idx.values())

    def _cancel_entries(self, event_id: str, reason: str) -> None:
        for o in self._open_orders():
            if o.event_id == event_id and o.action == "entry" and o.open:
                self._close_order(o, "cancelled", reason)

    def _close_order(self, o: Order, status: str, reason: str) -> None:
        p = self.portfolios[o.portfolio]
        released = p.release(o.order_id)
        units = p.pending_entry_units.pop(o.order_id, 0.0)
        o.status = status
        self.journal.write(f"order_{status}", self.clock, order_id=o.order_id, portfolio=o.portfolio,
                           event_id=o.event_id, action=o.action, reason=reason, released_cash=released,
                           released_units=units, filled_notional=o.filled_notional, n_fills=o.n_fills)

    def _expire(self, now: pd.Timestamp) -> None:
        for o in self._open_orders():
            if o.open and o.action == "entry" and o.expires_at is not None and now > o.expires_at:
                self._close_order(o, "expired", f"not filled by {o.expires_at.isoformat()}")

    def _new_id(self, kind: str) -> str:
        self.counters["orders"] += 1
        return f"{kind[0].upper()}{self.counters['orders']:06d}"

    def _exit_order(self, p: Portfolio, d, avail: pd.Timestamp) -> Order:
        pos = p.positions[d.event_id]
        s = self.config.sleeve(d.sleeve)
        ex = self.config.execution
        latency = ex.td("min_latency") or pd.Timedelta(0)
        o = Order(self._new_id("exit"), p.key, d.event_id, d.sleeve, d.asset, pos.instrument, "exit",
                  -int(pos.side), d.decision_time, ex.source_tag(s), units=pos.units, qty=pos.qty, reason=d.reason,
                  venue=s.exec_venue, available_at=avail + latency, trigger=_trigger_json(d.trigger),
                  inputs_at=avail)
        pos.exit_order = o.order_id
        self.orders[o.order_id] = o
        self._open_idx[o.order_id] = o
        self._order_asset[o.order_id] = d.asset
        fixed = self._replay_exit_fill(d, s, avail)
        if fixed is not None:
            o.fixed_fill = fixed
            o.source = fixed["source"]
        self.journal.write("order", self.clock, **o.to_dict())
        if o.fixed_fill is not None:
            self._fill_fixed(o)
        return o

    def _replay_exit_fill(self, d, sleeve, avail) -> dict | None:
        """Replay convention for an exit that a resting stop / target caused inside a closed bar (the engine learned
        about it from the bar, not from a live observation).  ``None``: an ordinary exit order."""
        tr = d.trigger
        if tr is None or tr.get("kind") not in ("intrabar", "gap_open") or tr.get("observed"):
            return None
        if self.config.execution.fill_source != "candle_open" and not self.config.data_end:
            return None                              # live: the next observed book fills it (never back-dated)
        v, inst, bar = sleeve.runner_stream(d.asset)
        ev, einst, ebar = sleeve.exec_stream(d.asset)
        rbuf, ebuf = self.streams[(v, inst, bar)], self.streams.get((ev, einst, ebar))
        i = int(tr["bar"])                           # runner-bar index of the bar in which it triggered
        if tr["kind"] == "gap_open":                 # found late (no open tick was delivered): the execution open
            if (v, inst, bar) == (ev, einst, ebar):
                return {"price": float(tr["price"]), "time": tr["time"], "source": "replay_gap_open"}
            k = ebuf.index_of_start(int(rbuf.cols["bar_start_us"].a[i])) if ebuf is not None else None
            if k is None:
                return None
            return {"price": float(ebuf.cols["open"].a[k]), "time": tr["time"], "source": "replay_gap_open"}
        if self.config.execution.intrabar_exit_fill == "next_open":
            return None
        ratio = 1.0
        if (v, inst, bar) != (ev, einst, ebar):
            if i == 0 or ebuf is None:
                return None
            k = ebuf.index_of_end(int(rbuf.cols["bar_end_us"].a[i - 1]))
            if k is None:
                return None
            ratio = float(ebuf.cols["close"].a[k]) / float(rbuf.cols["close"].a[i - 1])
        return {"price": float(tr["price"]) * ratio, "time": tr["time"], "source": "replay_level", "ratio": ratio}

    # ------------------------------------------------------------------------------------------------ opportunities
    def _opportunity(self, d, t: pd.Timestamp, avail: pd.Timestamp) -> dict:
        """Decision-time inputs, model vintage, probability and the units every portfolio's rule requests."""
        s = self.config.sleeve(d.sleeve)
        srow = d.strategy_view.get("signal_row")
        ev = {"event_id": d.event_id, "sleeve": d.sleeve, "asset": d.asset, "side": int(d.side),
              "decision_time": d.decision_time, "available_at": avail, "signal_bar_start": d.signal_bar_start,
              "signal_instrument": s.signal_instrument(d.asset), "exec_instrument": s.exec_instrument(d.asset),
              "late": bool(d.decision_time < t), "block": "", "model_vintage": None, "model_stale": False,
              "p": np.nan, "p_be": np.nan, "prior": np.nan, "vol": np.nan, "vol_med": np.nan,
              "inverse_vol": np.nan, "afml_size": np.nan, "requested": {}, "inputs_sha": None,
              "n_inputs_missing": None, "signal_close": float(srow.close) if srow is not None else np.nan}
        inputs = None
        need_inputs = s.feature_set != "none"
        x = None
        age = self.config.execution.td("max_decision_age")
        if age is not None and avail - d.decision_time > age:
            ev["late"] = True
        if ev["late"] and self.config.execution.late_entry == "reject":
            ev["block"] = "LATE_DATA"
        elif need_inputs:
            try:
                self._check_feature_panel(s, d.asset, d.decision_time)
                x = self.features[s.feature_set].inputs(s, d.asset, d.decision_time, srow, int(d.side), self)
            except NotInResearchUniverse as exc:
                ev["block"] = "RESEARCH_UNIVERSE"
                ev["block_detail"] = str(exc)[:300]
            except (FeatureError, KeyError) as exc:
                ev["block"] = "DATA_MISSING"
                ev["block_detail"] = str(exc)[:300]
        vin, k = None, None
        if s.model and not ev["block"]:
            mcfg = self.config.models[s.model_set]
            try:
                vin, flags = self.models[s.model_set].select(s.model, d.decision_time, mcfg.policy)
                k = vin.constants
                ev.update(model_vintage=vin.vintage, model_stale=bool(flags["stale"]), p_be=k.p_be, prior=k.prior,
                          vol_med=k.vol_med, model_age_days=flags["age_days"])
                self.health["models"][f"{s.model_set}/{s.model}"] = {
                    "vintage": vin.vintage, "age_days": round(flags["age_days"], 2),
                    "refit_due": flags["refit_due"].isoformat(), "stale": bool(flags["stale"])}
                if flags["stale"] and mcfg.on_stale == "halt":
                    self._halt(f"model {vin.vintage} is past its refit date {flags['refit_due']} (policy: halt)")
                if flags["stale"] and mcfg.on_stale == "reject_entries":
                    ev["model_block"] = "MODEL_STALE"
            except ModelError as exc:
                if mcfg.on_missing == "halt":
                    self._halt(f"{exc} (policy: halt)")
                ev["model_block"] = "MODEL_UNAVAILABLE"
                ev["block_detail"] = str(exc)[:300]
                vin = None
        if x is not None:
            ev["vol"] = float(x["v_rvol_30d"]) if "v_rvol_30d" in x else np.nan
            if "raw_close" in x and np.isnan(ev["signal_close"]):
                ev["signal_close"] = float(x["raw_close"])
        if vin is not None and x is not None:
            try:
                p = vin.predict_one(x)
            except ModelError as exc:
                ev["block"], ev["block_detail"], p = "DATA_MISSING", str(exc)[:300], np.nan
            if not ev["block"]:
                raw = qz.rule_sizes(np.array([p]), np.array([ev["vol"]]), k)
                ev.update(p=p, inverse_vol=float(raw["D"][0]), afml_size=float(raw["P"][0]),
                          inputs_sha=_row_hash(x[vin.columns]), n_inputs_missing=int(x[vin.columns].isna().sum()))
                inputs = {c: (None if pd.isna(x[c]) else float(x[c])) for c in vin.columns}
                for pc in self.config.portfolios:
                    rule = POLICY_RULES[pc.rule]
                    v = raw[rule][0] / k.norm[rule] if k.norm[rule] > 0 else 0.0
                    ev["requested"][pc.key] = float(min(v, pc.size_cap_units)) if np.isfinite(v) else float(v)
        for pc in self.config.portfolios:               # rules that need neither inputs nor a model
            if pc.key not in ev["requested"] and pc.rule not in VOL_RULES:
                ev["requested"][pc.key] = 1.0
        self.events[d.event_id] = ev
        self.journal.write("decision_entry", self.clock, **{k_: v for k_, v in ev.items()}, inputs=inputs)
        return ev

    def _check_feature_panel(self, sleeve, asset: str, t: pd.Timestamp) -> None:
        """Every feature-panel stream must have its bar of the decision (or lag by at most the configured
        staleness); otherwise the entry has no valid inputs."""
        if getattr(self.features.get(sleeve.feature_set), "mode", "") != "live":
            return                                    # batch rows were computed from complete histories
        tol = pd.Timedelta(self.config.data.max_feature_staleness)
        lim = int((t - tol).value // 1000)
        late = [k for k in feature_set_streams(self.config, sleeve, asset)
                if k in self.streams and len(self.streams[k]) and self.streams[k].last_end_us < lim]
        if late:
            raise FeatureError(f"{len(late)} feature-panel streams lag the decision at {t}, e.g. {late[:3]}")

    def _halt(self, why: str) -> None:
        self.health["halted"] = why
        self.journal.write("engine_halt", self.clock, reason=why)
        self.journal.flush()
        raise EngineHalt(why)

    # ------------------------------------------------------------------------------------------------ allocation
    def _reason_blocked(self, ev: dict, pc) -> str:
        if not self.config.portfolio_takes(pc, ev["sleeve"], ev["asset"]):
            return "NOT_IN_PORTFOLIO"
        if ev["block"] in ("LATE_DATA", "RESEARCH_UNIVERSE"):
            return ev["block"]
        if ev["block"]:
            if self.config.data.on_missing_features == "reject_all" or pc.rule in VOL_RULES:
                return ev["block"]
        if ev.get("model_block") and pc.rule in MODEL_RULES:
            return ev["model_block"]
        if pc.key not in ev["requested"]:
            return ev.get("model_block") or ev["block"] or "DATA_MISSING"
        return ""

    def _allocate(self, t: pd.Timestamp, event_ids: list, avail: pd.Timestamp,
                  now: pd.Timestamp | None = None) -> list[Order]:
        """Size the entries ``event_ids`` of barrier ``t`` in every portfolio.  ``avail``: when their inputs were
        available; ``now``: when this sizing happens (never before ``avail``) - the orders it creates are eligible
        from then on, not from the barrier."""
        ex, cfg = self.config.execution, self.config
        now = avail if now is None else max(avail, now)
        new_orders = []
        for key, p in self.portfolios.items():
            pc = p.cfg
            rows, live = [], []
            for e in event_ids:
                ev = self.events[e]
                why = self._reason_blocked(ev, pc)
                rq = float(ev["requested"].get(key, np.nan))
                row = {"event_id": e, "sleeve": ev["sleeve"], "asset": ev["asset"], "requested": rq, "allocated": 0.0,
                       "order_id": None, "reason": why, "why_zero": REASONS.get(why) if why else None}
                rows.append(row)
                if not why:
                    live.append(row)
            halt = cfg.risk.halt_drawdown_pct
            if halt is not None and live:
                eq, _ = p.equity(self.exec_marks | self.marks)
                p.peak = max(p.peak, eq)
                if eq < p.peak * (1 - halt / 100.0):
                    for r in live:
                        r["reason"], r["why_zero"] = "RISK_DRAWDOWN_HALT", REASONS["RISK_DRAWDOWN_HALT"]
                    live = []
            req = [max(r["requested"], 0.0) if np.isfinite(r["requested"]) else 0.0 for r in live]
            cap = cfg.risk.max_asset_units
            if cap is not None and live:
                by_asset: dict = {}
                for r, q in zip(live, req):
                    by_asset.setdefault(r["asset"], []).append(q)
                for i, r in enumerate(live):
                    room = max(cap - p.asset_units(r["asset"], self._order_asset), 0.0)
                    tot = sum(by_asset[r["asset"]])
                    if tot > room + 1e-12:
                        req[i] = req[i] * room / tot if tot > 0 else 0.0
                        r["risk_cut"] = True
            marks = self.marks | self.exec_marks
            rates = [self._cost_rate_on_top(r["asset"], t) for r in live]
            fee_top = (rates[0] if rates else 0.0) if len(set(rates)) <= 1 else np.asarray(rates, float)
            al = p.allocate(req, marks, reserve_pct=ex.reserve_pct, fee_rate_on_top=fee_top)
            floor = max(ex.min_alloc_units, ex.min_order_quote / al.unit if al.unit > 0 else 0.0)
            for r, q, u in zip(live, req, al.units):
                r["allocated"] = float(u)
                rules = self.rules.get(self.events[r["event_id"]]["exec_instrument"])
                ref = marks.get(self.events[r["event_id"]]["exec_instrument"])
                too_small = u <= floor or (ex.enforce_instrument_rules and rules is not None and ref
                                           and u * al.unit / ref < rules.min_size)
                if r["requested"] <= 0 or not np.isfinite(r["requested"]):
                    r["reason"] = "ML_ZERO"
                elif u <= 0:
                    r["reason"] = ("RISK_ASSET_LIMIT" if r.get("risk_cut") and q <= 0 else
                                   "CASH_NONE" if al.binding == "CASH" else "BUDGET_FULL")
                elif too_small:
                    r["reason"] = "MIN_SIZE"
                else:
                    o = self._entry_order(p, self.events[r["event_id"]], float(u), al.unit, avail, now)
                    new_orders.append(o)
                    r["order_id"] = o.order_id
                    r["reason"] = ("RISK_ASSET_LIMIT" if r.get("risk_cut") else
                                   "CASH_LIMITED" if al.binding == "CASH" else
                                   "BUDGET_CUT" if al.binding == "BUDGET" else "ACCEPTED")
                r["why_zero"] = None if r["order_id"] else (
                    "requested 0 (filter / size rule)" if r["reason"] == "ML_ZERO" else
                    "no free budget" if r["reason"] == "BUDGET_FULL" else
                    f"below the minimum entry ({u:.3g} units)" if r["reason"] == "MIN_SIZE" else REASONS[r["reason"]])
                r.pop("risk_cut", None)
            self.journal.write("allocation", t, policy=key, committed_before=al.committed_before, budget=p.budget,
                               room=al.room, requested_total=al.requested_total, scale=al.scale,
                               cut_by_budget=bool(al.scale < 1.0), binding=al.binding, unit=al.unit,
                               value=al.value, cash_available=al.cash_available, scale_budget=al.scale_budget,
                               scale_cash=al.scale_cash, entries=rows, inputs_at=avail, allocated_at=now)
        return new_orders

    def _cost_rate_on_top(self, asset: str, t) -> float:
        """Share of an entry's notional that its costs take from cash on top of the notional: with book fills the fee
        when it is charged in quote on the notional; with reference-price fills the fee and the modelled book cost of
        that hour (both are charged on the traded value).  The cash an entry needs includes it."""
        c = self.config.cost
        if self.config.execution.fill_source == "book":
            return c.fee_bps / 1e4 if c.fee_mode == "quote_on_notional" else 0.0
        return (c.fee_bps + self.cost.book_bps(asset, pd.Timestamp(t))[0]) / 1e4

    def _entry_order(self, p: Portfolio, ev: dict, units: float, unit: float, avail: pd.Timestamp,
                     now: pd.Timestamp | None = None) -> Order:
        s = self.config.sleeve(ev["sleeve"])
        ex = self.config.execution
        latency = ex.td("min_latency") or pd.Timedelta(0)
        delay = ex.td("max_entry_delay")
        now = avail if now is None else max(avail, now)
        notional = float(units) * unit
        o = Order(self._new_id("entry"), p.key, ev["event_id"], ev["sleeve"], ev["asset"], ev["exec_instrument"],
                  "entry", int(ev["side"]), pd.Timestamp(ev["decision_time"]), ex.source_tag(s), units=float(units),
                  notional=notional, reason="ENTRY_SIGNAL", venue=s.exec_venue, available_at=now + latency,
                  expires_at=(avail + delay) if delay is not None else None, inputs_at=avail,
                  funded_at=p.cash_time if p.cash_time is not None else self.config.inception, allocated_at=now)
        self.orders[o.order_id] = o
        self._open_idx[o.order_id] = o
        self._order_asset[o.order_id] = ev["asset"]
        p.pending_entry_units[o.order_id] = float(units)
        if p.cfg.cash == "available":
            fee_top = self._cost_rate_on_top(ev["asset"], ev["decision_time"])
            o.reserved = notional * (1.0 + ex.reserve_pct / 100.0 + fee_top)
            p.reserve(o.order_id, o.reserved)
        self.journal.write("order", self.clock, **o.to_dict())
        if o.expires_at is not None and o.available_at > o.expires_at:
            # sized after its window (a service that was down between the barrier and the settle): never tradable
            self._close_order(o, "expired", f"sized at {now.isoformat()}, after its window ended "
                                            f"({o.expires_at.isoformat()})")
        return o

    # ================================================================================================ settle
    def settle(self, t=None, at=None) -> list[Order]:
        """Size the entries left by the barrier(s) since the last settle.  With ``valuation.snapshot ==
        "at_settle"`` the daily snapshot is booked first (after the barrier's exits, before its entries).

        ``at`` is the wall time at which the sizing happens (the live service passes it).  The orders are eligible
        from that moment (+ ``min_latency``): they were sized on the cash that existed then, so **no observation
        received before it can fill them** - not the book that filled the exit which funded them, not a book cached
        from an earlier poll, not one restored from a checkpoint.

        Without ``at`` the sizing is stamped with the latest time the engine has seen.  That is the declared
        *same-timestamp* convention of a historical replay (:mod:`.replay`): its feed gives every event of a barrier
        the barrier's timestamp, and the entries are filled by the observation of that timestamp - the one its
        exits were filled by.  An observation that carries an earlier time is not eligible there either."""
        out: list[Order] = []
        if self.clock is None:
            return out
        if at is not None:
            self._see(at)
        if self.config.valuation.snapshot == "at_settle":
            self._daily_snapshot(self.clock)
        groups, self.pending_groups = self.pending_groups, []
        for tb, entries, avail in groups:
            self._refresh_marks(tb)
            now = max(avail, self.seen) if self.seen is not None else avail
            out += self._allocate(tb, entries, avail, now)
        if at is None:
            max_age = self.config.execution.td("max_quote_age")
            for o in out:
                if o.open:
                    for (venue, inst, src), q in self.last_quotes.items():
                        if venue == o.venue and inst == o.instrument and src == o.source and not (
                                max_age is not None and self.seen is not None and self.seen - utc(q.ts) > max_age):
                            self._fill_orders(q, [o])
        self._verify_accounts()
        return out

    def _daily_snapshot(self, t: pd.Timestamp) -> None:
        if t != t.normalize() or (t - pd.Timedelta(days=1)) < self.config.inception.normalize():
            return
        day = t - pd.Timedelta(days=1)
        t_us = int(t.value // 1000)
        no_close = set()                       # instruments whose valuation candle of the day has not arrived
        for a in self.config.assets:
            key = self.config.valuation.stream(a)
            buf = self.streams.get(key)
            if buf is None or not len(buf) or buf.last_end_us < t_us:
                no_close.add(key[1])
        for p in self.portfolios.values():
            if p.snapshots and p.snapshots[-1]["day"] == day.isoformat():
                continue
            s = p.snapshot(day, self.marks)
            held = {x.instrument for x in p.positions.values()} | set(p.dust)
            stale = sorted(held & no_close)
            self.journal.write("snapshot", t, **s)
            if stale:                          # valued at an older close (or the entry price): said, not hidden
                self.journal.write("stale_marks", t, policy=p.key, day=day, instruments=stale,
                                   note="the day's valuation candle had not arrived: the snapshot uses an older "
                                        "close for these instruments")

    def _verify_accounts(self) -> None:
        problems = [m for p in self.portfolios.values() for m in p.check()]
        if problems:
            self._accounting_failure(problems)

    def _accounting_failure(self, problems: list) -> None:
        """An accounting invariant is broken: the books of a portfolio are wrong.  The input in progress completes
        (pending fills are not torn), the record is journalled, and the engine halts at the next barrier."""
        self.health["accounting"] = problems
        self.journal.write("accounting_failure", self.clock, problems=problems)
        if not self.health["halted"]:
            self.health["halted"] = f"accounting failure: {problems[0]}"
            self.journal.write("engine_halt", self.clock, reason=self.health["halted"], effective="next barrier")

    # ================================================================================================ ticks
    def watched_triggers(self) -> dict:
        """``{(venue, instrument): earliest activation}`` of the resting stops / targets that concern a portfolio:
        the strategy's position is held by a portfolio, or its entry order is waiting.  (A stop of a position no
        portfolio holds needs no live observation: its closed bar tells the virtual ledger the same.)"""
        out: dict = {}
        open_events = {o.event_id for o in self._open_orders() if o.open}
        for key, runners in self._tick_index.items():
            for k in runners:
                r = self.runners[k]
                b = r.bracket
                if b is None or f"exit:{b['event_id']}" in r.emitted:
                    continue
                eid = b["event_id"]
                if eid in open_events or any(eid in p.positions for p in self.portfolios.values()):
                    out[key] = min(out[key], b["active_from"]) if key in out else b["active_from"]
        return out

    def on_tick(self, tick: Tick) -> list[Order]:
        """A price observation of a trigger instrument: a stop or target that is active and crossed becomes an exit
        decision now - never from the high / low of a bar that has not closed.

        ``"trade"`` / ``"open"``: the observed price, not earlier than the bracket's activation.  ``"range"``: the
        extremes of everything traded in ``(since, ts]`` - used when the whole window lies after the activation
        (otherwise only its last price counts), so a level that was crossed and left again between two polls is
        seen at the next poll instead of when the 4-hour bar closes.  When one window holds both the stop and the
        target the stop is taken (the order the strategy itself assumes inside a bar) and the trigger is flagged
        ``ambiguous``.  The exit is decided at the observation's time and filled by a book observed after it."""
        out: list[Order] = []
        ts = utc(tick.ts)
        self._see(tick.received if tick.received is not None else ts)
        for sk, a in self._tick_index.get((tick.venue, tick.instrument), ()):
            r = self.runners[(sk, a)]
            b = r.bracket
            if b is None or ts < b["active_from"] or f"exit:{b['event_id']}" in r.emitted:
                continue
            side, px = b["side"], float(tick.price)
            lo = hi = px
            if tick.kind == "range" and tick.since is not None and utc(tick.since) >= b["active_from"]:
                lo = min(px, float(tick.low)) if np.isfinite(tick.low) else px
                hi = max(px, float(tick.high)) if np.isfinite(tick.high) else px
            adverse, favourable = (lo, hi) if side > 0 else (hi, lo)
            stop_hit = (adverse <= b["stop"]) if side > 0 else (adverse >= b["stop"])
            target_hit = bool(np.isfinite(b["target"])) and ((favourable >= b["target"]) if side > 0
                                                             else (favourable <= b["target"]))
            hit = "STOP_LOSS" if stop_hit else ("TAKE_PROFIT" if target_hit else None)
            if hit is None:
                continue
            r.mark_exit_emitted(b["event_id"])
            kind = "gap_open" if tick.kind == "open" else "live"
            seen_px = adverse if hit == "STOP_LOSS" else favourable
            d = Decision("exit", sk, a, b["event_id"], side, ts, ts, reason=hit,
                         trigger={"kind": kind, "time": ts, "price": seen_px, "observed": True,
                                  "level": b["stop"] if hit == "STOP_LOSS" else b["target"]})
            self.ledger.exit_decided(b["event_id"], ts)
            avail = max(ts, utc(tick.received)) if tick.received is not None else ts
            if a in self.config.assets:
                extra = {}
                if tick.kind == "range":
                    extra = {"observation": "range", "window_start": tick.since, "last_price": px,
                             "ambiguous": bool(stop_hit and target_hit)}
                self.journal.write("trigger", self.clock, sleeve=sk, asset=a, event_id=b["event_id"], reason=hit,
                                   observed_price=seen_px, level=d.trigger["level"], time=ts, trigger_kind=kind,
                                   instrument=tick.instrument, venue=tick.venue, **extra)
            out += self._on_exit_decision(d, self.clock if self.clock is not None else ts, avail)
        return out

    # ================================================================================================ fills
    def on_quote(self, q: Quote) -> list[dict]:
        self._see(q.received if q.received is not None else q.ts)
        max_age = self.config.execution.td("max_quote_age")
        if max_age is not None and q.received is not None and utc(q.received) - utc(q.ts) > max_age:
            self.counters["stale_quotes"] += 1
            self.journal.write("stale_quote_ignored", self.clock, instrument=q.instrument, ts=q.ts,
                               received=q.received, age_s=(utc(q.received) - utc(q.ts)).total_seconds())
            return []
        key = (q.venue, q.instrument, q.source)
        last = self.last_quotes.get(key)
        if last is not None and utc(q.ts) < utc(last.ts):
            # observations of an instrument are used in event-time order: an older one arriving late could fill
            # at a price that was already superseded (and would reset the depth consumed from the newer one)
            self.counters["out_of_order_quotes"] += 1
            self.journal.write("out_of_order_quote_ignored", self.clock, instrument=q.instrument, ts=q.ts,
                               last_ts=last.ts)
            return []
        self.last_quotes[key] = q
        self._expire(utc(q.ts))
        pend = [o for o in self._open_orders() if o.open and o.instrument == q.instrument and o.venue == q.venue
                and o.source == q.source]
        return self._fill_orders(q, pend)

    def _eligible(self, o: Order, q: Quote) -> bool:
        ts = utc(q.ts)
        if not o.open or ts < (o.available_at if o.available_at is not None else o.decision_time):
            return False
        if q.received is not None and o.available_at is not None and utc(q.received) < o.available_at:
            return False
        return not (o.action == "entry" and o.expires_at is not None and ts > o.expires_at)

    def _fill_orders(self, q: Quote, orders: list) -> list[dict]:
        fills = []
        orders = sorted([o for o in orders if self._eligible(o, q)], key=lambda o: (o.action != "exit", o.order_id))
        for o in orders:
            rec = self._fill_book(o, q) if q.source == "book" else self._fill_reference(o, q.price, utc(q.ts), q.source)
            if rec is not None:
                fills.append(rec)
        return fills

    def _fill_fixed(self, o: Order) -> dict | None:
        """Replay-convention fill (see :meth:`_replay_exit_fill`)."""
        f = o.fixed_fill
        ts = utc(f["time"])
        if self.config.execution.fill_source == "book":
            c = self.cost.table_bps(o.asset, ts) / 1e4 if self.config.cost.instrument_bps else 0.0
            px = float(f["price"])
            q = Quote(o.instrument, ts, px, source=f["source"], bid=px * (1 - c), ask=px * (1 + c),
                      bids=[(px * (1 - c), float("inf"))], asks=[(px * (1 + c), float("inf"))], venue=o.venue)
            return self._fill_book(o, q)
        return self._fill_reference(o, float(f["price"]), ts, f["source"])

    def _fill_reference(self, o: Order, price: float, ts: pd.Timestamp, source: str) -> dict:
        """Reference-price fill with the modelled costs (research convention)."""
        p = self.portfolios[o.portfolio]
        book, method = self.cost.book_bps(o.asset, ts)
        fee = self.config.cost.fee_bps
        res = (p.apply_entry(o, price, ts, fee, book) if o.action == "entry" else p.apply_exit(o, price, ts, fee, book))
        p.cash_changed(ts)
        o.status, o.n_fills = "filled", o.n_fills + 1
        if o.action == "entry":
            o.filled_notional, o.filled_qty = o.notional, res["qty"]
        else:
            o.filled_qty = res["qty"]
        o.fill = {"time": ts.isoformat(), "price": price, "source": source, "fee_bps": fee, "book_bps": book,
                  "book_method": method, "delay_s": (ts - o.decision_time).total_seconds(), "partial": False, **res}
        rec = self.journal.write("fill", self.clock, order_id=o.order_id, portfolio=o.portfolio,
                                 event_id=o.event_id, sleeve=o.sleeve, asset=o.asset, action=o.action,
                                 instrument=o.instrument, cash_after=p.cash, **o.fill)
        if o.action == "entry" and p.cash < -1e-9:       # (a rounding residue of 1e-13 is not an overdraft)
            # the research budget limits entry notional to K, not to cash: after losses an entry can need more
            # quote currency than the account holds (a spot account would reject or shrink it)
            self.journal.write("cash_negative", self.clock, portfolio=o.portfolio, order_id=o.order_id,
                               cash_after=p.cash, committed_units=p.committed_units())
        return rec

    def _depth_book(self, portfolio: str, q: Quote) -> DepthBook:
        key = (portfolio, q.uid)
        if key not in self._depth:
            for k in [k for k in self._depth if k[0] == portfolio and k[1][:3] == q.uid[:3]]:
                del self._depth[k]                    # an older observation of the same instrument
            self._depth[key] = DepthBook(q.bids, q.asks)
        return self._depth[key]

    def _fill_book(self, o: Order, q: Quote) -> dict | None:
        """Book fill: a buy walks the asks, a sell the bids, on this portfolio's copy of the observation."""
        cfg, ex = self.config, self.config.execution
        p = self.portfolios[o.portfolio]
        ts = utc(q.ts)
        rules = self.rules.get(o.instrument, InstrumentRules())
        enforce = ex.enforce_instrument_rules
        book = self._depth_book(o.portfolio, q)
        mid = (q.bid + q.ask) / 2.0 if (q.bid and q.ask) else q.price
        rate = cfg.cost.fee_bps / 1e4
        if o.action == "entry":
            others = p.reserved() - p.reservations.get(o.order_id, 0.0)
            fee_top = rate if cfg.cost.fee_mode == "quote_on_notional" else 0.0
            spendable = min(o.remaining_notional, max(p.cash - others, 0.0) / (1.0 + fee_top)) \
                if p.cfg.cash == "available" else o.remaining_notional
            before = book.mark("asks")
            bf = sliced(lambda done: fill_buy(book, spendable - done.value, rules, enforce=enforce))
            if ex.on_insufficient_depth == "reject" and bf.qty > 0 and not bf.complete and bf.reason == "DEPTH":
                # nothing of this order trades: give back what this attempt took - all its child orders, and
                # nothing that earlier orders of the portfolio consumed from the same observation
                book.rollback("asks", before)
                self._close_order(o, "rejected", "observed depth cannot fill the whole order (policy: reject)")
                return None
            if bf.qty <= 0:
                if bf.reason in ("MIN_SIZE", "NO_CASH") or (ex.on_insufficient_depth == "reject"):
                    self._close_order(o, "rejected", {"MIN_SIZE": "quantity below the instrument's minimum size at "
                                                      "the observed price", "NO_CASH": "no cash left for the order",
                                                      "DEPTH": "no depth on the observed book"}[bf.reason or "DEPTH"])
                else:
                    self._note_unfilled(o, q, bf.reason)
                return None
            res = p.apply_book_entry(o, bf.qty, bf.value, ts, fee_rate=rate, fee_mode=cfg.cost.fee_mode, mid=mid)
            p.cash_changed(utc(q.received) if q.received is not None else ts)
            o.filled_notional += bf.value
            o.filled_qty += res["qty_net"]
            o.n_fills += 1
            used = bf.value * (1.0 + ex.reserve_pct / 100.0 + fee_top)
            done = bf.complete or o.remaining_notional < max(ex.min_order_quote, 1e-9) or \
                (enforce and o.remaining_notional / bf.vwap < rules.min_size)
            if done:
                p.release(o.order_id)
                left = p.pending_entry_units.pop(o.order_id, 0.0)
                o.status = "filled"
                if o.remaining_notional > max(0.01, 1e-6 * o.notional) and left > 0:
                    # lot rounding leaves a fraction of a cent unspent; anything larger was cut by cash or the minimum
                    self.journal.write("order_remainder_dropped", self.clock, order_id=o.order_id,
                                       portfolio=o.portfolio, remaining_notional=o.remaining_notional,
                                       released_units=left,
                                       reason="lot rounding / remainder below the minimum order" if not bf.complete
                                       or spendable >= o.remaining_notional + bf.value - 1e-9 else "available cash")
            else:
                p.release(o.order_id, used)
                o.status = "partial"
        else:
            pos = p.positions[o.event_id]
            bf = sliced(lambda done: fill_sell(book, pos.qty - done.qty, rules, enforce=enforce))
            if bf.qty <= 0:
                if bf.reason == "MIN_SIZE":              # nothing sellable is left: the rest is dust
                    res = p.apply_book_exit(o, 0.0, 0.0, ts, fee_rate=rate, mid=mid, final=True)
                    o.status = "filled"
                    o.fill = {"time": ts.isoformat(), "price": float("nan"), "source": q.source, "partial": False,
                              "fee_bps": cfg.cost.fee_bps, "book_bps": 0.0, "book_method": "in_price",
                              "delay_s": (ts - o.decision_time).total_seconds(), "note": "position below the "
                              "instrument's minimum size: written to dust", **res}
                    return self.journal.write("fill", self.clock, order_id=o.order_id, portfolio=o.portfolio,
                                              event_id=o.event_id, sleeve=o.sleeve, asset=o.asset, action=o.action,
                                              instrument=o.instrument, cash_after=p.cash, **o.fill)
                self._note_unfilled(o, q, bf.reason)
                return None
            left_after = pos.qty - bf.qty
            final = bf.complete or (enforce and not rules.tradable(rules.round_qty(left_after))) or left_after <= 1e-15
            res = p.apply_book_exit(o, bf.qty, bf.value, ts, fee_rate=rate, mid=mid, final=final)
            p.cash_changed(utc(q.received) if q.received is not None else ts)
            o.filled_qty += bf.qty
            o.n_fills += 1
            o.status = "filled" if final else "partial"
        o.fill = {"time": ts.isoformat(), "price": res["price"], "source": q.source, "fee_bps": cfg.cost.fee_bps,
                  "book_bps": 0.0, "book_method": "in_price", "mid": mid, "bid": q.bid, "ask": q.ask,
                  "levels": bf.levels, "child_orders": bf.slices, "partial": o.status == "partial",
                  "depth_note": bf.reason,
                  "quote_received": utc(q.received).isoformat() if q.received is not None else None,
                  "latency_s": ((utc(q.received) - ts).total_seconds() if q.received is not None else None),
                  "delay_s": (ts - o.decision_time).total_seconds(), **res}
        rec = self.journal.write("fill", self.clock, order_id=o.order_id, portfolio=o.portfolio, event_id=o.event_id,
                                 sleeve=o.sleeve, asset=o.asset, action=o.action, instrument=o.instrument,
                                 cash_after=p.cash, reserved_after=p.reserved(), **o.fill)
        bad = p.check()
        if bad:
            self._accounting_failure(bad)
        return rec

    def _note_unfilled(self, o: Order, q: Quote, reason: str) -> None:
        if o.fill.get("unfilled_at") != utc(q.ts).isoformat():
            o.fill = {**o.fill, "unfilled_at": utc(q.ts).isoformat(), "unfilled_reason": reason}
            self.journal.write("order_waiting", self.clock, order_id=o.order_id, portfolio=o.portfolio,
                               instrument=o.instrument, reason=reason or "DEPTH", quote_ts=q.ts)

    # ================================================================================================ inspection
    def pending_orders(self) -> list[Order]:
        return [o for o in self._open_orders() if o.open]

    def positions_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"policy": k, **p.to_dict()} for k, pf in self.portfolios.items()
                             for p in pf.positions.values()])

    def snapshots_frame(self) -> pd.DataFrame:
        return pd.DataFrame([s for p in self.portfolios.values() for s in p.snapshots])

    def model_status(self, t=None) -> dict:
        """The vintage in force for every sleeve's model at ``t`` (default: the engine clock, before the first input
        the inception), under the model set's selection policy: vintage, age, refit date, whether the refit is due;
        ``vintage: None`` with the reason when no vintage is available."""
        t = pd.Timestamp(t) if t is not None else (self.clock if self.clock is not None else self.config.inception)
        out = {}
        for s in self.config.sleeves:
            key = f"{s.model_set}/{s.model}"
            if not s.model or key in out:
                continue
            try:
                vin, flags = self.models[s.model_set].select(s.model, t, self.config.models[s.model_set].policy)
                out[key] = {"vintage": vin.vintage, "age_days": round(flags["age_days"], 2),
                            "refit_due": flags["refit_due"].isoformat(), "stale": bool(flags["stale"])}
            except ModelError as exc:
                out[key] = {"vintage": None, "age_days": None, "refit_due": None, "stale": False,
                            "missing": str(exc)[:300]}
        return out

    def status(self) -> dict:
        """Health and progress: clock, last barrier, missing streams, model ages, pending orders, accounting."""
        marks = self.marks | self.exec_marks
        ports = {}
        for k, p in self.portfolios.items():
            eq, mv = p.equity(marks)
            ports[k] = {"equity": eq, "cash": p.cash, "reserved": p.reserved(), "available_cash": p.available_cash(),
                        "positions": len(p.positions), "positions_value": mv, "committed_units": p.committed_units(),
                        "realized": p.realized, "fees": p.fees, "last_snapshot": p.snapshots[-1]["day"] if p.snapshots else None}
        return {"config": self.config.name, "version": self.config.version, "mode": self.config.mode,
                "fingerprint": self.config.fingerprint(), "clock": self.clock.isoformat() if self.clock is not None else None,
                "last_barrier": self.health["last_barrier"], "missing_streams": self.health["missing_streams"],
                "models": self.model_status(), "halted": self.health["halted"],
                "accounting_failures": self.health["accounting"],
                "pending_orders": [{"order_id": o.order_id, "portfolio": o.portfolio, "action": o.action,
                                    "instrument": o.instrument, "status": o.status,
                                    "decision_time": o.decision_time.isoformat(),
                                    "expires_at": o.expires_at.isoformat() if o.expires_at is not None else None}
                                   for o in self.pending_orders()],
                "unsettled_entry_groups": len(self.pending_groups),
                "virtual_positions": int(len(self.ledger.open_positions())), "virtual_trades": len(self.ledger),
                "portfolios": ports, "counters": dict(self.counters), "journal_records": len(self.journal.records),
                "seen": self.seen.isoformat() if self.seen is not None else None, "failure": self.failure}

    # ================================================================================================ persistence
    def save_state(self, path, *, keep: int = 2) -> Path:
        """Checkpoint: everything needed to continue - cash, reservations, orders with their timelines, positions,
        the strategies' virtual state and ledger, bar histories, the last observation of every instrument and the
        depth already consumed from it, model identities, the number of inputs consumed and the journal length it
        corresponds to.

        The checkpoint is one **generation** (:class:`~.storage.CheckpointStore`): its files are written into a
        directory of their own, made durable, and published by replacing one pointer - a crash at any moment
        leaves either the previous generation or this one, never files of both.  Returns the generation
        directory.  An engine that failed on an input (:class:`EngineFailure`) is not saved."""
        if self.failure is not None:
            raise EngineFailure(f"not saved: the engine failed on input {self.failure['input_index']} "
                                f"({self.failure['error']}) and its state is partial")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        local = path / JOURNAL_FILE
        if self.journal.path is None:                     # an in-memory journal: a copy next to the checkpoint
            Journal.rewrite(local, self.journal.records)
            journal = None
        else:
            self.journal.flush()                          # the records the checkpoint counts are on disk before it
            same = self.journal.path.resolve() == local.resolve()
            journal = JOURNAL_FILE if same else str(self.journal.path.resolve())
        store = CheckpointStore(path, keep=keep)
        number, tmp = store.begin()
        (tmp / "streams").mkdir()
        (tmp / "runners").mkdir()
        for (venue, inst, bar), buf in self.streams.items():
            if len(buf):
                buf.to_frame_raw().to_parquet(tmp / "streams" / f"{venue}__{inst}__{bar}.parquet", index=False)
        for (sk, a), r in self.runners.items():
            r.arrays_frame().to_parquet(tmp / "runners" / f"{sk}__{a}.parquet", index=False)
        self.ledger.to_frame().to_parquet(tmp / "ledger.parquet", index=False)
        depth = []
        for (pk, uid), book in self._depth.items():
            used = book.consumed()
            if used is not None:
                depth.append({"portfolio": pk, "uid": list(uid), "used": used})
        state = {"version": STATE_VERSION, "saved_utc": str(pd.Timestamp.now(tz="UTC")),
                 "config_name": self.config.name, "config_fingerprint": self.config.fingerprint(),
                 "config_sha256": self.config.sha256(), "config": self.config.to_dict(),
                 "models_sha256": {k: m.manifest.get("sha256") for k, m in self.models.items()},
                 "clock": self.clock.isoformat() if self.clock is not None else None,
                 "seen": self.seen.isoformat() if self.seen is not None else None,
                 "counters": self.counters, "marks": self.marks, "exec_marks": self.exec_marks,
                 "health": self.health,
                 "portfolios": {k: p.to_state() for k, p in self.portfolios.items()},
                 "orders": [o.to_dict() for o in self.orders.values()],
                 "order_asset": self._order_asset,
                 "events": self.events,
                 "pending_groups": [[tb.isoformat(), list(e), av.isoformat()] for tb, e, av in self.pending_groups],
                 "last_quotes": [_quote_json(q) for q in self.last_quotes.values()],
                 "depth": depth,
                 "runners": {f"{sk}|{a}": r.state() for (sk, a), r in self.runners.items()},
                 "journal_len": len(self.journal.records), "journal": journal}
        with open(tmp / "state.json", "w") as fh:
            fh.write(json.dumps(state, default=_json_default, indent=1))
        return store.commit(tmp, number, {"config_name": self.config.name, "config_sha256": self.config.sha256(),
                                          "clock": state["clock"], "inputs": int(self.counters.get("inputs", 0)),
                                          "journal_len": state["journal_len"]})

    @classmethod
    def load_state(cls, path, config: EngineConfig, models, signal_source, feature_sources, *,
                   journal_path=None, durable: bool = False) -> "PaperTradingEngine":
        """Restore the committed checkpoint generation of ``path``.  Refuses a different configuration or model
        file.  The journal is cut back **in place** to the length the checkpoint covers: records written after it
        (a crash before the next checkpoint) are re-derived when the inputs after the checkpoint are processed
        again, so nothing is duplicated.  The journal read is always the one of ``path`` itself - a run directory
        can be copied or moved - unless the engine wrote it elsewhere on purpose.

        If the committed generation does not verify (a damaged file), the previous one is loaded instead and the
        journal says so (``checkpoint_fallback``); with no complete generation :class:`~.storage.CheckpointError`
        is raised.  Changing a run directory needs its :class:`~.storage.RunLock` (the service, ``recover`` and the
        command line take it)."""
        path = Path(path)
        store = CheckpointStore(path)
        gen, info = store.resolve()
        st = json.loads((gen / "state.json").read_text())
        if st.get("version") not in STATE_VERSIONS:
            raise ValueError(f"state version {st.get('version')} is not supported (this code reads {STATE_VERSIONS})")
        if st["config_fingerprint"] != config.fingerprint():
            raise ValueError(f"state was saved with configuration {st['config_name']} {st['config_fingerprint']}, "
                             f"got {config.name} {config.fingerprint()}: a changed configuration is a new experiment")
        mods = dict(models) if isinstance(models, Mapping) else ({k: models for k in config.models} if models is not None else {})
        for k, sha in st["models_sha256"].items():
            if k not in mods or mods[k].manifest.get("sha256") != sha:
                raise ValueError(f"state was saved with a different model file for model set {k!r}")
        # the journal of a checkpoint is the one next to it.  State version 2 recorded the path the engine had been
        # started with instead - a copied or moved directory then read, cut and appended to the journal of the
        # original one; that path is only used when the directory has no journal of its own.
        local = path / JOURNAL_FILE
        recorded = st["journal"] if "journal" in st else st.get("journal_path")
        if recorded and recorded != JOURNAL_FILE and not local.exists():
            source = Path(recorded)                       # written elsewhere on purpose (journal_path=...)
        else:
            source = local
        file_backed = bool(recorded)
        n = int(st["journal_len"])
        recs = Journal.read(source, upto=n) if source.exists() else []
        if len(recs) < n:
            raise CheckpointError(f"journal {source} holds {len(recs)} complete records, the checkpoint needs {n}")
        target = Path(journal_path) if journal_path is not None else (source if file_backed else None)
        if target is not None:
            if target.exists() and target.resolve() == source.resolve():
                trim_jsonl(target, keep=n)                 # in place: the file keeps its identity
            else:
                Journal.rewrite(target, recs)
        journal = Journal(target, recs, durable=durable)
        eng = cls(config, mods, signal_source, feature_sources, journal=journal)
        eng.clock = pd.Timestamp(st["clock"]) if st["clock"] else None
        eng.seen = pd.Timestamp(st["seen"]) if st.get("seen") else eng.clock
        eng.counters = {**_counters(), **st["counters"]}
        eng.marks = {k: float(v) for k, v in st["marks"].items()}
        eng.exec_marks = {k: float(v) for k, v in st.get("exec_marks", {}).items()}
        eng.health = {**eng.health, **st.get("health", {})}
        for f in (gen / "streams").glob("*.parquet"):
            venue, inst, bar = f.stem.split("__")
            if (venue, inst, bar) in eng.streams:
                eng.streams[(venue, inst, bar)] = BarBuffer.from_raw((venue, inst, bar), pd.read_parquet(f))
        for key, rs in st["runners"].items():
            sk, a = key.split("|")
            r = eng.runners[(sk, a)]
            r.exe = eng.streams[r.sleeve.runner_stream(a)]
            r.restore(rs, pd.read_parquet(gen / "runners" / f"{sk}__{a}.parquet"))
        if (gen / "ledger.parquet").exists():
            eng.ledger = VirtualLedger.from_frame(pd.read_parquet(gen / "ledger.parquet"))
        eng.portfolios = {p.key: Portfolio.from_state(p, st["portfolios"][p.key]) for p in config.portfolios}
        eng.orders = {d["order_id"]: Order.from_dict(d) for d in st["orders"]}
        eng._open_idx = {k: o for k, o in eng.orders.items() if o.open}
        eng._order_asset = dict(st.get("order_asset", {}))
        eng.events = st["events"]
        for ev in eng.events.values():
            for k in ("decision_time", "available_at", "signal_bar_start"):
                if ev.get(k) is not None:
                    ev[k] = pd.Timestamp(ev[k])
        eng.pending_groups = [(pd.Timestamp(tb), list(e), pd.Timestamp(av)) for tb, e, av in st.get("pending_groups", [])]
        for qd in st.get("last_quotes", []):
            q = _quote_from_json(qd)
            eng.last_quotes[(q.venue, q.instrument, q.source)] = q
        by_uid = {q.uid: q for q in eng.last_quotes.values()}
        for d in st.get("depth", []):                      # what each portfolio already took from those observations
            uid = (d["uid"][0], d["uid"][1], d["uid"][2], int(d["uid"][3]))
            if uid in by_uid and d["portfolio"] in eng.portfolios:
                eng._depth_book(d["portfolio"], by_uid[uid]).restore(d["used"])
        eng.journal.write("engine_restart", eng.clock, from_state=str(path), journal_len=st["journal_len"],
                          inputs_consumed=eng.counters.get("inputs", 0), generation=info.get("generation"),
                          layout=info["layout"])
        if info.get("fallback_from"):
            store.quarantine(store.root / info["fallback_from"], gen)
            eng.journal.write("checkpoint_fallback", eng.clock, damaged=info["fallback_from"],
                              problems=info["problems"][:10], loaded=gen.name,
                              note="the committed generation did not verify: the previous one was loaded and the "
                                   "inputs after it are processed again")
        return eng


class _View:
    """A prefix of a buffer (the first ``n`` bars) passed to a signal source."""

    def __init__(self, buf: BarBuffer, n: int):
        self.buf, self.n = buf, n

    def __len__(self):
        return self.n

    @property
    def last_start_us(self):
        return int(self.buf.cols["bar_start_us"].a[self.n - 1])

    def frame(self):
        return self.buf.frame(upto=self.n)


def _ts(us) -> pd.Timestamp:
    return pd.Timestamp(int(us), unit="us", tz="UTC")


def _empty_arrays() -> dict:
    z = np.zeros(0)
    return {"start_us": z, "end_us": z, "valid": np.zeros(0, bool), "close": z, "entry_side": np.zeros(0, np.int8),
            "extras": {}, "features": {}, "sim_keys": ()}


def _trigger_json(tr) -> dict | None:
    if tr is None:
        return None
    return {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in tr.items()}


def _row_hash(x: pd.Series) -> str:
    import hashlib

    return hashlib.sha256(np.asarray(x.to_numpy(float), dtype=np.float64).tobytes()).hexdigest()[:16]


def _counters() -> dict:
    return {"orders": 0, "bars": 0, "duplicates": 0, "conflicts": 0, "gaps": 0, "out_of_order": 0, "inputs": 0,
            "stale_quotes": 0, "out_of_order_quotes": 0}


def _quote_json(q: Quote) -> dict:
    return {"instrument": q.instrument, "ts": utc(q.ts).isoformat(), "price": q.price, "source": q.source,
            "bid": q.bid, "ask": q.ask, "bids": [list(map(float, b[:2])) for b in q.bids],
            "asks": [list(map(float, a[:2])) for a in q.asks],
            "received": utc(q.received).isoformat() if q.received is not None else None, "venue": q.venue}


def _quote_from_json(d: dict) -> Quote:
    return Quote(d["instrument"], pd.Timestamp(d["ts"]), d["price"], d["source"], d.get("bid"), d.get("ask"),
                 [tuple(b) for b in d.get("bids", [])], [tuple(a) for a in d.get("asks", [])],
                 pd.Timestamp(d["received"]) if d.get("received") else None, d.get("venue", "okx"))
