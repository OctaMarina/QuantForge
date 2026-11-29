"""The OKX paper-trading engine: closed bars in, decisions, orders, fills and daily equity out.

Call sequence (identical in the historical replay and in a live process)::

    eng = PaperTradingEngine(config, models, signal_source, feature_source, journal_path=...)
    eng.warm_start(history)                # bars ending before config.inception: indicators + strategy state
    for each closed candle:  eng.on_bar(bar)
    when every stream closing at T has delivered:  eng.on_barrier(T)      -> orders
    first quote of an instrument after a decision: eng.on_quote(quote)   -> fills
    eng.save_state(dir) / PaperTradingEngine.load_state(dir, ...)

At a barrier ``T`` the engine, in this order: (1) books the daily snapshot of every portfolio for the UTC day that ended
at ``T`` (marks = the EUR books' 1Dutc closes ending at ``T``) before any fill at ``T``; (2) runs every strategy whose
execution bar closed at ``T`` (its own ``simulate`` on point-in-time signal rows); (3) turns exit decisions into exit
orders for every portfolio holding that trade; (4) sizes the entry decisions of sleeves whose trading start has
passed - decision-time features, the model vintage valid at ``T``, its sizing constants, the requested units of each
policy - and allocates each portfolio's free budget pro rata across *all* entries decided at ``T`` (so a daily RSI
entry and 4h Donchian entries at 00:00 UTC share one allocation).  Every step is journalled with the inputs that
explain it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .. import sizing as qz
from .config import POLICY_RULES, EngineConfig, utc
from .execution import CostModel, Order
from .features import event_inputs
from .market import Bar, BarBuffer, Quote
from .portfolio import Portfolio, allocate_group
from .signals import StrategyRunner

__all__ = ["PaperTradingEngine", "Journal", "GapError"]

STATE_VERSION = 1


class GapError(RuntimeError):
    """A candle is missing in a stream (live adapters must backfill before delivering)."""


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
    """Append-only record of everything the engine did (JSON lines on disk when ``path`` is given)."""

    def __init__(self, path=None, records: list | None = None):
        self.records: list[dict] = list(records or [])
        self.path = Path(path) if path else None
        self._fh = None

    def write(self, kind: str, clock, **data) -> dict:
        rec = {"seq": len(self.records), "type": kind, "clock": clock.isoformat() if clock is not None else None}
        rec.update(data)
        self.records.append(rec)
        if self.path is not None:
            if self._fh is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = open(self.path, "a")
            self._fh.write(json.dumps(rec, default=_json_default) + "\n")
        return rec

    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()

    def frame(self, kind: str | None = None) -> pd.DataFrame:
        recs = self.records if kind is None else [r for r in self.records if r["type"] == kind]
        return pd.DataFrame(recs)

    @classmethod
    def read(cls, path, upto: int | None = None) -> list[dict]:
        out = []
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
        return out[:upto] if upto is not None else out


class PaperTradingEngine:
    def __init__(self, config: EngineConfig, models, signal_source, feature_source, *, journal_path=None,
                 journal: Journal | None = None):
        self.config = config
        self.models = models
        self.signals = signal_source
        self.features = feature_source
        self.journal = journal or Journal(journal_path)
        self.cost = CostModel(config.cost)
        self.clock: pd.Timestamp | None = None
        self.streams: dict = {k: BarBuffer(k) for k in config.streams()}
        self.runners: dict = {(s.key, a): StrategyRunner(s, a) for s in config.sleeves for a in config.assets}
        self.portfolios: dict = {p: Portfolio(p, config.capital_eur, config.unit_notional_eur, config.budget_units)
                                 for p in config.policies}
        self.orders: dict[str, Order] = {}
        self.events: dict[str, dict] = {}          # tradable entry events: inputs, probability, requested sizes
        self.marks: dict[str, float] = {}
        self.counters = {"orders": 0, "bars": 0, "duplicates": 0, "conflicts": 0, "gaps": 0}
        self.timing = {"barrier_s": 0.0, "features_s": 0.0, "signals_s": 0.0}

    # ================================================================================================ warm start
    def warm_start(self, history: Mapping, until=None) -> dict:
        """Load the bars that ended before ``until`` (default: the inception) and bring every strategy to its state at
        that time; decisions found in the history are shadow (never traded)."""
        until = utc(until if until is not None else self.config.inception)
        u_us = int(until.value // 1000)
        info = {}
        for key, frame in history.items():
            if key not in self.streams:
                continue
            f = frame[frame["bar_end_us"] < u_us]
            self.streams[key] = BarBuffer(key, f)
            info[key] = len(f)
            if key[1] == "1Dutc" and key[0].endswith("-EUR") and len(f):
                self.marks[key[0]] = float(f["close"].iloc[-1])
        for (sk, a), r in self.runners.items():
            s = r.sleeve
            sig = self.streams[(s.signal_instrument(a), s.bar)].frame()
            exe = self.streams[(s.exec_instrument(a), s.bar)].frame()
            t0 = time.time()
            rows = {x.bar_start_us: x for x in self.signals.warmup_rows(sk, a, sig)} if len(sig) else {}
            r.warm_start(exe, rows)
            self.journal.write("warm_start", None, sleeve=sk, asset=a, signal_bars=len(sig), exec_bars=len(exe),
                               anchor=r.anchor, strategy_position=r.open_event,
                               last_bar_end=str(exe.index[-1]) if len(exe) else None,
                               seconds=round(time.time() - t0, 3))
        self.clock = until - pd.Timedelta(microseconds=1)
        self.journal.write("engine_start", None, config=self.config.name, fingerprint=self.config.fingerprint(),
                           inception=self.config.inception, models=self.models.manifest.get("sha256"),
                           signal_source=getattr(self.signals, "mode", "?"),
                           feature_source=getattr(self.features, "mode", "?"))
        return info

    # ================================================================================================ market events
    def on_bar(self, bar: Bar) -> str:
        key = bar.key
        if key not in self.streams:
            return "ignored"
        row = bar.as_row(seq_origin=self.config.seq_origin, empty_bars=self.config.empty_bars)
        status = self.streams[key].append(row)
        self.counters["bars"] += 1
        if status == "duplicate":
            self.counters["duplicates"] += 1
            self.journal.write("duplicate_bar_ignored", self.clock, stream=list(key), start=bar.start)
        elif status == "conflict":
            self.counters["conflicts"] += 1
            self.journal.write("conflicting_bar_ignored", self.clock, stream=list(key), start=bar.start,
                               close=bar.close)
        elif status == "gap":
            self.counters["gaps"] += 1
            self.journal.write("gap", self.clock, stream=list(key), start=bar.start)
            if self.config.gap_policy == "raise":
                raise GapError(f"missing candle(s) before {bar.start} in {key}: backfill before delivering")
        return status

    def _mark_prices(self, t: pd.Timestamp) -> dict:
        t_us = int(t.value // 1000)
        for a in self.config.assets:
            buf = self.streams.get((f"{a}-EUR", "1Dutc"))
            if buf is not None and len(buf):
                c = buf.last_close_upto(t_us)
                if c is not None:
                    self.marks[f"{a}-EUR"] = float(c)
        return dict(self.marks)

    def required_streams(self, t) -> list:
        """Streams whose candle closes at ``t`` (what a live adapter waits for before calling the barrier)."""
        from ..data.okx import okx_bar_timedelta

        t = utc(t)
        return [k for k in self.streams if (t - pd.Timestamp("1970-01-01", tz="UTC")) % okx_bar_timedelta(k[1]) == pd.Timedelta(0)]

    # ================================================================================================ barrier
    def on_barrier(self, t) -> list[Order]:
        t = utc(t)
        if self.clock is not None and t <= self.clock:
            self.journal.write("duplicate_barrier_ignored", self.clock, barrier=t)
            return []
        t0 = time.time()
        self.clock = t
        t_us = int(t.value // 1000)
        # 1. daily snapshot of the day that ended at t (before any fill at t)
        if t == t.normalize() and (t - pd.Timedelta(days=1)) >= self.config.inception.normalize():
            marks = self._mark_prices(t)
            day = t - pd.Timedelta(days=1)
            for p in self.portfolios.values():
                s = p.snapshot(day, marks)
                self.journal.write("snapshot", t, **s)
        # 2. strategies
        decisions = []
        ts = time.time()
        last_rows = {}
        for (sk, a), r in self.runners.items():
            s = r.sleeve
            exe_buf = self.streams[(s.exec_instrument(a), s.bar)]
            sig_buf = self.streams[(s.signal_instrument(a), s.bar)]
            n0 = len(r.exe)
            pos = exe_buf.index_of_start(r.exe.last_start_us) + 1 if n0 else 0
            while pos < len(exe_buf) and exe_buf.cols["bar_end_us"][pos] <= t_us:
                row = exe_buf.row(pos)
                k = sig_buf.index_of_start(row["bar_start_us"])
                srow = self.signals.row(sk, a, _View(sig_buf, k + 1)) if k is not None else None
                r.append(row, srow)
                last_rows[(sk, a)] = srow
                for d in r.step():
                    d.strategy_view["signal_row"] = srow
                    decisions.append(d)
                pos += 1
        self.timing["signals_s"] += time.time() - ts
        for d in decisions:
            if d.kind in ("strategy_entry_fill", "strategy_exit_fill"):
                v = {k: v for k, v in d.strategy_view.items() if k != "signal_row"}
                self.journal.write(d.kind, t, sleeve=d.sleeve, asset=d.asset, event_id=d.event_id,
                                   time=d.decision_time, reason=d.reason, **v)
        # 3. exits (and censored strategy positions)
        new_orders: list[Order] = []
        for d in decisions:
            if d.kind not in ("exit", "censor"):
                continue
            self.journal.write("decision_exit", t, sleeve=d.sleeve, asset=d.asset, event_id=d.event_id,
                               decision_time=d.decision_time, reason=d.reason,
                               late=bool(d.decision_time < t))
            for p in self.portfolios.values():
                if d.event_id in p.positions:
                    new_orders.append(self._exit_order(p, d))
                for o in list(self.orders.values()):        # an entry still waiting for its fill is cancelled
                    if o.portfolio == p.policy and o.event_id == d.event_id and o.action == "entry" and o.status == "pending":
                        o.status = "cancelled"
                        p.pending_entry_units.pop(o.order_id, None)
                        self.journal.write("order_cancelled", t, order_id=o.order_id, reason="exit decided before entry fill")
        # 4. entries: shadow before the trading start, otherwise sized and allocated jointly
        entries = []
        for d in decisions:
            if d.kind != "entry":
                continue
            start = self.config.start_of(d.sleeve, d.asset)
            if d.decision_time < start:
                self.journal.write("shadow_entry", t, sleeve=d.sleeve, asset=d.asset, event_id=d.event_id,
                                   decision_time=d.decision_time, trading_start=start)
                continue
            tf = time.time()
            ev = self._event(d, d.strategy_view.get("signal_row"))
            self.timing["features_s"] += time.time() - tf
            entries.append((d, ev))
        order = {s.key: i for i, s in enumerate(self.config.sleeves)}
        entries.sort(key=lambda de: (order[de[0].sleeve], de[0].asset))   # research row order inside a group
        if entries:
            for pol, p in self.portfolios.items():
                req = [ev["requested"][pol] for _, ev in entries]
                committed = p.committed_units()
                sc, room, tot, alloc = allocate_group(req, committed, p.budget)
                rows = []
                floor = max(self.config.min_alloc_units, self.config.min_order_eur / p.unit)
                for (d, ev), rq, al in zip(entries, req, alloc):
                    oid = None
                    if al > floor:
                        o = self._entry_order(p, d, al)
                        new_orders.append(o)
                        oid = o.order_id
                    rows.append({"event_id": d.event_id, "sleeve": d.sleeve, "asset": d.asset, "requested": rq,
                                 "allocated": al, "order_id": oid,
                                 "why_zero": None if oid else ("requested 0 (filter / size rule)" if rq <= 0 else
                                                               "no free budget" if al <= 0 else
                                                               f"below the minimum entry ({al:.3g} units)")})
                self.journal.write("allocation", t, policy=pol, committed_before=committed, budget=p.budget,
                                   room=room, requested_total=tot, scale=sc, cut_by_budget=bool(sc < 1.0),
                                   entries=rows)
        self.timing["barrier_s"] += time.time() - t0
        return new_orders

    # ------------------------------------------------------------------------------------------------ event sizing
    def _event(self, d, srow) -> dict:
        s = self.config.sleeve(d.sleeve)
        frow = self.features.features(d.asset, s.signal_quote, s.bar, d.decision_time, market=self)
        x = event_inputs(frow, srow.features if srow is not None else {}, s.strategy)
        vin, flags = self.models.select(s.model, d.decision_time, self.config.model_policy)
        p = vin.predict_one(x)
        vol = float(x["v_rvol_30d"])
        k = vin.constants
        raw = qz.rule_sizes(np.array([p]), np.array([vol]), k)
        req = {}
        for pol in self.config.policies:
            rule = POLICY_RULES[pol]
            v = raw[rule][0] / k.norm[rule] if k.norm[rule] > 0 else 0.0
            req[pol] = float(min(v, self.config.size_cap_units)) if np.isfinite(v) else float(v)
        ev = {"event_id": d.event_id, "sleeve": d.sleeve, "asset": d.asset, "side": d.side,
              "decision_time": d.decision_time, "signal_bar_start": d.signal_bar_start,
              "signal_instrument": s.signal_instrument(d.asset), "exec_instrument": s.exec_instrument(d.asset),
              "model_vintage": vin.vintage, "model_stale": flags["stale"], "p": p, "p_be": k.p_be,
              "prior": k.prior, "vol": vol, "vol_med": k.vol_med, "inverse_vol": float(raw["D"][0]),
              "afml_size": float(raw["P"][0]), "requested": req,
              "inputs_sha": _row_hash(x[vin.columns]), "n_inputs_missing": int(x[vin.columns].isna().sum()),
              "signal_close": float(frow["raw_close"])}
        self.events[d.event_id] = ev
        self.journal.write("decision_entry", self.clock, **{k_: v for k_, v in ev.items()},
                           inputs={c: (None if pd.isna(x[c]) else float(x[c])) for c in vin.columns})
        return ev

    def _source(self, sleeve_key: str) -> str:
        return self.config.execution.source_tag(self.config.sleeve(sleeve_key))

    def _new_id(self, kind: str) -> str:
        self.counters["orders"] += 1
        return f"{kind[0].upper()}{self.counters['orders']:06d}"

    def _entry_order(self, p: Portfolio, d, units: float) -> Order:
        s = self.config.sleeve(d.sleeve)
        o = Order(self._new_id("entry"), p.policy, d.event_id, d.sleeve, d.asset, s.exec_instrument(d.asset), "entry",
                  int(d.side), d.decision_time, self._source(d.sleeve), units=float(units),
                  notional=float(units) * p.unit, reason=d.reason)
        self.orders[o.order_id] = o
        p.pending_entry_units[o.order_id] = float(units)
        self.journal.write("order", self.clock, **o.to_dict())
        return o

    def _exit_order(self, p: Portfolio, d) -> Order:
        pos = p.positions[d.event_id]
        o = Order(self._new_id("exit"), p.policy, d.event_id, d.sleeve, d.asset, pos.instrument, "exit",
                  -int(d.side), d.decision_time, self._source(d.sleeve), units=pos.units, qty=pos.qty, reason=d.reason)
        pos.exit_order = o.order_id
        self.orders[o.order_id] = o
        self.journal.write("order", self.clock, **o.to_dict())
        return o

    # ================================================================================================ fills
    def on_quote(self, q: Quote) -> list[dict]:
        fills = []
        pend = [o for o in self.orders.values() if o.status == "pending" and o.instrument == q.instrument
                and (o.source == q.source or o.source == "quote") and utc(q.ts) >= o.decision_time]
        pend.sort(key=lambda o: (o.action != "exit", o.order_id))
        delay = pd.Timedelta(self.config.execution.max_fill_delay) if self.config.execution.max_fill_delay else None
        for o in pend:
            p = self.portfolios[o.portfolio]
            ts = utc(q.ts)
            if o.action == "entry" and delay is not None and ts - o.decision_time > delay:
                o.status = "cancelled"
                p.pending_entry_units.pop(o.order_id, None)
                self.journal.write("order_cancelled", self.clock, order_id=o.order_id, reason="fill delay exceeded")
                continue
            value = o.notional if o.action == "entry" else o.qty * q.price
            book, method = self.cost.book_bps(o.asset, ts, q, value, o.side)
            fee = self.config.cost.fee_bps
            res = (p.apply_entry(o, q.price, ts, fee, book) if o.action == "entry"
                   else p.apply_exit(o, q.price, ts, fee, book))
            o.status = "filled"
            o.fill = {"time": ts.isoformat(), "price": q.price, "source": q.source, "fee_bps": fee, "book_bps": book,
                      "book_method": method, "delay_s": (ts - o.decision_time).total_seconds(), **res}
            rec = self.journal.write("fill", self.clock, order_id=o.order_id, portfolio=o.portfolio,
                                     event_id=o.event_id, sleeve=o.sleeve, asset=o.asset, action=o.action,
                                     instrument=o.instrument, cash_after=p.cash, **o.fill)
            fills.append(rec)
            if o.action == "entry" and p.cash < 0:
                # the research budget limits entry notional to K, not to cash: after losses an entry can need more
                # EUR than the account holds (a spot account would reject or shrink it)
                self.journal.write("cash_negative", self.clock, portfolio=o.portfolio, order_id=o.order_id,
                                   cash_after=p.cash, committed_units=p.committed_units())
        return fills

    # ================================================================================================ inspection
    def pending_orders(self) -> list[Order]:
        return [o for o in self.orders.values() if o.status == "pending"]

    def positions_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"policy": k, **p.to_dict()} for k, pf in self.portfolios.items()
                             for p in pf.positions.values()])

    def snapshots_frame(self) -> pd.DataFrame:
        return pd.DataFrame([s for p in self.portfolios.values() for s in p.snapshots])

    # ================================================================================================ persistence
    def save_state(self, path) -> Path:
        path = Path(path)
        (path / "streams").mkdir(parents=True, exist_ok=True)
        (path / "runners").mkdir(parents=True, exist_ok=True)
        self.journal.flush()
        for (inst, bar), buf in self.streams.items():
            if len(buf):
                buf.to_frame_raw().to_parquet(path / "streams" / f"{inst}_{bar}.parquet", index=False)
        for (sk, a), r in self.runners.items():
            r.exe.to_frame_raw().to_parquet(path / "runners" / f"{sk}_{a}_exe.parquet", index=False)
            r.arrays_frame().to_parquet(path / "runners" / f"{sk}_{a}_arrays.parquet", index=False)
        state = {"version": STATE_VERSION, "saved_utc": str(pd.Timestamp.now(tz="UTC")),
                 "config_name": self.config.name, "config_fingerprint": self.config.fingerprint(),
                 "config": self.config.to_dict(), "models_sha256": self.models.manifest.get("sha256"),
                 "clock": self.clock.isoformat() if self.clock is not None else None,
                 "counters": self.counters, "marks": self.marks,
                 "portfolios": {k: p.to_state() for k, p in self.portfolios.items()},
                 "orders": [o.to_dict() for o in self.orders.values()],
                 "events": self.events,
                 "runners": {f"{sk}|{a}": r.state() for (sk, a), r in self.runners.items()},
                 "journal_len": len(self.journal.records),
                 "journal_path": str(self.journal.path) if self.journal.path else None}
        tmp = path / "state.json.tmp"
        tmp.write_text(json.dumps(state, default=_json_default, indent=1))
        tmp.replace(path / "state.json")
        if self.journal.path is None:
            with open(path / "journal.jsonl", "w") as fh:
                for r in self.journal.records:
                    fh.write(json.dumps(r, default=_json_default) + "\n")
        return path

    @classmethod
    def load_state(cls, path, config: EngineConfig, models, signal_source, feature_source, *,
                   journal_path=None) -> "PaperTradingEngine":
        path = Path(path)
        st = json.loads((path / "state.json").read_text())
        if st["config_fingerprint"] != config.fingerprint():
            raise ValueError(f"state was saved with config {st['config_fingerprint']}, got {config.fingerprint()}")
        if st["models_sha256"] != models.manifest.get("sha256"):
            raise ValueError("state was saved with a different model file")
        jp = st["journal_path"] or str(path / "journal.jsonl")
        recs = Journal.read(jp, upto=st["journal_len"])
        if journal_path is not None:
            jpath = Path(journal_path)
            with open(jpath, "w") as fh:
                for r in recs:
                    fh.write(json.dumps(r, default=_json_default) + "\n")
            journal = Journal(jpath, recs)
        else:
            journal = Journal(None, recs)
        eng = cls(config, models, signal_source, feature_source, journal=journal)
        eng.clock = pd.Timestamp(st["clock"]) if st["clock"] else None
        eng.counters, eng.marks = dict(st["counters"]), {k: float(v) for k, v in st["marks"].items()}
        for f in (path / "streams").glob("*.parquet"):
            inst, bar = f.stem.rsplit("_", 1)
            df = pd.read_parquet(f)
            buf = BarBuffer((inst, bar))
            for c in buf.cols:
                buf.cols[c] = df[c].to_numpy().tolist()
            eng.streams[(inst, bar)] = buf
        for key, rs in st["runners"].items():
            sk, a = key.split("|")
            r = eng.runners[(sk, a)]
            r.restore(rs, pd.read_parquet(path / "runners" / f"{sk}_{a}_exe.parquet"),
                      pd.read_parquet(path / "runners" / f"{sk}_{a}_arrays.parquet"))
        eng.portfolios = {k: Portfolio.from_state(v) for k, v in st["portfolios"].items()}
        eng.orders = {d["order_id"]: Order.from_dict(d) for d in st["orders"]}
        eng.events = st["events"]
        eng.journal.write("engine_restart", eng.clock, from_state=str(path), journal_len=st["journal_len"])
        return eng


class _View:
    """A prefix of a buffer (the first ``n`` bars) passed to a signal source."""

    def __init__(self, buf: BarBuffer, n: int):
        self.buf, self.n = buf, n

    def __len__(self):
        return self.n

    @property
    def last_start_us(self):
        return self.buf.cols["bar_start_us"][self.n - 1]

    def frame(self):
        return self.buf.frame(upto=self.n)


def _row_hash(x: pd.Series) -> str:
    import hashlib

    return hashlib.sha256(np.asarray(x.to_numpy(float), dtype=np.float64).tobytes()).hexdigest()[:16]
