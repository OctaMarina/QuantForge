"""Bounded public-data connectivity and recording test (``python -m quant_forge.paper_trading smoke``).

Needs the network, no credentials, and sends no order.  For a configuration it

1. reads the exchange clocks and compares them with the local clock;
2. fetches the latest candles of a bounded number of the configuration's required streams and checks what the engine
   relies on: only confirmed candles are returned, their open times are UTC multiples of the bar length, they are
   strictly increasing and closed before the exchange clock, the newest closed candle is the one that just ended;
3. fetches one order book per execution instrument and checks: bids descending, asks ascending, best bid < best ask,
   event time close to the receive time; reports the cost of the configuration's largest unit against the mid;
4. fetches a last price for one trigger instrument;
5. records every observation as an engine input (the format of ``inputs.jsonl``), reads the file back and checks that
   the events survive the round trip, and delivers the bars to fresh buffers (no duplicate, conflict or gap).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .adapters import BinancePublic, OkxPublic
from .config import EngineConfig, bar_timedelta, utc
from .execution import book_walk_bps
from .market import BarBuffer
from .service import InputLog, event_to_json

__all__ = ["run_smoke"]

EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def run_smoke(cfg: EngineConfig, out_dir, *, max_streams: int = 12, feeds: dict | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    feeds = feeds or {"okx": OkxPublic(), "binance": BinancePublic()}
    res: dict = {"config": cfg.name, "started_utc": str(pd.Timestamp.now(tz="UTC")), "failures": [], "streams": [],
                 "books": [], "clock": {}}
    fail = res["failures"].append
    streams = cfg.streams()
    venues = sorted({k[0] for k in streams})
    clocks = {}
    for v in venues:
        t0 = time.time()
        try:
            st = feeds[v].server_time()
            clocks[v] = st
            res["clock"][v] = {"server_time": str(st), "round_trip_ms": round((time.time() - t0) * 1000, 1),
                               "local_minus_server_s": round((pd.Timestamp.now(tz="UTC") - st).total_seconds(), 3)}
            if abs(res["clock"][v]["local_minus_server_s"]) > 5:
                fail(f"{v}: local clock differs from the exchange clock by {res['clock'][v]['local_minus_server_s']} s")
        except Exception as exc:
            fail(f"{v}: server time failed: {exc}")
    # streams: runner / signal / execution / mark streams first, then panel streams, bounded
    order = sorted(streams, key=lambda k: (streams[k] == ("feature_panel",), k))
    picked, seen_roles = [], set()
    for k in order:
        role = (k[0], k[2], streams[k][0].split(":")[0])
        if role not in seen_roles or len(picked) < max_streams // 2:
            picked.append(k)
            seen_roles.add(role)
        if len(picked) >= max_streams:
            break
    path = out / "smoke_inputs.jsonl"
    if path.exists():
        path.unlink()
    log = InputLog(path)
    events = []
    for key in picked:
        venue, inst, bar = key
        td = bar_timedelta(venue, bar)
        row = {"stream": "|".join(key), "roles": list(streams[key])}
        try:
            bars = feeds[venue].candles(inst, bar, limit=5)
        except Exception as exc:
            fail(f"{row['stream']}: candles failed: {exc}")
            res["streams"].append({**row, "error": str(exc)[:200]})
            continue
        now = clocks.get(venue, pd.Timestamp.now(tz="UTC"))
        buf = BarBuffer(key)
        statuses = []
        for b in bars:
            if (utc(b.start) - EPOCH) % td != pd.Timedelta(0):
                fail(f"{row['stream']}: candle start {b.start} is not a UTC multiple of {td}")
            if b.end > now + pd.Timedelta(seconds=2):
                fail(f"{row['stream']}: candle ending {b.end} delivered before it closed ({now})")
            if b.received is not None and b.received < b.end:
                fail(f"{row['stream']}: candle received {b.received} before its end {b.end}")
            statuses.append(buf.append(b.as_row(seq_origin=cfg.data.seq_origin, empty_bars=cfg.data.empty_bars)))
            ev = ("bar", b)
            log.append(ev)
            events.append(ev)
        if not bars:
            fail(f"{row['stream']}: no confirmed candle returned")
        else:
            if any(s != "appended" for s in statuses):
                fail(f"{row['stream']}: delivery statuses {statuses} (expected consecutive candles)")
            expected_last_end = now.floor(td)
            if bars[-1].end != expected_last_end:
                fail(f"{row['stream']}: newest confirmed candle ends {bars[-1].end}, expected {expected_last_end}")
            row.update({"candles": len(bars), "first_start": str(bars[0].start), "last_end": str(bars[-1].end),
                        "last_close": bars[-1].close,
                        "available_after_close_s": round((bars[-1].received - bars[-1].end).total_seconds(), 1)})
        res["streams"].append(row)
    unit = max(p.fixed_unit for p in cfg.portfolios if p.unit == "fixed") if any(p.unit == "fixed" for p in cfg.portfolios) else 1000.0
    for venue, inst in sorted({(s.exec_venue, s.exec_instrument(a)) for s in cfg.sleeves for a in cfg.assets}):
        if not hasattr(feeds[venue], "book"):
            continue
        try:
            q = feeds[venue].book(inst, 50)
        except Exception as exc:
            fail(f"{inst}: order book failed: {exc}")
            continue
        bids, asks = [p for p, _ in q.bids], [p for p, _ in q.asks]
        if bids != sorted(bids, reverse=True) or asks != sorted(asks):
            fail(f"{inst}: book levels are not sorted best first")
        if not q.bid < q.ask:
            fail(f"{inst}: best bid {q.bid} is not below best ask {q.ask}")
        lat = (q.received - q.ts).total_seconds()
        if abs(lat) > 10:
            fail(f"{inst}: book event time differs from the receive time by {lat:.1f} s")
        rules = cfg.execution.instruments.get(inst, {})
        res["books"].append({"instrument": inst, "ts": str(q.ts), "latency_s": round(lat, 3), "bid": q.bid, "ask": q.ask,
                             "spread_bps": round((q.ask / q.bid - 1) * 1e4, 2), "levels": [len(q.bids), len(q.asks)],
                             f"buy {unit:,.0f} cost vs mid (bps)": round(float(book_walk_bps(q.asks, unit, q.price)), 2),
                             f"sell {unit:,.0f} cost vs mid (bps)": round(float(book_walk_bps(q.bids, unit, q.price)), 2),
                             "configured rules": rules})
        ev = ("quote", q)
        log.append(ev)
        events.append(ev)
    trig = sorted({s.runner_stream(a)[:2] for s in cfg.sleeves for a in cfg.assets})[:1]
    for venue, inst in trig:
        try:
            tk = feeds[venue].tick(inst)
            res["tick"] = {"instrument": inst, "venue": venue, "price": tk.price, "ts": str(tk.ts)}
            ev = ("tick", tk)
            log.append(ev)
            events.append(ev)
        except Exception as exc:
            fail(f"{inst}: last price failed: {exc}")
    log.close()
    back = InputLog.read(path)
    same = len(back) == len(events) and all(
        json.dumps(event_to_json(a), sort_keys=True) == json.dumps(event_to_json(b), sort_keys=True)
        for a, b in zip(events, back))
    if not same:
        fail("recorded inputs do not survive the write / read round trip")
    try:                                   # public instrument rules against the configured assumptions
        live = feeds["okx"].instruments(list(cfg.execution.instruments)) if cfg.execution.instruments else {}
        diff = {i: {"configured": dict(cfg.execution.instruments[i]), "exchange": {k: v for k, v in r.items() if k != "state"}}
                for i, r in live.items()
                if any(abs(float(cfg.execution.instruments[i].get(k, float("nan"))) - float(r[k])) > 1e-15
                       for k in ("lot", "min_size", "tick", "max_market_quote"))}
        res["instrument_rules"] = {"checked": len(live), "different_from_configuration": diff,
                                   "not_live": [i for i, r in live.items() if r.get("state") != "live"]}
    except Exception as exc:
        fail(f"instrument rules failed: {exc}")
    res.update({"recorded_events": len(events), "recording": str(path), "round_trip_ok": same,
                "ok": not res["failures"], "finished_utc": str(pd.Timestamp.now(tz="UTC"))})
    (out / "smoke_result.json").write_text(json.dumps(res, indent=1, default=str))
    return res
