"""Command line of the OKX paper-trading engine (runs outside Jupyter).

    python -m quant_forge.paper_trading replay --state-dir runs/historical       # historical reproduction
    python -m quant_forge.paper_trading init --start 2026-12-01 --capital 140000 --state-dir runs/paper
    python -m quant_forge.paper_trading status --state-dir runs/paper

``replay`` runs the named historical configuration end to end on the local OKX caches and prints the parity numbers;
``init`` performs the fresh-start warm-up (indicators, strategy state, model vintage) and persists a flat engine state
that a live adapter resumes with :meth:`PaperTradingEngine.load_state`; ``status`` summarises a persisted state.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def _registry(cfg, artifact_dir):
    from . import ModelRegistry

    return ModelRegistry.load(Path(artifact_dir) / cfg.model_artifact, cfg.model_artifact_sha256 or None)


def cmd_replay(a) -> int:
    from . import (BatchFeatureSource, PaperTradingEngine, ReplaySignalSource, historical_events,
                   historical_reproduction, load_market_history, okx_meta_features, precompute_signal_rows,
                   run_events)
    from .. import data as qd

    t0 = time.time()
    cfg = historical_reproduction(a.artifact_dir)
    if a.fee_bps is not None:
        import dataclasses
        cfg = cfg.replace(name=f"{cfg.name}_fee{a.fee_bps:g}", cost=dataclasses.replace(cfg.cost, fee_bps=a.fee_bps))
    models = _registry(cfg, a.artifact_dir)
    hist = load_market_history(cfg)
    sig = {(s.key, x): hist[(s.signal_instrument(x), s.bar)] for s in cfg.sleeves for x in cfg.assets}
    rows = precompute_signal_rows(cfg, sig, cfg.inception, n_jobs=a.n_jobs,
                                  cache_dir=Path("~/.cache/quantforge/paper_trading/signal_rows").expanduser())
    frames = {}
    for b in sorted({s.bar for s in cfg.sleeves}):
        panel = dict(qd.load_okx_bars(list(cfg.panel_assets), end=cfg.data_end, quote="USDT", bar=b,
                                      warmup_days=cfg.warmup_days, update=False, empty_bars=cfg.empty_bars))
        eur = {x: hist[(f"{x}-EUR", b)] for x in cfg.assets if (f"{x}-EUR", b) in hist}
        frames[b] = okx_meta_features(panel, eur, panel_from=cfg.panel_from, n_jobs=a.n_jobs)
    state = Path(a.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    eng = PaperTradingEngine(cfg, models, ReplaySignalSource(cfg, rows), BatchFeatureSource(frames),
                             journal_path=state / "journal.jsonl")
    eng.warm_start(hist)
    run_events(eng, historical_events(hist, cfg, start=cfg.inception, end=cfg.data_end))
    eng.save_state(state)
    cfg.save(state / "config.json")
    snap = eng.snapshots_frame()
    print(f"{cfg.name} ({cfg.fingerprint()}): {len(eng.events)} traded events, {len(eng.orders)} orders, "
          f"{time.time() - t0:.0f} s")
    for p, g in snap.groupby("policy", sort=False):
        d = g["daily_pnl"].to_numpy()
        print(f"  {p:4s} final equity EUR {g['equity'].iloc[-1]:,.2f}  Sharpe {d.mean() / d.std(ddof=1) * np.sqrt(365):.6f}"
              f"  max DD / budget {g['drawdown_on_budget'].min():.4f}")
    print("state ->", state)
    return 0


def cmd_init(a) -> int:
    from . import (LiveFeatureSource, LiveSignalSource, PaperTradingEngine, load_market_history, paper_fresh_start,
                   utc)

    cfg = paper_fresh_start(a.start, capital_eur=a.capital, fee_bps=a.fee_bps, book_cost=a.book_cost,
                            fill_source=a.fill_source, min_order_eur=a.min_order_eur, artifact_dir=a.artifact_dir)
    models = _registry(cfg, a.artifact_dir)
    end = utc(a.history_end) if a.history_end else utc(a.start)
    hist = load_market_history(cfg, end=end, include_panel=True, update=a.update)
    state = Path(a.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    eng = PaperTradingEngine(cfg, models, LiveSignalSource(cfg), LiveFeatureSource(cfg),
                             journal_path=state / "journal.jsonl")
    eng.warm_start(hist)
    need = {f"{k[0]} {k[1]}": str(pd.Timestamp(b.last_end_us, unit="us", tz="UTC")) for k, b in eng.streams.items()
            if len(b) and b.last_end_us < int(cfg.inception.value // 1000)}
    eng.save_state(state)
    cfg.save(state / "config.json")
    print(cfg.describe().to_string())
    print("strategy positions held at the start (virtual, never bought):",
          {f"{k[0]} {k[1]}": r.open_event for k, r in eng.runners.items() if r.open_event} or "none")
    for m in sorted({s.model for s in cfg.sleeves}):
        v, fl = models.select(m, cfg.inception, cfg.model_policy)
        print(f"model {m}: vintage {v.vintage}, refit due {v.refit_due.date()}{' (DUE)' if fl['stale'] else ''}")
    if need:
        print(f"{len(need)} streams end before the start and must be backfilled by the adapter, e.g.",
              dict(list(need.items())[:3]))
    print("state ->", state)
    return 0


def cmd_status(a) -> int:
    st = json.loads((Path(a.state_dir) / "state.json").read_text())
    print(f"config {st['config_name']} ({st['config_fingerprint']}), clock {st['clock']}, models {str(st['models_sha256'])[:16]}")
    for k, p in st["portfolios"].items():
        last = p["snapshots"][-1] if p["snapshots"] else {}
        print(f"  {k:4s} cash EUR {p['cash']:,.2f}  positions {len(p['positions'])}  pending entries "
              f"{len(p['pending_entry_units'])}  last equity {last.get('equity', p['capital']):,.2f} ({last.get('day', '-')})")
    pend = [o for o in st["orders"] if o["status"] == "pending"]
    print(f"  pending orders: {len(pend)}; journal records: {st['journal_len']}")
    return 0


def main(argv=None) -> int:
    from .config import DEFAULT_ARTIFACT_DIR

    ap = argparse.ArgumentParser(prog="python -m quant_forge.paper_trading", description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="historical reproduction on the local OKX caches")
    r.add_argument("--state-dir", required=True)
    r.add_argument("--n-jobs", type=int, default=8)
    r.add_argument("--fee-bps", type=float, default=None, help="re-price the same decisions (e.g. 35 = stress)")
    i = sub.add_parser("init", help="fresh-start warm-up and a persisted flat state")
    i.add_argument("--start", required=True, help="UTC start: entries decided at or after it are traded")
    i.add_argument("--capital", type=float, default=140_000.0, help="EUR per portfolio")
    i.add_argument("--fee-bps", type=float, default=10.0)
    i.add_argument("--book-cost", default="order_book", choices=["order_book", "hourly_table", "none"])
    i.add_argument("--fill-source", default="first_quote", choices=["first_quote", "candle_open"])
    i.add_argument("--min-order-eur", type=float, default=10.0)
    i.add_argument("--history-end", default=None, help="default: the start")
    i.add_argument("--update", action="store_true", help="download missing OKX candles first")
    i.add_argument("--state-dir", required=True)
    s = sub.add_parser("status", help="summary of a persisted state")
    s.add_argument("--state-dir", required=True)
    a = ap.parse_args(argv)
    return {"replay": cmd_replay, "init": cmd_init, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
