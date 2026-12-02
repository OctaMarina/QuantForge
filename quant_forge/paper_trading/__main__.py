"""Command line of the QuantForge paper-trading system (runs outside Jupyter).

    python -m quant_forge.paper_trading list-configs
    python -m quant_forge.paper_trading validate-config --config a_paper
    python -m quant_forge.paper_trading prepare-models --variant spot_long_flat
    python -m quant_forge.paper_trading replay --config a_research --state-dir runs/a_research --check-reference
    python -m quant_forge.paper_trading init --config a_paper --start 2026-12-01T00:00 --state-dir runs/a_paper
    python -m quant_forge.paper_trading run --state-dir runs/a_paper            # start or resume (Ctrl-C / stop to end)
    python -m quant_forge.paper_trading stop --state-dir runs/a_paper
    python -m quant_forge.paper_trading status --state-dir runs/a_paper
    python -m quant_forge.paper_trading report --state-dir runs/a_paper
    python -m quant_forge.paper_trading check-reference --state-dir runs/a_research
    python -m quant_forge.paper_trading smoke --config a_paper --out runs/smoke

Nothing here sends an order to an exchange: market data comes from public endpoints, portfolios are virtual.
``--config`` takes a name of ``paper_trading/configs`` or a path to a JSON file.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd


def _cfg(a):
    from . import load_named

    return load_named(a.config)


def cmd_list(a) -> int:
    from . import CONFIG_DIR, list_configs, load_named

    for name in list_configs():
        c = load_named(name)
        print(f"{name:16s} family {c.family or '-':2s} {c.mode:22s} v{c.version} {c.fingerprint()}  "
              f"{'runnable' if c.runnable else 'NOT RUNNABLE'}  {c.description}")
    print(f"({CONFIG_DIR})")
    return 0


def cmd_validate(a) -> int:
    from . import validate

    cfg = _cfg(a)
    print(cfg.describe().to_string())
    print(f"sha256 {cfg.sha256()}")
    problems = validate(cfg, check_artifacts=not a.no_artifacts)
    if problems:
        print(f"\nINVALID: {len(problems)} problem(s)")
        for p in problems:
            print("  -", p)
        return 1
    print("\nVALID" + (" (model files, sha256 and sleeve compatibility checked)" if not a.no_artifacts else
                       " (schema and compatibility rules; model files not checked)"))
    return 0


def cmd_prepare(a) -> int:
    from . import prepare as P

    for v in (("directional", "spot_long_flat") if a.variant == "all" else (a.variant,)):
        man = P.prepare_meta_set(v, n_jobs=a.n_jobs, inner_n_jobs=a.inner_n_jobs)
        print(f"{man['set_id']}: sha256 {man['sha256']} (pin it in the configurations: "
              "python paper_trading/configs/build_configs.py)")
    return 0


def _check_reference(run, cfg) -> int:
    """Reconcile a run (``.tables``) with the frozen reference of its configuration, if one exists."""
    from . import validation as V

    if cfg.family == "A" and cfg.mode == "research_reproduction":
        scen = "stress" if abs(cfg.cost.fee_bps - 35.0) < 1e-12 else "primary"
        ref = V.load_reference(scen)
        names = {p.key: {"U": "U", "D": "D", "DxP": "DxP"}[p.rule] for p in cfg.portfolios}
        rec = V.reconcile_reference(run.tables, ref, policy_names=names)
        s = rec["summary"]
        print(f"\nreference check against paper_trading/okx_eur/reference ({scen}): {len(s)} checks, "
              f"{int(s['mismatches'].sum())} mismatches, largest money difference "
              f"{s.loc[s['kind'].eq('abs') & s['check'].str.contains('EUR'), 'max difference'].max():.2e} EUR")
        if not rec["ok"]:
            print("FIRST DIVERGENCE:\n", rec["first_divergence"])
            print(s[s["mismatches"] > 0].to_string())
            return 1
        sh = V.daily_sharpe(run.tables["daily"])
        for k, v in sh.items():
            print(f"  {k:6s} Sharpe {v:.6f}   reference {ref['meta']['scenarios'][scen]['sharpe'][names[k]]:.6f}")
        print("RECONCILED: every event, position and day is within tolerance (first divergence: none)")
        return 0
    if cfg.family == "R":
        if cfg.data.replay_universe != "research_closed_trades":
            print("\n(the frozen reference is the study's closed-trades-only trade list: reconcile r_research, not "
                  "its causal variant)")
            return 0
        rec = V.reconcile_portfolio_reference(run.tables, cfg)
        print("\nreference check against paper_trading/reference/r_research:")
        print(rec["sharpe"].to_string())
        s = rec["summary"]
        print(s[["table", "check", "tolerance", "compared", "mismatches", "max difference"]].to_string())
        print("RECONCILED" if rec["ok"] else f"NOT RECONCILED; first divergence:\n{rec['first_divergence']}")
        return 0 if rec["ok"] else 1
    print("\n(no frozen reference exists for this configuration: family B is an adaptation, paper re-runs are "
          "compared with their research counterpart by `report`)")
    return 0


def cmd_replay(a) -> int:
    import dataclasses

    from . import runtime as RT

    cfg = _cfg(a)
    if a.fee_bps is not None:
        cfg = cfg.replace(name=f"{cfg.name}_fee{a.fee_bps:g}", cost=dataclasses.replace(cfg.cost, fee_bps=a.fee_bps))
    if a.end:
        cfg = cfg.replace(data_end=pd.Timestamp(a.end, tz="UTC"))
    if a.update:
        from .replay import load_market_history

        load_market_history(cfg, end=cfg.data_end, include_panel=True, update=True)
    run = RT.run_replay(cfg, state_dir=a.state_dir, pit=a.pit, n_jobs=a.n_jobs, verbose=True)
    print("state ->", a.state_dir)
    w = run.tables["warnings"]
    if len(w):
        print("journal warnings:", w["type"].value_counts().to_dict())
    return _check_reference(run, cfg) if a.check_reference else 0


def cmd_check(a) -> int:
    from types import SimpleNamespace

    from . import validation as V

    run = V.load_run(a.state_dir)
    return _check_reference(SimpleNamespace(tables=run["tables"]), run["config"])


def cmd_init(a) -> int:
    from . import derive_fresh_start, runtime as RT

    base = _cfg(a)
    cfg = derive_fresh_start(base, a.start, capital=a.capital, name=a.name or base.name)
    eng = RT.init_paper(cfg, a.state_dir, update=not a.no_update, n_jobs=a.n_jobs)
    eng.journal.close()
    print(cfg.describe().to_string())
    st = eng.status()
    held = [r for r in eng.journal.records if r["type"] == "engine_start"][0]["virtual_positions_at_start"]
    print(f"\nportfolios flat at {cfg.inception}; strategy positions held virtually at the start (never bought "
          f"late): {held or 'none'}")
    for k, m in eng.models.items():
        print(m.status(cfg.inception, cfg.models[k].policy).to_string(index=False))
    short = {"|".join(k): str(pd.Timestamp(b.last_end_us, unit="us", tz="UTC")) for k, b in eng.streams.items()
             if k in set(eng.required_streams()) and (b.last_end_us is None or b.last_end_us < int(cfg.inception.value // 1000) - 86_400_000_000)}
    if short:
        print(f"{len(short)} required streams end more than a day before the start (the service backfills them):",
              dict(list(short.items())[:3]))
    print(f"state -> {a.state_dir}   (config sha256 {cfg.sha256()}; {st['virtual_trades']} virtual trades in history)")
    return 0


def cmd_run(a) -> int:
    from .adapters import BinancePublic, OkxPublic
    from .service import serve
    from .storage import RunLocked

    try:                                                 # the lock is taken before recovery touches anything
        res = serve(a.state_dir, {"okx": OkxPublic(), "binance": BinancePublic()}, until=a.until,
                    max_barriers=a.max_barriers, max_seconds=a.max_seconds, poll_s=a.poll_s,
                    tick_poll_s=a.tick_poll_s, trigger_feed=a.trigger_feed)
    except RunLocked as exc:
        print(f"not started: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(res, indent=1, default=str))
    return 0


def cmd_stop(a) -> int:
    (Path(a.state_dir) / "STOP").write_text(str(pd.Timestamp.now(tz="UTC")))
    print(f"stop requested: the service running on {a.state_dir} checkpoints and exits at its next iteration")
    return 0


def _service_state(state: Path) -> str:
    """``RUNNING (pid N)`` when a process holds the directory's lock (not: when a file names a process id), else
    ``not running``.  With a heartbeat the age of the last one is added, and ``UNRESPONSIVE`` when the owner has
    not written one for five intervals."""
    from .service import HEARTBEAT_FILE
    from .storage import RunLock

    who = RunLock.owner(state)
    if who is None:
        return "not running"
    out = f"RUNNING (pid {who.get('pid', '?')})"
    try:
        hb = json.loads((state / HEARTBEAT_FILE).read_text())
        age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(hb["wall_utc"])).total_seconds()
        if str(hb.get("pid")) == str(who.get("pid")):
            out += f", heartbeat {age:.0f} s ago ({hb.get('state')})"
            if age > 5 * float(hb.get("interval_s", 60.0)) + 60:
                out += "  ** UNRESPONSIVE **"
    except (OSError, ValueError, KeyError):
        pass
    return out


def cmd_status(a) -> int:
    from .service import HEARTBEAT_FILE
    from .storage import checkpoint_dir, read_errors

    state = Path(a.state_dir)
    sp = state / "status.json"
    if sp.exists():
        st = json.loads(sp.read_text())
    else:
        ck = checkpoint_dir(state)
        if ck is None:
            print(f"{state}: no checkpoint and no status (was the run initialised?)")
            return 1
        s = json.loads((ck / "state.json").read_text())
        st = {"config": s["config_name"], "fingerprint": s["config_fingerprint"], "clock": s["clock"],
              "last_barrier": s.get("health", {}).get("last_barrier"), "missing_streams": s.get("health", {}).get("missing_streams", []),
              "models": s.get("health", {}).get("models", {}), "halted": s.get("health", {}).get("halted", ""),
              "accounting_failures": s.get("health", {}).get("accounting", []),
              "pending_orders": [o for o in s["orders"] if o["status"] in ("pending", "partial")],
              "portfolios": {k: {"cash": p["cash"], "positions": len(p["positions"]),
                                 "reserved": sum(p.get("reservations", {}).values()),
                                 "equity": (p["snapshots"][-1]["equity"] if p["snapshots"] else p["cash"]),
                                 "last_snapshot": p["snapshots"][-1]["day"] if p["snapshots"] else None}
                             for k, p in s["portfolios"].items()},
              "journal_records": s["journal_len"], "counters": s["counters"]}
    errors = read_errors(state)
    hb = {}
    try:
        hb = json.loads((state / HEARTBEAT_FILE).read_text())
    except (OSError, ValueError):
        pass
    if a.json:
        print(json.dumps({**st, "service_state": _service_state(state), "heartbeat": hb,
                          "processing_failures": len(errors), "last_failure": errors[-1] if errors else None},
                         indent=1, default=str))
        return 0
    print(f"{st['config']} ({st['fingerprint']})  clock {st['clock']}  last complete barrier {st.get('last_barrier')}")
    if st.get("halted"):
        print("HALTED:", st["halted"])
    svc = st.get("service")
    failure = (svc or {}).get("failure")
    if failure:
        print(f"** FAILED ** input {failure.get('input_index')} raised {failure.get('error')} at {failure.get('utc')}: "
              "no checkpoint was written after it; the next `run` recovers from the last checkpoint and processes "
              "that input again (errors.jsonl has the traceback)")
    if svc:
        print(f"service: {_service_state(state)}; last checkpoint {svc.get('checkpoint_utc')}, next barrier "
              f"{svc.get('next_barrier')}, {svc.get('barriers')} barriers and {svc.get('errors')} feed errors since "
              f"its start (pid {svc.get('pid')})")
    else:
        print(f"service: {_service_state(state)}")
    off = hb.get("clock_offset_s") or {}
    if off:
        worst = max(off.values(), key=abs)
        print(f"exchange clock - local clock: {off} s"
              + ("  ** CLOCK OFFSET: synchronise this machine **" if abs(worst) > hb.get("max_clock_offset_s", 2.0)
                 else ""))
    if hb.get("last_error"):
        print(f"last feed error: {hb['last_error']}")
    if hb.get("withheld_gaps"):
        print(f"streams waiting for a candle the exchange has not returned: {hb['withheld_gaps']}")
    if errors and not failure:
        print(f"processing failures on record: {len(errors)} (last: {errors[-1].get('error')} at "
              f"{errors[-1].get('utc')}, input {errors[-1].get('input_index')}; recovered since)")
    print(f"missing streams at the last barrier: {len(st.get('missing_streams', []))}"
          + (f" e.g. {st['missing_streams'][:3]}" if st.get("missing_streams") else ""))
    for k, m in (st.get("models") or {}).items():
        if m.get("vintage") is None:
            print(f"model {k}: ** NO VINTAGE AVAILABLE ** {m.get('missing', '')}")
            continue
        print(f"model {k}: {m['vintage']}, age {m['age_days']} d, refit due {m['refit_due']}"
              + ("  ** REFIT DUE **" if m.get("stale") else ""))
    for k, p in st["portfolios"].items():
        print(f"  {k:10s} equity {p.get('equity', float('nan')):>12,.2f}  cash {p['cash']:>12,.2f}  reserved "
              f"{p.get('reserved', 0.0):>10,.2f}  positions {p['positions']}  last daily mark {p.get('last_snapshot')}")
    po = st.get("pending_orders", [])
    print(f"pending orders: {len(po)}" + (f" {[(o['order_id'], o['portfolio'], o['action'], o['instrument']) for o in po[:5]]}" if po else ""))
    af = st.get("accounting_failures") or []
    print(f"accounting failures: {len(af)}" + (f" {af[:3]}" if af else ""))
    print(f"journal records: {st.get('journal_records')}; counters: {st.get('counters')}")
    return 0


def cmd_report(a) -> int:
    from .reports import write_report

    out = write_report(a.state_dir, a.out, n_boot=a.n_boot)
    print((out / "report.md").read_text())
    print("report ->", out)
    return 0


def cmd_smoke(a) -> int:
    from .smoke import run_smoke

    res = run_smoke(_cfg(a), a.out, max_streams=a.max_streams)
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["ok"] else 1


def main(argv=None) -> int:
    warnings.filterwarnings("ignore", message=".*InconsistentVersionWarning.*")
    ap = argparse.ArgumentParser(prog="python -m quant_forge.paper_trading", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list-configs", help="named configurations of paper_trading/configs")
    v = sub.add_parser("validate-config", help="schema, compatibility rules, model files")
    v.add_argument("--config", required=True)
    v.add_argument("--no-artifacts", action="store_true", help="do not load the model files")
    p = sub.add_parser("prepare-models", help="build and verify a meta_selection_v1 model set from the kline cache")
    p.add_argument("--variant", required=True, choices=["directional", "spot_long_flat", "all"])
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--inner-n-jobs", type=int, default=2)
    r = sub.add_parser("replay", help="historical replay of a configuration on the local caches")
    r.add_argument("--config", required=True)
    r.add_argument("--state-dir", required=True)
    r.add_argument("--n-jobs", type=int, default=8)
    r.add_argument("--pit", default="traded", choices=["traded", "all", "none"],
                   help="which (sleeve, asset) pairs get point-in-time signal rows (default: the traded assets)")
    r.add_argument("--end", default=None, help="replay end (UTC, exclusive); default: the configuration's data end")
    r.add_argument("--update", action="store_true", help="download missing public candles up to the end first")
    r.add_argument("--fee-bps", type=float, default=None, help="full causal re-run with another taker fee")
    r.add_argument("--check-reference", action="store_true", help="reconcile with the frozen reference tables")
    i = sub.add_parser("init", help="warm up and persist a flat paper run")
    i.add_argument("--config", required=True)
    i.add_argument("--start", required=True, help="UTC start: entries decided at or after it are traded")
    i.add_argument("--state-dir", required=True)
    i.add_argument("--capital", type=float, default=None, help="starting balance per portfolio (default: the config's)")
    i.add_argument("--name", default=None, help="experiment name recorded with the run")
    i.add_argument("--no-update", action="store_true", help="use the local caches only (no download)")
    i.add_argument("--n-jobs", type=int, default=4)
    u = sub.add_parser("run", help="start or resume the live paper service")
    u.add_argument("--state-dir", required=True)
    u.add_argument("--until", default=None)
    u.add_argument("--max-barriers", type=int, default=None)
    u.add_argument("--max-seconds", type=float, default=None)
    u.add_argument("--poll-s", type=float, default=5.0)
    u.add_argument("--tick-poll-s", type=float, default=30.0)
    u.add_argument("--trigger-feed", default="range", choices=["range", "last"],
                   help="stop / target monitor: 'range' = extremes of every trade since the last poll (1-minute "
                        "candles; default), 'last' = the last traded price only")
    for name, hlp in (("stop", "ask a running service to checkpoint and exit"), ("status", "health and balances"),
                      ("report", "performance, opportunities, attribution and comparisons"),
                      ("check-reference", "reconcile a persisted replay with its frozen reference")):
        x = sub.add_parser(name, help=hlp)
        x.add_argument("--state-dir", required=True)
        if name == "status":
            x.add_argument("--json", action="store_true")
        if name == "report":
            x.add_argument("--out", default=None)
            x.add_argument("--n-boot", type=int, default=2000)
    s = sub.add_parser("smoke", help="bounded public-data connectivity and recording test (network)")
    s.add_argument("--config", default="a_paper")
    s.add_argument("--out", required=True)
    s.add_argument("--max-streams", type=int, default=12)
    a = ap.parse_args(argv)
    return {"list-configs": cmd_list, "validate-config": cmd_validate, "prepare-models": cmd_prepare,
            "replay": cmd_replay, "init": cmd_init, "run": cmd_run, "stop": cmd_stop, "status": cmd_status,
            "report": cmd_report, "smoke": cmd_smoke, "check-reference": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
