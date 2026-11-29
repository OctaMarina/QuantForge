"""Run registered strategies on one dataset (:func:`test_strategies`) or on a research universe
(:func:`run_universe`) under the three execution views.

    import quant_forge.strategy_testing as qt
    res = qt.test_strategies(bars, "all", asset="BTC", bar="time_4h")
    res.summary("spot")                    # one row per strategy
    res.plot(qs.Strategies.OBV_OSCILLATOR, view="directional")
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

import quant_forge
import quant_forge.strategies as qs

from .catalog import COMPATIBLE, compatibility, resolve_strategies, strategy_info, timeframe_role
from .ledger import BASE_COSTS, HIGH_COSTS, CostAssumptions, Ledger, Sizing, buy_and_hold, build_ledger
from .metrics import calendar_table, reconcile, summarize, trade_distribution

RAW = {"fee_bps": 0.0, "slippage_ticks": 0}


@dataclass(frozen=True)
class Windows:
    """Evaluation periods.  Strategies always run on the full history (indicator warm-up); statistics count trades
    entered from ``first bar + preroll_days`` (or ``common_start`` if later) to ``data_end``.  ``dev_end`` splits the
    evaluation window into a development period and a final chronological window."""

    data_end: pd.Timestamp
    dev_end: pd.Timestamp
    preroll_days: float = 90.0
    common_start: pd.Timestamp | None = None

    def eval_window(self, bars: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
        first = pd.Timestamp(int(bars["bar_start_us"].iloc[0]), unit="us", tz="UTC")
        start = (first + pd.Timedelta(days=self.preroll_days)).ceil("D")
        if self.common_start is not None:
            start = max(start, pd.Timestamp(self.common_start))
        return start, pd.Timestamp(self.data_end)

    def periods(self, bars: pd.DataFrame) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
        s, e = self.eval_window(bars)
        d = pd.Timestamp(self.dev_end)
        out = {"eval": (s, e)}
        if s < d:
            out["dev"] = (s, min(d, e))
        if d < e:
            out["final"] = (max(s, d), e)
        return out

    def key(self) -> dict:
        return {k: str(v) for k, v in dataclasses.asdict(self).items()}


def bar_key_of(bar) -> str:
    return bar.key if hasattr(bar, "key") else str(bar)


@dataclass
class StrategyRun:
    """Everything one strategy produced on one dataset."""

    name: str
    label: str
    status: str
    reason: str
    role: str
    results: dict = field(default_factory=dict)       # "native" / "raw" / "spot" / "<variant>:raw" ... -> StrategyResult
    ledgers: dict = field(default_factory=dict)       # (view, costs label, side, variant) -> Ledger
    n_signals: dict = field(default_factory=dict)     # result key -> candidate events in the eval window
    seconds: float = 0.0

    def ledger(self, view: str, costs: str = "base", side: int | None = None, variant: str = "") -> Ledger:
        if view == "native":
            costs = "native"
        return self.ledgers[(view, costs, side, variant)]


def _signals_in(result, window) -> int:
    ev = result.events
    if ev is None or not len(ev):
        return 0
    t = ev["decision_time"]
    return int(((t >= window[0]) & (t < window[1])).sum())


def run_strategy_views(bars: pd.DataFrame, strategy, *, bar_key: str, windows: Windows,
                       costs: Sequence[CostAssumptions] = (BASE_COSTS, HIGH_COSTS), sizing: Sizing = Sizing(),
                       views: Sequence[str] = ("native", "directional", "spot"), seed_variants: bool = True,
                       side_ledgers: bool = True, tick_size: float | None = None) -> StrategyRun:
    """Run one strategy (source-native, raw, long/flat and EMA-seed variants as needed) and build its ledgers.

    tick_size  the asset's price tick (``quant_forge.data.TICK_SIZES``); only the native run of strategies with a
               default slippage in ticks depends on it."""
    t0 = time.time()
    st = qs.get_strategy(strategy)
    info = strategy_info(st.name)
    tick = {"tick_size": float(tick_size)} if tick_size else {}
    cfg = st.make_config(None, **tick)
    window = windows.eval_window(bars) if len(bars) else (pd.Timestamp(windows.data_end),) * 2
    status, reason = compatibility(st.name, bar_key, bars, min_bars=st.min_segment_bars(cfg))
    if status == COMPATIBLE:
        n_in = int((bars["bar_start_us"].to_numpy(np.int64) >= window[0].value // 1000).sum()) if len(bars) else 0
        if n_in == 0:
            status, reason = "insufficient history", "no bars after the pre-roll"
    run = StrategyRun(st.name, info.label, status, reason, timeframe_role(st.name, bar_key))
    if status != COMPATIBLE:
        run.seconds = time.time() - t0
        return run

    native = st.run(bars, **tick)
    run.results["native"] = native
    reuse_raw = getattr(cfg, "slippage_ticks", 0) == 0
    raw = native if reuse_raw else st.run(bars, **RAW)
    run.results["raw"] = raw
    spot = st.run(bars, **RAW, **info.spot_overrides) if info.spot_overrides else raw
    run.results["spot"] = spot
    variants = {}
    if seed_variants and info.seed_variants:
        for seed in info.seed_variants:
            if seed == cfg.ema_seed:
                continue
            v = f"ema_seed={seed}"
            variants[v] = (st.run(bars, ema_seed=seed, **tick),
                           st.run(bars, ema_seed=seed, **RAW, **info.spot_overrides))
            run.results[f"{v}:raw"], run.results[f"{v}:spot"] = variants[v]
    for k, r in run.results.items():
        run.n_signals[k] = _signals_in(r, window)

    if "native" in views:
        run.ledgers[("native", "native", None, "")] = build_ledger(
            native.trades, bars, "native", window=window, capital=cfg.initial_capital,
            native_fee_rate=cfg.fee_bps / 1e4, sizing=sizing)
    for c in costs:
        if "directional" in views:
            run.ledgers[("directional", c.label, None, "")] = build_ledger(raw.trades, bars, "directional",
                                                                           window=window, costs=c, sizing=sizing)
            if side_ledgers and c.label == costs[0].label:
                for sd in (1, -1):
                    run.ledgers[("directional", c.label, sd, "")] = build_ledger(
                        raw.trades, bars, "directional", window=window, costs=c, sizing=sizing, side=sd)
        if "spot" in views:
            run.ledgers[("spot", c.label, None, "")] = build_ledger(spot.trades, bars, "spot", window=window,
                                                                    costs=c, sizing=sizing)
    c0 = costs[0]
    for v, (vr, vs) in variants.items():
        if "directional" in views:
            run.ledgers[("directional", c0.label, None, v)] = build_ledger(vr.trades, bars, "directional",
                                                                           window=window, costs=c0, sizing=sizing)
        if "spot" in views:
            run.ledgers[("spot", c0.label, None, v)] = build_ledger(vs.trades, bars, "spot", window=window,
                                                                    costs=c0, sizing=sizing)
    run.seconds = time.time() - t0
    return run


class DatasetTest:
    """Strategies tested on one dataset (one asset, one bar configuration)."""

    def __init__(self, bars, runs, *, asset, bar_key, windows, costs, sizing):
        self.bars, self.runs, self.asset, self.bar_key = bars, runs, asset, bar_key
        self.windows, self.costs, self.sizing = windows, costs, sizing
        self.window = windows.eval_window(bars) if len(bars) else None
        self.periods = windows.periods(bars) if len(bars) else {}
        self._bh = {}

    # ------------------------------------------------------------------ access
    def run(self, strategy) -> StrategyRun:
        return self.runs[qs.get_strategy(strategy).name]

    def ledger(self, strategy, view: str = "spot", costs: str = "base", side: int | None = None,
               variant: str = "") -> Ledger:
        return self.run(strategy).ledger(view, costs, side, variant)

    def trades(self, strategy, view: str = "spot", costs: str = "base") -> pd.DataFrame:
        return self.ledger(strategy, view, costs).trades

    def buy_and_hold(self, view: str = "spot", costs: str | None = "base") -> pd.Series:
        key = (view, costs)
        if key not in self._bh:
            cap = self.sizing.directional_notional if view == "directional" else self.sizing.spot_capital
            c = next((x for x in self.costs if x.label == costs), None)
            self._bh[key] = buy_and_hold(self.bars, self.window, cap, c)
        return self._bh[key]

    # ------------------------------------------------------------------ tables
    def coverage(self) -> pd.DataFrame:
        rows = []
        for r in self.runs.values():
            led = r.ledgers.get(("directional", self.costs[0].label, None, ""))
            n_tr = len(led.trades) if led is not None else 0
            rows.append({"strategy": r.name, "label": r.label, "asset": self.asset, "bar": self.bar_key,
                         "role": r.role, "status": ("zero trades" if (r.status == COMPATIBLE and n_tr == 0)
                                                    else ("completed" if r.status == COMPATIBLE else r.status)),
                         "reason": r.reason, "entries": n_tr, "seconds": round(r.seconds, 2)})
        return pd.DataFrame(rows)

    def summary(self, view: str = "spot", costs: str = "base", period: str = "eval", side: int | None = None,
                variant: str = "", include_incompatible: bool = True) -> pd.DataFrame:
        """One row per strategy; incompatible / insufficient runs are kept with their status (no metrics)."""
        rows = []
        win = self.periods.get(period)
        for r in self.runs.values():
            base = {"strategy": r.name, "label": r.label, "asset": self.asset, "bar": self.bar_key, "role": r.role,
                    "status": r.status, "reason": r.reason}
            key = (view, "native" if view == "native" else costs, side, variant)
            if r.status != COMPATIBLE or key not in r.ledgers or win is None:
                if include_incompatible:
                    rows.append(base)
                continue
            res_key = {"native": "native", "directional": "raw", "spot": "spot"}[view]
            if variant:
                res_key = f"{variant}:{'spot' if view == 'spot' else 'raw'}"
            n_sig = _signals_in(r.results[res_key], win) if res_key in r.results else None
            row = summarize(r.ledgers[key], n_signals=n_sig, window=win, bh_daily=self.buy_and_hold(
                view if view != "native" else "spot", costs if view != "native" else None))
            if row["entries"] == 0:
                base["status"] = "zero trades"
            rows.append({**base, **row})
        return pd.DataFrame(rows).set_index("strategy")

    def calendar(self, strategy, view: str = "spot", freq: str = "M", costs: str = "base") -> pd.DataFrame:
        return calendar_table(self.ledger(strategy, view, costs), freq, window=self.window)

    def distribution(self, strategy, view: str = "directional", costs: str = "base") -> pd.DataFrame:
        return trade_distribution(self.ledger(strategy, view, costs))

    def reconcile(self) -> pd.DataFrame:
        rows = []
        for r in self.runs.values():
            for (view, c, side, variant), led in r.ledgers.items():
                if side is None and not variant:
                    rows.append({"strategy": r.name, "view": view, "costs": c, **reconcile(led)})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ plots (see .plots)
    def plot(self, strategy, view: str = "spot", costs: str = "base", **kw):
        from .plots import plot_strategy
        return plot_strategy(self, strategy, view=view, costs=costs, **kw)

    def plot_overview(self, view: str = "spot", costs: str = "base", **kw):
        from .plots import plot_overview
        return plot_overview(self, view=view, costs=costs, **kw)


def _prepare(bars: pd.DataFrame) -> pd.DataFrame:
    if not bars["bar_start_us"].is_monotonic_increasing:
        bars = bars.sort_values("bar_start_us", kind="stable")
    return bars


def test_strategies(bars: pd.DataFrame, strategies="all", *, asset: str = "", bar="", windows: Windows | None = None,
                    costs: Sequence[CostAssumptions] = (BASE_COSTS, HIGH_COSTS), sizing: Sizing = Sizing(),
                    views: Sequence[str] = ("native", "directional", "spot"), seed_variants: bool = True,
                    tick_size: float | None = None) -> DatasetTest:
    """Run one strategy, a list, or ``"all"`` registered strategies on one bar frame.

    bars      a bar frame of :func:`quant_forge.data.load_bars` (one asset).
    bar       a :class:`~quant_forge.data.BarConfig` or its key (``"time_4h"``, ``"volume_6"``...); decides bar-type
              compatibility and the native/transfer label.
    windows   evaluation periods (default: whole history after a 90-day pre-roll, no final window).
    """
    bars = _prepare(bars)
    if windows is None:
        end = pd.Timestamp(int(bars["bar_end_us"].iloc[-1]), unit="us", tz="UTC") if len(bars) else pd.Timestamp.now(tz="UTC")
        windows = Windows(data_end=end, dev_end=end)
    key = bar_key_of(bar)
    if tick_size is None and asset:
        from quant_forge.data import TICK_SIZES
        tick_size = TICK_SIZES.get(asset)
    runs = {}
    for name in resolve_strategies(strategies):
        runs[name] = run_strategy_views(bars, name, bar_key=key, windows=windows, costs=costs, sizing=sizing,
                                        views=views, seed_variants=seed_variants, tick_size=tick_size)
    return DatasetTest(bars, runs, asset=asset, bar_key=key, windows=windows, costs=list(costs), sizing=sizing)


test_strategies.__test__ = False      # not a pytest test despite the name


# ===================================================================================================== universe
SUMMARY_PERIODS = ("eval", "dev", "final")


def _daily_position(led: Ledger) -> pd.Series:
    p = led.position.astype(float)
    if not len(p):
        return pd.Series(dtype="float32")
    key = (p.index - pd.Timedelta(1, "ns")).normalize()
    return p.groupby(key).mean().reindex(led.daily_equity.index).fillna(0.0).astype("float32")


def compact_dataset(dt: DatasetTest, *, store_daily: Sequence[tuple] | None = None) -> dict:
    """Small, picklable digest of a :class:`DatasetTest` for universe studies: summary rows for every ledger and
    period, daily returns of selected ledgers, compact trade lists and the coverage row."""
    rows, daily, trades, positions = [], {}, [], {}
    for r in dt.runs.values():
        for (view, c, side, variant), led in r.ledgers.items():
            for period, win in dt.periods.items():
                if period != "eval" and (side is not None or variant):
                    continue
                res_key = {"native": "native", "directional": "raw", "spot": "spot"}[view]
                if variant:
                    res_key = f"{variant}:{'spot' if view == 'spot' else 'raw'}"
                n_sig = _signals_in(r.results[res_key], win)
                row = summarize(led, n_signals=n_sig, window=win)
                rows.append({"strategy": r.name, "label": r.label, "asset": dt.asset, "bar": dt.bar_key,
                             "role": r.role, "side": "all" if side is None else ("long" if side > 0 else "short"),
                             "variant": variant or "default", "period": period, **row})
            key = (r.name, view, c, side, variant)
            if store_daily is None or (view, c, side, variant) in store_daily:
                daily[key] = led.daily_returns.astype("float32")
            if view in ("directional", "spot") and c == dt.costs[0].label and side is None:
                if not variant:
                    positions[(r.name, view)] = _daily_position(led)
                tt = led.trades[["side", "status", "entry_time", "exit_time", "net_return", "net_pnl",
                                 "holding_hours", "holding_bars"]].copy()
                tt.insert(0, "variant", variant or "default")
                tt.insert(0, "view", view)
                tt.insert(0, "strategy", r.name)
                trades.append(tt)
            if view == "native":
                tt = led.trades[["side", "status", "entry_time", "exit_time", "net_return", "net_pnl",
                                 "affordability", "margin_sensitive"]].copy()
                tt.insert(0, "variant", "default")
                tt.insert(0, "view", "native")
                tt.insert(0, "strategy", r.name)
                trades.append(tt)
    cov = dt.coverage()
    if len(dt.bars):
        first = pd.Timestamp(int(dt.bars["bar_start_us"].iloc[0]), unit="us", tz="UTC")
        last = pd.Timestamp(int(dt.bars["bar_end_us"].iloc[-1]), unit="us", tz="UTC")
        cov["first_bar"], cov["last_bar"], cov["n_bars"] = first, last, len(dt.bars)
        cov["eval_start"] = dt.window[0]
        span_days = (last - first).total_seconds() / 86400
        cov["bars_per_day"] = len(dt.bars) / span_days if span_days > 0 else np.nan
        gaps = (~(np.diff(dt.bars["bar_seq"].to_numpy()) == 1)).sum() if "bar_seq" in dt.bars and "segment_id" not in dt.bars \
            else (dt.bars["segment_id"].nunique() - 1 if "segment_id" in dt.bars else 0)
        cov["data_gaps"] = int(gaps)
    tr = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    if len(tr):
        tr.insert(1, "asset", dt.asset)
        tr.insert(2, "bar", dt.bar_key)
    return {"summary": pd.DataFrame(rows), "daily": daily, "trades": tr, "coverage": cov, "positions": positions}


def _universe_task(asset, bar_config, strategies, end, windows, costs, sizing, store_daily, cache_dir, cache_key):
    from quant_forge import data as qd
    from quant_forge.utils import DiskCache

    cache = DiskCache(cache_dir, key=cache_key) if cache_dir else None
    name = f"{bar_config.key}__{asset}"

    def compute():
        bars = qd.load_bars([asset], bar_config, end=end, update=False)[asset]
        dt = test_strategies(bars, strategies, asset=asset, bar=bar_config, windows=windows, costs=costs,
                             sizing=sizing)
        return compact_dataset(dt, store_daily=store_daily)

    return cache.get_or_compute(name, compute) if cache is not None else compute()


DEFAULT_STORE_DAILY = (("directional", "base", None, ""), ("directional", "base", 1, ""),
                       ("directional", "base", -1, ""), ("directional", "high", None, ""),
                       ("spot", "base", None, ""), ("spot", "high", None, ""),
                       ("directional", "base", None, "ema_seed=sma"), ("spot", "base", None, "ema_seed=sma"),
                       ("native", "native", None, ""))


@dataclass
class UniverseTest:
    summary: pd.DataFrame
    daily: dict
    trades: pd.DataFrame
    coverage: pd.DataFrame
    positions: dict
    config: dict

    def daily_panel(self, strategy, bar: str, view: str, costs: str = "base", side=None, variant: str = "",
                    assets: Sequence[str] | None = None) -> pd.DataFrame:
        """Days x assets daily returns of one (strategy, bar, view) cell (NaN outside each asset's window)."""
        name = qs.get_strategy(strategy).name
        cols = {}
        for (a, b), d in self.daily.items():
            if b != bar or (assets is not None and a not in assets):
                continue
            s = d.get((name, view, "native" if view == "native" else costs, side, variant))
            if s is not None:
                cols[a] = s
        return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()

    def position_panel(self, strategy, bar: str, view: str = "directional") -> pd.DataFrame:
        name = qs.get_strategy(strategy).name
        cols = {a: p[(name, view)] for (a, b), p in self.positions.items() if b == bar and (name, view) in p}
        return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()


def run_universe(assets: Sequence[str], bar_configs: Sequence, strategies="all", *, end, windows: Windows,
                 costs: Sequence[CostAssumptions] = (BASE_COSTS, HIGH_COSTS), sizing: Sizing = Sizing(),
                 n_jobs: int = 8, cache_dir: str | Path | None = None, store_daily=DEFAULT_STORE_DAILY,
                 keep_trades: str = "all", verbose: bool = True) -> UniverseTest:
    """All strategy x asset x bar-configuration runs, processed one bar configuration at a time (memory / disk),
    in parallel over assets, cached per (bar configuration, asset).

    keep_trades  ``"all"`` (default), ``"variants"`` (only strategies with EMA-seed variants, standardised views:
                 enough for the seed comparison; summaries already hold every trade statistic) or ``"none"``.  The
                 filter is applied after loading, so it never changes the cache."""
    from joblib import Parallel, delayed

    names = resolve_strategies(strategies)
    cache_key = {"strategies": names, "windows": windows.key(), "costs": [dataclasses.asdict(c) for c in costs],
                 "sizing": dataclasses.asdict(sizing), "version": quant_forge.__version__, "end": str(end),
                 "store_daily": [list(map(str, k)) for k in store_daily], "schema": 5}
    parts, t0 = [], time.time()
    for cfg in bar_configs:
        t1 = time.time()
        out = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_universe_task)(a, cfg, names, end, windows, list(costs), sizing, store_daily,
                                    str(cache_dir) if cache_dir else None, cache_key) for a in assets)
        for a, o in zip(assets, out):
            parts.append(((a, cfg.key), _filter_trades(o, keep_trades)))
        if verbose:
            print(f"{cfg.key:>12}: {len(assets)} assets in {time.time() - t1:6.1f} s")
    u = assemble_universe(parts, {"assets": list(assets), "bars": [c.key for c in bar_configs], "strategies": names,
                                  "windows": windows, "costs": list(costs), "sizing": sizing})
    if verbose:
        print(f"universe done in {(time.time() - t0) / 60:.1f} min: {len(u.coverage)} strategy runs")
    return u


def _filter_trades(digest: dict, keep: str) -> dict:
    if keep == "all" or not len(digest["trades"]):
        return digest
    tr = digest["trades"]
    if keep == "none":
        tr = tr.iloc[:0]
    else:
        names = [n for n in tr["strategy"].unique() if strategy_info(n).seed_variants]
        tr = tr[tr["strategy"].isin(names) & tr["view"].isin(["directional", "spot"])]
    return {**digest, "trades": tr.reset_index(drop=True)}


def assemble_universe(parts, config: dict) -> UniverseTest:
    """Combine ``[((asset, bar_key), compact_dataset(...)), ...]`` into a :class:`UniverseTest`."""
    sums = [o["summary"] for _, o in parts if len(o["summary"])]
    trs = [o["trades"] for _, o in parts if len(o["trades"])]
    return UniverseTest(pd.concat(sums, ignore_index=True) if sums else pd.DataFrame(),
                        {k: o["daily"] for k, o in parts},
                        pd.concat(trs, ignore_index=True) if trs else pd.DataFrame(),
                        pd.concat([o["coverage"] for _, o in parts], ignore_index=True),
                        {k: o["positions"] for k, o in parts}, config)
