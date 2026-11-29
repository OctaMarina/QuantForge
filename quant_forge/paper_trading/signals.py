"""Point-in-time strategy signals and the per-(sleeve, asset) strategy state machine.

Signals.  The canonical decision function is :func:`signal_row`: the registered strategy's own ``compute_features`` and
``generate_signals`` run on the signal-instrument history **that ends with the bar just closed**, and the last row is
kept (entry side, signal-driven exit conditions, the strategy's features).  Nothing after that bar exists in the input,
so a row cannot see the future.  :class:`LiveSignalSource` evaluates it on the engine's buffer at every bar close;
:class:`ReplaySignalSource` serves rows produced by the very same function on each truncated history of a historical
data set (computed in parallel ahead of a replay by :func:`precompute_signal_rows`) and checks that the engine's buffer
has exactly the length the row was computed from.

State machine.  :class:`StrategyRunner` keeps the execution-instrument bars with the aligned signal rows (the alignment,
price-feature scaling and defaults of :func:`quant_forge.strategy_testing.cross_venue_run`) and, at each bar close, runs
the strategy's own ``simulate`` on the execution bars since its *anchor*: the last bar at which the strategy was flat
with no pending order (or the signal bar of the position it holds).  ``simulate``'s state at such a bar depends on
nothing before it, so the anchored run reproduces the full-history run while costing only the bars of the current
position.  The run's end state is the decision: an entry order pending at the last bar (``order_unfilled_end_of_data``)
is an entry decision, an exit order pending at the last bar is an exit decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

import quant_forge.strategies as qs
from quant_forge.strategies.bars import prepare_bars
from quant_forge.strategies.base import SignalSet
from quant_forge.strategies.execution import (CENSORED_DATA_BREAK, CLOSED, OPEN_AT_END, ORDER_UNFILLED_END_OF_DATA)
from quant_forge.strategies.results import event_id as make_event_id
from quant_forge.strategy_testing.venue import PRICE_FEATURES

from .config import EngineConfig, SleeveConfig
from .market import BarBuffer

__all__ = ["SignalRow", "strategy_for", "signal_arrays", "signal_row", "LiveSignalSource", "ReplaySignalSource",
           "precompute_signal_rows", "Decision", "StrategyRunner"]

SIGNAL_CODE_VERSION = "pt-signals-v1"
#: strategies whose simulate() state is exactly (open position, pending order): a flat strategy without a candidate
#: on the new bar stays flat, so the re-simulation of that bar can be skipped (checked against the full run in tests)
FLAT_STATELESS = {"donchian_breakout_continuation", "rsi_cross_above", "tis_btc_momentum_confluence"}


def strategy_for(sleeve: SleeveConfig):
    st = qs.get_strategy(sleeve.strategy)
    return st, st.make_config(**sleeve.params)


# ====================================================================================================== signal rows
@dataclass
class SignalRow:
    """The strategy's view of one closed signal bar, computed from the history ending with that bar."""

    bar_start_us: int
    bar_end_us: int
    n_history: int                 # bars in the history the row was computed from
    valid: bool
    close: float
    entry_side: int
    extras: dict                   # signal-driven exit conditions at the bar (strategy specific)
    features: dict                 # every strategy feature at the bar (compute + optional)

    def to_record(self) -> dict:
        r = {"bar_start_us": self.bar_start_us, "bar_end_us": self.bar_end_us, "n_history": self.n_history,
             "valid": self.valid, "close": self.close, "entry_side": self.entry_side}
        r.update({f"x:{k}": v for k, v in self.extras.items()})
        r.update({f"f:{k}": v for k, v in self.features.items()})
        return r

    @classmethod
    def from_record(cls, r: Mapping) -> "SignalRow":
        def py(v):
            if isinstance(v, (np.bool_,)):
                return bool(v)
            if isinstance(v, np.integer):
                return int(v)
            if isinstance(v, np.floating):
                return float(v)
            return v
        return cls(int(r["bar_start_us"]), int(r["bar_end_us"]), int(r["n_history"]), bool(r["valid"]),
                   float(r["close"]), int(r["entry_side"]),
                   {k[2:]: py(v) for k, v in r.items() if k.startswith("x:")},
                   {k[2:]: py(v) for k, v in r.items() if k.startswith("f:")})


def signal_arrays(st, cfg, sig_frame: pd.DataFrame) -> dict:
    """Batch evaluation of the strategy on a signal history: per-bar arrays (the input of :func:`signal_row`)."""
    sb = prepare_bars(sig_frame, volume_column=st.volume_column(cfg))
    feats = st.compute_features(sb, cfg) if sb.n else {}
    allf = dict(feats)
    if sb.n and any(f in st.spec.optional_features for f in st.spec.feature_names):
        allf.update(st.optional_features(sb, feats, cfg))
    sig = st.generate_signals(sb, feats, cfg) if sb.n else SignalSet(np.zeros(0, np.int8))
    return {"start_us": sb.start_us, "end_us": sb.end_us, "valid": sb.valid, "close": sb.c,
            "entry_side": np.asarray(sig.entry_side), "extras": dict(sig.extras),
            "features": {k: np.asarray(allf[k]) for k in st.spec.feature_names if k in allf},
            "sim_keys": tuple(feats.keys())}


def _scalar(v):
    if isinstance(v, np.generic):
        return v.item()
    return v


def _row_from_arrays(arr: dict, i: int, n_history: int) -> SignalRow:
    return SignalRow(int(arr["start_us"][i]), int(arr["end_us"][i]), int(n_history), bool(arr["valid"][i]),
                     float(arr["close"][i]), int(arr["entry_side"][i]),
                     {k: _scalar(v[i]) for k, v in arr["extras"].items()},
                     {k: _scalar(v[i]) for k, v in arr["features"].items()})


def signal_row(st, cfg, sig_frame: pd.DataFrame) -> SignalRow:
    """**The canonical point-in-time decision input**: the last bar of the strategy evaluated on ``sig_frame``."""
    arr = signal_arrays(st, cfg, sig_frame)
    return _row_from_arrays(arr, len(arr["start_us"]) - 1, len(sig_frame))


def rows_from_arrays(arr: dict, n_offset: int = 0) -> list[SignalRow]:
    """All rows of one batch evaluation (warm-up: each row's history = the batch input up to the end)."""
    n = len(arr["start_us"])
    return [_row_from_arrays(arr, i, n_offset + i + 1) for i in range(n)]


class LiveSignalSource:
    """Evaluates :func:`signal_row` on the engine's signal buffer at every bar close (the live path)."""

    mode = "live"

    def __init__(self, config: EngineConfig):
        self.strategies = {s.key: strategy_for(s) for s in config.sleeves}

    def row(self, sleeve: str, asset: str, buffer: BarBuffer) -> SignalRow:
        st, cfg = self.strategies[sleeve]
        return signal_row(st, cfg, buffer.frame())

    def warmup_rows(self, sleeve: str, asset: str, frame: pd.DataFrame) -> list[SignalRow]:
        st, cfg = self.strategies[sleeve]
        return rows_from_arrays(signal_arrays(st, cfg, frame))


def _rows_worker(sleeve: SleeveConfig, frame: pd.DataFrame, k0: int, k1: int) -> list[dict]:
    st, cfg = strategy_for(sleeve)
    return [signal_row(st, cfg, frame.iloc[:k + 1]).to_record() for k in range(k0, k1)]


def precompute_signal_rows(config: EngineConfig, signal_frames: Mapping, from_time, *, n_jobs: int = 8,
                           chunk: int = 400, cache_dir=None) -> dict:
    """Rows of :func:`signal_row` for every signal bar ending at or after ``from_time`` (each on its own truncated
    history), for every ``(sleeve, asset)`` in ``signal_frames``: ``{(sleeve, asset): DataFrame of records}``.

    The result is what :class:`LiveSignalSource` would have computed bar by bar; it is cached on disk under a key of
    the data, the strategy configuration and the code version.
    """
    from joblib import Parallel, delayed

    from ..utils import DiskCache, frame_fingerprint

    from_us = int(pd.Timestamp(from_time).value // 1000)
    out, todo = {}, []
    cache = None
    if cache_dir is not None:
        cache = DiskCache(cache_dir, key={"version": SIGNAL_CODE_VERSION, "from": from_us,
                                          "sleeves": [s.__dict__ for s in config.sleeves]})
    for (sk, a), frame in signal_frames.items():
        name = f"{sk}_{a}_{frame_fingerprint(frame, columns=['bar_start_us', 'open', 'high', 'low', 'close', 'volume', 'bar_seq', 'complete'])}"
        if cache is not None and name in cache:
            out[(sk, a)] = cache.load(name)
            continue
        k0 = int(np.searchsorted(frame["bar_end_us"].to_numpy(np.int64), from_us, side="left"))
        todo.append(((sk, a), name, frame, k0))
    tasks = [(key, name, lo, min(lo + chunk, len(frame))) for key, name, frame, k0 in todo
             for lo in range(k0, len(frame), chunk)]
    frames = {key: frame for key, _, frame, _ in todo}
    res = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_rows_worker)(config.sleeve(key[0]), frames[key], lo, hi) for key, _, lo, hi in tasks)
    acc: dict = {}
    for (key, name, lo, hi), recs in zip(tasks, res):
        acc.setdefault((key, name), []).extend(recs)
    for (key, name), recs in acc.items():
        df = pd.DataFrame(recs).sort_values("bar_start_us").reset_index(drop=True)
        out[key] = df
        if cache is not None:
            cache.save(name, df)
    for key, name, frame, k0 in todo:
        if key not in out:                    # nothing to compute (no bar after from_time)
            out[key] = pd.DataFrame(columns=["bar_start_us", "bar_end_us", "n_history"])
    return out


class ReplaySignalSource:
    """Serves precomputed point-in-time rows (see :func:`precompute_signal_rows`) during a historical replay."""

    mode = "replay"

    def __init__(self, config: EngineConfig, rows: Mapping):
        self.strategies = {s.key: strategy_for(s) for s in config.sleeves}
        self.rows = {}
        for key, df in rows.items():
            recs = df.to_dict("records")
            self.rows[key] = {int(r["bar_start_us"]): r for r in recs}

    def row(self, sleeve: str, asset: str, buffer: BarBuffer) -> SignalRow:
        r = self.rows[(sleeve, asset)].get(int(buffer.last_start_us))
        if r is None:
            raise KeyError(f"no precomputed signal row for {sleeve} {asset} at bar start {buffer.last_start_us}")
        if int(r["n_history"]) != len(buffer):
            raise AssertionError(f"{sleeve} {asset}: row computed from {r['n_history']} bars, buffer has {len(buffer)}")
        return SignalRow.from_record(r)

    def warmup_rows(self, sleeve: str, asset: str, frame: pd.DataFrame) -> list[SignalRow]:
        st, cfg = self.strategies[sleeve]
        return rows_from_arrays(signal_arrays(st, cfg, frame))


# ====================================================================================================== state machine
@dataclass
class Decision:
    kind: str                  # "entry", "exit", "censor"
    sleeve: str
    asset: str
    event_id: str              # id of the strategy trade (signal bar start + side), shared by its entry and exit
    side: int
    decision_time: pd.Timestamp
    signal_bar_start: pd.Timestamp
    reason: str = ""
    strategy_view: dict = field(default_factory=dict)


def _exit_reason(st, cfg, extras: dict, L: int, sig_local: int, side: int) -> str:
    if "exit_reason" in extras and extras["exit_reason"][L] is not None:
        return str(extras["exit_reason"][L])
    if st.name == "donchian_breakout_continuation":
        ch = bool(extras["exit_long_channel"][L] if side == 1 else extras["exit_short_channel"][L])
        to = (L - sig_local) >= cfg.hold_bars
        return "DONCHIAN_EXIT_AND_MAX_HOLD" if ch and to else "DONCHIAN_EXIT" if ch else "MAX_HOLD_BARS"
    return "SIGNAL_EXIT"


def _default(dtype):
    if dtype == bool:
        return False
    if np.dtype(dtype).kind in "iu":
        return 0
    if np.dtype(dtype).kind == "f":
        return np.nan
    return None


class StrategyRunner:
    """Execution bars + aligned signal rows of one (sleeve, asset) and the strategy's own position state."""

    def __init__(self, sleeve: SleeveConfig, asset: str):
        self.sleeve, self.asset = sleeve, asset
        self.st, self.cfg = strategy_for(sleeve)
        self.price_keys = set(PRICE_FEATURES[self.st.name])
        self.exe = BarBuffer((sleeve.exec_instrument(asset), sleeve.bar))
        self.side: list[int] = []
        # dtypes of the strategy's signal extras (bool exit flags, object reasons) and its simulate features
        probe = signal_arrays(self.st, self.cfg, _probe_frame())
        self.sim_keys: tuple = probe["sim_keys"]
        self.extras: dict[str, list] = {k: [] for k in probe["extras"]}
        self.extra_dtype: dict[str, str] = {k: str(np.asarray(v).dtype) for k, v in probe["extras"].items()}
        self.feats: dict[str, list] = {k: [] for k in self.sim_keys}   # aligned, price levels scaled
        self.anchor = 0
        self.emitted: set[str] = set()          # decisions already emitted (dedupe across re-simulations)
        self.views: set[str] = set()            # strategy-side fills already reported
        self.open_event: str | None = None      # the strategy's own position (event id), None = flat

    # ---------------------------------------------------------------- alignment (cross_venue_run semantics)
    def _append_aligned(self, exe_row: dict, srow: SignalRow | None) -> None:
        ok = srow is not None and srow.valid and srow.bar_start_us == exe_row["bar_start_us"]
        ratio = exe_row["close"] / srow.close if ok else np.nan
        self.side.append(int(srow.entry_side) if ok else 0)
        for k in self.extras:
            self.extras[k].append(srow.extras[k] if ok else _default(self.extra_dtype[k]))
        for k in self.sim_keys:
            v = float(srow.features[k]) if ok else np.nan
            self.feats[k].append(v * ratio if k in self.price_keys else v)

    def append(self, exe_row: dict, srow: SignalRow | None) -> str:
        status = self.exe.append(exe_row)
        if status in ("duplicate", "conflict"):
            return status
        self._append_aligned(exe_row, srow)
        return status

    # ---------------------------------------------------------------- simulation
    def _simulate(self, start: int):
        n = len(self.exe)
        eb = prepare_bars(self.exe.frame(start=start, lite=True), volume_column=self.st.volume_column(self.cfg))
        feats = {k: np.asarray(self.feats[k][start:n], float) for k in self.sim_keys}
        extras = {k: np.asarray(self.extras[k][start:n], dtype=object if self.extra_dtype[k] == "object"
                                else self.extra_dtype[k]) for k in self.extras}
        side = np.asarray(self.side[start:n], np.int8)
        return eb, extras, self.st.simulate(eb, feats, SignalSet(side, extras), self.cfg)

    def _eid(self, gi: int) -> str:
        """Engine event id: ``<sleeve>|<asset>|<strategy event id>`` (the strategy id = signal-bar start + side)."""
        return f"{self.sleeve.key}|{self.asset}|" + make_event_id(self.st.name, self.exe.cols["bar_start_us"][gi],
                                                                    self.side[gi] or 1)

    def step(self, *, emit: bool = True) -> list[Decision]:
        """Re-simulate from the anchor; return the decisions taken at the last bar (and strategy-side fills)."""
        n = len(self.exe)
        if n == 0:
            return []
        a = self.anchor
        if (a == n - 1 and self.open_event is None and self.side[n - 1] == 0
                and self.st.name in FLAT_STATELESS):
            # flat, nothing pending, no entry candidate on the new bar: simulate() cannot change state here
            self.anchor = n
            return []
        eb, extras, led = self._simulate(a)
        L = n - 1 - a
        out: list[Decision] = []
        t_dec = pd.Timestamp(int(eb.ready_us[L]), unit="us", tz="UTC")
        entry_pending = led.status.get(L) == ORDER_UNFILLED_END_OF_DATA
        open_tr = [t for t in led.trades if t.status == OPEN_AT_END]
        # strategy-side fills seen in the bars (diagnostics: the strategy's own fill price at its reference bar)
        for t in led.trades:
            gi = a + t.signal_idx
            eid = self._eid(gi)
            k_in = f"in:{eid}"
            if k_in not in self.views:
                self.views.add(k_in)
                out.append(Decision("strategy_entry_fill", self.sleeve.key, self.asset, eid, t.side,
                                    pd.Timestamp(int(t.entry_us), unit="us", tz="UTC"),
                                    pd.Timestamp(int(self.exe.cols["bar_start_us"][gi]), unit="us", tz="UTC"),
                                    strategy_view={"entry_price": t.entry_price, "entry_bar": a + t.entry_idx}))
            if t.status in (CLOSED, CENSORED_DATA_BREAK) and f"out:{eid}" not in self.views:
                self.views.add(f"out:{eid}")
                if t.status == CLOSED:
                    out.append(Decision("strategy_exit_fill", self.sleeve.key, self.asset, eid, t.side,
                                        pd.Timestamp(int(t.exit_us), unit="us", tz="UTC"),
                                        pd.Timestamp(int(self.exe.cols["bar_start_us"][gi]), unit="us", tz="UTC"),
                                        reason=str(t.exit_reason),
                                        strategy_view={"exit_price": t.exit_price, "exit_bar": a + t.exit_idx,
                                                       "exit_decision_time": pd.Timestamp(int(t.exit_decision_us), unit="us", tz="UTC")}))
                else:
                    out.append(Decision("censor", self.sleeve.key, self.asset, eid, t.side, t_dec,
                                        pd.Timestamp(int(self.exe.cols["bar_start_us"][gi]), unit="us", tz="UTC"),
                                        reason="DATA_BREAK_CENSORED"))
        if entry_pending:
            gi = n - 1
            eid = self._eid(gi)
            if f"entry:{eid}" not in self.emitted:
                self.emitted.add(f"entry:{eid}")
                out.append(Decision("entry", self.sleeve.key, self.asset, eid, int(self.side[gi]), t_dec,
                                    pd.Timestamp(int(self.exe.cols["bar_start_us"][gi]), unit="us", tz="UTC"),
                                    reason="ENTRY_SIGNAL"))
        elif led.pending_unfilled_at_end and open_tr:
            t = open_tr[-1]
            eid = self._eid(a + t.signal_idx)
            if f"exit:{eid}" not in self.emitted:
                self.emitted.add(f"exit:{eid}")
                out.append(Decision("exit", self.sleeve.key, self.asset, eid, t.side, t_dec,
                                    pd.Timestamp(int(self.exe.cols["bar_start_us"][a + t.signal_idx]), unit="us", tz="UTC"),
                                    reason=_exit_reason(self.st, self.cfg, extras, L, t.signal_idx, t.side)))
        # anchor: the signal bar of the position / pending entry, else the next bar (flat, nothing pending)
        if open_tr:
            self.anchor = a + open_tr[-1].signal_idx
            self.open_event = self._eid(self.anchor)
        elif entry_pending:
            self.anchor = n - 1
            self.open_event = None
        else:
            self.anchor = n
            self.open_event = None
        return out if emit else []

    # ---------------------------------------------------------------- warm-up / persistence
    def warm_start(self, exe_frame: pd.DataFrame, rows_by_start: Mapping[int, SignalRow]) -> list[Decision]:
        """Load the execution history (bars ending before the start) with its aligned rows and run the strategy once
        over it; every decision found there is history (shadow), only the end state is kept."""
        for r in exe_frame[list(self.exe.cols)].to_dict("records"):
            self.append({k: (int(v) if k in ("bar_start_us", "bar_end_us", "bar_seq", "complete") else float(v))
                         for k, v in r.items()}, rows_by_start.get(int(r["bar_start_us"])))
        dec = self.step(emit=True) if len(self.exe) else []
        for d in dec:
            self.emitted.add(f"{d.kind}:{d.event_id}")
        # every executed signal of the history is marked emitted (its decisions belonged to the past)
        eb, extras, led = self._simulate(0) if len(self.exe) else (None, None, None)
        if led is not None:
            for t in led.trades:
                eid = self._eid(t.signal_idx)
                self.emitted.update({f"entry:{eid}", f"in:{eid}"})
                self.views.add(f"in:{eid}")
                if t.status != OPEN_AT_END:
                    self.emitted.add(f"exit:{eid}")
                    self.views.add(f"out:{eid}")
        return dec

    def state(self) -> dict:
        return {"anchor": self.anchor, "emitted": sorted(self.emitted), "views": sorted(self.views),
                "open_event": self.open_event, "sim_keys": list(self.sim_keys), "extra_dtype": self.extra_dtype}

    def arrays_frame(self) -> pd.DataFrame:
        d = {"side": self.side}
        d.update({f"x:{k}": v for k, v in self.extras.items()})
        d.update({f"s:{k}": v for k, v in self.feats.items()})
        return pd.DataFrame(d)

    def restore(self, state: dict, exe_raw: pd.DataFrame, arrays: pd.DataFrame) -> None:
        self.exe = BarBuffer(self.exe.key)
        for c in self.exe.cols:
            self.exe.cols[c] = exe_raw[c].to_numpy().tolist()
        self.anchor, self.open_event = int(state["anchor"]), state["open_event"]
        self.emitted, self.views = set(state["emitted"]), set(state["views"])
        self.sim_keys, self.extra_dtype = tuple(state["sim_keys"]), dict(state["extra_dtype"])
        self.side = arrays["side"].astype(int).tolist()
        self.extras = {k: [(_none(v) if self.extra_dtype[k] == "object" else v) for v in arrays[f"x:{k}"].tolist()]
                       for k in self.extra_dtype}
        self.feats = {k: arrays[f"s:{k}"].astype(float).tolist() for k in self.sim_keys}


def _none(v):
    return None if (v is None or (isinstance(v, float) and np.isnan(v))) else v


def _probe_frame(n: int = 40) -> pd.DataFrame:
    t = pd.date_range("2020-01-01", periods=n, freq="4h", tz="UTC")
    c = 100 + np.cumsum(np.sin(np.arange(n)))
    df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1.0, "quote_volume": 100.0,
                       "bar_start_us": (t.asi8 // 1000), "bar_end_us": (t.asi8 // 1000) + 4 * 3600 * 10 ** 6,
                       "bar_seq": np.arange(n), "complete": 1})
    return df
