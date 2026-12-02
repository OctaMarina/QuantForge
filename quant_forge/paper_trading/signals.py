"""Point-in-time strategy signals and the per-(sleeve, asset) strategy state machine.

Signals.  The canonical decision function is :func:`signal_row`: the registered strategy's own ``compute_features`` and
``generate_signals`` run on the signal-instrument history **that ends with the bar just closed**, and the last row is
kept (entry side, signal-driven exit conditions, the strategy's features).  Nothing after that bar exists in the input,
so a row cannot see the future.  :class:`LiveSignalSource` evaluates it on the engine's buffer at every bar close;
:class:`ReplaySignalSource` serves rows produced by the very same function on each truncated history of a historical
data set (computed in parallel ahead of a replay by :func:`precompute_signal_rows`) and checks that the engine's buffer
has exactly the length the row was computed from; :class:`BatchSignalSource` serves the rows of **one** evaluation on
the full history (the strategies' indicators are causal recursions, so the two agree - checked on samples and by the
mutation tests - and it is what large panels and long replays use).

State machine.  :class:`StrategyRunner` keeps, for the bars of its *runner stream* (the execution instrument's bars
for the ``exec_bars`` contract, the signal instrument's for ``signal_bars``), the aligned signal rows (the alignment,
price-feature scaling and defaults of :func:`quant_forge.strategy_testing.cross_venue_run`) and, at each bar close,
runs the strategy's own ``simulate`` from an *anchor* whose state is known:

* strategies whose flat state is empty (RSI, Donchian, TIS): the anchor is the bar at which the strategy was last flat
  with nothing pending, or the signal bar of the position it holds;
* strategies that remember their last entry while flat (SuperTrend's cooldown): the anchor is the signal bar of the
  **previous** entry - ``simulate`` counts its cooldown from bar 0 of its input - with the entry signals between that
  bar and the current position's signal bar blanked, so nothing already settled is traded again.

The run's end state is the decision: an entry order pending at the last bar is an entry decision, an exit order pending
there an exit decision (both for a reversal), and a position that a resting stop / target closed inside the last bar
is an exit that already happened (its trigger time, level and reason are passed on).  The strategy's position never
depends on what a portfolio accepted, filled or could afford: a rejected entry leaves the strategy's own trade - and
therefore every later opportunity - unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np
import pandas as pd

import quant_forge.strategies as qs
from quant_forge.strategies.bars import prepare_bars
from quant_forge.strategies.base import SignalSet
from quant_forge.strategies.execution import (CENSORED_DATA_BREAK, CLOSED, OPEN_AT_END, ORDER_UNFILLED_END_OF_DATA)
from quant_forge.strategies.results import event_id as make_event_id
from quant_forge.strategy_testing.venue import PRICE_FEATURES

from .config import EngineConfig, SleeveConfig
from .market import BarBuffer, _Grow

__all__ = ["SignalRow", "strategy_for", "signal_arrays", "signal_row", "LiveSignalSource", "ReplaySignalSource",
           "BatchSignalSource", "MixedSignalSource", "precompute_signal_rows", "Decision", "StrategyRunner",
           "RunnerProfile", "PROFILES"]

SIGNAL_CODE_VERSION = "pt-signals-v2"


# ====================================================================================================== profiles
def _supertrend_brackets(feats: Mapping, close: float, i: int, side: int) -> tuple[float, float]:
    """Stop and target of an entry signalled at bar ``i`` (``SupertrendRegimeConfluence.simulate``: both anchored
    to the signal close)."""
    sl, tp = float(feats["sl_distance"][i]), float(feats["tp_distance"][i])
    return close - side * sl, (close + side * tp) if np.isfinite(tp) else np.nan


@dataclass(frozen=True)
class RunnerProfile:
    """What the runner must know about a strategy's ``simulate`` beyond the common interface.

    cooldown   ``simulate`` remembers the last entry's signal bar while flat (anchor = that bar);
    brackets   ``(aligned features, signal close, index, side) -> (stop, target)`` of a resting stop / target, or
               ``None`` for strategies whose exits are all decided at bar closes.
    """

    cooldown: bool = False
    brackets: Callable | None = None


#: strategies the paper engine supports (their flat state is empty, or exactly the last entry bar)
PROFILES: dict[str, RunnerProfile] = {
    "donchian_breakout_continuation": RunnerProfile(),
    "rsi_cross_above": RunnerProfile(),
    "tis_btc_momentum_confluence": RunnerProfile(),
    "supertrend_regime_confluence": RunnerProfile(cooldown=True, brackets=_supertrend_brackets),
}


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
    names = list(dict.fromkeys(list(st.spec.feature_names) + list(feats.keys())))
    return {"start_us": sb.start_us, "end_us": sb.end_us, "valid": sb.valid, "close": sb.c,
            "entry_side": np.asarray(sig.entry_side), "extras": dict(sig.extras),
            "features": {k: np.asarray(allf[k]) for k in names if k in allf},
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

    def row(self, sleeve: str, asset: str, buffer) -> SignalRow:
        st, cfg = self.strategies[sleeve]
        return signal_row(st, cfg, buffer.frame())

    def warmup_arrays(self, sleeve: str, asset: str, frame: pd.DataFrame) -> dict:
        st, cfg = self.strategies[sleeve]
        return signal_arrays(st, cfg, frame)


def _rows_worker(sleeve: SleeveConfig, frame: pd.DataFrame, k0: int, k1: int) -> list[dict]:
    st, cfg = strategy_for(sleeve)
    return [signal_row(st, cfg, frame.iloc[:k + 1]).to_record() for k in range(k0, k1)]


def precompute_signal_rows(config: EngineConfig, signal_frames: Mapping, from_time, *, n_jobs: int = 8,
                           chunk: int = 400, cache_dir=None) -> dict:
    """Rows of :func:`signal_row` for every signal bar ending at or after ``from_time`` (each on its own truncated
    history), for every ``(sleeve, asset)`` in ``signal_frames``: ``{(sleeve, asset): DataFrame of records}``.

    The result is what :class:`LiveSignalSource` would have computed bar by bar; it is cached on disk under a key of
    the data (venue, instrument, bar and content), the strategy configuration and the code version.
    """
    from joblib import Parallel, delayed

    from ..utils import DiskCache, frame_fingerprint

    from_us = int(pd.Timestamp(from_time).value // 1000)
    out, todo = {}, []
    cache = None
    if cache_dir is not None:
        cache = DiskCache(cache_dir, key={"version": SIGNAL_CODE_VERSION, "from": from_us})
    for (sk, a), frame in signal_frames.items():
        s = config.sleeve(sk)
        ident = {"strategy": s.strategy, "params": [list(p) for p in s.strategy_params], "stream": list(s.signal_stream(a))}
        from ..utils import stable_hash

        name = (f"{sk}_{a}_{stable_hash(ident)}_"
                f"{frame_fingerprint(frame, columns=['bar_start_us', 'open', 'high', 'low', 'close', 'volume', 'bar_seq', 'complete'])}")
        if cache is not None and name in cache:
            out[(sk, a)] = cache.load(name)
            continue
        k0 = int(np.searchsorted(frame["bar_end_us"].to_numpy(np.int64), from_us, side="left"))
        todo.append(((sk, a), name, frame, k0))
    tasks = [(key, name, lo, min(lo + chunk, len(frame))) for key, name, frame, k0 in todo
             for lo in range(k0, len(frame), chunk)]
    frames = {key: frame for key, _, frame, _ in todo}
    res = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_rows_worker)(config.sleeve(key[0]), frames[key], lo, hi) for key, _, lo, hi in tasks) if tasks else []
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

    def has(self, sleeve: str, asset: str) -> bool:
        return (sleeve, asset) in self.rows

    def row(self, sleeve: str, asset: str, buffer) -> SignalRow:
        r = self.rows[(sleeve, asset)].get(int(buffer.last_start_us))
        if r is None:
            raise KeyError(f"no precomputed signal row for {sleeve} {asset} at bar start {buffer.last_start_us}")
        if int(r["n_history"]) != len(buffer):
            raise AssertionError(f"{sleeve} {asset}: row computed from {r['n_history']} bars, buffer has {len(buffer)}")
        return SignalRow.from_record(r)

    def warmup_arrays(self, sleeve: str, asset: str, frame: pd.DataFrame) -> dict:
        st, cfg = self.strategies[sleeve]
        return signal_arrays(st, cfg, frame)


class BatchSignalSource:
    """Rows of one evaluation per ``(sleeve, asset)`` on its full signal history (``frames[(sleeve, asset)]``).

    A row is only served for the bar the engine's buffer currently ends with, and only if the buffer holds exactly
    the bars the evaluation saw up to it (same count, same start)."""

    mode = "batch"

    def __init__(self, config: EngineConfig, frames: Mapping):
        self.strategies = {s.key: strategy_for(s) for s in config.sleeves}
        self.frames = dict(frames)
        self.arr: dict = {}

    def has(self, sleeve: str, asset: str) -> bool:
        return (sleeve, asset) in self.frames

    def arrays(self, sleeve: str, asset: str) -> dict:
        key = (sleeve, asset)
        if key not in self.arr:
            st, cfg = self.strategies[sleeve]
            self.arr[key] = signal_arrays(st, cfg, self.frames[key])
        return self.arr[key]

    def row(self, sleeve: str, asset: str, buffer) -> SignalRow:
        arr = self.arrays(sleeve, asset)
        i = len(buffer) - 1
        if i >= len(arr["start_us"]) or int(arr["start_us"][i]) != int(buffer.last_start_us):
            raise AssertionError(f"{sleeve} {asset}: the buffer ({len(buffer)} bars, last start "
                                 f"{buffer.last_start_us}) is not a prefix of the batch history")
        return _row_from_arrays(arr, i, i + 1)

    def warmup_arrays(self, sleeve: str, asset: str, frame: pd.DataFrame) -> dict:
        arr = self.arrays(sleeve, asset)
        n = len(frame)
        if n and int(arr["start_us"][n - 1]) != int(frame["bar_start_us"].iloc[-1]):
            raise AssertionError(f"{sleeve} {asset}: warm-up history is not a prefix of the batch history")
        return {"start_us": arr["start_us"][:n], "end_us": arr["end_us"][:n], "valid": arr["valid"][:n],
                "close": arr["close"][:n], "entry_side": arr["entry_side"][:n],
                "extras": {k: v[:n] for k, v in arr["extras"].items()},
                "features": {k: v[:n] for k, v in arr["features"].items()}, "sim_keys": arr["sim_keys"]}


class MixedSignalSource:
    """``primary`` for the ``(sleeve, asset)`` pairs it has, ``fallback`` for the others (e.g. point-in-time rows for
    the traded assets, one batch evaluation for the virtual-only panel)."""

    mode = "mixed"

    def __init__(self, primary, fallback):
        self.primary, self.fallback = primary, fallback

    def _src(self, sleeve, asset):
        return self.primary if self.primary.has(sleeve, asset) else self.fallback

    def row(self, sleeve: str, asset: str, buffer) -> SignalRow:
        return self._src(sleeve, asset).row(sleeve, asset, buffer)

    def warmup_arrays(self, sleeve: str, asset: str, frame: pd.DataFrame) -> dict:
        return self._src(sleeve, asset).warmup_arrays(sleeve, asset, frame)


# ====================================================================================================== state machine
@dataclass
class Decision:
    kind: str                  # "entry", "exit", "censor", "strategy_entry_fill", "strategy_exit_fill", "entry_dropped"
    sleeve: str
    asset: str
    event_id: str              # id of the strategy trade (signal bar start + side), shared by its entry and exit
    side: int
    decision_time: pd.Timestamp
    signal_bar_start: pd.Timestamp
    reason: str = ""
    strategy_view: dict = field(default_factory=dict)
    trigger: dict | None = None        # exits by a resting stop / target: {"kind", "time", "price"}


def _exit_reason(st, cfg, extras: dict, L: int, sig_local: int, side: int, side_at_L: int) -> str:
    if "exit_reason" in extras and extras["exit_reason"][L] is not None:
        return str(extras["exit_reason"][L])
    if st.name == "donchian_breakout_continuation":
        ch = bool(extras["exit_long_channel"][L] if side == 1 else extras["exit_short_channel"][L])
        to = (L - sig_local) >= cfg.hold_bars
        return "DONCHIAN_EXIT_AND_MAX_HOLD" if ch and to else "DONCHIAN_EXIT" if ch else "MAX_HOLD_BARS"
    if st.name == "supertrend_regime_confluence":
        if getattr(cfg, "spot_long_flat", False) and side_at_L < 0:
            return "SHORT_SIGNAL_FLAT"
        return "SUPERTREND_FLIP"
    return "SIGNAL_EXIT"


def _default(dtype):
    if dtype == bool:
        return False
    if np.dtype(dtype).kind in "iu":
        return 0
    if np.dtype(dtype).kind == "f":
        return np.nan
    return None


def _ts(us) -> pd.Timestamp:
    return pd.Timestamp(int(us), unit="us", tz="UTC")


class StrategyRunner:
    """Bars of the runner stream + aligned signal rows of one (sleeve, asset) and the strategy's own position state."""

    def __init__(self, sleeve: SleeveConfig, asset: str, buffer: BarBuffer | None = None):
        self.sleeve, self.asset = sleeve, asset
        self.st, self.cfg = strategy_for(sleeve)
        if self.st.name not in PROFILES:
            raise ValueError(f"strategy {self.st.name} has no runner profile (supported: {sorted(PROFILES)})")
        self.profile = PROFILES[self.st.name]
        self.price_keys = set(PRICE_FEATURES[self.st.name])
        self.exe = buffer if buffer is not None else BarBuffer(sleeve.runner_stream(asset))
        self.n = 0                              # bars of ``exe`` consumed (aligned arrays have this length)
        # dtypes of the strategy's signal extras (bool exit flags, object reasons) and its simulate features
        probe = signal_arrays(self.st, self.cfg, _probe_frame())
        self.sim_keys: tuple = probe["sim_keys"]
        self.extra_dtype: dict[str, str] = {k: str(np.asarray(v).dtype) for k, v in probe["extras"].items()}
        self.side = _Grow(np.int8)
        self.extras: dict = {k: ([] if dt == "object" else _Grow(np.dtype(dt))) for k, dt in self.extra_dtype.items()}
        self.feats: dict[str, _Grow] = {k: _Grow(np.float64) for k in self.sim_keys}   # aligned, price levels scaled
        self.sim_start = 0                      # simulate() runs on bars [sim_start, n)
        self.keep_from = 0                      # entry signals before this bar are blanked (already settled)
        self.emitted: set[str] = set()          # decisions already emitted (dedupe across re-simulations)
        self.views: set[str] = set()            # strategy-side fills already reported
        self.open_event: str | None = None      # the strategy's own position (event id), None = flat
        self.pending_event: str | None = None   # an entry decided and waiting for its fill bar
        self.bracket: dict | None = None        # stop / target of the open position or pending entry

    # ---------------------------------------------------------------- alignment (cross_venue_run semantics)
    def _append_aligned(self, exe_row: dict, srow: SignalRow | None) -> None:
        ok = srow is not None and srow.valid and srow.bar_start_us == exe_row["bar_start_us"]
        ratio = exe_row["close"] / srow.close if ok else np.nan
        self.side.append(int(srow.entry_side) if ok else 0)
        for k, dt in self.extra_dtype.items():
            self.extras[k].append(srow.extras[k] if ok else _default(object if dt == "object" else np.dtype(dt)))
        for k in self.sim_keys:
            v = float(srow.features[k]) if ok else np.nan
            self.feats[k].append(v * ratio if k in self.price_keys else v)

    def advance(self, srow: SignalRow | None) -> dict:
        """Consume the next bar of the runner stream with its signal row; returns the bar row."""
        row = self.exe.row(self.n)
        self._append_aligned(row, srow)
        self.n += 1
        return row

    def load_aligned(self, arr: dict, exe_frame_n: int, sig_index: dict | None = None) -> None:
        """Warm-up: align one batch evaluation (``signal_arrays``) onto the first ``exe_frame_n`` runner bars."""
        n = exe_frame_n
        es, ec = self.exe.col("bar_start_us", 0, n), self.exe.col("close", 0, n)
        ss = np.asarray(arr["start_us"]).astype(np.int64) if len(arr["start_us"]) else np.zeros(0, np.int64)
        pos = np.searchsorted(ss, es)
        pos_c = np.minimum(pos, max(len(ss) - 1, 0))
        ok = (pos < len(ss)) & (ss[pos_c] == es) if len(ss) else np.zeros(n, bool)
        if len(ss):
            ok &= np.asarray(arr["valid"], bool)[pos_c]
        m = pos_c
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(ok, ec / np.where(ok, np.asarray(arr["close"], float)[m] if len(ss) else 1.0, 1.0), np.nan)
        side = np.zeros(n, np.int8)
        if len(ss):
            side[ok] = np.asarray(arr["entry_side"])[m[ok]]
        self.side = _Grow(np.int8, side)
        for k, dt in self.extra_dtype.items():
            v = np.asarray(arr["extras"][k]) if len(ss) else np.zeros(0, dtype=object if dt == "object" else dt)
            if dt == "object":
                out = [None] * n
                for i in np.flatnonzero(ok):
                    out[i] = v[m[i]]
                self.extras[k] = out
            else:
                a = np.full(n, _default(np.dtype(dt)), dtype=np.dtype(dt))
                a[ok] = v[m[ok]]
                self.extras[k] = _Grow(np.dtype(dt), a)
        for k in self.sim_keys:
            a = np.full(n, np.nan)
            if len(ss):
                a[ok] = np.asarray(arr["features"][k], float)[m[ok]]
            if k in self.price_keys:
                a = a * ratio
            self.feats[k] = _Grow(np.float64, a)
        self.n = n

    # ---------------------------------------------------------------- simulation
    def _extra(self, k: str, start: int, stop: int):
        if self.extra_dtype[k] == "object":
            return np.asarray(self.extras[k][start:stop], dtype=object)
        return self.extras[k].view(start, stop).copy()

    def _simulate(self, start: int, keep_from: int):
        n = self.n
        eb = prepare_bars(self.exe.frame(start=start, upto=n, lite=True), volume_column=self.st.volume_column(self.cfg))
        feats = {k: self.feats[k].view(start, n).copy() for k in self.sim_keys}
        extras = {k: self._extra(k, start, n) for k in self.extra_dtype}
        side = self.side.view(start, n).copy()
        if keep_from > start:
            side[:keep_from - start] = 0
        return eb, extras, feats, side, self.st.simulate(eb, feats, SignalSet(side, extras), self.cfg)

    def _eid(self, gi: int, side: int | None = None) -> str:
        """Engine event id: ``<sleeve>|<asset>|<strategy event id>`` (the strategy id = signal-bar start + side)."""
        s = int(self.side.a[gi]) if side is None else side
        return f"{self.sleeve.key}|{self.asset}|" + make_event_id(self.st.name, int(self.exe.cols["bar_start_us"].a[gi]),
                                                                    s or 1)

    def _flat_skip(self) -> bool:
        """Flat, nothing pending, no entry candidate on the new bar: ``simulate`` cannot change state."""
        n = self.n
        if self.open_event is None and self.pending_event is None and self.keep_from == n - 1 and self.side.a[n - 1] == 0:
            self.keep_from = n
            if not self.profile.cooldown:
                self.sim_start = n
            return True
        return False

    def step(self, *, emit: bool = True) -> list[Decision]:
        """Re-simulate from the anchor; return the decisions taken at the last bar (and strategy-side fills)."""
        n = self.n
        if n == 0:
            return []
        if self._flat_skip():
            return []
        a = self.sim_start
        eb, extras, feats, side, led = self._simulate(a, self.keep_from)
        L = n - 1 - a
        out: list[Decision] = []
        sk, asset = self.sleeve.key, self.asset
        t_dec = _ts(eb.ready_us[L])
        entry_pending = led.status.get(L) == ORDER_UNFILLED_END_OF_DATA
        open_tr = [t for t in led.trades if t.status == OPEN_AT_END]
        bar_start = self.exe.cols["bar_start_us"].a
        for t in led.trades:
            gi = a + t.signal_idx
            eid = self._eid(gi, t.side)
            if f"in:{eid}" not in self.views:
                self.views.add(f"in:{eid}")
                out.append(Decision("strategy_entry_fill", sk, asset, eid, t.side, _ts(t.entry_us), _ts(bar_start[gi]),
                                    strategy_view={"entry_price": t.entry_price, "entry_bar": a + t.entry_idx}))
            if t.status == CLOSED and f"out:{eid}" not in self.views:
                self.views.add(f"out:{eid}")
                view = {"exit_price": t.exit_price, "exit_bar": a + t.exit_idx, "gross_return": t.gross_return,
                        "net_return": t.net_return, "entry_price": t.entry_price,
                        "exit_decision_time": _ts(t.exit_decision_us) if t.exit_decision_us is not None else None,
                        "proxy_time": bool(t.extras.get("exit_time_is_bar_end_proxy", False)),
                        "ambiguous": bool(t.extras.get("ambiguous_intrabar", False))}
                if t.exit_signal_idx is not None:
                    self.emitted.add(f"exit:{eid}")          # decided at a bar close (emitted then, or history)
                elif f"exit:{eid}" not in self.emitted:
                    # a resting stop / target closed the position inside this bar (or at its open): no exit order
                    # was pending - the exit is known now, with the level and the time the strategy recorded
                    self.emitted.add(f"exit:{eid}")
                    kind = "intrabar" if view["proxy_time"] else "gap_open"
                    out.append(Decision("exit", sk, asset, eid, t.side, t_dec, _ts(bar_start[gi]),
                                        reason=str(t.exit_reason),
                                        trigger={"kind": kind, "time": _ts(t.exit_us), "price": float(t.exit_price),
                                                 "bar": a + t.exit_idx}))
                out.append(Decision("strategy_exit_fill", sk, asset, eid, t.side, _ts(t.exit_us), _ts(bar_start[gi]),
                                    reason=str(t.exit_reason), strategy_view=view))
            elif t.status == CENSORED_DATA_BREAK and f"out:{eid}" not in self.views:
                self.views.add(f"out:{eid}")
                out.append(Decision("censor", sk, asset, eid, t.side, t_dec, _ts(bar_start[gi]),
                                    reason="DATA_BREAK_CENSORED"))
        if open_tr and led.pending_unfilled_at_end:
            t = open_tr[-1]
            eid = self._eid(a + t.signal_idx, t.side)
            if f"exit:{eid}" not in self.emitted:
                self.emitted.add(f"exit:{eid}")
                reason = "OPPOSITE_SIGNAL" if entry_pending else _exit_reason(
                    self.st, self.cfg, extras, L, t.signal_idx, t.side, int(side[L]))
                out.append(Decision("exit", sk, asset, eid, t.side, t_dec, _ts(bar_start[a + t.signal_idx]),
                                    reason=reason))
        if entry_pending:
            gi = n - 1
            eid = self._eid(gi)
            if f"entry:{eid}" not in self.emitted:
                self.emitted.add(f"entry:{eid}")
                out.append(Decision("entry", sk, asset, eid, int(self.side.a[gi]), t_dec, _ts(bar_start[gi]),
                                    reason="ENTRY_SIGNAL"))
        # a pending entry that never became a trade (the data broke before its fill bar)
        if self.pending_event is not None and not entry_pending:
            filled = any(self._eid(a + t.signal_idx, t.side) == self.pending_event for t in led.trades)
            if not filled:
                out.append(Decision("entry_dropped", sk, asset, self.pending_event, 0, t_dec, t_dec,
                                    reason="ORDER_DISCARDED_DATA_BREAK"))
        # ---- new state ----------------------------------------------------------------------------------------
        executed = sorted(a + t.signal_idx for t in led.trades)
        if open_tr:
            keep = a + open_tr[-1].signal_idx
            self.open_event = self._eid(keep, open_tr[-1].side)
        else:
            keep = n - 1 if entry_pending else n
            self.open_event = None
        self.pending_event = self._eid(n - 1) if entry_pending else None
        if self.profile.cooldown:
            earlier = [g for g in executed if g < keep]
            if earlier:
                self.sim_start = earlier[-1]
        else:
            self.sim_start = keep
        self.keep_from = keep
        exit_pending = bool(open_tr) and bool(led.pending_unfilled_at_end) and not entry_pending
        self.bracket = None if exit_pending else self._bracket(led, a, feats, eb, open_tr, entry_pending, t_dec)
        return out if emit else []

    def _bracket(self, led, a, feats, eb, open_tr, entry_pending, t_dec) -> dict | None:
        """Resting stop / target of the position the strategy holds or is about to open."""
        if self.profile.brackets is None:
            return None
        if entry_pending:          # a reversal's new entry replaces the old position's bracket at the same fill
            i = self.n - 1 - a
            s = int(self.side.a[self.n - 1])
            stop, target = self.profile.brackets(feats, float(eb.c[i]), i, s)
            return {"event_id": self.pending_event, "side": s, "stop": float(stop), "target": float(target),
                    "active_from": t_dec, "pending": True,
                    "closes": self.open_event}       # the position this entry's fill reverses (None when flat)
        if open_tr:
            t = open_tr[-1]
            return {"event_id": self.open_event, "side": int(t.side), "stop": float(t.extras.get("sl_price", np.nan)),
                    "target": float(t.extras.get("tp_price", np.nan)), "active_from": _ts(t.entry_us),
                    "pending": False, "closes": None}
        return None

    def mark_exit_emitted(self, event_id: str) -> None:
        """An exit of ``event_id`` was triggered outside ``step`` (the trigger monitor)."""
        self.emitted.add(f"exit:{event_id}")

    # ---------------------------------------------------------------- warm-up / persistence
    def warm_start(self, arr: dict, n_bars: int) -> list[Decision]:
        """Align the history (the first ``n_bars`` bars of the runner stream) and run the strategy once over it; every
        decision found there is history (never traded), only the end state is kept.  Returns the strategy-side
        fills of the history (the virtual trade ledger is seeded with them)."""
        self.load_aligned(arr, n_bars)
        self.sim_start = self.keep_from = 0
        if not self.n:
            return []
        dec = self.step(emit=True)
        for d in dec:
            if d.kind in ("entry", "exit"):
                self.emitted.add(f"{d.kind}:{d.event_id}")
        return dec

    def state(self) -> dict:
        return {"n": self.n, "sim_start": self.sim_start, "keep_from": self.keep_from,
                "emitted": sorted(self.emitted), "views": sorted(self.views), "open_event": self.open_event,
                "pending_event": self.pending_event, "sim_keys": list(self.sim_keys), "extra_dtype": self.extra_dtype,
                "bracket": ({**self.bracket, "active_from": self.bracket["active_from"].isoformat()}
                            if self.bracket else None)}

    def arrays_frame(self) -> pd.DataFrame:
        n = self.n
        d = {"side": self.side.view(0, n).copy()}
        for k, dt in self.extra_dtype.items():
            d[f"x:{k}"] = list(self.extras[k][:n]) if dt == "object" else self.extras[k].view(0, n).copy()
        d.update({f"s:{k}": v.view(0, n).copy() for k, v in self.feats.items()})
        return pd.DataFrame(d)

    def restore(self, state: dict, arrays: pd.DataFrame) -> None:
        self.n = int(state["n"])
        self.sim_start, self.keep_from = int(state["sim_start"]), int(state["keep_from"])
        self.open_event, self.pending_event = state["open_event"], state.get("pending_event")
        self.emitted, self.views = set(state["emitted"]), set(state["views"])
        self.sim_keys, self.extra_dtype = tuple(state["sim_keys"]), dict(state["extra_dtype"])
        b = state.get("bracket")
        self.bracket = {**b, "active_from": pd.Timestamp(b["active_from"])} if b else None
        self.side = _Grow(np.int8, arrays["side"].to_numpy())
        self.extras = {}
        for k, dt in self.extra_dtype.items():
            if dt == "object":
                self.extras[k] = [_none(v) for v in arrays[f"x:{k}"].tolist()]
            else:
                self.extras[k] = _Grow(np.dtype(dt), arrays[f"x:{k}"].to_numpy())
        self.feats = {k: _Grow(np.float64, arrays[f"s:{k}"].to_numpy(float)) for k in self.sim_keys}


def _none(v):
    return None if (v is None or (isinstance(v, float) and np.isnan(v))) else v


def _probe_frame(n: int = 40) -> pd.DataFrame:
    t = pd.date_range("2020-01-01", periods=n, freq="4h", tz="UTC")
    c = 100 + np.cumsum(np.sin(np.arange(n)))
    df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1.0, "quote_volume": 100.0,
                       "bar_start_us": (t.asi8 // 1000), "bar_end_us": (t.asi8 // 1000) + 4 * 3600 * 10 ** 6,
                       "bar_seq": np.arange(n), "complete": 1})
    return df
