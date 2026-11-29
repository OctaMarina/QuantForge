"""Cross-venue execution and signal comparison: signals decided on one venue's bars, orders filled on another's.

    raw = qs.run_strategy(binance_bars, S.DONCHIAN_BREAKOUT_CONTINUATION, fee_bps=0, slippage_ticks=0)
    exec_trades = rebase_trades(raw.trades, okx_bars)              # Binance signals, OKX fills
    led = build_ledger(exec_trades, okx_bars, "directional", window=w, costs=c)

Conventions of :func:`rebase_trades`:

* The signal venue controls every decision: the entry signal, the signal-driven exit (here: channel / RSI exits and
  the max-hold count, which are counted on the signal venue's bars) and nothing else.  Both QuantForge strategies are
  close-based with no resting protective order; if one existed it would have to live on the execution venue, where
  the position is, and be triggered by that venue's prices.
* A decision taken at the close of a signal bar (its ``decision_time``) becomes a market order on the execution venue.
  It fills at the open of the first *valid* execution bar that starts at or after the decision time (the analogue of
  the strategies' own ``next_open`` rule); ``fill_prices`` can replace that open by a later price (fill-delay
  sensitivity).  A missing execution bar delays the fill to the next valid bar (``entry_delay`` / ``exit_delay``).
* Trades decided before the first execution bar, or whose entry could not fill before the exit decision, are dropped
  and reported (``rebase_report``).  A position censored on the signal venue (data break there) is censored on the
  execution venue at the last execution close at or before the signal venue's last mark.
* Mark-to-market uses the execution venue's closes (:func:`~.ledger.build_ledger` on the execution bars).

:func:`match_signals` classifies the entry signals of two venues on one asset as *same bar*, *delayed* (the other
venue signals within ``tolerance`` bars, one-to-one nearest matching) or *exclusive*; a signal at a time the other
venue had no valid bar is reported separately (*other venue without data*).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import quant_forge.strategies as qs

__all__ = ["rebase_trades", "match_signals", "signal_match_summary", "REBASE_COLUMNS", "cross_venue_run",
           "CrossVenueRun", "PRICE_FEATURES"]

#: Price-denominated features (levels or distances) that each strategy's ``simulate`` reads.  In a cross-venue run they
#: are computed on the signal instrument and translated into the execution instrument's price space with the ratio of
#: the two closes on the decision bar.  Everything else ``simulate`` uses is either a signal array (decided on the
#: signal instrument) or the execution bars themselves (fills, stop/target triggers, marks).  The list is checked by a
#: scale-invariance test (tests/strategy_testing/test_venue.py): an execution venue quoting the same path times a
#: constant must give the same trades at scaled prices.
PRICE_FEATURES: dict[str, tuple[str, ...]] = {
    "rsi_cross_above": (),
    "donchian_breakout_continuation": (),
    "tis_btc_momentum_confluence": ("atr_value",),
    "supertrend_regime_confluence": ("st_band", "atr_value", "sl_distance", "tp_distance"),
    "connors_3day_high_low": (),
    "nr7_inside_day_long": (),
    "vwap_mean_reversion_2candle": ("lower_stop", "upper_stop", "vwap"),
    "liquidity_sweep_vwap_reversal": ("atr_value",),
    "obv_oscillator": (),
    "candle_breakout": ("range_high", "range_low"),
}


@dataclass
class CrossVenueRun:
    """Result of :func:`cross_venue_run`: trades on the execution bars plus what was decided on the signal bars."""

    strategy: str
    trades: pd.DataFrame                     # StrategyResult.trades layout, indices into the execution bars
    signal_events: pd.DataFrame              # rule-level candidates on the signal bars (decision_time, side)
    counters: dict = field(default_factory=dict)
    aligned_share: float = np.nan            # execution bars with a valid signal bar at the same start


def _default(arr: np.ndarray):
    if arr.dtype == bool:
        return False
    if arr.dtype.kind in "iu":
        return 0
    if arr.dtype.kind == "f":
        return np.nan
    return None


def cross_venue_run(strategy, signal_bars: pd.DataFrame, exec_bars: pd.DataFrame, config=None,
                    **overrides) -> CrossVenueRun:
    """Run a registered strategy with its decisions on ``signal_bars`` and its orders on ``exec_bars``.

    * ``compute_features`` and ``generate_signals`` run on the signal bars (indicators, entry candidates and
      signal-driven exits are the signal instrument's);
    * features and signals are aligned onto the execution bars by bar start (same UTC grid required); an execution
      bar without a valid signal bar carries no signal and NaN features;
    * price-level features (:data:`PRICE_FEATURES`) are multiplied by ``exec close / signal close`` of that bar, so a
      stop or target keeps its distance relative to the signal venue's price;
    * the strategy's own ``simulate`` then runs on the execution bars: market orders fill at the execution venue's
      next open (or close, for on-close strategies), resting stops/targets trigger on its high/low with the
      simulator's documented intrabar convention, and position state (open / flat, brackets) is the execution
      venue's.
    """
    from quant_forge.strategies.bars import prepare_bars
    from quant_forge.strategies.base import SignalSet
    from quant_forge.strategies.results import build_trades_frame, event_id

    st = qs.get_strategy(strategy)
    cfg = st.make_config(config, **overrides)
    if st.name not in PRICE_FEATURES:
        raise ValueError(f"no PRICE_FEATURES entry for {st.name}: list the price levels its simulate() reads")
    vol = st.volume_column(cfg)
    sb = prepare_bars(signal_bars, volume_column=vol)
    eb = prepare_bars(exec_bars, volume_column=vol)
    feats = st.compute_features(sb, cfg) if sb.n else {}
    sig = st.generate_signals(sb, feats, cfg) if sb.n else SignalSet(np.zeros(0, np.int8))
    cand = np.flatnonzero(sig.entry_side != 0)
    events = pd.DataFrame({"decision_time": pd.to_datetime(sb.ready_us[cand].astype(np.int64), unit="us", utc=True),
                           "side": sig.entry_side[cand].astype(int)})
    pos = np.searchsorted(sb.start_us, eb.start_us)
    pos_c = np.minimum(pos, max(sb.n - 1, 0))
    m = np.where((pos < sb.n) & (sb.start_us[pos_c] == eb.start_us), pos_c, -1) if sb.n else np.full(eb.n, -1)
    ok = (m >= 0)
    ok[ok] &= sb.valid[m[ok]]
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(ok, eb.c / np.where(ok, sb.c[np.maximum(m, 0)], 1.0), np.nan)
    price = set(PRICE_FEATURES[st.name])
    feats_e = {}
    for k, v in feats.items():
        v = np.asarray(v)
        arr = np.full(eb.n, _default(v), dtype=v.dtype if v.dtype.kind != "f" else float)
        arr[ok] = v[m[ok]]
        if k in price:
            arr = arr.astype(float) * ratio
        feats_e[k] = arr
    side = np.zeros(eb.n, np.int8)
    side[ok] = sig.entry_side[m[ok]]
    extras = {}
    for k, v in sig.extras.items():
        v = np.asarray(v)
        arr = np.full(eb.n, _default(v), dtype=v.dtype if v.dtype.kind != "f" else float)
        arr[ok] = v[m[ok]]
        extras[k] = arr
    ledger = st.simulate(eb, feats_e, SignalSet(side, extras), cfg)
    idx = np.flatnonzero(side != 0)
    ids = {int(i): event_id(st.name, eb.start_us[i], s) for i, s in zip(idx, side[idx])}
    trades = build_trades_frame(ledger.trades, eb, st.name, getattr(cfg, "execution", ""), ids, st.trade_extra_roles)
    return CrossVenueRun(st.name, trades, events, dict(ledger.counters), float(ok.mean()) if eb.n else np.nan)

REBASE_COLUMNS = ["trade_id", "side", "trade_status", "decision_time", "entry_time", "exit_decision_time", "exit_time",
                  "entry_bar_index", "exit_bar_index", "entry_price", "exit_price", "exit_reason", "last_mark_time",
                  "last_mark_price", "position_qty", "pnl_usd", "signal_entry_time", "signal_entry_price",
                  "signal_exit_time", "signal_exit_price", "entry_delay", "exit_delay"]


def _valid_mask(bars: pd.DataFrame) -> np.ndarray:
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ok = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & (o > 0) & (l > 0)
    if "complete" in bars:
        ok &= bars["complete"].fillna(0).astype(bool).to_numpy()
    return ok


def rebase_trades(trades: pd.DataFrame, exec_bars: pd.DataFrame, *, fill_prices: pd.Series | None = None,
                  max_fill_delay: pd.Timedelta | None = None) -> pd.DataFrame:
    """Re-express a raw strategy run's ``trades`` (decided on the signal venue) as fills on ``exec_bars``.

    trades          ``StrategyResult.trades`` of a run made with ``fee_bps=0, slippage_ticks=0`` on the signal bars.
    exec_bars       execution venue bar frame (:func:`quant_forge.data.load_bars` / ``load_okx_bars`` format),
                    sorted by ``bar_start_us``.  The returned indices point into this frame.
    fill_prices     optional Series indexed by execution-bar start time (UTC) giving the fill price to use instead
                    of that bar's open (NaN -> the open is used).
    max_fill_delay  a fill later than ``decision time + max_fill_delay`` is not accepted (the entry is dropped; an
                    exit waits for the next acceptable bar).  Default: no limit.

    The result has the columns of :data:`REBASE_COLUMNS` and is accepted by :func:`~.ledger.build_ledger`; its
    ``attrs["rebase_report"]`` counts dropped trades by reason.
    """
    report = {"input_trades": int(len(trades)) if trades is not None else 0, "before_exec_history": 0,
              "entry_not_filled_before_exit": 0, "entry_delay_too_long": 0, "kept": 0, "entry_delayed": 0,
              "exit_delayed": 0}
    if trades is None or not len(trades) or not len(exec_bars):
        out = pd.DataFrame(columns=REBASE_COLUMNS)
        out.attrs["rebase_report"] = report
        return out
    # nanosecond resolution everywhere: pandas >= 3 keeps microsecond indexes, whose asi8 is not comparable to .value
    start = pd.to_datetime(exec_bars["bar_start_us"].to_numpy(np.int64), unit="us", utc=True).as_unit("ns")
    end = pd.to_datetime(exec_bars["bar_end_us"].to_numpy(np.int64), unit="us", utc=True).as_unit("ns")
    opens = exec_bars["open"].to_numpy(float)
    closes = exec_bars["close"].to_numpy(float)
    valid = _valid_mask(exec_bars)
    vidx = np.flatnonzero(valid)
    vstart = start[valid]
    vend = end[valid]
    override = None
    if fill_prices is not None and len(fill_prices):
        fp = fill_prices.copy()
        fi = pd.DatetimeIndex(fp.index)
        fp.index = (fi.tz_convert("UTC") if fi.tz is not None else fi.tz_localize("UTC")).as_unit("ns")
        override = fp[~fp.index.duplicated(keep="first")].reindex(start).to_numpy(float)

    def fill(t: pd.Timestamp):
        """(index, price, time) of the first valid exec bar starting at/after t, or None."""
        k = int(np.searchsorted(vstart.asi8, t.value, side="left"))
        if k >= len(vidx):
            return None
        i = int(vidx[k])
        if max_fill_delay is not None and start[i] - t > max_fill_delay:
            return None
        px = opens[i]
        if override is not None and np.isfinite(override[i]):
            px = override[i]
        return i, float(px), start[i]

    first_exec = vstart[0] if len(vstart) else None
    rows = []
    for t in trades.sort_values("entry_time", kind="stable").itertuples(index=False):
        dec = pd.Timestamp(t.decision_time)
        if first_exec is None or dec < first_exec:
            report["before_exec_history"] += 1
            continue
        status = t.trade_status
        xdec = pd.Timestamp(t.exit_decision_time) if status == "closed" else None
        ent = fill(dec)
        if ent is None:
            report["entry_delay_too_long" if max_fill_delay is not None else "before_exec_history"] += 1
            continue
        if xdec is not None and ent[2] > xdec:
            report["entry_not_filled_before_exit"] += 1
            continue
        row = {"trade_id": int(t.trade_id), "side": int(t.side), "trade_status": status, "decision_time": dec,
               "entry_time": ent[2], "exit_decision_time": xdec if xdec is not None else pd.NaT,
               "exit_time": pd.NaT, "entry_bar_index": ent[0], "exit_bar_index": pd.NA, "entry_price": ent[1],
               "exit_price": np.nan, "exit_reason": getattr(t, "exit_reason", None), "last_mark_time": pd.NaT,
               "last_mark_price": np.nan, "position_qty": 1.0, "pnl_usd": np.nan,
               "signal_entry_time": pd.Timestamp(t.entry_time), "signal_entry_price": float(t.entry_price),
               "signal_exit_time": pd.Timestamp(t.exit_time) if status == "closed" else pd.NaT,
               "signal_exit_price": float(t.exit_price) if status == "closed" else np.nan,
               "entry_delay": ent[2] - dec, "exit_delay": pd.NaT}
        if status == "closed":
            ex = fill(xdec)
            if ex is None and max_fill_delay is not None:          # exits wait for the next acceptable bar
                k = int(np.searchsorted(vstart.asi8, xdec.value, side="left"))
                ex = (int(vidx[k]), float(opens[vidx[k]]), start[vidx[k]]) if k < len(vidx) else None
            if ex is None:                                          # execution data ended first: open at the end
                row["trade_status"] = "open_at_end"
                row["exit_decision_time"] = pd.NaT
            else:
                row.update(exit_bar_index=ex[0], exit_price=ex[1], exit_time=ex[2], exit_delay=ex[2] - xdec)
                report["exit_delayed"] += int(ex[2] > xdec)
        elif status == "censored_data_break":
            mark_t = pd.Timestamp(t.last_mark_time) if pd.notna(t.last_mark_time) else dec
            k = int(np.searchsorted(vend.asi8, mark_t.value, side="right")) - 1
            if k < 0 or vidx[k] < ent[0]:
                k = int(np.searchsorted(vidx, ent[0]))
            i = int(vidx[k])
            row.update(last_mark_time=end[i], last_mark_price=float(closes[i]))
        report["entry_delayed"] += int(ent[2] > dec)
        rows.append(row)
    out = pd.DataFrame(rows, columns=REBASE_COLUMNS)
    if len(out):
        out["exit_bar_index"] = out["exit_bar_index"].astype("Int64")
        out["entry_bar_index"] = out["entry_bar_index"].astype("int64")
        for c in ("decision_time", "entry_time", "exit_decision_time", "exit_time", "last_mark_time",
                  "signal_entry_time", "signal_exit_time"):
            out[c] = pd.to_datetime(out[c], utc=True)
    report["kept"] = int(len(out))
    out.attrs["rebase_report"] = report
    return out


def match_signals(times_a, times_b, *, bar: pd.Timedelta, tolerance: int, valid_a=None, valid_b=None,
                  labels: tuple[str, str] = ("a", "b")) -> pd.DataFrame:
    """One row per entry signal of either venue, classified against the other venue.

    times_a, times_b  decision times (bar ends, UTC) of the entry signals of venue a and venue b on one asset.
    bar               bar length; lags are counted in bars.
    tolerance         maximum |lag| in bars for a *delayed* match.
    valid_a, valid_b  optional decision times of the valid bars of each venue: a signal at a time where the other
                      venue had no valid bar is classified ``other venue without data`` instead of exclusive.

    Matching: exact same-bar pairs first, then one-to-one nearest pairs within the tolerance (closest lag first, the
    earlier signal winning ties).  ``lag_bars`` = (time on b - time on a) / bar, so a positive lag means venue a
    signalled first.
    """
    la, lb = labels
    ta = pd.DatetimeIndex(pd.to_datetime(times_a, utc=True)).as_unit("ns").sort_values()
    tb = pd.DatetimeIndex(pd.to_datetime(times_b, utc=True)).as_unit("ns").sort_values()
    bar_ns = pd.Timedelta(bar).value
    a = ta.asi8
    b = tb.asi8
    used_a = np.zeros(len(a), bool)
    used_b = np.zeros(len(b), bool)
    pairs = []
    common, ia, ib = np.intersect1d(a, b, return_indices=True)
    used_a[ia] = used_b[ib] = True
    pairs += [(i, j, 0) for i, j in zip(ia, ib)]
    cand = []
    for i in np.flatnonzero(~used_a):
        lo = np.searchsorted(b, a[i] - tolerance * bar_ns, side="left")
        hi = np.searchsorted(b, a[i] + tolerance * bar_ns, side="right")
        for j in range(lo, hi):
            if not used_b[j]:
                cand.append((abs(b[j] - a[i]), min(a[i], b[j]), i, j))
    for _, _, i, j in sorted(cand):
        if not used_a[i] and not used_b[j]:
            used_a[i] = used_b[j] = True
            pairs.append((i, j, int(round((b[j] - a[i]) / bar_ns))))
    rows = []
    for i, j, lag in pairs:
        cat = "same bar" if lag == 0 else (f"{la} first" if lag > 0 else f"{lb} first")
        rows.append({f"time_{la}": ta[i], f"time_{lb}": tb[j], "lag_bars": lag,
                     "category": "same bar" if lag == 0 else "delayed", "leader": cat if lag else ""})
    va = set(pd.DatetimeIndex(pd.to_datetime(valid_a, utc=True)).as_unit("ns").asi8) if valid_a is not None else None
    vb = set(pd.DatetimeIndex(pd.to_datetime(valid_b, utc=True)).as_unit("ns").asi8) if valid_b is not None else None
    for i in np.flatnonzero(~used_a):
        miss = vb is not None and a[i] not in vb
        rows.append({f"time_{la}": ta[i], f"time_{lb}": pd.NaT, "lag_bars": np.nan,
                     "category": f"{lb} without data" if miss else f"{la} only", "leader": ""})
    for j in np.flatnonzero(~used_b):
        miss = va is not None and b[j] not in va
        rows.append({f"time_{la}": pd.NaT, f"time_{lb}": tb[j], "lag_bars": np.nan,
                     "category": f"{la} without data" if miss else f"{lb} only", "leader": ""})
    out = pd.DataFrame(rows, columns=[f"time_{la}", f"time_{lb}", "lag_bars", "category", "leader"])
    for c in (f"time_{la}", f"time_{lb}"):
        out[c] = pd.to_datetime(out[c], utc=True)
    out["time"] = out[f"time_{la}"].fillna(out[f"time_{lb}"])
    return out.sort_values("time", kind="stable").reset_index(drop=True)


def signal_match_summary(matches: pd.DataFrame, labels: tuple[str, str] = ("a", "b")) -> dict:
    """Counts and shares of the categories of :func:`match_signals` (shares of all distinct signal events)."""
    la, lb = labels
    n = len(matches)
    cats = matches["category"].value_counts() if n else pd.Series(dtype=int)
    lead = matches.loc[matches["category"] == "delayed", "leader"].value_counts() if n else pd.Series(dtype=int)
    out = {"events": n, "same bar": int(cats.get("same bar", 0)), "delayed": int(cats.get("delayed", 0)),
           f"{la} first": int(lead.get(f"{la} first", 0)), f"{lb} first": int(lead.get(f"{lb} first", 0)),
           f"{la} only": int(cats.get(f"{la} only", 0)), f"{lb} only": int(cats.get(f"{lb} only", 0)),
           f"{la} without data": int(cats.get(f"{la} without data", 0)),
           f"{lb} without data": int(cats.get(f"{lb} without data", 0))}
    for k in ("same bar", "delayed", f"{la} only", f"{lb} only"):
        out[f"share {k}"] = out[k] / n if n else np.nan
    return out
