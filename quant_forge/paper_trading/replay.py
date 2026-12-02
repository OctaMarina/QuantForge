"""Historical replay: market history from the local caches, a chronological event feed, and a driver.

:func:`historical_events` turns bar frames into the sequence a live adapter produces.  For every timestamp ``T``
(ascending):

1. the candles closing at ``T`` (one :class:`~.market.Bar` per stream, sorted by venue, instrument, bar);
2. the decision barrier ``T``;
3. the **open ticks** at ``T`` - the first price of the candles of trigger instruments that start at ``T`` (a stop or
   target already crossed at an open is an exit at that open, as in the strategies' own gap rule);
4. the observations that can fill orders decided at ``T``: with ``quotes="candle_open"`` the open of each execution
   candle starting at ``T``, tagged with its bar series (``candle_open:4H`` / ``candle_open:1Dutc``: the research's
   next-open fill, each sleeve at the open of its own series); with ``quotes="synthetic_book"`` one book per
   execution instrument built from that open and the configured hour-matched cost (``ask = open (1 + c)``,
   ``bid = open (1 - c)``, unlimited depth) - a declared replay assumption for re-running history under the paper
   policies, since no historical books exist;
5. ``("settle", T)``: entries of the barrier are sized (if not already) and filled.

Nothing in the feed at ``T`` uses data after ``T`` except the opens at ``T`` themselves, which are the next-open
convention of the research (explicit, named, and absent from the live path).
"""

from __future__ import annotations

from typing import Iterator, Mapping

import numpy as np
import pandas as pd

from .. import data as qd
from .config import EngineConfig, utc
from .execution import CostModel
from .market import Bar, Quote, Tick
from .signals import PROFILES

__all__ = ["load_market_history", "historical_events", "run_events", "replay_streams", "stream_specs"]


def stream_specs(config: EngineConfig) -> dict:
    """``{(venue, instrument, bar): (asset, quote)}`` for every stream of ``config``."""
    out = {}
    for s in config.sleeves:
        for a in config.all_assets:
            out[s.signal_stream(a)] = (a, s.signal_quote)
        for a in config.assets:
            out[s.exec_stream(a)] = (a, s.exec_quote)
    for a in config.assets:
        out[config.valuation.stream(a)] = (a, config.valuation.quote)
    for a in config.data.panels.get("okx_usdt", ()):
        for b in sorted({s.signal_bar_code for s in config.sleeves if s.feature_set == "okx_elapsed_v1"}):
            out[("okx", f"{a}-USDT", b)] = (a, "USDT")
    for a in config.data.panels.get("binance_usdt", ()):
        for b in sorted({s.signal_bar_code for s in config.sleeves if s.feature_set == "binance_panel_v1"}):
            out[("binance", f"{a}USDT", b)] = (a, "USDT")
    return out


def replay_streams(config: EngineConfig, include_panel: bool = False) -> list:
    return [k for k, roles in config.streams().items() if include_panel or roles != ("feature_panel",)]


def load_market_history(config: EngineConfig, *, end=None, include_panel: bool = False, update: bool = False) -> dict:
    """``{(venue, instrument, bar): bar frame}`` for every stream of ``config`` from the local candle caches
    (``quant_forge.data.load_okx_bars`` / ``load_binance_bars`` with the configured warm-up drop and empty-bar
    convention).  ``update=True`` downloads what the caches miss up to ``end`` (public endpoints, no credentials)."""
    end = utc(end if end is not None else (config.data_end or pd.Timestamp.now(tz="UTC").floor("h")))
    specs = stream_specs(config)
    d = config.data
    out = {}
    for key in replay_streams(config, include_panel):
        venue, inst, bar = key
        asset, quote = specs[key]
        if venue == "okx":
            b = dict(qd.load_okx_bars([asset], end=end, quote=quote, bar=bar, warmup_days=d.warmup_days,
                                      update=update, empty_bars=d.empty_bars))
        else:
            b = dict(qd.load_binance_bars([asset], end=end, interval=bar, quote=quote, warmup_days=d.warmup_days,
                                          update=update))
        if asset in b and len(b[asset]):
            out[key] = b[asset]
    return out


def historical_events(history: Mapping, config: EngineConfig, *, start, end=None, include_panel: bool = False,
                      quotes: str | None = None, ticks: bool = True) -> Iterator[tuple]:
    """Chronological input events for bars ending in ``[start, end]`` (see the module docstring).

    quotes  ``"candle_open"`` or ``"synthetic_book"``; default: by ``config.execution.fill_source``.
    """
    quotes = quotes or ("candle_open" if config.execution.fill_source == "candle_open" else "synthetic_book")
    if quotes not in ("candle_open", "synthetic_book"):
        raise ValueError("quotes must be 'candle_open' or 'synthetic_book'")
    start = utc(start)
    end = utc(end) if end is not None else None
    s_us = int(start.value // 1000)
    e_us = int(end.value // 1000) if end is not None else np.iinfo(np.int64).max
    keys = [k for k in replay_streams(config, include_panel) if k in history]
    exec_keys = sorted({s.exec_stream(a) for s in config.sleeves for a in config.assets} & set(keys))
    tick_keys = sorted({s.runner_stream(a) for s in config.sleeves for a in config.all_assets
                        if PROFILES[_strategy_name(s)].brackets is not None} & set(keys)) if ticks else []
    asset_of = {s.exec_stream(a): a for s in config.sleeves for a in config.assets}
    cost = CostModel(config.cost)
    bars_at: dict[int, list] = {}
    opens_at: dict[int, dict] = {}
    ticks_at: dict[int, list] = {}
    for k in keys:
        f = history[k]
        st = f["bar_start_us"].to_numpy(np.int64)
        en = f["bar_end_us"].to_numpy(np.int64)
        o, h, l, c = (f[x].to_numpy(float) for x in ("open", "high", "low", "close"))
        v, qv = f["volume"].to_numpy(float), f["quote_volume"].to_numpy(float)
        nt = f["n_trades"].to_numpy(float) if "n_trades" in f else np.full(len(f), np.nan)
        tb = f["taker_buy_base"].to_numpy(float) if "taker_buy_base" in f else np.full(len(f), np.nan)
        for i in np.flatnonzero((en >= s_us) & (en <= e_us)):
            bars_at.setdefault(int(en[i]), []).append(
                Bar(k[1], k[2], pd.Timestamp(int(st[i]), unit="us", tz="UTC"), o[i], h[i], l[i], c[i], v[i], qv[i],
                    venue=k[0], n_trades=nt[i], taker_buy_base=tb[i]))
        opening = np.flatnonzero((st >= s_us) & (st < e_us))
        if k in exec_keys:
            for i in opening:
                opens_at.setdefault(int(st[i]), {})[k] = float(o[i])
        if k in tick_keys:
            for i in opening:
                ticks_at.setdefault(int(st[i]), []).append(
                    Tick(k[1], pd.Timestamp(int(st[i]), unit="us", tz="UTC"), float(o[i]), kind="open", venue=k[0]))
    for t_us in sorted(set(bars_at) | set(opens_at)):
        T = pd.Timestamp(t_us, unit="us", tz="UTC")
        for b in sorted(bars_at.get(t_us, []), key=lambda b: (b.venue, b.instrument, b.bar)):
            yield ("bar", b)
        if t_us in bars_at:
            yield ("barrier", T)
        for tk in sorted(ticks_at.get(t_us, []), key=lambda x: (x.venue, x.instrument)):
            yield ("tick", tk)
        op = opens_at.get(t_us, {})
        if quotes == "candle_open":
            for k in sorted(op):
                yield ("quote", Quote(k[1], T, op[k], source=f"candle_open:{k[2]}", venue=k[0]))
        else:
            seen = {}
            for k in sorted(op, key=lambda k: (k[0], k[1], pd.Timedelta(_bar_td(k)))):   # shortest bar first
                seen.setdefault((k[0], k[1]), k)
            for (venue, inst), k in sorted(seen.items()):
                px = op[k]
                c_ = cost.table_bps(asset_of[k], T) / 1e4 if config.cost.instrument_bps else 0.0
                c_ = min(c_, config.cost.cap_bps / 1e4)
                bid, ask = px * (1 - c_), px * (1 + c_)
                yield ("quote", Quote(inst, T, px, source="book", bid=bid, ask=ask, bids=[(bid, float("inf"))],
                                      asks=[(ask, float("inf"))], venue=venue))
        if t_us in bars_at:
            yield ("settle", T)


def _bar_td(k):
    from .config import bar_timedelta

    return bar_timedelta(k[0], k[2])


def _strategy_name(sleeve) -> str:
    import quant_forge.strategies as qs

    return qs.get_strategy(sleeve.strategy).name


def run_events(engine, events, *, stop=None, on_event=None) -> dict:
    """Feed ``events`` to ``engine``; ``stop(i, event, engine) -> True`` stops after event ``i``.

    Returns ``{"processed": n, "stopped_at": index or None, "last_event": event}``.
    """
    n, last = 0, None
    for i, ev in enumerate(events):
        engine.process(ev)
        n, last = i + 1, ev
        if on_event is not None:
            on_event(i, ev, engine)
        if stop is not None and stop(i, ev, engine):
            return {"processed": n, "stopped_at": i, "last_event": ev}
    return {"processed": n, "stopped_at": None, "last_event": last}
