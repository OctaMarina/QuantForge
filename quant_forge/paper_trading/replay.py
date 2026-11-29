"""Historical replay: market history from the OKX caches, a chronological event feed, and a driver.

:func:`historical_events` turns bar frames into the exact sequence a live adapter produces: for every timestamp ``T``
(ascending) the candles closing at ``T`` (one :class:`~.market.Bar` per stream), then the decision barrier ``T``, then
one :class:`~.market.Quote` per execution stream whose next candle opens at ``T`` - its open price, tagged with the bar
series (``candle_open:4H`` / ``candle_open:1Dutc``), the research's next-open fill.
"""

from __future__ import annotations

from typing import Iterator, Mapping

import numpy as np
import pandas as pd

from .. import data as qd
from .config import EngineConfig, utc
from .market import Bar, Quote

__all__ = ["load_market_history", "historical_events", "run_events", "replay_streams"]


def load_market_history(config: EngineConfig, *, end=None, include_panel: bool = False, update: bool = False) -> dict:
    """``{(instrument, bar): bar frame}`` for every stream of ``config`` from the local OKX candle caches
    (``quant_forge.data.load_okx_bars`` with the configured warm-up drop and empty-bar convention)."""
    end = utc(end if end is not None else (config.data_end or pd.Timestamp.now(tz="UTC").floor("h")))
    out = {}
    for (inst, bar), roles in config.streams().items():
        if roles == ("feature_panel",) and not include_panel:
            continue
        asset, quote = inst.split("-")
        b = dict(qd.load_okx_bars([asset], end=end, quote=quote, bar=bar, warmup_days=config.warmup_days,
                                  update=update, empty_bars=config.empty_bars))
        if asset in b:
            out[(inst, bar)] = b[asset]
    return out


def replay_streams(config: EngineConfig, include_panel: bool = False) -> list:
    return [k for k, roles in config.streams().items() if include_panel or roles != ("feature_panel",)]


def historical_events(history: Mapping, config: EngineConfig, *, start, end=None,
                      include_panel: bool = False) -> Iterator[tuple]:
    """Chronological events ``("bar", Bar) | ("barrier", T) | ("quote", Quote)`` for bars ending in ``[start, end]``."""
    start = utc(start)
    end = utc(end) if end is not None else None
    s_us = int(start.value // 1000)
    e_us = int(end.value // 1000) if end is not None else np.iinfo(np.int64).max
    keys = [k for k in replay_streams(config, include_panel) if k in history]
    quote_keys = sorted({(s.exec_instrument(a), s.bar) for s in config.sleeves for a in config.assets} & set(keys))
    bars_at: dict[int, list] = {}
    opens_at: dict[int, list] = {}
    for k in keys:
        f = history[k]
        st = f["bar_start_us"].to_numpy(np.int64)
        en = f["bar_end_us"].to_numpy(np.int64)
        o, h, l, c = (f[x].to_numpy(float) for x in ("open", "high", "low", "close"))
        v, qv = f["volume"].to_numpy(float), f["quote_volume"].to_numpy(float)
        for i in np.flatnonzero((en >= s_us) & (en <= e_us)):
            bars_at.setdefault(int(en[i]), []).append(
                Bar(k[0], k[1], pd.Timestamp(int(st[i]), unit="us", tz="UTC"), o[i], h[i], l[i], c[i], v[i], qv[i]))
        if k in quote_keys:
            for i in np.flatnonzero((st >= s_us) & (st < e_us)):
                opens_at.setdefault(int(st[i]), []).append(
                    Quote(k[0], pd.Timestamp(int(st[i]), unit="us", tz="UTC"), float(o[i]), source=f"candle_open:{k[1]}"))
    for t_us in sorted(set(bars_at) | set(opens_at)):
        T = pd.Timestamp(t_us, unit="us", tz="UTC")
        for b in sorted(bars_at.get(t_us, []), key=lambda b: (b.instrument, b.bar)):
            yield ("bar", b)
        if t_us in bars_at:
            yield ("barrier", T)
        for q in sorted(opens_at.get(t_us, []), key=lambda q: (q.instrument, q.source)):
            yield ("quote", q)


def run_events(engine, events, *, stop=None, on_event=None) -> dict:
    """Feed ``events`` to ``engine``; ``stop(i, event, engine) -> True`` stops after event ``i``.

    Returns ``{"processed": n, "stopped_at": index or None, "last_event": event}``.
    """
    n, last = 0, None
    for i, ev in enumerate(events):
        kind, x = ev
        if kind == "bar":
            engine.on_bar(x)
        elif kind == "barrier":
            engine.on_barrier(x)
        else:
            engine.on_quote(x)
        n, last = i + 1, ev
        if on_event is not None:
            on_event(i, ev, engine)
        if stop is not None and stop(i, ev, engine):
            return {"processed": n, "stopped_at": i, "last_event": ev}
    return {"processed": n, "stopped_at": None, "last_event": last}
