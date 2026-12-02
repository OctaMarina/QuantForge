"""Market events delivered to the engine, the per-stream bar buffers and instrument rules.

Times of a market event (kept apart on purpose):

* **candle start / end** - ``Bar.start`` and ``Bar.end`` (UTC; exchange timestamps are candle *open* times in
  milliseconds and are translated by the adapters);
* **event time** - ``Quote.ts`` / ``Tick.ts``: when the exchange produced the observation;
* **receive / availability time** - ``received``: when this process had it.  A decision is *available* no earlier
  than the last candle it needs was received; a live fill needs an observation whose event time is at or after that;
* **decision time** - the close of the signal bar (the research convention); **fill time** - the event time of the
  observation that filled the order.

Delivery contract of an adapter:

* :class:`Bar` - one **confirmed** candle (OKX ``confirm == 1``; a Binance kline whose close time has passed), once
  per stream ``(venue, instrument, bar)``.  Identical re-deliveries are ignored, a different candle for a delivered
  start is rejected (``conflict``), a candle older than the last one that was never delivered is rejected
  (``out_of_order``), a candle after a hole is appended and flagged (``gap``).
* the decision barrier ``T`` once every stream closing at ``T`` has delivered (or the grace period ended);
* :class:`Tick` - a price observation of a strategy's trigger instrument (stops / targets): the last traded price,
  or - ``kind == "range"`` - the lowest and highest traded price of a window ``(since, ts]`` together with the last
  one, so that a level crossed between two polls is not missed;
* :class:`Quote` - an order-book observation of an execution instrument (best bid / ask and levels), or in a replay
  the open of the execution candle that starts at the decision (``source = "candle_open:<bar>"``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from .config import bar_timedelta, utc

__all__ = ["Bar", "Quote", "Tick", "BarBuffer", "BAR_COLUMNS", "StreamKey", "bars_from_frame", "InstrumentRules",
           "floor_to_step"]

StreamKey = tuple  # (venue, instrument, bar)

#: columns of a QuantForge bar frame kept in a buffer (the strategies and the feature pipelines read these)
BAR_COLUMNS = ("bar_start_us", "bar_end_us", "open", "high", "low", "close", "volume", "quote_volume", "n_trades",
               "taker_buy_base", "bar_seq", "complete")
_INT = ("bar_start_us", "bar_end_us", "bar_seq", "complete")


@dataclass(frozen=True)
class Bar:
    instrument: str          # e.g. "BTC-EUR" (OKX), "BTCUSDT" (Binance)
    bar: str                 # bar code of the venue: "4H", "1Dutc" (OKX); "4h" (Binance)
    start: pd.Timestamp      # candle open time (UTC)
    open: float
    high: float
    low: float
    close: float
    volume: float            # base-currency volume
    quote_volume: float      # quote-currency volume
    received: pd.Timestamp | None = None   # when the adapter had the confirmed candle
    venue: str = "okx"
    n_trades: float = float("nan")         # Binance only
    taker_buy_base: float = float("nan")   # Binance only

    @property
    def key(self) -> StreamKey:
        return (self.venue, self.instrument, self.bar)

    @property
    def end(self) -> pd.Timestamp:
        return utc(self.start) + bar_timedelta(self.venue, self.bar)

    def as_row(self, *, seq_origin: str, empty_bars: str) -> dict:
        td = bar_timedelta(self.venue, self.bar)
        start = utc(self.start)
        if self.venue == "binance":            # klines_to_bars: complete = at least one trade
            complete = 1 if self.n_trades > 0 else 0
        else:                                  # okx_candles_to_bars: empty candles stay valid flat bars ("flat")
            complete = 1 if (empty_bars == "flat" or self.volume > 0) else 0
        return {"bar_start_us": int(start.value // 1000), "bar_end_us": int((start + td).value // 1000),
                "open": float(self.open), "high": float(self.high), "low": float(self.low),
                "close": float(self.close), "volume": float(self.volume), "quote_volume": float(self.quote_volume),
                "n_trades": float(self.n_trades), "taker_buy_base": float(self.taker_buy_base),
                "bar_seq": int((start - utc(seq_origin)) // td), "complete": complete}


@dataclass(frozen=True)
class Tick:
    """A price observation of a trigger instrument.

    ``kind``: ``"trade"`` - the last traded price at ``ts`` (live);  ``"open"`` - the first price of a new candle in
    a replay;  ``"range"`` - everything traded in the window ``(since, ts]``: ``low`` / ``high`` are its extremes
    and ``price`` its last trade (live: 1-minute candles of the trigger instrument, the forming one included).  A
    range lets the monitor see a level that was crossed and left again between two polls; its extremes are prices
    that were traded before ``ts``, so they say *that* a stop or target was hit - never at which price a paper
    order fills (that is the book observed afterwards)."""

    instrument: str
    ts: pd.Timestamp
    price: float
    kind: str = "trade"
    received: pd.Timestamp | None = None
    venue: str = "okx"
    low: float = float("nan")
    high: float = float("nan")
    since: pd.Timestamp | None = None


@dataclass(frozen=True)
class Quote:
    instrument: str
    ts: pd.Timestamp                  # event time of the observation (UTC)
    price: float                      # reference price: the candle open (replay) or the mid (book)
    source: str = "book"              # "book" or "candle_open:<bar>" (replay)
    bid: float | None = None
    ask: float | None = None
    bids: Sequence = field(default=())   # [(price, size), ...] best first
    asks: Sequence = field(default=())
    received: pd.Timestamp | None = None
    venue: str = "okx"

    @property
    def uid(self) -> tuple:
        return (self.venue, self.instrument, self.source, utc(self.ts).value)


def bars_from_frame(frame: pd.DataFrame, instrument: str, bar: str, venue: str = "okx") -> list[Bar]:
    """Bars of a QuantForge bar frame (``load_okx_bars`` / ``load_binance_bars`` output) as :class:`Bar` events."""
    st = pd.to_datetime(frame["bar_start_us"].to_numpy(np.int64), unit="us", utc=True)
    cols = [frame[c].to_numpy(float) for c in ("open", "high", "low", "close", "volume", "quote_volume")]
    nt = frame["n_trades"].to_numpy(float) if "n_trades" in frame else np.full(len(frame), np.nan)
    tb = frame["taker_buy_base"].to_numpy(float) if "taker_buy_base" in frame else np.full(len(frame), np.nan)
    return [Bar(instrument, bar, st[i], *(float(c[i]) for c in cols), venue=venue, n_trades=float(nt[i]),
                taker_buy_base=float(tb[i])) for i in range(len(frame))]


class _Grow:
    """Append-only numpy array with amortised growth."""

    __slots__ = ("a", "n")

    def __init__(self, dtype, values=None):
        if values is None:
            self.a, self.n = np.empty(256, dtype), 0
        else:
            v = np.asarray(values, dtype)
            self.a, self.n = v.copy(), len(v)

    def append(self, v) -> None:
        if self.n == len(self.a):
            self.a = np.concatenate([self.a, np.empty(max(256, len(self.a)), self.a.dtype)])
        self.a[self.n] = v
        self.n += 1

    def view(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        return self.a[start:self.n if stop is None else stop]


class BarBuffer:
    """Append-only history of one stream in the QuantForge bar-frame layout (numpy columns).

    ``frame(upto)`` materialises a DataFrame (index ``t`` = bar end, like the loaders) for the strategies and the
    feature pipelines.
    """

    def __init__(self, key: StreamKey, frame: pd.DataFrame | None = None):
        self.key = key
        self.cols: dict[str, _Grow] = {}
        for c in BAR_COLUMNS:
            dt = np.int64 if c in _INT else np.float64
            if frame is not None and len(frame):
                v = frame[c].to_numpy() if c in frame.columns else np.full(len(frame), np.nan)
                self.cols[c] = _Grow(dt, v)
            else:
                self.cols[c] = _Grow(dt)
        self._cache: tuple | None = None

    def __len__(self) -> int:
        return self.cols["bar_start_us"].n

    def col(self, name: str, start: int = 0, stop: int | None = None) -> np.ndarray:
        return self.cols[name].view(start, stop)

    @property
    def last_start_us(self) -> int | None:
        return int(self.cols["bar_start_us"].a[len(self) - 1]) if len(self) else None

    @property
    def last_end_us(self) -> int | None:
        return int(self.cols["bar_end_us"].a[len(self) - 1]) if len(self) else None

    def row(self, i: int) -> dict:
        return {c: (int(g.a[i]) if c in _INT else float(g.a[i])) for c, g in self.cols.items()}

    def index_of_start(self, start_us: int) -> int | None:
        s = self.col("bar_start_us")
        n = len(s)
        lo = max(n - 512, 0)
        k = lo + int(np.searchsorted(s[lo:], start_us))
        if k < n and s[k] == start_us:
            return k
        k = int(np.searchsorted(s, start_us))
        return k if k < n and s[k] == start_us else None

    def index_of_end(self, end_us: int) -> int | None:
        e = self.col("bar_end_us")
        k = int(np.searchsorted(e, end_us))
        return k if k < len(e) and e[k] == end_us else None

    def status_of(self, row: dict) -> str:
        """What :meth:`append` would do with ``row`` (nothing is changed): ``"appended"``, ``"duplicate"``,
        ``"conflict"``, ``"out_of_order"`` or ``"gap"``."""
        s = row["bar_start_us"]
        n = len(self)
        if n and s <= self.last_start_us:
            i = self.index_of_start(s)
            if i is None:
                return "out_of_order"
            same = all((self.cols[c].a[i] == row[c]) or (c not in _INT and math.isnan(self.cols[c].a[i])
                                                         and math.isnan(row[c])) for c in BAR_COLUMNS)
            return "duplicate" if same else "conflict"
        return "gap" if n and row["bar_seq"] != self.cols["bar_seq"].a[n - 1] + 1 else "appended"

    def append(self, row: dict) -> str:
        """Append a bar row; returns ``"appended"``, ``"duplicate"`` (identical re-delivery), ``"conflict"``
        (a different candle for a delivered start: ignored), ``"out_of_order"`` (older than the last candle and
        never delivered: ignored - history is append-only) or ``"gap"`` (appended after a missing candle:
        ``bar_seq`` jumps and the strategies restart their indicator segment, as in the research data)."""
        status = self.status_of(row)
        if status in ("appended", "gap"):
            for c in BAR_COLUMNS:
                self.cols[c].append(row[c])
            self._cache = None
        return status

    def frame(self, upto: int | None = None, start: int = 0, lite: bool = False) -> pd.DataFrame:
        """Bars ``[start, upto)`` as a bar frame (index = bar end, UTC); ``lite``: only the numeric columns the
        strategies read (no datetime columns, default index)."""
        n = len(self) if upto is None else upto
        if not lite and self._cache is not None and self._cache[0] == (start, n):
            return self._cache[1]
        df = pd.DataFrame({c: self.col(c, start, n).copy() for c in BAR_COLUMNS})
        if lite:
            return df
        df.insert(0, "bar_start", pd.to_datetime(df["bar_start_us"], unit="us", utc=True))
        df.insert(1, "bar_end", pd.to_datetime(df["bar_end_us"], unit="us", utc=True))
        df.index = pd.DatetimeIndex(df["bar_end"]).rename("t")
        df = df[["bar_start", "bar_end", "open", "high", "low", "close", "volume", "quote_volume", "n_trades",
                 "taker_buy_base", "bar_start_us", "bar_end_us", "bar_seq", "complete"]]
        self._cache = ((start, n), df)
        return df

    def close_at_end(self, end_us: int) -> float | None:
        """Close of the bar that ends at ``end_us`` (None if absent)."""
        k = self.index_of_end(end_us)
        return float(self.cols["close"].a[k]) if k is not None else None

    def last_close_upto(self, end_us: int) -> float | None:
        e = self.col("bar_end_us")
        k = int(np.searchsorted(e, end_us, side="right")) - 1
        return float(self.cols["close"].a[k]) if k >= 0 else None

    def to_frame_raw(self) -> pd.DataFrame:
        return pd.DataFrame({c: self.col(c).copy() for c in BAR_COLUMNS})

    @classmethod
    def from_raw(cls, key: StreamKey, df: pd.DataFrame) -> "BarBuffer":
        return cls(key, df)


# ====================================================================================================== instruments
def floor_to_step(x: float, step: float) -> float:
    """Largest multiple of ``step`` that is <= ``x`` (robust to binary rounding of decimal steps)."""
    if not step or step <= 0 or not math.isfinite(x):
        return float(x)
    k = math.floor(x / step + 1e-9)
    return float(round(k * step, 12))


@dataclass(frozen=True)
class InstrumentRules:
    """Trading rules of one spot instrument (OKX ``/public/instruments``: ``lotSz``, ``minSz``, ``tickSz``,
    ``maxMktAmt``).  Sizes are in base currency, ``max_market_quote`` in quote currency."""

    lot: float = 0.0
    min_size: float = 0.0
    tick: float = 0.0
    max_market_quote: float = float("inf")

    @classmethod
    def from_mapping(cls, d) -> "InstrumentRules":
        d = dict(d or {})
        return cls(float(d.get("lot", 0.0)), float(d.get("min_size", 0.0)), float(d.get("tick", 0.0)),
                   float(d.get("max_market_quote", float("inf"))))

    def round_qty(self, qty: float) -> float:
        return floor_to_step(qty, self.lot)

    def tradable(self, qty: float) -> bool:
        return qty > 0 and qty >= self.min_size - 1e-15
