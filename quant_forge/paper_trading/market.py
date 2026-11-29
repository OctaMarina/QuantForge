"""Market events delivered to the engine and the per-stream bar buffers.

Delivery points (the contract a live adapter implements):

* :class:`Bar` - one **confirmed** OKX candle (``confirm == 1`` on the websocket candle channel or REST
  ``/market/history-candles``), delivered through :meth:`PaperTradingEngine.on_bar` once per ``(instrument, bar)``;
  times are the candle's UTC open (``start``) and close (``end = start + bar length``).  Revisions of an already
  delivered candle are rejected (journalled), identical re-deliveries are ignored.
* the decision barrier - :meth:`PaperTradingEngine.on_barrier(T)` once every stream that closes at ``T`` has delivered
  its candle (or after the adapter's grace period, then missing streams are journalled and those sleeves skip ``T``);
* :class:`Quote` - the first market observation of an execution instrument at or after a decision (best bid / ask and
  optionally the order-book levels), delivered through :meth:`PaperTradingEngine.on_quote`.  In the historical replay a
  quote is the open of the execution candle that starts at the decision time, tagged with that bar series
  (``source = "candle_open:4H"``) so each sleeve fills at its research reference price.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from ..data.okx import okx_bar_timedelta
from .config import utc

__all__ = ["Bar", "Quote", "BarBuffer", "BAR_COLUMNS", "StreamKey", "bars_from_frame"]

StreamKey = tuple  # (instrument, bar)

#: columns of a QuantForge bar frame kept in a buffer (the strategies and the feature pipeline read these)
BAR_COLUMNS = ("bar_start_us", "bar_end_us", "open", "high", "low", "close", "volume", "quote_volume", "bar_seq",
               "complete")


@dataclass(frozen=True)
class Bar:
    instrument: str          # e.g. "BTC-EUR"
    bar: str                 # OKX bar code: "4H", "1Dutc"
    start: pd.Timestamp      # candle open time (UTC)
    open: float
    high: float
    low: float
    close: float
    volume: float            # base-currency volume (OKX ``vol``)
    quote_volume: float      # quote-currency volume (OKX ``volCcy`` for SPOT)
    received: pd.Timestamp | None = None   # adapter receive time (journal only)

    @property
    def key(self) -> StreamKey:
        return (self.instrument, self.bar)

    @property
    def end(self) -> pd.Timestamp:
        return self.start + okx_bar_timedelta(self.bar)

    def as_row(self, *, seq_origin: str, empty_bars: str) -> dict:
        td = okx_bar_timedelta(self.bar)
        start = utc(self.start)
        complete = 1 if (empty_bars == "flat" or self.volume > 0) else 0
        return {"bar_start_us": int(start.value // 1000), "bar_end_us": int((start + td).value // 1000),
                "open": float(self.open), "high": float(self.high), "low": float(self.low),
                "close": float(self.close), "volume": float(self.volume), "quote_volume": float(self.quote_volume),
                "bar_seq": int((start - utc(seq_origin)) // td), "complete": complete}


@dataclass(frozen=True)
class Quote:
    instrument: str
    ts: pd.Timestamp                  # observation time (UTC)
    price: float                      # reference price: mid (live) or the candle open (replay)
    source: str = "quote"             # "quote" (live) or "candle_open:<bar>" (replay)
    bid: float | None = None
    ask: float | None = None
    bids: Sequence = field(default=())   # [(price, size), ...] best first (optional)
    asks: Sequence = field(default=())


def bars_from_frame(frame: pd.DataFrame, instrument: str, bar: str) -> list[Bar]:
    """Bars of a QuantForge/OKX bar frame (``load_okx_bars`` output) as :class:`Bar` events."""
    st = pd.to_datetime(frame["bar_start_us"].to_numpy(np.int64), unit="us", utc=True)
    cols = [frame[c].to_numpy(float) for c in ("open", "high", "low", "close", "volume", "quote_volume")]
    return [Bar(instrument, bar, st[i], *(float(c[i]) for c in cols)) for i in range(len(frame))]


class BarBuffer:
    """Append-only history of one stream in the QuantForge bar-frame layout.

    ``frame(upto)`` materialises a DataFrame (index ``t`` = bar end, like ``load_okx_bars``) for the strategies and
    the feature pipeline; the columnar lists make appends O(1).
    """

    def __init__(self, key: StreamKey, frame: pd.DataFrame | None = None):
        self.key = key
        self.cols: dict[str, list] = {c: [] for c in BAR_COLUMNS}
        if frame is not None and len(frame):
            for c in BAR_COLUMNS:
                self.cols[c] = frame[c].to_numpy().tolist()
        self._cache: tuple | None = None

    def __len__(self) -> int:
        return len(self.cols["bar_start_us"])

    @property
    def last_start_us(self) -> int | None:
        return self.cols["bar_start_us"][-1] if len(self) else None

    @property
    def last_end_us(self) -> int | None:
        return self.cols["bar_end_us"][-1] if len(self) else None

    def row(self, i: int) -> dict:
        return {c: self.cols[c][i] for c in BAR_COLUMNS}

    def index_of_start(self, start_us: int) -> int | None:
        s = self.cols["bar_start_us"]
        k = int(np.searchsorted(np.asarray(s[-512:] if len(s) > 512 else s), start_us))
        off = max(len(s) - 512, 0)
        k += off
        if k < len(s) and s[k] == start_us:
            return k
        k = int(np.searchsorted(np.asarray(s), start_us))
        return k if k < len(s) and s[k] == start_us else None

    def append(self, row: dict) -> str:
        """Append a bar row; returns ``"appended"``, ``"duplicate"`` (identical re-delivery), ``"conflict"``
        (a different candle for an already delivered start: ignored) or ``"gap"`` (appended after a missing
        candle: ``bar_seq`` jumps, the strategies restart their indicator segment as in the research data)."""
        s = row["bar_start_us"]
        if len(self) and s <= self.last_start_us:
            i = self.index_of_start(s)
            if i is not None and all(self.cols[c][i] == row[c] for c in BAR_COLUMNS):
                return "duplicate"
            return "conflict"
        status = "gap" if len(self) and row["bar_seq"] != self.cols["bar_seq"][-1] + 1 else "appended"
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
        d = {c: np.asarray(self.cols[c][start:n]) for c in BAR_COLUMNS}
        for c in ("bar_start_us", "bar_end_us", "bar_seq", "complete"):
            d[c] = d[c].astype(np.int64) if len(d[c]) else np.zeros(0, np.int64)
        for c in ("open", "high", "low", "close", "volume", "quote_volume"):
            d[c] = d[c].astype(float) if len(d[c]) else np.zeros(0)
        df = pd.DataFrame(d)
        if lite:
            return df
        df.insert(0, "bar_start", pd.to_datetime(df["bar_start_us"], unit="us", utc=True))
        df.insert(1, "bar_end", pd.to_datetime(df["bar_end_us"], unit="us", utc=True))
        df["n_trades"] = np.nan
        df["taker_buy_base"] = np.nan
        df.index = pd.DatetimeIndex(df["bar_end"]).rename("t")
        df = df[["bar_start", "bar_end", "open", "high", "low", "close", "volume", "quote_volume", "n_trades",
                 "taker_buy_base", "bar_start_us", "bar_end_us", "bar_seq", "complete"]]
        self._cache = ((start, n), df)
        return df

    def close_at_end(self, end_us: int) -> float | None:
        """Close of the bar that ends at ``end_us`` (None if absent)."""
        e = self.cols["bar_end_us"]
        if not e:
            return None
        k = len(e) - 1
        while k >= 0 and e[k] > end_us:
            k -= 1
        return self.cols["close"][k] if k >= 0 and e[k] == end_us else None

    def last_close_upto(self, end_us: int) -> float | None:
        e = self.cols["bar_end_us"]
        k = len(e) - 1
        while k >= 0 and e[k] > end_us:
            k -= 1
        return self.cols["close"][k] if k >= 0 else None

    def to_frame_raw(self) -> pd.DataFrame:
        return pd.DataFrame({c: self.cols[c] for c in BAR_COLUMNS})
