"""OKX spot candles: public REST download, a local parquet cache and bar frames in the QuantForge format.

The public market-data endpoints need no API key.  ``GET /api/v5/market/history-candles`` returns candles "from recent
years" (newest first, at most 300 per request, 20 requests per 2 s per IP); each row is
``[ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]`` with ``ts`` = candle OPEN time in UTC milliseconds, ``vol`` =
base-currency volume and ``volCcy`` = quote-currency volume for SPOT, ``confirm`` = 1 once the candle is closed.

Only UTC-aligned bars are supported: ``1m`` ... ``4H`` (their boundaries are the same in UTC and UTC+8) and the
``*utc`` bars (``6Hutc``, ``12Hutc``, ``1Dutc``).  OKX's plain ``1D``/``6H``/``12H`` bars open at 00:00 UTC+8
(16:00 UTC) and are deliberately rejected.

:func:`load_okx_candles` keeps one parquet file per instrument and bar (``<cache_dir>/<INST-ID>.parquet``) and only
downloads what is missing, like :func:`quant_forge.data.binance.load_klines`; only confirmed candles are stored.
:func:`okx_candles_to_bars` produces the exact column set of :func:`quant_forge.data.klines_to_bars`, so strategies,
ledgers and features run on OKX bars unchanged.  OKX publishes no trade count and no taker volume: ``n_trades`` and
``taker_buy_base`` are NaN.  OKX publishes a candle without trades with the previous close and zero volume; by default
it stays a valid flat bar (``empty_bars="flat"``), ``empty_bars="invalid"`` applies the Binance-kline rule instead.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from ..utils.cache import DEFAULT_CACHE_ROOT
from .bars import klines_to_bars

__all__ = ["OKX_REST_URL", "OKX_EEA_REST_URL", "OKX_BARS", "OKX_CANDLE_COLUMNS", "OKXError", "okx_bar_timedelta",
           "okx_get",
           "fetch_okx_candles", "load_okx_candles", "okx_candles_to_bars", "load_okx_bars", "fetch_okx_instruments",
           "default_okx_dir"]

OKX_REST_URL = "https://www.okx.com"
OKX_EEA_REST_URL = "https://eea.okx.com"           # API domain of accounts registered on my.okx.com (EEA)
#: supported OKX bar codes -> pandas frequency (UTC-aligned bars only)
OKX_BARS = {"1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min", "30m": "30min", "1H": "1h", "2H": "2h",
            "4H": "4h", "6Hutc": "6h", "12Hutc": "12h", "1Dutc": "1D"}
OKX_CANDLE_COLUMNS = ["ts", "open", "high", "low", "close", "volume", "volume_ccy", "volume_quote", "confirm"]
_FLOATS = ["open", "high", "low", "close", "volume", "volume_ccy", "volume_quote"]
_USER_AGENT = "quantforge-research"


def okx_bar_timedelta(bar: str) -> pd.Timedelta:
    """Bar length of an OKX bar code such as ``"4H"`` or ``"1Dutc"`` (UTC-aligned bars only)."""
    try:
        return pd.Timedelta(OKX_BARS[bar])
    except KeyError:
        raise ValueError(f"unsupported OKX bar {bar!r}; choose one of {list(OKX_BARS)} "
                         "(plain 1D/6H/12H open at UTC+8 and are not supported)") from None


def default_okx_dir(bar: str) -> Path:
    return DEFAULT_CACHE_ROOT / f"okx_candles_{bar}"


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _ms(ts) -> int:
    return int(_utc(ts).value // 10 ** 6)


class OKXError(RuntimeError):
    """An OKX API error response (``code`` is OKX's error code, e.g. ``"51001"`` = unknown instrument)."""

    def __init__(self, code: str, msg: str, url: str):
        super().__init__(f"OKX error {code}: {msg} ({url})")
        self.code = str(code)


UNKNOWN_INSTRUMENT = "51001"


def okx_get(path: str, params: dict | None = None, *, base_url: str = OKX_REST_URL, timeout: float = 30,
            retries: int = 6) -> list:
    """GET a public OKX v5 endpoint and return its ``data`` list (retries rate limits and network errors)."""
    url = f"{base_url}{path}" + (f"?{urlencode(params)}" if params else "")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    delay = 0.5
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                payload = json.load(response)
            if str(payload.get("code")) == "0":
                return payload.get("data", [])
            if str(payload.get("code")) in ("50011", "50061", "50001", "50013") and attempt < retries:  # busy / rate
                time.sleep(delay)
                delay *= 2
                continue
            raise OKXError(payload.get("code"), payload.get("msg"), url)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt < retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError(f"OKX request failed: {url}")


def _frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=OKX_CANDLE_COLUMNS) if rows else pd.DataFrame(columns=OKX_CANDLE_COLUMNS)
    df["ts"] = df["ts"].astype("int64")
    for c in _FLOATS:
        df[c] = df[c].astype(float)
    df["confirm"] = df["confirm"].astype("int64")
    return df


def fetch_okx_candles(inst_id: str, bar: str = "4H", start=None, end=None, *, base_url: str = OKX_REST_URL,
                      limit: int = 300, pause: float = 0.11, endpoint: str = "history-candles",
                      confirmed_only: bool = True) -> pd.DataFrame:
    """Candles of ``inst_id`` (e.g. ``"BTC-USDT"``) with open time in ``[start, end)``, oldest first.

    Pages backwards from ``end`` with the ``after`` cursor until a page is empty or reaches ``start``.  With
    ``confirmed_only`` the candle still forming (``confirm == 0``) is dropped.  An unknown instrument or a window
    without trading returns an empty frame (OKX answers with an empty list).
    """
    okx_bar_timedelta(bar)
    start_ms = _ms(start) if start is not None else 0
    cursor = _ms(end) if end is not None else _ms(pd.Timestamp.now(tz="UTC")) + 1
    end_ms = cursor
    rows: list = []
    while True:
        try:
            batch = okx_get(f"/api/v5/market/{endpoint}", {"instId": inst_id, "bar": bar, "after": cursor,
                                                          "limit": limit}, base_url=base_url)
        except OKXError as exc:
            if exc.code != UNKNOWN_INSTRUMENT:
                raise
            batch = []                                  # instrument not listed on OKX: no candles
        if not batch:
            break
        rows += batch
        oldest = min(int(r[0]) for r in batch)
        if oldest <= start_ms or oldest >= cursor:
            break
        cursor = oldest
        time.sleep(pause)
    df = _frame(rows).drop_duplicates("ts", keep="first")
    df = df.loc[(df["ts"] >= start_ms) & (df["ts"] < end_ms)]
    if confirmed_only:
        df = df.loc[df["confirm"] == 1]
    return df.sort_values("ts").reset_index(drop=True)


def load_okx_candles(inst_id: str, bar: str = "4H", *, end, start="2017-01-01", cache_dir=None, update: bool = True,
                     base_url: str = OKX_REST_URL, fetcher=fetch_okx_candles) -> pd.DataFrame:
    """Confirmed candles of ``inst_id`` from the parquet cache, downloading only what is missing up to ``end``.

    The cache is complete when its last candle closes at or after ``end``, or when it was last refreshed with an
    ``end`` at or after the requested one (stored in ``<INST-ID>.end`` next to the parquet file: instruments that
    stopped trading or never traded are not downloaded again).  Otherwise (and if ``update``) everything after the
    last cached candle is fetched and merged.  The returned frame holds every cached candle (trim with
    :func:`okx_candles_to_bars`).
    """
    bar_td = okx_bar_timedelta(bar)
    end = _utc(end)
    cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else default_okx_dir(bar)
    path = cache_dir / f"{inst_id}.parquet"
    marker = cache_dir / f"{inst_id}.end"
    cached = pd.read_parquet(path) if path.exists() else None
    refreshed_to = pd.Timestamp(marker.read_text().strip()) if marker.exists() else None
    if cached is not None:
        last_close = (pd.to_datetime(int(cached["ts"].max()), unit="ms", utc=True) + bar_td) if len(cached) else None
        if not update or (last_close is not None and last_close >= end) or (refreshed_to is not None
                                                                           and refreshed_to >= end):
            return cached
        fetch_from = last_close if last_close is not None else _utc(start)
        fresh = fetcher(inst_id, bar, start=fetch_from, end=end, base_url=base_url)
        merged = pd.concat([cached, fresh], ignore_index=True) if len(fresh) else cached
        merged = merged.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
    else:
        merged = fetcher(inst_id, bar, start=start, end=end, base_url=base_url)
    cache_dir.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(path, index=False)
    marker.write_text(str(end))
    return merged


def okx_candles_to_bars(candles: pd.DataFrame, *, bar: str = "4H", end=None, warmup_days: float = 30,
                        seq_origin="2017-01-01", empty_bars: str = "flat") -> pd.DataFrame:
    """Bar frame (columns of :func:`quant_forge.data.klines_to_bars`) from OKX candles.

    ``quote_volume`` = ``volCcy`` (quote currency for SPOT); ``n_trades`` and ``taker_buy_base`` are NaN (not
    published).  Missing candles make ``bar_seq`` jump, which splits the strategies' indicator segments exactly as for
    Binance klines.

    empty_bars  what a confirmed candle without trades (base volume 0; OKX publishes it with the previous close) is:
                ``"flat"`` (default) keeps it as a valid flat bar, as OKX publishes it and as a live system reading
                OKX candles sees it; ``"invalid"`` marks it ``complete = 0``, which breaks the strategies' indicator
                segments (the rule applied to Binance klines without trades).  On thin books (many EUR pairs) the
                two conventions differ materially; ``volume == 0`` identifies those bars in either case.
    """
    if empty_bars not in ("flat", "invalid"):
        raise ValueError("empty_bars must be 'flat' or 'invalid'")
    td = okx_bar_timedelta(bar)
    if len(candles) and (candles["ts"].to_numpy(np.int64) % int(td.total_seconds() * 1000)).any() \
            and td <= pd.Timedelta("1D"):
        raise ValueError(f"{bar} candles are not aligned to UTC multiples of the bar length")
    vol = candles["volume"].to_numpy(float)
    k = pd.DataFrame({"open_time": candles["ts"].to_numpy(np.int64), "open": candles["open"].to_numpy(float),
                      "high": candles["high"].to_numpy(float), "low": candles["low"].to_numpy(float),
                      "close": candles["close"].to_numpy(float), "volume": vol,
                      "quote_volume": candles["volume_ccy"].to_numpy(float),
                      "n_trades": ((vol > 0) | (empty_bars == "flat")).astype(float), "taker_buy_base": np.nan})
    if not len(k):                        # same columns and dtypes, no rows
        dummy = pd.DataFrame({c: [1.0] for c in k.columns}).astype({"open_time": "int64"})
        return klines_to_bars(dummy, bar=td, warmup_days=0, seq_origin=seq_origin).iloc[:0]
    bars = klines_to_bars(k, bar=td, end=end, warmup_days=warmup_days, seq_origin=seq_origin)
    bars["n_trades"] = np.nan             # placeholder above only set `complete`
    return bars


def load_okx_bars(assets: Sequence[str], *, end, quote: str = "USDT", bar: str = "4H", warmup_days: float = 30,
                  start="2017-01-01", cache_dir=None, update: bool = True, base_url: str = OKX_REST_URL,
                  empty_bars: str = "flat") -> Mapping[str, pd.DataFrame]:
    """``{asset: bars}`` for OKX spot ``<asset>-<quote>`` candles, cached locally, trimmed at ``end``.

    Assets without any candle (not listed, or no history) are omitted; the order of ``assets`` is kept.
    ``empty_bars``: see :func:`okx_candles_to_bars`.
    """
    out = {}
    for asset in assets:
        c = load_okx_candles(f"{asset}-{quote}", bar, end=end, start=start, cache_dir=cache_dir, update=update,
                             base_url=base_url)
        b = okx_candles_to_bars(c, bar=bar, end=end, warmup_days=warmup_days, empty_bars=empty_bars)
        if len(b):
            out[asset] = b
    return out


def fetch_okx_instruments(inst_type: str = "SPOT", *, base_url: str = OKX_REST_URL) -> pd.DataFrame:
    """Instrument list of ``GET /api/v5/public/instruments`` with ``listTime`` parsed (UTC) and numeric sizes."""
    df = pd.DataFrame(okx_get("/api/v5/public/instruments", {"instType": inst_type}, base_url=base_url))
    if not len(df):
        return df
    for c in ("listTime", "contTdSwTime", "expTime"):
        if c in df:
            v = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
            if v.notna().any():
                df[c] = pd.to_datetime(v, unit="ms", utc=True)
            else:                           # an all-empty column (SPOT has no expiry): pandas 2.3 overflows on all-NaN
                df[c] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    for c in ("tickSz", "lotSz", "minSz", "maxMktAmt", "maxLmtAmt"):
        if c in df:
            df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
    return df
