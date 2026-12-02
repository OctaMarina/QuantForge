"""Market-data adapters of the live paper service: public OKX and Binance REST, and an isolated OKX demo client.

Public data needs no credentials and is all the paper engine consumes:

* :class:`OkxPublic` - confirmed candles (``GET /api/v5/market/candles`` / ``history-candles``: rows
  ``[ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]``, ``ts`` = candle **open** time in UTC milliseconds,
  ``confirm == "1"`` once the candle is closed - only those are delivered), order books (``GET /api/v5/market/books``:
  ``asks`` / ``bids`` rows ``[price, size, deprecated, orders]`` best first, ``ts`` = book time), tickers, server time
  and the public instrument list (lot, minimum size, tick, maximum market amount).  The EEA host ``eea.okx.com`` is the
  default (accounts registered on my.okx.com).
* :class:`BinancePublic` - closed spot klines (``GET /api/v3/klines``; a kline is delivered once its close time has
  passed on the exchange clock) and last prices.

Every observation carries its event time and the time it was received; the adapters never invent either.

:class:`OkxDemo` is separate on purpose.  It talks to OKX **demo trading** only (every request carries
``x-simulated-trading: 1``; there is no way to make it sign a production request), it needs credentials from the
environment and an explicit ``enable=True`` *and* ``QF_OKX_DEMO=1``, and nothing in the engine, the service, the tests
or the setup constructs it.  It resolves the account's fee rates and tradable instruments and can place a demo market
order when a user calls it deliberately.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlencode

import pandas as pd

from ..data.okx import OKX_EEA_REST_URL, okx_get
from .config import bar_timedelta, utc
from .market import Bar, Quote, Tick

__all__ = ["OkxPublic", "BinancePublic", "OkxDemo", "DemoDisabled", "parse_okx_candles", "parse_okx_book",
           "parse_binance_klines", "parse_binance_ranges", "parse_okx_ranges", "okx_signature", "RANGE"]

#: length of the candles the trigger monitor reads (``trigger_ticks``)
RANGE = pd.Timedelta(minutes=1)

BINANCE_REST_URL = "https://api.binance.com"
_USER_AGENT = "quantforge-paper"


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


# ====================================================================================================== parsing
def parse_okx_candles(rows, instrument: str, bar: str, received: pd.Timestamp | None = None) -> list[Bar]:
    """Confirmed candles of an OKX candle response as :class:`Bar` events, oldest first (unconfirmed rows dropped)."""
    out = []
    for r in rows:
        if str(r[8]) != "1":
            continue
        out.append(Bar(instrument, bar, pd.Timestamp(int(r[0]), unit="ms", tz="UTC"), float(r[1]), float(r[2]),
                       float(r[3]), float(r[4]), float(r[5]), float(r[6]), received=received, venue="okx"))
    return sorted(out, key=lambda b: b.start)


def parse_okx_book(data, instrument: str, received: pd.Timestamp | None = None) -> Quote:
    """An OKX ``/market/books`` response as a :class:`Quote` (levels best first; ``price`` = mid)."""
    d = data[0]
    asks = [(float(a[0]), float(a[1])) for a in d.get("asks", [])]
    bids = [(float(b[0]), float(b[1])) for b in d.get("bids", [])]
    if not asks or not bids:
        raise ValueError(f"{instrument}: empty order book side")
    return Quote(instrument, pd.Timestamp(int(d["ts"]), unit="ms", tz="UTC"), (asks[0][0] + bids[0][0]) / 2.0,
                 source="book", bid=bids[0][0], ask=asks[0][0], bids=bids, asks=asks, received=received, venue="okx")


def parse_binance_klines(rows, symbol: str, interval: str, now: pd.Timestamp,
                         received: pd.Timestamp | None = None) -> list[Bar]:
    """Closed klines (close time before ``now``) of a Binance ``/api/v3/klines`` response, oldest first."""
    now_ms = int(utc(now).value // 10 ** 6)
    out = []
    for r in rows:
        if int(r[6]) >= now_ms:              # the kline still forming
            continue
        out.append(Bar(symbol, interval, pd.Timestamp(int(r[0]), unit="ms", tz="UTC"), float(r[1]), float(r[2]),
                       float(r[3]), float(r[4]), float(r[5]), float(r[7]), received=received, venue="binance",
                       n_trades=float(r[8]), taker_buy_base=float(r[9])))
    return sorted(out, key=lambda b: b.start)


def _range_tick(instrument: str, venue: str, open_ms: int, low: float, high: float, last: float,
                received: pd.Timestamp) -> Tick:
    """One 1-minute candle as a range observation: closed -> ``ts`` = its end; still forming -> ``ts`` = now."""
    start = pd.Timestamp(int(open_ms), unit="ms", tz="UTC")
    return Tick(instrument, min(start + RANGE, utc(received)), float(last), "range", received, venue, float(low),
                float(high), start)


def parse_binance_ranges(rows, symbol: str, received: pd.Timestamp) -> list[Tick]:
    """Binance 1-minute klines (``[open time, o, h, l, c, ...]``, the forming one included) as range observations,
    oldest first.  A minute without trades is not in the response and needs no observation."""
    return sorted((_range_tick(symbol, "binance", r[0], r[3], r[2], r[4], received) for r in rows),
                  key=lambda t: t.since)


def parse_okx_ranges(rows, instrument: str, received: pd.Timestamp) -> list[Tick]:
    """OKX 1-minute candles (``[ts, o, h, l, c, ...]``, confirmed or not) as range observations, oldest first."""
    return sorted((_range_tick(instrument, "okx", r[0], r[3], r[2], r[4], received) for r in rows),
                  key=lambda t: t.since)


# ====================================================================================================== public
class OkxPublic:
    venue = "okx"

    def __init__(self, base_url: str = OKX_EEA_REST_URL, *, timeout: float = 15.0, retries: int = 3, pause: float = 0.12):
        self.base_url, self.timeout, self.retries, self.pause = base_url, timeout, retries, pause

    def _get(self, path: str, params: dict | None = None) -> list:
        return okx_get(path, params, base_url=self.base_url, timeout=self.timeout, retries=self.retries)

    def server_time(self) -> pd.Timestamp:
        return pd.Timestamp(int(self._get("/api/v5/public/time")[0]["ts"]), unit="ms", tz="UTC")

    def candles(self, instrument: str, bar: str, since=None, limit: int = 100) -> list[Bar]:
        """Confirmed candles with open time after ``since`` (the latest ``limit`` when ``since`` is None), oldest
        first.  Pages ``history-candles`` backwards when more than one request is needed."""
        since_ms = int(utc(since).value // 10 ** 6) if since is not None else None
        rows = self._get("/api/v5/market/candles", {"instId": instrument, "bar": bar, "limit": min(limit, 300)})
        got = _now()
        while rows and since_ms is not None and min(int(r[0]) for r in rows) > since_ms:
            time.sleep(self.pause)
            more = self._get("/api/v5/market/history-candles", {"instId": instrument, "bar": bar, "limit": 300,
                                                                "after": min(int(r[0]) for r in rows)})
            if not more:
                break
            rows += more
        seen, uniq = set(), []
        for r in rows:
            if r[0] not in seen and (since_ms is None or int(r[0]) > since_ms):
                seen.add(r[0])
                uniq.append(r)
        return parse_okx_candles(uniq, instrument, bar, got)

    def book(self, instrument: str, depth: int = 50) -> Quote:
        data = self._get("/api/v5/market/books", {"instId": instrument, "sz": int(depth)})
        return parse_okx_book(data, instrument, _now())

    def tick(self, instrument: str) -> Tick:
        d = self._get("/api/v5/market/ticker", {"instId": instrument})[0]
        return Tick(instrument, pd.Timestamp(int(d["ts"]), unit="ms", tz="UTC"), float(d["last"]), "trade", _now(), "okx")

    def trigger_ticks(self, instrument: str, since=None) -> list[Tick]:
        """Range observations (1-minute candles, the forming one included) that cover every trade since ``since``
        (the minute that contains it; the last few minutes when ``None``), oldest first, at most 300 minutes."""
        p = {"instId": instrument, "bar": "1m", "limit": 300 if since is not None else 3}
        if since is not None:
            p["before"] = int(utc(since).floor("1min").value // 10 ** 6) - 1      # candles newer than this
        rows = self._get("/api/v5/market/candles", p)
        return parse_okx_ranges(rows, instrument, _now())

    def instruments(self, instruments) -> dict:
        """``{instId: {"lot", "min_size", "tick", "max_market_quote", "state"}}`` from the public instrument list."""
        want = set(instruments)
        out = {}
        for d in self._get("/api/v5/public/instruments", {"instType": "SPOT"}):
            if d["instId"] in want:
                out[d["instId"]] = {"lot": float(d["lotSz"]), "min_size": float(d["minSz"]), "tick": float(d["tickSz"]),
                                    "max_market_quote": float(d["maxMktAmt"]) if d.get("maxMktAmt") else float("inf"),
                                    "state": d.get("state")}
        return out


class BinancePublic:
    venue = "binance"

    def __init__(self, base_url: str = BINANCE_REST_URL, *, timeout: float = 15.0, retries: int = 3):
        self.base_url, self.timeout, self.retries = base_url, timeout, retries

    def _get(self, path: str, params: dict | None = None):
        url = f"{self.base_url}{path}" + (f"?{urlencode(params)}" if params else "")
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        delay = 0.5
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.load(resp)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt >= self.retries:
                    raise
                time.sleep(delay)
                delay *= 2

    def server_time(self) -> pd.Timestamp:
        return pd.Timestamp(int(self._get("/api/v3/time")["serverTime"]), unit="ms", tz="UTC")

    def candles(self, instrument: str, bar: str, since=None, limit: int = 100) -> list[Bar]:
        """Closed klines with open time after ``since`` (the latest ``limit`` when ``since`` is None), oldest first."""
        td = bar_timedelta("binance", bar)
        now = self.server_time()
        out, start = [], (utc(since) + td if since is not None else None)
        while True:
            p = {"symbol": instrument, "interval": bar, "limit": 1000 if start is not None else min(limit + 1, 1000)}
            if start is not None:
                p["startTime"] = int(start.value // 10 ** 6)
            rows = self._get("/api/v3/klines", p)
            got = _now()
            bars = parse_binance_klines(rows, instrument, bar, now, got)
            out += bars
            if start is None or len(rows) < 1000 or not bars:
                break
            start = bars[-1].start + td
        return out

    def tick(self, instrument: str) -> Tick:
        d = self._get("/api/v3/ticker/price", {"symbol": instrument})
        got = _now()
        return Tick(instrument, got, float(d["price"]), "trade", got, "binance")

    def trigger_ticks(self, instrument: str, since=None) -> list[Tick]:
        """Range observations (1-minute klines, the forming one included) that cover every trade since ``since``
        (the minute that contains it; the last few minutes when ``None``), oldest first, at most 1000 minutes."""
        p = {"symbol": instrument, "interval": "1m", "limit": 1000 if since is not None else 3}
        if since is not None:
            p["startTime"] = int(utc(since).floor("1min").value // 10 ** 6)
        rows = self._get("/api/v3/klines", p)
        return parse_binance_ranges(rows, instrument, _now())


# ====================================================================================================== demo (isolated)
class DemoDisabled(RuntimeError):
    """The OKX demo client was used without its explicit switches."""


def okx_signature(secret: str, timestamp: str, method: str, request_path: str, body: str = "") -> str:
    """OKX REST signature: ``base64(HMAC-SHA256(secret, timestamp + METHOD + requestPath + body))``."""
    msg = f"{timestamp}{method.upper()}{request_path}{body}".encode()
    return base64.b64encode(hmac.new(secret.encode(), msg, hashlib.sha256).digest()).decode()


class OkxDemo:
    """OKX **demo trading** REST client (``x-simulated-trading: 1`` on every request; EEA host).

    Never constructed by the engine, the service, the tests or any setup command.  To use it a person must pass
    ``enable=True`` *and* set ``QF_OKX_DEMO=1`` *and* provide ``OKX_DEMO_API_KEY`` / ``OKX_DEMO_API_SECRET`` /
    ``OKX_DEMO_API_PASSPHRASE`` in the environment (credentials are read there and nowhere else: not from
    configurations, never logged).  The header that marks a request as simulated is not optional in this class.
    """

    SIMULATED = {"x-simulated-trading": "1"}

    def __init__(self, *, enable: bool = False, base_url: str = OKX_EEA_REST_URL, timeout: float = 15.0, env=os.environ):
        if not enable or env.get("QF_OKX_DEMO") != "1":
            raise DemoDisabled("the OKX demo client is off: pass enable=True and set QF_OKX_DEMO=1 to use it")
        missing = [k for k in ("OKX_DEMO_API_KEY", "OKX_DEMO_API_SECRET", "OKX_DEMO_API_PASSPHRASE") if not env.get(k)]
        if missing:
            raise DemoDisabled(f"demo credentials missing in the environment: {missing}")
        self._key, self._secret, self._pass = (env["OKX_DEMO_API_KEY"], env["OKX_DEMO_API_SECRET"],
                                               env["OKX_DEMO_API_PASSPHRASE"])
        self.base_url, self.timeout = base_url, timeout

    def headers(self, method: str, path: str, body: str = "", timestamp: str | None = None) -> dict:
        ts = timestamp or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.") + f"{pd.Timestamp.now(tz='UTC').microsecond // 1000:03d}Z"
        return {"OK-ACCESS-KEY": self._key, "OK-ACCESS-SIGN": okx_signature(self._secret, ts, method, path, body),
                "OK-ACCESS-TIMESTAMP": ts, "OK-ACCESS-PASSPHRASE": self._pass, "Content-Type": "application/json",
                "User-Agent": _USER_AGENT, **self.SIMULATED}

    def _request(self, method: str, path: str, params: dict | None = None, body: dict | None = None):
        full = path + (f"?{urlencode(params)}" if params else "")
        payload = json.dumps(body) if body is not None else ""
        req = urllib.request.Request(self.base_url + full, data=payload.encode() if payload else None, method=method,
                                     headers=self.headers(method, full, payload))
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            out = json.load(resp)
        if str(out.get("code")) != "0":
            raise RuntimeError(f"OKX demo error {out.get('code')}: {out.get('msg')}")
        return out.get("data", [])

    def fee_rates(self, instrument: str) -> dict:
        """Account fee rates of a spot instrument (``GET /api/v5/account/trade-fee``; OKX reports them negative)."""
        d = self._request("GET", "/api/v5/account/trade-fee", {"instType": "SPOT", "instId": instrument})[0]
        return {"taker_bps": abs(float(d["taker"])) * 1e4, "maker_bps": abs(float(d["maker"])) * 1e4, "raw": d}

    def account_instruments(self, instruments) -> dict:
        """Instruments this account can trade (``GET /api/v5/account/instruments``) with their rules."""
        want = set(instruments)
        return {d["instId"]: {"lot": float(d["lotSz"]), "min_size": float(d["minSz"]), "tick": float(d["tickSz"]),
                              "max_market_quote": float(d["maxMktAmt"]) if d.get("maxMktAmt") else float("inf"),
                              "state": d.get("state")}
                for d in self._request("GET", "/api/v5/account/instruments", {"instType": "SPOT"}) if d["instId"] in want}

    def place_market_order(self, instrument: str, side: str, size: str, *, quote_size: bool) -> dict:
        """A **demo** spot market order (``tgtCcy``: ``quote_ccy`` = ``size`` in quote currency, ``base_ccy`` = in
        base).  Only ever sent with the simulated-trading header."""
        if side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        body = {"instId": instrument, "tdMode": "cash", "side": side, "ordType": "market", "sz": str(size),
                "tgtCcy": "quote_ccy" if quote_size else "base_ccy"}
        return self._request("POST", "/api/v5/trade/order", body=body)[0]
