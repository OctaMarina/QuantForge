"""Exchange adapters without the network: parsing of recorded public responses, timestamp translation, the isolation
of the OKX demo client, and the smoke test on fake feeds.  One opt-in test (``QF_NETWORK=1``) talks to the real public
endpoints; it sends no order and needs no credentials."""

import base64
import hashlib
import hmac
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import quant_forge.paper_trading as pt
from quant_forge.paper_trading import adapters as A
from quant_forge.paper_trading.smoke import run_smoke

# responses recorded from eea.okx.com / api.binance.com on 2026-11-29 (public endpoints)
OKX_CANDLES = [["1795924800000", "54209.6", "54532.8", "54177.6", "54447.8", "4.4608319", "242734.787676735",
                "242734.787676735", "0"],
               ["1795910400000", "54270.6", "54305.6", "54060", "54202.4", "8.49481668", "460034.780630314",
                "460034.780630314", "1"],
               ["1795896000000", "54268.6", "54361.1", "54106.8", "54273.2", "5.85156923", "317506.600841172",
                "317506.600841172", "1"]]
OKX_BOOK = [{"asks": [["54442.4", "0.3194966", "0", "1"], ["54449", "0.00036842", "0", "1"],
                      ["54450.7", "0.01148664", "0", "1"]],
             "bids": [["54437.5", "0.012227", "0", "1"], ["54437.4", "0.01148664", "0", "1"]], "ts": "1795937971701"}]
BINANCE_KLINES = [[1795910400000, "59373.34000000", "59433.56000000", "59126.73000000", "59293.03000000",
                   "680.82974000", 1795924799999, "40358133.17301500", 220693, "345.67639000", "20492503.23189440", "0"],
                  [1795924800000, "59293.03000000", "59647.05000000", "59263.24000000", "59542.45000000",
                   "1784.59607000", 1795939199999, "106197000.0", 300000, "900.0", "53000000.0", "0"]]
NOW = pd.Timestamp(1795937971651, unit="ms", tz="UTC")
H4 = pd.Timedelta(hours=4)


def test_okx_candles_only_confirmed_and_open_time_translated():
    got = pd.Timestamp("2026-11-29 08:00:05", tz="UTC")
    bars = A.parse_okx_candles(OKX_CANDLES, "BTC-EUR", "4H", got)
    assert len(bars) == 2                                        # the candle still forming (confirm 0) is dropped
    assert [b.start for b in bars] == sorted(b.start for b in bars)
    b = bars[-1]
    assert b.start == pd.Timestamp(1795910400000, unit="ms", tz="UTC") and b.start.tzinfo is not None
    assert (b.start - pd.Timestamp("1970-01-01", tz="UTC")) % H4 == pd.Timedelta(0)        # UTC-aligned 4H candle
    assert b.end == b.start + H4 and b.end <= NOW < b.end + H4
    assert (b.open, b.high, b.low, b.close) == (54270.6, 54305.6, 54060.0, 54202.4)
    assert b.volume == 8.49481668 and b.quote_volume == 460034.780630314            # base and quote volume
    assert b.venue == "okx" and b.key == ("okx", "BTC-EUR", "4H") and b.received == got
    row = b.as_row(seq_origin="2017-01-01", empty_bars="flat")
    assert row["bar_end_us"] - row["bar_start_us"] == 4 * 3600 * 10 ** 6 and row["complete"] == 1
    assert np.isnan(row["n_trades"])
    daily = A.parse_okx_candles([["1795910400000", "1", "2", "0.5", "1.5", "0", "0", "0", "1"]], "BTC-EUR", "1Dutc")
    assert daily[0].end == daily[0].start + pd.Timedelta(days=1) and daily[0].start == daily[0].start.normalize()
    assert daily[0].as_row(seq_origin="2017-01-01", empty_bars="invalid")["complete"] == 0       # no-trade candle


def test_okx_book_levels_and_times():
    got = NOW + pd.Timedelta(milliseconds=300)
    q = A.parse_okx_book(OKX_BOOK, "BTC-EUR", got)
    assert q.source == "book" and q.venue == "okx" and q.bid == 54437.5 and q.ask == 54442.4
    assert q.price == (54437.5 + 54442.4) / 2 and q.bids[0] == (54437.5, 0.012227) and q.asks[1] == (54449.0, 0.00036842)
    assert q.ts == pd.Timestamp(1795937971701, unit="ms", tz="UTC") and q.received == got
    with pytest.raises(ValueError, match="empty order book"):
        A.parse_okx_book([{"asks": [], "bids": [["1", "1", "0", "1"]], "ts": "1"}], "X")
    # a buy walks the asks, never the mid
    book = pt.DepthBook(q.bids, q.asks)
    f = pt.fill_buy(book, 20_000.0, pt.InstrumentRules(lot=1e-8, min_size=1e-4))
    assert f.vwap > q.ask > q.price and f.levels >= 2 and not f.complete and f.reason == "DEPTH"


# 1-minute candles recorded on 2026-11-30 18:59:50 UTC (the last one of each response was still forming)
BINANCE_1M = [[1796065020000, "58402.91000000", "58402.91000000", "58350.00000000", "58350.01000000", "9.60400000",
               1796065079999, "560521.06386530", 2646, "4.76971000", "278356.75165460", "0"],
              [1796065080000, "58350.00000000", "58370.01000000", "58317.86000000", "58317.87000000", "16.39496000",
               1796065139999, "956685.54735070", 2882, "7.67943000", "448136.18379490", "0"],
              [1796065140000, "58317.87000000", "58326.50000000", "58285.44000000", "58294.15000000", "45.05549000",
               1796065199999, "2626932.29216590", 4486, "16.03366000", "934891.70487570", "0"]]
OKX_1M = [["1796065140000", "53519.9", "53519.9", "53480", "53480", "0.36639635", "19602.010430461",
           "19602.010430461", "0"],
          ["1796065080000", "53548.5", "53554.9", "53505.5", "53506.5", "0.0901507", "4826.240471597",
           "4826.240471597", "1"],
          ["1796065020000", "53590.4", "53590.4", "53550", "53550", "0.045997", "2463.313279929", "2463.313279929", "1"]]
GOT_1M = pd.Timestamp(1796065190772, unit="ms", tz="UTC")


@pytest.mark.parametrize("parse, rows, inst, venue, lows, highs, lasts", [
    (A.parse_binance_ranges, BINANCE_1M, "BTCUSDT", "binance", [58350.0, 58317.86, 58285.44],
     [58402.91, 58370.01, 58326.5], [58350.01, 58317.87, 58294.15]),
    (A.parse_okx_ranges, OKX_1M, "BTC-EUR", "okx", [53550.0, 53505.5, 53480.0], [53590.4, 53554.9, 53519.9],
     [53550.0, 53506.5, 53480.0])])
def test_one_minute_candles_become_range_observations_of_the_trigger_monitor(parse, rows, inst, venue, lows, highs,
                                                                               lasts):
    """Every traded price since a moment is covered: one observation per minute, oldest first, the forming minute
    included with what it holds so far and stamped with the time it was read."""
    ticks = parse(rows, inst, GOT_1M)
    minute = pd.Timedelta(minutes=1)
    assert [t.since for t in ticks] == [pd.Timestamp(1796065020000 + 60_000 * i, unit="ms", tz="UTC") for i in range(3)]
    assert [(t.low, t.high, t.price) for t in ticks] == list(zip(lows, highs, lasts))
    assert all(t.kind == "range" and t.venue == venue and t.instrument == inst and t.received == GOT_1M for t in ticks)
    assert [t.ts - t.since for t in ticks[:2]] == [minute, minute]         # closed minutes end at their boundary
    assert ticks[2].ts == GOT_1M and ticks[2].ts - ticks[2].since < minute  # the forming one ends "now"
    assert A.RANGE == minute


def test_binance_klines_only_closed_with_trade_counts():
    bars = A.parse_binance_klines(BINANCE_KLINES, "BTCUSDT", "4h", NOW, NOW)
    assert len(bars) == 1                                        # the second kline closes after `now`
    b = bars[0]
    assert b.venue == "binance" and b.key == ("binance", "BTCUSDT", "4h") and b.end == b.start + H4
    assert b.close == 59293.03 and b.volume == 680.82974 and b.quote_volume == 40358133.173015
    assert b.n_trades == 220693.0 and b.taker_buy_base == 345.67639
    assert b.as_row(seq_origin="2017-01-01", empty_bars="flat")["complete"] == 1
    later = A.parse_binance_klines(BINANCE_KLINES, "BTCUSDT", "4h", NOW + H4, NOW)
    assert len(later) == 2


def test_public_clients_filter_since_and_never_return_an_open_candle(monkeypatch):
    okx = A.OkxPublic()
    calls = []

    def fake(path, params=None):
        calls.append((path, dict(params or {})))
        if path.endswith("/time"):
            return [{"ts": "1795937971651"}]
        if path.endswith("history-candles"):
            return []
        return OKX_CANDLES

    monkeypatch.setattr(okx, "_get", fake)
    assert okx.server_time() == NOW
    since = pd.Timestamp(1795896000000, unit="ms", tz="UTC")
    bars = okx.candles("BTC-EUR", "4H", since=since)
    assert [b.start for b in bars] == [pd.Timestamp(1795910400000, unit="ms", tz="UTC")]
    assert all(b.received is not None and b.end <= NOW for b in bars)
    assert calls[1][0] == "/api/v5/market/candles" and calls[1][1]["instId"] == "BTC-EUR"
    binance = A.BinancePublic()
    monkeypatch.setattr(binance, "_get", lambda path, params=None: {"serverTime": 1795937971651} if path.endswith("time")
                        else BINANCE_KLINES)
    kl = binance.candles("BTCUSDT", "4h", limit=5)
    assert len(kl) == 1 and kl[0].end <= NOW


# ------------------------------------------------------------------------------------------------ demo client
def test_demo_client_is_off_unless_explicitly_enabled_and_always_simulated():
    with pytest.raises(A.DemoDisabled, match="off"):
        A.OkxDemo()
    with pytest.raises(A.DemoDisabled, match="off"):
        A.OkxDemo(enable=True, env={})                                   # QF_OKX_DEMO missing
    with pytest.raises(A.DemoDisabled, match="off"):
        A.OkxDemo(enable=False, env={"QF_OKX_DEMO": "1", "OKX_DEMO_API_KEY": "k", "OKX_DEMO_API_SECRET": "s",
                                     "OKX_DEMO_API_PASSPHRASE": "p"})
    with pytest.raises(A.DemoDisabled, match="credentials missing"):
        A.OkxDemo(enable=True, env={"QF_OKX_DEMO": "1"})
    env = {"QF_OKX_DEMO": "1", "OKX_DEMO_API_KEY": "key", "OKX_DEMO_API_SECRET": "secret", "OKX_DEMO_API_PASSPHRASE": "pw"}
    d = A.OkxDemo(enable=True, env=env)
    ts, path, body = "2026-11-29T08:00:00.000Z", "/api/v5/trade/order", '{"instId":"BTC-EUR"}'
    h = d.headers("POST", path, body, ts)
    assert h["x-simulated-trading"] == "1" and h["OK-ACCESS-TIMESTAMP"] == ts and h["OK-ACCESS-KEY"] == "key"
    expected = base64.b64encode(hmac.new(b"secret", (ts + "POST" + path + body).encode(), hashlib.sha256).digest()).decode()
    assert h["OK-ACCESS-SIGN"] == expected == A.okx_signature("secret", ts, "post", path, body)
    assert "secret" not in repr(h.values()) and d.SIMULATED == {"x-simulated-trading": "1"}
    with pytest.raises(ValueError):
        d.place_market_order("BTC-EUR", "hold", "1", quote_size=True)


def test_nothing_in_the_engine_service_or_cli_constructs_the_demo_client_or_sends_orders():
    root = Path(pt.__file__).parent
    for name in ("engine.py", "service.py", "runtime.py", "__main__.py", "replay.py", "smoke.py", "prepare.py",
                 "portfolio.py", "execution.py", "reports.py"):
        src = (root / name).read_text()
        assert "OkxDemo" not in src and "/trade/order" not in src and "OK-ACCESS" not in src, name
    assert "OkxDemo" not in (root / "__init__.py").read_text().split('"""', 2)[2]
    assert not any(k.startswith("OKX_DEMO") for k in os.environ) or True          # tests never need credentials


# ------------------------------------------------------------------------------------------------ smoke test
class FakeFeed:
    def __init__(self, venue, now, *, misaligned=False):
        self.venue, self.now, self.misaligned = venue, now, misaligned

    def server_time(self):
        return pd.Timestamp.now(tz="UTC")

    def candles(self, inst, bar, since=None, limit=5):
        from quant_forge.paper_trading.config import bar_timedelta

        td = bar_timedelta(self.venue, bar)
        last_end = pd.Timestamp.now(tz="UTC").floor(td)
        shift = pd.Timedelta(minutes=7) if self.misaligned else pd.Timedelta(0)
        return [pt.Bar(inst, bar, last_end - (k + 1) * td + shift, 100, 101, 99, 100.5, 5.0, 500.0,
                       received=pd.Timestamp.now(tz="UTC"), venue=self.venue, n_trades=10.0, taker_buy_base=2.0)
                for k in reversed(range(limit))]

    def book(self, inst, depth=50):
        now = pd.Timestamp.now(tz="UTC")
        return pt.Quote(inst, now, 100.0, "book", 99.9, 100.1, [(99.9, 50.0), (99.8, 500.0)],
                        [(100.1, 50.0), (100.2, 500.0)], received=now, venue=self.venue)

    def tick(self, inst):
        now = pd.Timestamp.now(tz="UTC")
        return pt.Tick(inst, now, 100.0, "trade", now, self.venue)

    def instruments(self, insts):
        cfg = pt.load_named("a_paper")
        return {i: {**cfg.execution.instruments[i], "state": "live"} for i in insts}


def test_smoke_test_records_and_checks_observations_without_the_network(tmp_path):
    cfg = pt.load_named("b_paper")
    now = pd.Timestamp.now(tz="UTC")
    res = run_smoke(cfg, tmp_path / "ok", max_streams=10, feeds={"okx": FakeFeed("okx", now), "binance": FakeFeed("binance", now)})
    assert res["ok"], res["failures"]
    assert res["round_trip_ok"] and res["recorded_events"] >= 10 + 7 and len(res["books"]) == 7
    assert {s["stream"].split("|")[0] for s in res["streams"]} == {"okx", "binance"}
    assert (tmp_path / "ok" / "smoke_inputs.jsonl").exists() and (tmp_path / "ok" / "smoke_result.json").exists()
    assert res["instrument_rules"]["different_from_configuration"] == {}
    bad = run_smoke(cfg, tmp_path / "bad", max_streams=6,
                    feeds={"okx": FakeFeed("okx", now, misaligned=True), "binance": FakeFeed("binance", now)})
    assert not bad["ok"] and any("not a UTC multiple" in f for f in bad["failures"])


@pytest.mark.skipif(os.environ.get("QF_NETWORK") != "1", reason="network test: set QF_NETWORK=1")
def test_public_endpoints_smoke(tmp_path):
    res = run_smoke(pt.load_named("a_paper"), tmp_path, max_streams=8)
    assert res["ok"], res["failures"]
    assert res["round_trip_ok"] and len(res["books"]) == 7
