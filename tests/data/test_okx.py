"""quant_forge.data.okx: candle frames, bar conversion (same columns as Binance klines), cache semantics."""

import numpy as np
import pandas as pd
import pytest

from quant_forge.data import klines_to_bars, okx
from tests.synthetic import H4_MS, make_klines


def okx_candles(n=60, start="2020-01-01", interval_ms=H4_MS, seed=0):
    k = make_klines(n, start=start, seed=seed, interval_ms=interval_ms)
    return pd.DataFrame({"ts": k["open_time"].astype("int64"), "open": k["open"], "high": k["high"], "low": k["low"],
                         "close": k["close"], "volume": k["volume"], "volume_ccy": k["quote_volume"],
                         "volume_quote": k["quote_volume"], "confirm": 1})


def test_bar_codes():
    assert okx.okx_bar_timedelta("4H") == pd.Timedelta(hours=4)
    assert okx.okx_bar_timedelta("1Dutc") == pd.Timedelta(days=1)
    for bad in ("1D", "6H", "12H", "1W"):           # UTC+8 bars are rejected
        with pytest.raises(ValueError):
            okx.okx_bar_timedelta(bad)


def test_candles_to_bars_matches_kline_layout():
    c = okx_candles(60)
    c.loc[7, "volume"] = 0.0                        # OKX fills a no-trade candle with the previous close
    bars = okx.okx_candles_to_bars(c, bar="4H", warmup_days=1, end="2020-01-08")
    ref = klines_to_bars(make_klines(60), bar="4h", warmup_days=1, end="2020-01-08")
    assert list(bars.columns) == list(ref.columns)
    assert bars["n_trades"].isna().all() and bars["taker_buy_base"].isna().all()
    assert bars["bar_start"].iloc[0] == pd.Timestamp("2020-01-02", tz="UTC")
    assert (bars["bar_end_us"] - bars["bar_start_us"] == 4 * 3600 * 10 ** 6).all()
    assert bars["complete"].eq(1).all()                             # default: the published flat bar stays valid
    np.testing.assert_allclose(bars["quote_volume"].to_numpy(), ref["quote_volume"].to_numpy())
    strict = okx.okx_candles_to_bars(c, bar="4H", warmup_days=1, end="2020-01-08", empty_bars="invalid")
    assert strict["complete"].eq((strict["volume"] > 0).astype(int)).all() and strict["complete"].eq(0).sum() == 1
    with pytest.raises(ValueError):
        okx.okx_candles_to_bars(c, bar="4H", empty_bars="drop")


def test_misaligned_candles_rejected():
    c = okx_candles(10)
    c["ts"] += 3600 * 1000
    with pytest.raises(ValueError):
        okx.okx_candles_to_bars(c, bar="4H", warmup_days=0)


def test_missing_candle_jumps_bar_seq():
    c = okx_candles(30).drop(index=[5, 6]).reset_index(drop=True)
    bars = okx.okx_candles_to_bars(c, bar="4H", warmup_days=0)
    assert np.diff(bars["bar_seq"]).max() == 3


def test_load_okx_candles_cache_and_marker(tmp_path):
    full = okx_candles(100)
    calls = []

    def fetcher(inst, bar, start, end, base_url):
        calls.append((pd.Timestamp(start), pd.Timestamp(end)))
        s, e = int(pd.Timestamp(start).value // 10 ** 6), int(pd.Timestamp(end).value // 10 ** 6)
        return full.loc[(full["ts"] >= s) & (full["ts"] < e)].reset_index(drop=True)

    end1 = pd.to_datetime(int(full["ts"].iloc[50]), unit="ms", utc=True)
    a = okx.load_okx_candles("X-EUR", "4H", end=end1, start="2019-12-01", cache_dir=tmp_path, fetcher=fetcher)
    assert len(a) == 50 and len(calls) == 1
    okx.load_okx_candles("X-EUR", "4H", end=end1, cache_dir=tmp_path, fetcher=fetcher)
    assert len(calls) == 1                                          # complete -> no request
    end2 = pd.to_datetime(int(full["ts"].iloc[-1]), unit="ms", utc=True) + pd.Timedelta(hours=4)
    b = okx.load_okx_candles("X-EUR", "4H", end=end2, cache_dir=tmp_path, fetcher=fetcher)
    assert len(b) == 100 and b["ts"].is_unique and len(calls) == 2
    assert calls[1][0] == end1                                      # resumes after the last cached candle


def test_empty_instrument_is_not_refetched(tmp_path):
    calls = []

    def fetcher(inst, bar, start, end, base_url):
        calls.append(inst)
        return okx._frame([])

    for _ in range(2):
        c = okx.load_okx_candles("NONE-EUR", "1Dutc", end="2026-01-01", cache_dir=tmp_path, fetcher=fetcher)
        assert len(c) == 0
    assert calls == ["NONE-EUR"]                                    # the .end marker records the refresh
    assert len(okx.okx_candles_to_bars(c, bar="1Dutc")) == 0
