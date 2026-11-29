"""quant_forge.paper_trading on synthetic OKX-format bars (no market data, no research artifacts needed)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge import sizing as qz
from quant_forge.data.okx import okx_candles_to_bars
from quant_forge.models import PlattCalibrator
from quant_forge.strategy_testing import cross_venue_run

START = pd.Timestamp("2024-01-01", tz="UTC")


def _candles(n, freq, seed, scale=1.0, start=START):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    r = rng.normal(0, 0.012, n) + 0.004 * np.sin(np.arange(n) / 37.0)
    c = 100 * np.exp(np.cumsum(r)) * scale
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.001, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    v = rng.lognormal(3, 0.5, n)
    return pd.DataFrame({"ts": t.as_unit("ns").asi8 // 10 ** 6, "open": o, "high": h, "low": lo, "close": c, "volume": v,
                         "volume_ccy": v * c, "volume_quote": v * c, "confirm": 1})


def _bars(n, freq, bar, seed, scale=1.0):
    return okx_candles_to_bars(_candles(n, freq, seed, scale), bar=bar, warmup_days=0)


@pytest.fixture(scope="module")
def market():
    usdt4 = _bars(2600, "4h", "4H", 1)
    eur4 = _bars(2600, "4h", "4H", 1, scale=0.92)            # same path, other quote (cross-venue)
    eur4["open"] *= 1.0005                                    # opens differ a little between books
    eur1 = _bars(433, "1D", "1Dutc", 2, scale=0.92)
    return {("AAA-USDT", "4H"): usdt4, ("AAA-EUR", "4H"): eur4, ("AAA-EUR", "1Dutc"): eur1}


def _config(inception, cost_bps=10.0):
    hourly = {"AAA": {str(h): 3.0 + h % 5 for h in range(24)}}
    return pt.EngineConfig(
        name="synthetic", assets=("AAA",), panel_assets=("AAA",), inception=inception,
        sleeves=(pt.SleeveConfig("DONCHIAN", "donchian_breakout_continuation", "M", "4H", "USDT", "EUR",
                                 (("fee_bps", 0.0), ("slippage_ticks", 0))),
                 pt.SleeveConfig("RSI", "rsi_cross_above", "M", "1Dutc", "EUR", "EUR",
                                 (("fee_bps", 0.0), ("slippage_ticks", 0)))),
        trading_start={"DONCHIAN": {"AAA": inception.isoformat()}, "RSI": {"AAA": inception.isoformat()}},
        capital_eur=30_000.0, unit_notional_eur=10_000.0,
        cost=pt.CostConfig(fee_bps=cost_bps, book_cost="hourly_table", hourly_bps=hourly, instrument_bps={"AAA": 4.0}),
        model_policy="walk_forward", data_end=None)


class _Features:
    mode = "stub"

    def features(self, asset, quote, bar, t, market=None):
        x = (pd.Timestamp(t).value // 10 ** 9) % 997 / 997.0
        return pd.Series({"raw_close": 100.0, "v_rvol_30d": 0.3 + 0.4 * x, "x1": x})


def _registry():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"v_rvol_30d": rng.uniform(0.2, 0.8, 400), "x1": rng.uniform(0, 1, 400)})
    y = (rng.uniform(size=400) < 0.35 + 0.3 * X["x1"]).astype(int)
    est = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    p = est.predict_proba(X)[:, 1]
    cal = PlattCalibrator().fit(p, y)
    r = np.where(y == 1, 0.04, -0.02)
    k = qz.fit_sizing_constants(cal.predict(p), y, r, X["v_rvol_30d"].to_numpy())
    v = pt.FrozenMetaModel("M", pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2030-01-01", tz="UTC"),
                           pd.Timestamp("2030-01-01", tz="UTC"), "LR-FULL", {"C": 1.0}, ["v_rvol_30d", "x1"], est, cal,
                           None, k, 400)
    return pt.ModelRegistry([v], {"sha256": "synthetic"})


def _engine(cfg, market, journal=None):
    eng = pt.PaperTradingEngine(cfg, _registry(), pt.LiveSignalSource(cfg), _Features(), journal_path=journal)
    eng.warm_start(market)
    return eng


def _events(cfg, market):
    return list(pt.historical_events(market, cfg, start=cfg.inception))


# ------------------------------------------------------------------------------------------------ strategy parity
@pytest.fixture(scope="module")
def replayed(market):
    cfg = _config(pd.Timestamp("2024-08-01", tz="UTC"))
    eng = _engine(cfg, market)
    pt.run_events(eng, _events(cfg, market))
    return cfg, eng


@pytest.mark.parametrize("sleeve", ["DONCHIAN", "RSI"])
def test_engine_decisions_equal_cross_venue_run(market, replayed, sleeve):
    cfg, eng = replayed
    inception = cfg.inception
    s = cfg.sleeve(sleeve)
    ref = cross_venue_run(s.strategy, market[(s.signal_instrument("AAA"), s.bar)],
                          market[(s.exec_instrument("AAA"), s.bar)], **s.params).trades
    ref = ref[ref["decision_time"] >= inception]
    tab = pt.engine_tables(eng.journal.records)["events"]
    tab = tab[tab["sleeve"] == sleeve]
    tab = tab[tab["strategy_entry_time"].notna()]      # an entry decided on the last bar never fills (as in the run)
    assert len(ref) > 3 and len(tab) == len(ref)
    assert list(tab["decision_time"]) == list(pd.to_datetime(ref["decision_time"], utc=True))
    assert list(tab["strategy_entry_price"]) == list(ref["entry_price"])
    closed = ref["trade_status"].eq("closed").to_numpy()
    assert list(tab["exit_decision_time"][closed]) == list(pd.to_datetime(ref["exit_decision_time"], utc=True)[closed])
    assert np.allclose(tab["strategy_exit_price"][closed], ref["exit_price"][closed], rtol=0, atol=0)
    pos = pt.engine_tables(eng.journal.records)["positions"]
    u = pos[(pos["policy"] == "U") & pos["event_id"].isin(tab["event_id"])]
    assert np.array_equal(u["entry_price"].to_numpy(), tab["strategy_entry_price"].to_numpy())


def test_fills_costs_and_cash(replayed):
    cfg, eng = replayed
    for f in eng.journal.frame("fill").to_dict("records"):
        hour = pd.Timestamp(f["time"]).hour
        assert f["book_bps"] == 3.0 + hour % 5 and f["fee_bps"] == 10.0
        base = f["notional"] if f["action"] == "entry" else f["value"]
        assert abs(f["fee"] - 1e-3 * base) < 1e-9
    for p in eng.portfolios.values():          # cash identity: capital + realised PnL - open entry outlays
        open_out = sum(x.notional + x.entry_fee + x.entry_book for x in p.positions.values())
        assert abs(p.cash - (p.capital + p.realized - open_out)) < 1e-6


def test_allocation_pro_rata():
    sc, room, tot, w = pt.allocate_group([1.0, 3.0], committed=12.0, budget=14.0)
    assert room == 2.0 and tot == 4.0 and sc == 0.5 and w == [0.5, 1.5]
    assert pt.allocate_group([1.0], 14.0, 14.0)[3] == [0.0]
    assert pt.allocate_group([1.0, 1.0], 0.0, 14.0)[0] == 1.0


# ------------------------------------------------------------------------------------------------ restart
def test_restart_and_duplicates_reproduce_uninterrupted_run(market, tmp_path):
    cfg = _config(pd.Timestamp("2024-12-01", tz="UTC"))
    ev = _events(cfg, market)
    a = _engine(cfg, market)
    pt.run_events(a, ev)
    k = next(i for i, e in enumerate(ev) if e[0] == "barrier" and e[1] >= pd.Timestamp("2025-01-15", tz="UTC"))
    b = _engine(cfg, market)
    pt.run_events(b, ev[:k + 1])
    n = len(b.journal.records)
    b.save_state(tmp_path / "state")
    c = pt.PaperTradingEngine.load_state(tmp_path / "state", cfg, _registry(), pt.LiveSignalSource(cfg), _Features())
    bar = next(e[1] for e in reversed(ev[:k]) if e[0] == "bar")
    assert c.on_bar(bar) == "duplicate"
    assert c.on_barrier(ev[k][1]) == []
    pt.run_events(c, ev[k + 1:])
    keep = {"order", "fill", "allocation", "snapshot", "decision_entry", "decision_exit"}
    ra = [{k_: v for k_, v in r.items() if k_ != "seq"} for r in a.journal.records[n:] if r["type"] in keep]
    rc = [{k_: v for k_, v in r.items() if k_ != "seq"} for r in c.journal.records[n:] if r["type"] in keep]
    assert len(ra) == len(rc) > 0
    assert pd.DataFrame(ra).astype(str).equals(pd.DataFrame(rc).astype(str))
    for p in cfg.policies:
        assert a.portfolios[p].cash == c.portfolios[p].cash


def test_config_roundtrip_and_conflicts(market, tmp_path):
    cfg = _config(pd.Timestamp("2025-03-01", tz="UTC"))
    path = cfg.save(tmp_path / "c.json")
    again = pt.load_config(path)
    assert again.fingerprint() == cfg.fingerprint() and again == cfg
    eng = _engine(cfg, market)
    ev = _events(cfg, market)
    bar = next(e[1] for e in ev if e[0] == "bar")
    eng.on_bar(bar)
    assert eng.on_bar(dataclasses.replace(bar, close=bar.close * 1.01)) == "conflict"
    other = cfg.replace(capital_eur=1.0)
    eng.save_state(tmp_path / "s")
    with pytest.raises(ValueError):
        pt.PaperTradingEngine.load_state(tmp_path / "s", other, _registry(), pt.LiveSignalSource(other), _Features())


def test_gap_policy_raise(market):
    cfg = _config(pd.Timestamp("2025-03-01", tz="UTC")).replace(gap_policy="raise")
    eng = _engine(cfg, market)
    bars = [e[1] for e in _events(cfg, market) if e[0] == "bar" and e[1].key == ("AAA-EUR", "4H")]
    eng.on_bar(bars[0])
    with pytest.raises(pt.GapError):
        eng.on_bar(bars[2])


def test_book_walk_and_quote_fill():
    assert pt.book_walk_bps([(100.0, 1000.0)], 10_000, 99.95) == pytest.approx((100 / 99.95 - 1) * 1e4)
    assert pt.book_walk_bps([(100.0, 1.0)], 10_000, 99.95) == np.inf
    cm = pt.CostModel(pt.CostConfig(fee_bps=10, book_cost="order_book", instrument_bps={"AAA": 4.0}))
    q = pt.Quote("AAA-EUR", START, 100.0, bid=99.9, ask=100.1, asks=[(100.1, 50), (100.3, 1000)])
    bps, how = cm.book_bps("AAA", START, q, 10_000, +1)
    assert how == "order_book" and 10 < bps < 30
    assert cm.book_bps("AAA", START, pt.Quote("AAA-EUR", START, 100.0), 10_000, +1) == (4.0, "hourly_table")


def test_live_feature_cache_separates_bar_types():
    """A 1Dutc and a 4H decision at the same 00:00 must not share cached own-family features."""
    t = pd.Timestamp("2024-06-01", tz="UTC")
    usdt4 = {"AAA": _bars(1500, "4h", "4H", 3), "BTC": _bars(1500, "4h", "4H", 4)}
    usdt1 = {"AAA": _bars(250, "1D", "1Dutc", 5), "BTC": _bars(250, "1D", "1Dutc", 6)}
    cache: dict = {}
    r4 = pt.okx_meta_features_at(t, "AAA", "USDT", usdt4, None, panel_from=START, own_cache=cache, cache_tag="4H")
    r1 = pt.okx_meta_features_at(t, "AAA", "USDT", usdt1, None, panel_from=START, own_cache=cache, cache_tag="1Dutc")
    r1_fresh = pt.okx_meta_features_at(t, "AAA", "USDT", usdt1, None, panel_from=START)
    assert len(cache) == 4
    assert r1.equals(r1_fresh) and not r1.equals(r4)
