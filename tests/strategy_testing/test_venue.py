"""quant_forge.strategy_testing.venue: cross-venue fills (rebase_trades) and signal matching (match_signals)."""

from __future__ import annotations

import numpy as np
import pandas as pd

import quant_forge.strategies as qs
import quant_forge.strategy_testing as qt
from quant_forge.data import klines_to_bars
from tests.synthetic import make_klines

H4 = pd.Timedelta(hours=4)


def venue_pair(n=600, shift=0.002, seed=3):
    """Two venues quoting the same random walk; venue b trades `shift` higher (a constant basis)."""
    ka = make_klines(n, seed=seed, vol=0.02)
    kb = ka.copy()
    for c in ("open", "high", "low", "close"):
        kb[c] = ka[c] * (1 + shift)
    return klines_to_bars(ka, bar="4h", warmup_days=0), klines_to_bars(kb, bar="4h", warmup_days=0)


def raw_run(bars, strategy=qs.Strategies.DONCHIAN_BREAKOUT_CONTINUATION):
    return qs.run_strategy(bars, strategy, fee_bps=0, slippage_ticks=0)


def test_rebase_on_identical_bars_reproduces_the_ledger():
    a, _ = venue_pair()
    raw = raw_run(a)
    assert len(raw.trades) > 3
    re = qt.rebase_trades(raw.trades, a)
    assert re.attrs["rebase_report"]["kept"] == len(raw.trades)
    w = (a.index[0], a.index[-1] + H4)
    l0 = qt.build_ledger(raw.trades, a, "directional", window=w, costs=qt.BASE_COSTS)
    l1 = qt.build_ledger(re, a, "directional", window=w, costs=qt.BASE_COSTS)
    np.testing.assert_allclose(l0.equity.to_numpy(), l1.equity.to_numpy())
    np.testing.assert_allclose(l0.trades["net_pnl"].to_numpy(float), l1.trades["net_pnl"].to_numpy(float))


def test_rebase_uses_exec_prices_at_signal_times():
    a, b = venue_pair(shift=0.01)
    raw = raw_run(a)
    re = qt.rebase_trades(raw.trades, b)
    closed = re[re.trade_status == "closed"]
    np.testing.assert_allclose(closed["entry_price"], closed["signal_entry_price"] * 1.01)
    np.testing.assert_allclose(closed["exit_price"], closed["signal_exit_price"] * 1.01)
    assert (closed["entry_time"] == closed["signal_entry_time"]).all()
    assert (re["entry_delay"] == pd.Timedelta(0)).all()


def test_missing_exec_bar_delays_the_fill_and_late_listing_drops_trades():
    a, b = venue_pair()
    raw = raw_run(a)
    t0 = raw.trades.iloc[2]
    b2 = b[b["bar_start"] != t0["entry_time"]]                     # exec venue has no bar at the fill time
    re = qt.rebase_trades(raw.trades, b2)
    r = re.set_index("trade_id").loc[int(t0["trade_id"])]
    assert r["entry_time"] == t0["entry_time"] + H4 and r["entry_delay"] == H4
    late = b[b["bar_start"] > raw.trades.iloc[1]["decision_time"]]  # exec venue lists after the second trade
    re2 = qt.rebase_trades(raw.trades, late)
    assert re2.attrs["rebase_report"]["before_exec_history"] >= 2
    assert re2["decision_time"].min() >= late["bar_start"].iloc[0]


def test_fill_price_override():
    a, b = venue_pair()
    raw = raw_run(a)
    t = raw.trades.iloc[0]
    fp = pd.Series({t["entry_time"]: 123.0})
    re = qt.rebase_trades(raw.trades, b, fill_prices=fp)
    assert re.iloc[0]["entry_price"] == 123.0
    assert re.iloc[1]["entry_price"] != 123.0


def test_match_signals_categories():
    t = pd.Timestamp("2024-01-01", tz="UTC")
    a = [t, t + 10 * H4, t + 30 * H4, t + 50 * H4]
    b = [t, t + 12 * H4, t + 40 * H4]
    m = qt.match_signals(a, b, bar=H4, tolerance=3, labels=("bin", "okx"),
                         valid_b=[t + k * H4 for k in range(0, 45)])
    cats = m["category"].value_counts().to_dict()
    assert cats == {"same bar": 1, "delayed": 1, "bin only": 1, "okx without data": 1, "okx only": 1}
    d = m[m.category == "delayed"].iloc[0]
    assert d["lag_bars"] == 2 and d["leader"] == "bin first"
    s = qt.signal_match_summary(m, labels=("bin", "okx"))
    assert s["events"] == 5 and s["same bar"] == 1 and s["bin first"] == 1


def test_match_signals_one_to_one():
    t = pd.Timestamp("2024-01-01", tz="UTC")
    m = qt.match_signals([t + H4, t + 2 * H4], [t + 2 * H4 + H4], bar=H4, tolerance=3)
    assert (m["category"] == "delayed").sum() == 1 and (m["category"] == "a only").sum() == 1


# ----------------------------------------------------------------------------------------- cross_venue_run (hybrid)
import pytest  # noqa: E402

TEST_OVERRIDES = {"vwap_mean_reversion_2candle": {"min_reward_risk": 0.2, "flat_atr_mult": 5.0}}   # to make it trade


def intraday_pair(factor=0.9, seed=2):
    k = make_klines(12000, seed=seed, interval_ms=30 * 60 * 1000, vol=0.012)
    a = klines_to_bars(k, bar="30min", warmup_days=0)
    b = a.copy()
    for c in ("open", "high", "low", "close"):
        b[c] = a[c] * factor
    return a, b


def spot_kwargs(name):
    return {"fee_bps": 0.0, "slippage_ticks": 0, **qt.strategy_info(name).spot_overrides, **TEST_OVERRIDES.get(name, {})}


@pytest.mark.parametrize("name", qs.list_strategies())
def test_cross_venue_identity_and_scale_invariance(name):
    """Same bars on both sides reproduce the strategy's own run; an execution venue quoting the same path x 0.9 gives the
    same trades at 0.9 x the prices (fails if a price level read by simulate() is missing from PRICE_FEATURES)."""
    a, b = intraday_pair()
    kw = spot_kwargs(name)
    ref = qs.run_strategy(a, name, **kw).trades
    assert len(ref) >= 5, "fixture must exercise the strategy"
    same = qt.cross_venue_run(name, a, a, **kw)
    assert same.aligned_share == 1.0
    cols = ["side", "trade_status", "entry_time", "exit_time", "entry_price", "exit_price", "exit_reason"]
    pd.testing.assert_frame_equal(ref[cols].reset_index(drop=True), same.trades[cols].reset_index(drop=True))
    sc = qt.cross_venue_run(name, a, b, **kw).trades
    pd.testing.assert_frame_equal(ref[["side", "trade_status", "entry_time", "exit_time", "exit_reason"]].reset_index(drop=True),
                                  sc[["side", "trade_status", "entry_time", "exit_time", "exit_reason"]].reset_index(drop=True))
    np.testing.assert_allclose(sc["entry_price"].to_numpy(), 0.9 * ref["entry_price"].to_numpy(), rtol=1e-12)
    closed = ref["trade_status"] == "closed"
    np.testing.assert_allclose(sc.loc[closed, "exit_price"].to_numpy(), 0.9 * ref.loc[closed, "exit_price"].to_numpy(),
                               rtol=1e-12)


def test_cross_venue_signals_from_signal_bars_stops_on_exec_bars():
    """SuperTrend: entries follow the signal venue; a stop is triggered by the execution venue's own low."""
    a, b = intraday_pair(factor=1.0)
    kw = spot_kwargs("supertrend_regime_confluence")
    ref = qs.run_strategy(a, "supertrend_regime_confluence", **kw).trades
    t = ref[ref.exit_reason.isin(["STOP_LOSS", "TAKE_PROFIT", "SHORT_SIGNAL_FLAT", "OPPOSITE_SIGNAL"])].iloc[0]
    b2 = b.copy()
    k = int(t["entry_bar_index"]) + 1                       # a crash on the execution venue right after the entry
    b2.iloc[k, b2.columns.get_loc("low")] = b2["low"].iloc[k] * 0.5
    run = qt.cross_venue_run("supertrend_regime_confluence", a, b2, **kw).trades
    r = run[run.entry_time == t["entry_time"]].iloc[0]
    assert r["exit_reason"] == "STOP_LOSS" and r["exit_time"] <= b2.index[k]
    assert set(run.entry_time) >= set(ref.entry_time[ref.entry_time < t["entry_time"]])


def test_cross_venue_missing_signal_bar_means_no_signal():
    a, b = intraday_pair(factor=1.0)
    kw = spot_kwargs("donchian_breakout_continuation")
    ref = qs.run_strategy(a, "donchian_breakout_continuation", **kw)
    t = ref.trades.iloc[1]
    sig_bar_start = a["bar_start"].iloc[int(t["signal_bar_index"])]
    a2 = a[a["bar_start"] != sig_bar_start]                 # the signal venue has no bar at that decision time
    run = qt.cross_venue_run("donchian_breakout_continuation", a2, b, **kw)
    assert run.aligned_share < 1.0
    assert not (run.trades["decision_time"] == t["decision_time"]).any()
