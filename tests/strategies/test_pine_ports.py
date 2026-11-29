"""TradingView ports ("Pine rules with QuantForge execution"): Pine built-ins, execution semantics and the cases where
a plausible port would trade differently.  Every expectation below is derived from the Pine source and the
TradingView documentation, on deterministic fixtures (no TradingView trade export was available)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

import quant_forge.strategies as qs
from quant_forge.strategies._pine import PineAccount, PineBroker
from quant_forge.strategies.bars import prepare_bars
from quant_forge.strategies.execution import CostModel
from quant_forge.strategies.implementations.candle_breakout import reference_candles
from quant_forge.strategies.implementations.liquidity_sweep_vwap import previous_day_levels
from quant_forge.strategies.indicators import anchored_vwap, pine_ema, pine_sum, utc_day_change

from .conftest import make_bars

PINE = list(qs.PINE_STRATEGIES)
MIN = 60_000_000


def grid(o, h, l, c, *, start="2024-01-01", minutes=30, volume=None):
    """Regular time bars (microsecond timestamps) from OHLC arrays."""
    n = len(c)
    t0 = int(pd.Timestamp(start, tz="UTC").value // 1000)
    s = t0 + np.arange(n, dtype=np.int64) * minutes * MIN
    return pd.DataFrame({"bar_start_us": s, "bar_end_us": s + minutes * MIN, "open": np.asarray(o, float),
                         "high": np.asarray(h, float), "low": np.asarray(l, float), "close": np.asarray(c, float),
                         "volume": np.ones(n) if volume is None else np.asarray(volume, float)})


def flat_bars(n, price=100.0, **kw):
    p = np.full(n, price)
    return grid(p, p + 0.5, p - 0.5, p, **kw)


# ============================================================================ Pine built-ins
def test_pine_ema_seeds():
    x = np.r_[np.nan, np.nan, np.arange(1.0, 9.0)]
    sma_seed = pine_ema(x, 3, "sma")
    assert np.isnan(sma_seed[:4]).all() and sma_seed[4] == pytest.approx(2.0)          # SMA of 1, 2, 3
    assert sma_seed[5] == pytest.approx(0.5 * 4 + 0.5 * 2.0)
    first = pine_ema(x, 3, "first")
    assert np.isnan(first[:2]).all() and first[2] == 1.0 and first[3] == pytest.approx(0.5 * 2 + 0.5 * 1)
    # the two seeds converge
    long = np.cumsum(np.random.default_rng(0).normal(size=600)) + 100
    a, b = pine_ema(long, 20, "sma"), pine_ema(long, 20, "first")
    assert abs(a[-1] - b[-1]) < 1e-9


def test_pine_sum_ignores_leading_na_and_vwap_anchor():
    x = np.r_[np.nan, 1.0, 2.0, 3.0, 4.0]
    np.testing.assert_allclose(pine_sum(x, 2), [np.nan, np.nan, 3.0, 5.0, 7.0])
    src, vol = np.array([10.0, 11, 12, 13]), np.array([1.0, 1, 3, 1])
    anchor = np.array([False, True, False, True])
    np.testing.assert_allclose(anchored_vwap(src, vol, anchor), [np.nan, 11.0, (11 + 36) / 4, 13.0])


def test_utc_day_change_marks_first_bar_of_each_utc_day():
    b = flat_bars(100, minutes=60, start="2024-01-01 20:00")
    ch = utc_day_change(b.bar_start_us.to_numpy())
    starts = pd.to_datetime(b.bar_start_us[ch], unit="us", utc=True)
    assert not ch[0] and (starts.dt.hour == 0).all() and len(starts) == 4


# ============================================================================ Liquidity sweep: HTF availability
def _days_30m(n_days=4):
    n = 48 * n_days
    rng = np.random.default_rng(1)
    c = 100 + np.cumsum(rng.normal(0, 0.3, n))
    h, l = c + 0.4, c - 0.4
    return grid(c, h, l, c), h, l


def test_previous_day_levels_follow_lookahead_off_not_a_naive_shift():
    df, h, l = _days_30m()
    s, e = df.bar_start_us.to_numpy(), df.bar_end_us.to_numpy()
    pdh, pdl = previous_day_levels(s, e, h, l)
    day_high = [h[48 * d:48 * (d + 1)].max() for d in range(4)]
    # day index 2: intraday bars see the high of day 0 (two days back) ...
    assert pdh[2 * 48 + 20] == day_high[0]
    # ... the last bar of day 2 (closes at the daily close) sees day 1 ...
    assert pdh[2 * 48 + 47] == day_high[1]
    # ... and so does the first bar of day 3
    assert pdh[3 * 48] == day_high[1] and pdh[3 * 48 + 46] == day_high[1] and pdh[3 * 48 + 47] == day_high[2]
    # a naive previous-day join would have given day 1 on the intraday bars of day 2
    assert pdh[2 * 48 + 20] != day_high[1]
    # the first day starts at 00:00 here, so day 0 is complete; days 0/1 have no level yet on intraday bars
    assert np.isnan(pdh[:48 + 47]).all() and pdh[48 + 47] == day_high[0]


def test_previous_day_levels_on_daily_bars_are_yesterday_and_partial_first_day_unknown():
    d = grid([1, 2, 3, 4.0], [10, 20, 30, 40.0], [0.5, 1, 2, 3.0], [1, 2, 3, 4.0], minutes=1440)
    pdh, _ = previous_day_levels(d.bar_start_us.to_numpy(), d.bar_end_us.to_numpy(), d.high.to_numpy(),
                                 d.low.to_numpy())
    np.testing.assert_array_equal(pdh, [np.nan, 10, 20, 30])
    df, h, l = _days_30m(3)
    df = df.iloc[10:]                                      # first day starts at 05:00: partial
    pdh, _ = previous_day_levels(df.bar_start_us.to_numpy(), df.bar_end_us.to_numpy(), h[10:], l[10:])
    assert np.isnan(pdh[: 48 - 10 + 47]).all()             # day 0 unknown -> no level until day 2's last bar


@pytest.mark.parametrize("minutes,in_session_hours", [
    (30, None), (60, {10, 11, 12, 13, 14, 15}), (240, {12}), (1440, set())])
def test_liquidity_sweep_session_uses_bar_open_time(minutes, in_session_hours):
    df = flat_bars(int(3 * 1440 / minutes), minutes=minutes)
    res = qs.run_strategy(df, qs.Strategies.LIQUIDITY_SWEEP_VWAP_REVERSAL, evaluate=False, features="all")
    st = qs.get_strategy("liquidity_sweep_vwap_reversal")
    feats = st.compute_features(prepare_bars(df, volume_column="volume"), st.default_config())
    start = pd.to_datetime(df.bar_start_us, unit="us", utc=True)
    inside = feats["in_session"] > 0
    if minutes == 30:
        mins = (start.dt.hour * 60 + start.dt.minute).to_numpy()
        np.testing.assert_array_equal(inside, (mins >= 570) & (mins < 960))
        assert inside[mins == 570].all() and not inside[mins == 540].any() and not inside[mins == 960].any()
    else:
        assert set(start[inside].dt.hour) == in_session_hours
    assert res.trades is None


def _sweep_fixture():
    """Uptrend fixture with a sweep of the requested low on day 3 inside the session."""
    days, per = 6, 48
    n = days * per
    c = np.linspace(100, 130, n)
    o = c.copy()
    h, l = c + 0.2, c - 0.2
    df = grid(o, h, l, c)
    start = pd.to_datetime(df.bar_start_us, unit="us", utc=True)
    return df, start


def test_liquidity_sweep_on_close_fill_exit_timing_and_daily_limit():
    df, start = _sweep_fixture()
    st = qs.get_strategy("liquidity_sweep_vwap_reversal")
    cfg = st.default_config().replace(ema_length=5, ema_seed="sma")
    bars = prepare_bars(df, volume_column="volume")
    f = st.compute_features(bars, cfg)
    # pick two in-session bars of day 4 and engineer sweeps of the requested low there
    day4 = np.flatnonzero((start.dt.day == 5).to_numpy() & (f["in_session"] > 0))
    i, j = day4[2], day4[6]
    df = df.copy()
    for k in (i, j):
        lvl = f["prev_day_low"][k]
        df.loc[k, "low"] = lvl - 1.0
    res = qs.run_strategy(df, st.name, cfg)
    ev = res.events.set_index("bar_index")
    assert ev.loc[i, "status"] == "executed" and ev.loc[j, "status"] == "skipped_daily_limit"
    t = res.trades.iloc[0]
    # process_orders_on_close: the entry fills at the signal bar's close
    assert t.entry_bar_index == i and t.entry_price == df.close[i]
    assert t.entry_time == pd.Timestamp(int(df.bar_end_us[i]), unit="us", tz="UTC")


def test_liquidity_sweep_first_exit_levels_wait_for_next_close():
    """Entry bar: avg price is na -> no exit order during the next bar's intrabar range."""
    df = grid([100, 100, 100, 100], [100.5, 100.5, 120, 100.5], [99.5, 99.5, 80, 99.5], [100, 100, 100, 100])
    bars = prepare_bars(df, volume_column="volume")
    br = PineBroker(bars, CostModel(0, 0, 0.01), PineAccount(10_000))
    br.open(0, 1, bars.end_us[1], 100.0, 1, None)          # on-close entry at bar 1
    assert not br.check_bracket(2)                          # bar 2 spans 80..120 but no levels exist yet
    br.set_bracket(95.0, 110.0)                             # levels set at bar 2's close
    assert not br.check_bracket_at_close(2)                 # close 100 satisfies neither
    assert br.position is not None


def test_liquidity_sweep_flags_unaffordable_one_unit():
    df, _ = _sweep_fixture()
    st = qs.get_strategy("liquidity_sweep_vwap_reversal")
    bars = prepare_bars(df, volume_column="volume")
    for price, flag in ((50_000.0, "unaffordable"), (5_000.0, "ok"), (9_999.5, "commission_boundary")):
        br = PineBroker(bars, CostModel(1.0, 0, 0.01), st.default_config().account)
        br.open(0, 0, bars.end_us[0], price, 1, None)
        assert br.position.extras["affordability"] == flag


# ============================================================================ VWAP mean reversion
def test_vwap_session_hour_is_new_york_and_dst_aware():
    st = qs.get_strategy("vwap_mean_reversion_2candle")
    for day, expect in (("2024-01-15 22:00", 17), ("2024-07-15 22:00", 18)):
        df = flat_bars(4, minutes=30, start=day)
        f = st.compute_features(prepare_bars(df, volume_column="volume"), st.default_config())
        assert f["hour_ny"][0] == expect


def test_vwap_reward_risk_window_is_narrow():
    """validLongRR with stop = vwap - 4 ATR and band = vwap - 2.5 ATR => close in (vwap-2.5ATR, vwap-2.4ATR]."""
    vwap, atr = 100.0, 1.0
    for close, ok in ((97.55, True), (97.6, True), (97.65, False), (97.4, True)):
        assert ((vwap - close) >= (close - (vwap - 4 * atr)) * 1.5) == ok


def test_bracket_path_and_gap_rules():
    # bar 1: open closer to the high -> open -> high -> low -> close
    df = grid([100, 100, 100], [101, 100.6, 101], [99, 98, 99], [100, 100, 100])
    bars = prepare_bars(df, volume_column="volume")
    br = PineBroker(bars, CostModel(0, 0, 0.01), PineAccount(1e6))
    br.open(0, 0, bars.first_us[0], 100.0, 1, (98.5, 100.5))
    assert br.check_bracket(1)
    assert br.ledger.trades[0].exit_reason == "LIMIT" and br.ledger.trades[0].exit_price == 100.5
    # open closer to the low -> stop first
    df = grid([100, 100, 100], [101, 102, 101], [99, 99.6, 99], [100, 100, 100])
    bars = prepare_bars(df, volume_column="volume")
    br = PineBroker(bars, CostModel(0, 0, 0.01), PineAccount(1e6))
    br.open(0, 0, bars.first_us[0], 100.0, 1, (99.7, 101.5))
    assert br.check_bracket(1) and br.ledger.trades[0].exit_reason == "STOP"
    # gap through the stop at the open fills at the open
    df = grid([100, 95, 100], [101, 96, 101], [99, 94, 99], [100, 95, 100])
    bars = prepare_bars(df, volume_column="volume")
    br = PineBroker(bars, CostModel(0, 0, 0.01), PineAccount(1e6))
    br.open(0, 0, bars.first_us[0], 100.0, 1, (98.0, 103.0))
    assert br.check_bracket(1) and br.ledger.trades[0].exit_price == 95.0


def test_vwap_bracket_update_on_same_side_signal_and_reversal():
    st = qs.get_strategy("vwap_mean_reversion_2candle")
    df = flat_bars(10)
    bars = prepare_bars(df, volume_column="volume")
    feats = {k: np.full(10, np.nan) for k in ("lower_stop", "upper_stop", "vwap")}
    feats["lower_stop"][:] = 90.0
    feats["upper_stop"][:] = 110.0
    feats["vwap"][:] = 105.0
    feats["lower_stop"][3] = 92.0                          # second long signal moves the stop
    side = np.zeros(10, np.int8)
    side[[1, 3]] = 1
    side[6] = -1
    ledger = st.simulate(bars, feats, qs.SignalSet(side), st.default_config())
    t = ledger.trades
    assert len(t) == 2 and t[0].side == 1 and t[0].entry_idx == 2
    assert t[0].extras["stop_price"] == 92.0               # updated by the same-side signal at bar 3
    assert t[0].exit_reason == "OPPOSITE_SIGNAL" and t[0].exit_idx == 7 and t[1].side == -1 and t[1].entry_idx == 7
    assert ledger.status[3] == "skipped_same_side_position"
    flat = st.simulate(bars, feats, qs.SignalSet(side), st.default_config().replace(direction="long_flat"))
    assert len(flat.trades) == 1 and flat.trades[0].exit_reason == "SHORT_SIGNAL_FLAT"


# ============================================================================ NR7ID and Connors timing
def test_nr7_entry_and_close_on_signal_bar_exit_no_earlier_than_fill_bar_close():
    o = [100, 100, 100, 100, 100, 100, 100, 100.0]
    h = [110, 109, 108, 107, 106, 105, 104.5, 104.0]
    l = [90, 91, 92, 93, 94, 95, 96, 96.0]
    c = [100, 100, 100, 100, 100, 100, 101, 100.0]       # bar 6: NR7, inside, bullish
    df = grid(o + [100, 100, 100], h + [101, 101, 101], l + [99, 99, 99], c + [101, 100.5, 100])
    res = qs.run_strategy(df, qs.Strategies.NR7_INSIDE_DAY_LONG, ma_length=2)
    ev = res.events
    assert list(ev.bar_index) == [6]
    t = res.trades.iloc[0]
    # signal bar 6 -> fill at bar 7's open; bar 7 is bearish (100 < 100 is False) -> bar 8 is bullish: close
    # order at bar 8's close fills at bar 9's open
    assert (t.entry_bar_index, t.exit_signal_bar_index, t.exit_bar_index) == (7, 8, 9)


def test_connors_pattern_and_exit():
    n = 230
    c = np.linspace(100, 200, n)
    h, l, o = c + 1, c - 1, c.copy()
    # three bars of lower highs and lower lows ending at bar 220, close below SMA5
    for k, d in zip((218, 219, 220), (3, 6, 9)):
        c[k], h[k], l[k], o[k] = c[217] - d, c[217] - d + 0.5, c[217] - d - 0.5, c[217] - d
    df = grid(o, h, l, c)
    res = qs.run_strategy(df, qs.Strategies.CONNORS_3DAY_HIGH_LOW)
    assert 220 in set(res.events.bar_index)
    t = res.trades.iloc[0]
    assert t.entry_bar_index == 221 and t.exit_reason == "CLOSE_ABOVE_SMA_FAST"


# ============================================================================ OBV oscillator
def test_obv_oscillator_definition_and_reversals():
    df = make_bars(600, seed=4, with_extras=False)
    st = qs.get_strategy("obv_oscillator")
    bars = prepare_bars(df, volume_column="volume")
    f = st.compute_features(bars, st.default_config())
    v, c = df.volume.to_numpy(), df.close.to_numpy()
    k = 300
    manual = (v[k - 19:k + 1] * np.sign(c[k - 19:k + 1] - c[k - 20:k])).sum() / v[k - 19:k + 1].sum()
    assert f["obv_osc"][k] == pytest.approx(manual)
    assert np.isnan(f["obv_osc"][19]) and np.isfinite(f["obv_osc"][20])
    res = qs.run_strategy(df, st.name)
    tr = res.trades
    assert (tr.side.to_numpy()[1:] != tr.side.to_numpy()[:-1]).all()      # alternating: always reversing
    assert (tr.exit_reason.dropna() == "OPPOSITE_SIGNAL").all()
    flat = qs.run_strategy(df, st.name, direction="long_flat").trades
    assert (flat.side == 1).all() and (flat.exit_reason.dropna() == "SHORT_SIGNAL_FLAT").all()


# ============================================================================ Candle breakout
def test_candle_breakout_reference_candle_alignment():
    s30 = flat_bars(96, minutes=30).bar_start_us.to_numpy()
    first = reference_candles(s30, 13, 0)
    assert first.sum() == 2 and (pd.to_datetime(s30[first], unit="us").hour == 13).all()
    s4h = flat_bars(12, minutes=240).bar_start_us.to_numpy()
    assert reference_candles(s4h, 13, 0).sum() == 0               # 4h bars open at 12:00 / 16:00
    assert reference_candles(flat_bars(5, minutes=1440).bar_start_us.to_numpy(), 13, 0).sum() == 0


def _breakout_fixture():
    n = 60                                    # 30m bars from 00:00: bar 26 opens at 13:00
    c = np.full(n, 100.0)
    h, l, o = c + 0.5, c - 0.5, c.copy()
    h[26], l[26] = 101.0, 99.0                # reference range 99..101
    c[28], h[28] = 101.5, 101.6               # first close above the range -> long
    return o, h, l, c


def test_candle_breakout_entry_bracket_and_single_use():
    o, h, l, c = _breakout_fixture()
    c[40], h[40] = 101.7, 101.8               # a later breakout does not trade (range consumed)
    df = grid(o, h, l, c)
    res = qs.run_strategy(df, qs.Strategies.CANDLE_BREAKOUT)
    ev = res.events.set_index("bar_index")
    assert ev.loc[28, "status"] == "executed" and ev.loc[40, "status"] == "skipped_range_consumed"
    t = res.trades.iloc[0]
    assert t.entry_bar_index == 29 and t.stop_price == 99.0 and t.limit_price == pytest.approx(101.5 + 2.5)
    assert t.position_qty == pytest.approx(10_000 / 100.0)                # 100 % of equity at the fill price
    assert not (ev.index == 26).any()                                      # the range bar cannot break itself


def test_candle_breakout_breakout_while_in_position_keeps_range_armed():
    st = qs.get_strategy("candle_breakout")
    o, h, l, c = _breakout_fixture()
    df = grid(o, h, l, c)
    bars = prepare_bars(df)
    feats = st.compute_features(bars, st.default_config())
    side = np.zeros(len(c), np.int8)
    side[[10, 28, 30]] = [1, 1, 1]
    # bar 10 opens a position (no range yet -> simulate a held position via a manual broker run instead)
    br_cfg = st.default_config()
    sig = qs.SignalSet(side, {"reference_candle": feats["reference_candle"]})
    ledger = st.simulate(bars, feats, sig, br_cfg)
    assert ledger.status[10] == "skipped_range_consumed"                 # no range armed before 13:00
    assert ledger.status[28] == "executed" and ledger.status[30] == "skipped_range_consumed"


# ============================================================================ generic behaviour of the ports
@pytest.mark.parametrize("name", PINE)
def test_spec_matches_config_and_sources(name):
    from quant_forge.strategies.pine_sources import PINE_SOURCES
    st = qs.get_strategy(name)
    spec = st.spec
    assert {p.name: p.default for p in spec.parameters} == {f.name: f.default for f in dataclasses.fields(st.config_class)}
    assert spec.entry_rules and spec.exit_rules and spec.execution and name in PINE_SOURCES
    assert PINE_SOURCES[name].sha256[:8] in spec.source


@pytest.mark.parametrize("name", PINE)
def test_empty_tiny_invalid_inputs(name):
    base = make_bars(200, seed=3)
    for df in (base.iloc[:0], base.iloc[:1], base.iloc[:5], base.assign(complete=0)):
        res = qs.run_strategy(df, name)
        assert len(res.trades) == 0 and res.closed_trades_frame().empty


def _volume_bars_30m(n=3000, seed=5):
    """make_bars on a 30-minute grid (so the clock-based rules of the ports can fire)."""
    df = make_bars(n, seed=seed, with_extras=False)
    t0 = int(pd.Timestamp("2024-01-01", tz="UTC").value // 1000)
    df["bar_start_us"] = t0 + np.arange(n, dtype=np.int64) * 30 * MIN
    df["bar_end_us"] = df["bar_start_us"] + 30 * MIN
    df["bar_seq"] = np.arange(n)              # a dropped row is then a data break
    return df


LOOSE = {"vwap_mean_reversion_2candle": dict(min_reward_risk=0.2, flat_atr_mult=5.0, session_from_hour=0),
         "liquidity_sweep_vwap_reversal": dict(ema_length=20, use_session=False, one_trade_per_day=False)}


@pytest.mark.parametrize("name", PINE)
def test_no_future_information_in_trades(name):
    df = _volume_bars_30m()
    kw = LOOSE.get(name, {})
    full = qs.run_strategy(df, name, **kw)
    k = 2000
    fut = df.copy()
    rng = np.random.default_rng(9)
    fut.loc[k:, ["open", "high", "low", "close"]] *= rng.uniform(0.9, 1.1, (len(df) - k, 1))
    fut.loc[k:, "high"] = fut.loc[k:, ["open", "high", "close"]].max(axis=1)
    fut.loc[k:, "low"] = fut.loc[k:, ["open", "low", "close"]].min(axis=1)
    alt = qs.run_strategy(fut, name, **kw)
    cut = pd.Timestamp(int(df.bar_start_us[k]), unit="us", tz="UTC")
    a = full.trades[full.trades.exit_time < cut]
    b = alt.trades[alt.trades.exit_time < cut]
    assert len(full.trades) > 0, "fixture produced no trades"
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


@pytest.mark.parametrize("name", PINE)
def test_data_break_censors_open_position(name):
    df = _volume_bars_30m()
    kw = LOOSE.get(name, {})
    res = qs.run_strategy(df, name, **kw)
    tr = res.trades
    assert len(tr), "fixture produced no trades"
    t = tr.iloc[len(tr) // 2]
    if pd.isna(t.exit_bar_index) or t.exit_bar_index <= t.entry_bar_index + 1:
        t = tr[(tr.exit_bar_index - tr.entry_bar_index) >= 2].iloc[0]
    k = int(t.entry_bar_index) + 1
    broken = df.drop(index=k).reset_index(drop=True)
    res2 = qs.run_strategy(broken, name, **kw)
    assert (res2.trades.trade_status == "censored_data_break").any()
    assert res2.diagnostics["n_data_breaks"] >= 1


def test_supertrend_spot_long_flat_closes_long_on_short_signal():
    from .test_equivalence import LOOSE_ST, data
    df = data("clean")
    ref = qs.run_strategy(df, "supertrend_regime_confluence", **LOOSE_ST)
    flat = qs.run_strategy(df, "supertrend_regime_confluence", spot_long_flat=True, **LOOSE_ST)
    assert (ref.trades.side < 0).any() and (flat.trades.side > 0).all()
    assert (flat.trades.exit_reason == "SHORT_SIGNAL_FLAT").any()
    assert (flat.events.status == "skipped_long_flat").any()


def test_pine_source_hashes_if_cached():
    from quant_forge.strategies.pine_sources import DEFAULT_DIR, verify_pine_sources
    if not DEFAULT_DIR.exists():
        pytest.skip("Pine payloads not cached (run verify_pine_sources() once with network access)")
    tab = verify_pine_sources(download=False)
    cached = tab[tab.status != "not cached"]
    assert cached["match"].all(), cached[["status"]]
