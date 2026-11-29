"""quant_forge.strategy_testing: ledger accounting, metric edge cases, reconciliation, the single-dataset and universe
workflows, and recommendations that keep zero-trade / incompatible cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import quant_forge.strategies as qs
import quant_forge.strategy_testing as qt
from quant_forge.strategy_testing.metrics import summarize, trade_distribution

MIN_US = 60_000_000


def grid_bars(close, start="2024-01-31 22:00", minutes=60):
    c = np.asarray(close, float)
    n = len(c)
    t0 = int(pd.Timestamp(start, tz="UTC").value // 1000)
    s = t0 + np.arange(n, dtype=np.int64) * minutes * MIN_US
    return pd.DataFrame({"bar_start_us": s, "bar_end_us": s + minutes * MIN_US, "open": c, "high": c * 1.001,
                         "low": c * 0.999, "close": c, "volume": np.ones(n), "bar_seq": np.arange(n)})


def trades_frame(bars, rows):
    """rows: (side, entry_idx, exit_idx or None, entry_price, exit_price)."""
    end = pd.to_datetime(bars["bar_end_us"], unit="us", utc=True)
    start = pd.to_datetime(bars["bar_start_us"], unit="us", utc=True)
    out = []
    for k, (side, e, x, pin, pout) in enumerate(rows):
        out.append({"trade_id": k + 1, "side": side, "trade_status": "closed" if x is not None else "open_at_end",
                    "entry_bar_index": e, "exit_bar_index": x, "entry_time": start[e],
                    "exit_time": start[x] if x is not None else pd.NaT, "entry_price": pin,
                    "exit_price": pout if x is not None else np.nan, "last_mark_price": np.nan,
                    "last_mark_time": pd.NaT, "exit_reason": "X" if x is not None else None, "position_qty": 1.0,
                    "pnl_usd": np.nan})
    return pd.DataFrame(out)


WIN = (pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-12-31", tz="UTC"))


def test_directional_fixed_notional_accounting_and_open_position():
    bars = grid_bars(np.r_[np.full(5, 100.0), np.full(5, 110.0), np.full(5, 99.0)])
    tr = trades_frame(bars, [(1, 1, 6, 100.0, 110.0), (-1, 7, 9, 110.0, 99.0), (1, 12, None, 99.0, None)])
    c = qt.CostAssumptions(10.0, 5.0)
    led = qt.build_ledger(tr, bars, "directional", window=WIN, costs=c)
    t0 = led.trades.iloc[0]
    ef, xf = 100 * 1.0005, 110 * (1 - 0.0005)
    qty = 10_000 / ef
    assert t0.qty == pytest.approx(qty)
    assert t0.net_pnl == pytest.approx(qty * (xf - ef) - 0.001 * qty * (ef + xf))
    assert t0.gross_pnl - t0.fees - t0.slippage == pytest.approx(t0.net_pnl)
    t1 = led.trades.iloc[1]
    ef1, xf1 = 110 * (1 - 0.0005), 99 * 1.0005            # short: sell lower at entry, buy higher at exit
    q1 = 10_000 / ef1
    assert t1.net_pnl == pytest.approx(-q1 * (xf1 - ef1) - 0.001 * q1 * (ef1 + xf1))
    # open position: in equity, not in closed statistics
    row = summarize(led)
    assert row["closed_trades"] == 2 and row["open_at_end"] == 1 and row["entries"] == 3
    open_mark = led.equity.iloc[-1] - 10_000 - (t0.net_pnl + t1.net_pnl)
    q2 = 10_000 / (99 * 1.0005)
    assert open_mark == pytest.approx(q2 * (99 - 99 * 1.0005) - 0.001 * q2 * 99 * 1.0005)
    rec = qt.reconcile(led)
    assert rec["calendar_matches"] and rec["gross_minus_costs_equals_net"] and rec["open_positions"] == 1
    assert row["long_entries"] == 2 and row["short_entries"] == 1 and row["short_win_rate"] == 1.0


def test_spot_compounding_min_notional_and_short_rejection():
    bars = grid_bars(np.r_[np.full(5, 100.0), np.full(5, 120.0), np.full(5, 60.0)])
    tr = trades_frame(bars, [(1, 1, 6, 100.0, 120.0), (1, 7, 11, 120.0, 60.0)])
    c = qt.CostAssumptions(10.0, 0.0)
    led = qt.build_ledger(tr, bars, "spot", window=WIN, costs=c)
    cash1 = 10_000 / (100 * 1.001) * 120 * 0.999
    cash2 = cash1 / (120 * 1.001) * 60 * 0.999
    assert led.equity.iloc[-1] == pytest.approx(cash2)
    assert led.trades.net_return.iloc[0] == pytest.approx(cash1 / 10_000 - 1)
    tiny = qt.build_ledger(tr, bars, "spot", window=WIN, costs=c, sizing=qt.Sizing(spot_capital=5.0))
    assert len(tiny.trades) == 0 and tiny.meta["skipped_min_notional"] == 2
    with pytest.raises(ValueError, match="long/flat"):
        qt.build_ledger(trades_frame(bars, [(-1, 1, 3, 100.0, 100.0)]), bars, "spot", window=WIN, costs=c)


def test_zero_trades_have_undefined_rates_and_flat_equity():
    bars = grid_bars(np.full(20, 100.0))
    led = qt.build_ledger(pd.DataFrame(columns=trades_frame(bars, [(1, 1, 2, 1.0, 1.0)]).columns), bars,
                          "directional", window=WIN, costs=qt.BASE_COSTS)
    row = summarize(led)
    assert row["entries"] == 0 and row["closed_trades"] == 0
    assert np.isnan(row["win_rate"]) and np.isnan(row["profit_factor"]) and np.isnan(row["expectancy"])
    assert row["net_pnl"] == 0 and row["max_drawdown"] == 0
    assert trade_distribution(led).loc[("all", "net_return"), "n"] == 0


def test_month_boundary_is_marked_to_market():
    # position opened 2024-01-31 22:00, price rises before midnight, exit in February
    bars = grid_bars([100, 110, 110, 110, 110, 120, 120])   # bar 1 = 23:00-24:00 Jan 31 closes at 110
    tr = trades_frame(bars, [(1, 1, 5, 100.0, 120.0)])
    led = qt.build_ledger(tr, bars, "directional", window=WIN, costs=qt.CostAssumptions(0.0, 0.0))
    cal = qt.calendar_table(led, "M")
    jan = cal.loc[pd.Period("2024-01", "M"), "pnl"]
    assert jan == pytest.approx(10_000 / 100 * 10)            # unrealized gain booked in January
    assert cal["pnl"].sum() == pytest.approx(led.trades.net_pnl.sum())


def test_directional_drawdown_is_relative_to_capital():
    bars = grid_bars(np.r_[np.full(3, 100.0), np.full(3, 50.0)])
    led = qt.build_ledger(trades_frame(bars, [(1, 1, 4, 100.0, 50.0)]), bars, "directional", window=WIN,
                          costs=qt.CostAssumptions(0.0, 0.0))
    assert summarize(led)["max_drawdown"] == pytest.approx(-0.5)


# ------------------------------------------------------------------------------------------------ workflows
def synthetic_bars(n=6000, seed=0, minutes=60):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.004, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.004, n))
    t0 = int(pd.Timestamp("2021-01-01", tz="UTC").value // 1000)
    s = t0 + np.arange(n, dtype=np.int64) * minutes * MIN_US
    return pd.DataFrame({"bar_start_us": s, "bar_end_us": s + minutes * MIN_US, "open": o, "high": h, "low": l,
                         "close": c, "volume": rng.lognormal(3, 0.5, n), "bar_seq": np.arange(n), "complete": 1})


W = qt.Windows(data_end=pd.Timestamp("2021-09-01", tz="UTC"), dev_end=pd.Timestamp("2021-07-01", tz="UTC"),
               preroll_days=20)


def test_single_dataset_workflow_all_one_and_list():
    bars = synthetic_bars()
    res = qt.test_strategies(bars, "all", asset="SYN", bar="time_1h", windows=W)
    assert set(res.runs) == set(qs.list_strategies())
    for view in ("native", "directional", "spot"):
        s = res.summary(view)
        assert len(s) == len(qs.list_strategies())                  # incompatible / zero-trade rows retained
    rec = res.reconcile()
    assert rec[["calendar_matches", "no_open_means_equity_equals_closed", "gross_minus_costs_equals_net"]].all().all()
    one = qt.test_strategies(bars, qs.Strategies.OBV_OSCILLATOR, asset="SYN", bar="time_1h", windows=W)
    assert list(one.runs) == ["obv_oscillator"]
    two = qt.test_strategies(bars, [qs.Strategies.RSI_CROSS_ABOVE, "candle_breakout"], bar="time_1h", windows=W)
    assert list(two.runs) == ["rsi_cross_above", "candle_breakout"]
    # spot view: no shorts; directional keeps both sides for reversing strategies
    assert (res.trades("obv_oscillator", "spot").side > 0).all()
    assert (res.trades("obv_oscillator", "directional").side < 0).any()
    # trades counted from the end of the pre-roll only
    w0 = res.window[0]
    assert (res.trades("rsi_cross_above", "directional").entry_time >= w0).all()
    assert set(res.periods) == {"eval", "dev", "final"}


def test_incompatible_and_event_bar_statuses():
    bars = synthetic_bars(minutes=240, n=2000)
    res = qt.test_strategies(bars, "all", bar="time_4h", windows=W)
    cov = res.coverage().set_index("strategy")
    assert cov.loc["candle_breakout", "status"] == qt.INCOMPATIBLE
    ev = qt.test_strategies(bars, ["candle_breakout", "tis_btc_momentum_confluence", "obv_oscillator"],
                            bar="volume_6", windows=W).coverage().set_index("strategy")
    assert ev.loc["candle_breakout", "status"] == qt.INCOMPATIBLE
    assert ev.loc["tis_btc_momentum_confluence", "status"] == qt.ALTERED
    assert ev.loc["obv_oscillator", "status"] == qt.ALTERED                 # OBV weights on volume bars
    s = res.summary("spot")
    assert s.loc["candle_breakout", "status"] == qt.INCOMPATIBLE and np.isnan(s.loc["candle_breakout"].get("sharpe", np.nan))


def test_universe_analysis_and_recommendations_keep_every_strategy():
    parts = []
    for i, asset in enumerate(["A1", "A2", "A3"]):
        bars = synthetic_bars(seed=i)
        dt = qt.test_strategies(bars, "all", asset=asset, bar="time_1h", windows=W)
        parts.append(((asset, "time_1h"), qt.compact_dataset(dt)))
    u = qt.assemble_universe(parts, {"assets": ["A1", "A2", "A3"], "bars": ["time_1h"],
                                     "strategies": qs.list_strategies(), "windows": W,
                                     "costs": [qt.BASE_COSTS, qt.HIGH_COSTS], "sizing": qt.Sizing()})
    tab = qt.cross_asset_table(u, "directional", period="dev")
    assert len(tab) == len(qs.list_strategies())
    crit = qt.RecommendationCriteria(min_compatible_assets=2, min_trades=10)
    rec, cells = qt.recommend(u, crit)
    assert set(rec.index) == set(qs.list_strategies())
    assert rec.verdict.isin(["advance to paper-trading evaluation", "retain for a targeted experiment",
                             "deprioritize", "insufficient evidence"]).all()
    assert rec.loc["candle_breakout", "verdict"] in ("insufficient evidence", "deprioritize",
                                                     "retain for a targeted experiment",
                                                     "advance to paper-trading evaluation")
    assert {"spot", "directional"} == set(cells.view)
    seeds = qt.seed_sensitivity(u)
    assert set(seeds.label) <= {"VWAPMR", "SWEEP"}
    inc = qt.incremental_contribution(u, "obv_oscillator", "supertrend_regime_confluence", "time_1h")
    assert "delta" in inc


def test_plots_handle_censored_trades_and_incompatible_runs():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bars = synthetic_bars()
    k = len(bars) // 2
    broken = bars.drop(index=range(k, k + 3)).reset_index(drop=True)          # bar_seq jump -> data break
    res = qt.test_strategies(broken, ["obv_oscillator", "candle_breakout"], asset="SYN", bar="time_1h", windows=W)
    statuses = set(res.ledger("obv_oscillator", "directional").trades.status)
    assert "censored_data_break" in statuses
    for fig in (res.plot("obv_oscillator", view="directional"), res.plot_overview("spot"),
                qt.plot_small_multiples(res, view="spot")):
        plt.close(fig)
