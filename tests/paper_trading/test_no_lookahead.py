"""No look-ahead: what the system decided, computed or fitted up to a time T does not change when everything after T
is changed or removed.  The tests mutate the future and compare the past bit for bit."""


import numpy as np
import pandas as pd
import pytest

import quant_forge.strategies as qs
from quant_forge import metalabeling as ml
from quant_forge import paper_trading as pt
from quant_forge.paper_trading.signals import PROFILES, signal_arrays, signal_row
from tests.synthetic import make_trade_panel

from .helpers import START, binance_random, comparable, make_engine, okx_random, random_market, research_config, same_records


def _mutate_after(frame: pd.DataFrame, t, seed=5) -> pd.DataFrame:
    """Same bars up to ``t``; afterwards prices are replaced by another path (and volume is changed)."""
    rng = np.random.default_rng(seed)
    f = frame.copy()
    m = (f["bar_end"] > t).to_numpy()
    k = np.exp(np.cumsum(rng.normal(0.002, 0.03, m.sum())))
    for c in ("open", "high", "low", "close"):
        f.loc[m, c] = f.loc[m, c].to_numpy() * k
    f.loc[m, "volume"] = f.loc[m, "volume"].to_numpy() * rng.uniform(0.2, 5, m.sum())
    f.loc[m, "quote_volume"] = f.loc[m, "volume"] * f.loc[m, "close"]
    return f


# ------------------------------------------------------------------------------------------------ engine decisions
def test_changing_or_removing_the_future_does_not_change_earlier_decisions_and_fills():
    market = random_market()
    cfg = research_config(pd.Timestamp("2024-08-01", tz="UTC"))
    T = pd.Timestamp("2024-12-01", tz="UTC")
    runs = {}
    for name, mk in (("full", market), ("mutated", {k: _mutate_after(f, T) for k, f in market.items()}),
                     ("truncated", {k: f[f["bar_end"] <= T] for k, f in market.items()})):
        eng = make_engine(cfg, mk)
        pt.run_events(eng, pt.historical_events(mk, cfg, start=cfg.inception, end=T))
        runs[name] = eng
    ref = comparable(runs["full"].journal.records)
    assert len(ref) > 100 and sum(r["type"] == "fill" for r in ref) > 20
    for other in ("mutated", "truncated"):
        assert same_records(ref, comparable(runs[other].journal.records)), other
        for k, p in runs["full"].portfolios.items():
            assert p.cash == runs[other].portfolios[k].cash
        assert runs["full"].ledger.frame().astype(str).equals(runs[other].ledger.frame().astype(str))
    # and the mutation is not a no-op: continuing after T gives different decisions
    cont = {}
    for name, mk in (("full", market), ("mutated", {k: _mutate_after(f, T) for k, f in market.items()})):
        pt.run_events(runs[name], pt.historical_events(mk, cfg, start=T + pd.Timedelta(microseconds=1)))
        cont[name] = comparable(runs[name].journal.records)
    assert not same_records(cont["full"], cont["mutated"])


# ------------------------------------------------------------------------------------------------ signals
@pytest.mark.parametrize("name", sorted(n for n in PROFILES if not n.startswith("qf_test")))
def test_signal_row_on_a_truncated_history_equals_the_full_history_evaluation(name):
    """The point-in-time row of bar k (computed from bars 0..k only) = row k of one evaluation on all bars: the
    strategies' indicators are causal.  Bars after k are also replaced by another path - nothing changes."""
    f = binance_random(900, 21, vol=0.02)
    st = qs.get_strategy(name)
    cfg = st.make_config(**({"spot_long_flat": True} if name == "supertrend_regime_confluence" else {}))
    full = signal_arrays(st, cfg, f)
    assert int((np.asarray(full["entry_side"]) != 0).sum()) >= 1
    rng = np.random.default_rng(0)
    cand = np.flatnonzero(np.asarray(full["entry_side"]) != 0)
    idx = sorted(set(rng.choice(np.arange(200, 900), 25, replace=False)) | set(cand[cand > 100][:15]))
    for k in idx:
        row = signal_row(st, cfg, f.iloc[:k + 1])
        assert row.entry_side == int(full["entry_side"][k]) and row.close == full["close"][k]
        for key, v in full["extras"].items():
            a, b = row.extras[key], np.asarray(v)[k]
            assert (a == b) or (a is None and b is None)
        for key, v in full["features"].items():
            a, b = float(row.features[key]), float(np.asarray(v, float)[k])
            assert a == b or (np.isnan(a) and np.isnan(b)), (key, k)
    k = idx[len(idx) // 2]
    mut = _mutate_after(f, f.index[k])
    again = signal_arrays(st, cfg, mut)
    for key, v in full["features"].items():
        a, b = np.asarray(v, float)[:k + 1], np.asarray(again["features"][key], float)[:k + 1]
        assert np.array_equal(a, b, equal_nan=True), key
    assert np.array_equal(np.asarray(full["entry_side"])[:k + 1], np.asarray(again["entry_side"])[:k + 1])


# ------------------------------------------------------------------------------------------------ features
def test_okx_elapsed_features_at_t_ignore_later_bars():
    t = pd.Timestamp("2024-06-01", tz="UTC")
    usdt = {"AAA": okx_random(1500, "4h", "4H", 3), "BTC": okx_random(1500, "4h", "4H", 4),
            "CCC": okx_random(1500, "4h", "4H", 8)}
    eur = okx_random(1500, "4h", "4H", 3, scale=0.9)
    base = pt.okx_meta_features_at(t, "AAA", "EUR", usdt, eur, panel_from=START)
    mut = pt.okx_meta_features_at(t, "AAA", "EUR", {a: _mutate_after(f, t) for a, f in usdt.items()},
                                  _mutate_after(eur, t), panel_from=START)
    cut = pt.okx_meta_features_at(t, "AAA", "EUR", {a: f[f.index <= t] for a, f in usdt.items()}, eur[eur.index <= t],
                                  panel_from=START)
    assert base.equals(mut) and base.equals(cut) and base.notna().sum() > 30
    # the batch computation over the full histories gives the same row
    batch = pt.okx_meta_features(usdt, {"AAA": eur}, panel_from=START, n_jobs=1)["EUR"]["AAA"].loc[t]
    assert batch.equals(base)


def test_binance_panel_features_at_t_ignore_later_bars():
    bars = {a: binance_random(1300, 30 + i, vol=0.02) for i, a in enumerate(("BTC", "ETH", "SOL"))}
    t = bars["ETH"].index[1000]
    full = pt.binance_panel_features(bars, d_star=0.3)
    cut = pt.binance_panel_features({a: f[f.index <= t] for a, f in bars.items()}, d_star=0.3)
    mut = pt.binance_panel_features({a: _mutate_after(f, t) for a, f in bars.items()}, d_star=0.3)
    for a in bars:
        cols = [c for c in full[a].columns if not c.startswith("_")]
        x = full[a].loc[t, cols].to_numpy(float)
        for other in (cut, mut):
            y = other[a].loc[t, cols].to_numpy(float)
            assert np.array_equal(x, y, equal_nan=True), a
        assert np.isfinite(x).sum() > 60
    assert not np.array_equal(full["ETH"].iloc[-1].to_numpy(float), mut["ETH"].iloc[-1].to_numpy(float), equal_nan=True)


# ------------------------------------------------------------------------------------------------ fitted constants
def _table(n=1400, seed=3):
    tr = make_trade_panel(n, seed=seed)
    tr["exit_time"] = tr["decision_time"] + (tr["exit_time"] - tr["decision_time"])
    return tr


def test_a_vintage_uses_only_trades_that_exited_before_its_cutoff():
    """Model, preprocessing, calibration, break-even win rate, volatility reference and rule normalisations of a
    vintage do not change when (a) every trade decided after the cut-off and (b) the outcome of every trade still
    open at the cut-off are replaced."""
    tr = _table()
    cands = ["f_inf", "f_inf_copy"] + [f"t_noise_{j}" for j in range(6)]
    cfg = ml.MetaLabelingConfig(model_names=("LR",), pca_models=(), feature_selection=False, min_train=100, seed=0)
    w0, w1 = pd.Timestamp("2021-07-01", tz="UTC"), pd.Timestamp("2022-01-01", tz="UTC")
    (base,), pred0 = pt.fit_frozen_models(tr.assign(strategy="M"), "M", [(w0, w1)], cands, cfg, n_jobs=1)
    mut = tr.copy()
    rng = np.random.default_rng(1)
    later = (mut["decision_time"] >= w0).to_numpy()
    open_at_cut = ((mut["decision_time"] < w0) & (mut["exit_time"] >= w0)).to_numpy()
    assert later.sum() > 200 and open_at_cut.sum() >= 3
    # (b) outcomes not yet known at the cut-off: flip them
    mut.loc[open_at_cut, "y"] = 1 - mut.loc[open_at_cut, "y"]
    mut.loc[open_at_cut, "trade_return"] = -mut.loc[open_at_cut, "trade_return"]
    # (a) the future: other labels, returns and volatilities (the features stay, so test predictions are comparable)
    mut.loc[later, "y"] = rng.integers(0, 2, later.sum())
    mut.loc[later, "trade_return"] = rng.normal(0, 0.05, later.sum())
    mut.loc[later, "v_rvol_30d"] = rng.uniform(0.1, 3.0, later.sum())
    (other,), pred1 = pt.fit_frozen_models(mut.assign(strategy="M"), "M", [(w0, w1)], cands, cfg, n_jobs=1)
    assert base.n_train == other.n_train == int((tr["exit_time"] < w0).sum())
    assert base.columns == other.columns and base.params == other.params
    lr0, lr1 = base.estimator[-1], other.estimator[-1]
    assert np.array_equal(lr0.coef_, lr1.coef_) and np.array_equal(lr0.intercept_, lr1.intercept_)
    assert base.calibrator.coefficients == other.calibrator.coefficients
    k0, k1 = base.constants, other.constants
    assert (k0.prior, k0.p_be, k0.avg_win, k0.avg_loss, k0.vol_med, k0.tau) == \
        (k1.prior, k1.p_be, k1.avg_win, k1.avg_loss, k1.vol_med, k1.tau)
    assert k0.norm == k1.norm and np.array_equal(k0.oof_sorted, k1.oof_sorted)
    assert np.array_equal(pred0["p"].to_numpy(), pred1["p"].to_numpy())
    # sanity: a change BEFORE the cut-off does move the vintage
    early = tr.copy()
    first = (early["exit_time"] < w0).to_numpy()
    early.loc[first, "y"] = 1 - early.loc[first, "y"]
    (moved,), _ = pt.fit_frozen_models(early.assign(strategy="M"), "M", [(w0, w1)], cands, cfg, n_jobs=1)
    assert not np.array_equal(moved.estimator[-1].coef_, lr0.coef_)


def test_training_labels_come_only_from_trades_that_have_exited():
    led = pt.VirtualLedger()
    t = pd.Timestamp("2026-01-01", tz="UTC")
    d = pd.Timedelta(days=1)
    for i, eid in enumerate(("closed_before", "closed_after", "exit_pending", "open", "censored", "pending")):
        led.decided(eid, "S", "S", "AAA", 1, t + i * d, tradable=True)
    for eid in ("closed_before", "closed_after", "exit_pending", "open", "censored"):
        led.filled(eid, led.rows[eid]["decision_time"], 100.0)
    led.closed("closed_before", t + 10 * d, 110.0, 0.10, 0.099, "X")
    led.closed("closed_after", t + 30 * d, 90.0, -0.10, -0.101, "X")
    led.exit_decided("exit_pending", t + 12 * d)
    led.censored("censored", t + 5 * d)
    cut = t + 20 * d
    ok = led.eligible_labels(cut)
    assert list(ok["event_id"]) == ["closed_before"] and ok["y"].iloc[0] == 1.0
    f = led.frame().set_index("event_id")
    assert f.loc[["exit_pending", "open", "censored", "pending"], "y"].isna().all()
    assert set(led.open_positions()["event_id"]) == {"exit_pending", "open", "pending"}
    # an unclosed trade never gets a label by being marked: closing it later is the only way
    led.closed("open", t + 40 * d, 105.0, 0.05, 0.049, "X")
    assert list(led.eligible_labels(cut)["event_id"]) == ["closed_before"]
    assert set(led.eligible_labels(t + 50 * d)["event_id"]) == {"closed_before", "closed_after", "open"}


def test_end_of_replay_does_not_liquidate_or_label_open_positions():
    market = random_market()
    cfg = research_config(pd.Timestamp("2024-08-01", tz="UTC"))
    from quant_forge.strategy_testing import cross_venue_run

    s = cfg.sleeve("DONCHIAN")                      # cut the replay two bars after a Donchian entry filled
    tr = cross_venue_run(s.strategy, market[s.signal_stream("AAA")], market[s.exec_stream("AAA")], **s.params).trades
    tr = tr[(tr["entry_time"] > cfg.inception + pd.Timedelta(days=20)) & (tr["exit_bar_index"] > tr["entry_bar_index"] + 4)]
    end = pd.Timestamp(tr["entry_time"].iloc[0]) + pd.Timedelta(hours=8)
    eng = make_engine(cfg, market)
    pt.run_events(eng, pt.historical_events(market, cfg, start=cfg.inception, end=end))
    led = eng.ledger.frame()
    still = led[led["status"].isin(["open", "exit_decided", "pending"])]
    held = {k: len(p.positions) for k, p in eng.portfolios.items()}
    assert len(still) >= 1
    assert still["y"].isna().all() and still["trade_return"].isna().all()
    assert max(held.values()) >= 1
    exits = [r for r in eng.journal.records if r["type"] == "fill" and r["action"] == "exit"]
    assert all(r["event_id"] not in set(still.loc[still["status"] == "open", "event_id"]) for r in exits)
    assert not any("END" in str(r.get("reason", "")).upper() for r in eng.journal.records if r["type"] == "decision_exit")
