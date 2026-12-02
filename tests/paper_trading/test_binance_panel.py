"""The ``binance_panel_v1`` feature set and the ``meta_selection_v1`` recipe on a small synthetic Binance panel.

* the recipe's panels: per-strategy overrides (long/flat SuperTrend), the all-status event panel against the closed
  training panel, the end time of a censored position;
* **live = batch**: the inputs the engine computes at a decision from its buffers and its virtual trade ledger equal
  the row of the batch event panel computed over the full history - bar features, strategy features, track record
  and orientation - although the engine never held anything later than the decision;
* the feature panel is the whole panel: dropping the assets that are not traded changes the inputs.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from quant_forge import metalabeling as ml
from quant_forge import paper_trading as pt
from quant_forge.paper_trading import recipes as R

from .helpers import binance_random, make_engine
from .test_triggers import eur_from

ASSETS = ("BTC", "ETH", "SOL", "XRP")
TRADED = ("ETH", "SOL")
START = pd.Timestamp("2018-06-01", tz="UTC")


@pytest.fixture(scope="module")
def bars():
    import quant_forge.strategies as qs

    out = {a: binance_random(3470, 50 + i, start=START, vol=0.02) for i, a in enumerate(ASSETS)}
    x = out["XRP"]                                  # a data break in a virtual-only asset, inside an open position
    for name in R.META_STRATEGIES:
        tr = qs.run_strategy(x, name, fee_bps=5.0, slippage_ticks=0).trades
        tr = tr[(tr["entry_bar_index"] > 2850) & (tr["exit_bar_index"] - tr["entry_bar_index"] > 3)]
        if len(tr):
            out["XRP"] = x.drop(x.index[[int(tr["entry_bar_index"].iloc[0]) + 2]])
            break
    else:
        raise AssertionError("no trade to censor in the synthetic panel")
    return out


@pytest.fixture(scope="module")
def panel(bars):
    recipe = R.MetaSelectionRecipe(variant="spot_long_flat", data_end="2020-01-01")
    return R.build_meta_panel(recipe, bars, n_jobs=1, verbose=False)


def test_recipe_variants_and_their_panels(bars, panel):
    r = panel.recipe
    assert r.strategy_params == {"SUPERTREND": {"spot_long_flat": True}} and r.track_record == "point_in_time"
    d = R.MetaSelectionRecipe(variant="directional")
    assert d.strategy_params == {} and d.track_record == "closed_panel" and d.set_id != r.set_id
    assert d.config.train_assets == r.config.train_assets and len(d.windows) == 8
    ev, cl = panel.events, panel.closed
    assert set(ev.loc[ev["strategy"] == "SUPERTREND", "side"]) == {1}
    assert (ev["trade_status"] == "closed").sum() == len(cl)
    # closed rows of the event panel = the training panel, except where the point-in-time track record counts an
    # entry the closed-only panel cannot know (censored or still open)
    key = ["strategy", "asset", "decision_time"]
    a = cl.set_index(key)
    b = ev[ev["trade_status"] == "closed"].set_index(key).reindex(a.index)
    cols = [c for c in panel.candidates["RSI"] if not c.startswith("s_")]
    assert np.array_equal(a[cols].to_numpy(float), b[cols].to_numpy(float), equal_nan=True)
    cen = ev[ev["trade_status"] == "censored_data_break"]
    op = ev[ev["trade_status"] == "open_at_end"]
    assert len(cen) + len(op) >= 1 and ev.loc[ev["trade_status"] != "closed", "y"].isna().all()
    for row in cen.itertuples():                    # a censored position ends at the first bar after the break
        ends = bars[row.asset].index
        assert row.exit_time == ends[ends > row.last_mark_time][0]
    assert op["exit_time"].isna().all()
    assert panel.training.equals(ev.loc[ev["trade_status"].eq("closed")])


def test_per_strategy_overrides_reach_only_their_strategy(bars):
    feats = pt.binance_panel_features(bars, d_star=0.3)
    cols = ["raw_close", "v_rvol_30d", "m_n_assets"]
    S = {k: v for k, v in R.MetaSelectionRecipe().strategies.items() if v in ("RSI", "SUPERTREND")}
    from quant_forge import data as qd

    base = ml.build_trade_panel(bars, feats, S, feature_columns=cols, tick_sizes=qd.TICK_SIZES)
    lf = ml.build_trade_panel(bars, feats, S, feature_columns=cols, tick_sizes=qd.TICK_SIZES,
                              strategy_params={"SUPERTREND": {"spot_long_flat": True}})
    pd.testing.assert_frame_equal(base[base["strategy"] == "RSI"].reset_index(drop=True),
                                  lf[lf["strategy"] == "RSI"].reset_index(drop=True))
    assert set(base.loc[base["strategy"] == "SUPERTREND", "side"]) == {-1, 1}
    assert set(lf.loc[lf["strategy"] == "SUPERTREND", "side"]) == {1}
    with pytest.raises(ValueError, match="unknown strategies"):
        ml.build_trade_panel(bars, feats, S, feature_columns=cols, tick_sizes=qd.TICK_SIZES,
                             strategy_params={"TIS": {"ma_length": 20}})
    with pytest.raises(TypeError, match="unknown parameters"):
        ml.build_trade_panel(bars, feats, S, feature_columns=cols, tick_sizes=qd.TICK_SIZES, spot_long_flat=True)


class Recorder:
    mode = "live"
    feature_set = "binance_panel_v1"

    def __init__(self, source):
        self.source, self.rows = source, {}

    def inputs(self, sleeve, asset, t, srow, side, engine):
        x = self.source.inputs(sleeve, asset, t, srow, side, engine)
        self.rows[(sleeve.key, asset, pd.Timestamp(t))] = x
        return x


def _config(panel, inception, traded=TRADED, panel_assets=ASSETS):
    sleeves = []
    for strat, key in R.META_STRATEGIES.items():
        params = (("fee_bps", 5.0), ("slippage_ticks", 0)) + ((("spot_long_flat", True),) if key == "SUPERTREND" else ())
        sleeves.append(pt.SleeveConfig(key, strat, "", "4H", "USDT", "EUR", params, signal_venue="binance",
                                       signal_bar="4h", exec_venue="okx", contract="signal_bars",
                                       feature_set="binance_panel_v1"))
    return pt.EngineConfig(
        name="b_synthetic", mode="research_reproduction", family="T", assets=tuple(traded),
        virtual_assets=tuple(a for a in panel_assets if a not in traded), sleeves=tuple(sleeves), inception=inception,
        portfolios=(pt.PortfolioConfig("P", "U", 100_000.0, budget_units=16.0),),
        cost=pt.CostConfig(fee_bps=10.0, book_cost="none"),
        data=pt.DataConfig(warmup_days=0.0, panels={"binance_usdt": tuple(panel_assets)}),
        valuation=pt.ValuationConfig("okx", "EUR", "4H", "at_barrier"))


def _history(bars, traded=TRADED):
    h = {("binance", f"{a}USDT", "4h"): f for a, f in bars.items()}
    h.update({("okx", f"{a}-EUR", "4H"): eur_from(bars[a], seed=11 + i) for i, a in enumerate(traded)})
    return h


@pytest.fixture(scope="module")
def live_run(bars, panel):
    inception = pd.Timestamp("2019-09-20", tz="UTC")
    cfg = _config(panel, inception)
    history = _history(bars)
    rec = Recorder(pt.BinancePanelLive(cfg, d_star=panel.d_star))
    eng = make_engine(cfg, history, features={"binance_panel_v1": rec})
    pt.run_events(eng, pt.historical_events(history, cfg, start=cfg.inception, include_panel=True))
    return cfg, eng, rec, history


def test_live_inputs_equal_the_batch_event_panel(panel, live_run):
    cfg, eng, rec, history = live_run
    ev = panel.events.set_index(["strategy", "asset", "decision_time"])
    assert len(rec.rows) >= 40 and {k[0] for k in rec.rows} == {"RSI", "DONCHIAN", "TIS", "SUPERTREND"}
    checked = 0
    for (model, asset, t), x in rec.rows.items():
        if (model, asset, t) not in ev.index:
            continue                                 # an entry decided at the last bar never became a trade
        ref = ev.loc[(model, asset, t)]
        cols = panel.candidates[model]
        a, b = x[cols].to_numpy(float), ref[cols].to_numpy(float)
        bad = [c for c, u, v in zip(cols, a, b) if not (u == v or (np.isnan(u) and np.isnan(v)))]
        assert not bad, (model, asset, t, bad[:5], [(float(x[c]), float(ref[c])) for c in bad[:3]])
        assert float(x["v_rvol_30d"]) == float(ref["v_rvol_30d"]) and float(x["raw_close"]) == float(ref["raw_close"])
        checked += 1
    assert checked >= 40
    # the families are all there: bar features, FFD, strategy features, panel features, track record
    one = next(iter(rec.rows.values()))
    for prefix in ("v_", "t_", "ffd_", "m_", "x_", "xr_", "s_", "cal_", "lib_"):
        assert any(c.startswith(prefix) for c in one.index), prefix


def test_the_track_record_comes_from_the_virtual_trades_of_the_whole_panel(panel, live_run):
    cfg, eng, rec, history = live_run
    led = eng.ledger.frame()
    assert set(led["asset"]) == set(ASSETS) and (~led.loc[led["asset"].isin(("BTC", "XRP")), "tradable"]).all()
    assert (led["status"] == "censored").sum() == (panel.events["trade_status"] == "censored_data_break").sum()
    rows = [x for (m, a, t), x in rec.rows.items() if m == "RSI"]
    opened = np.array([float(x["s_open_positions"]) for x in rows])
    assert opened.max() >= 2 / 4                     # more than the two traded assets can explain on their own? no:
    # open positions are counted over the four panel assets and divided by the four assets with data
    assert set(np.round(opened * 4).astype(int)) <= set(range(0, 5)) and np.allclose(opened * 4, np.round(opened * 4))


def test_dropping_the_untraded_assets_from_the_panel_changes_the_inputs(bars, panel, live_run):
    """The feature panel is not the traded universe: the same decision computed on a panel reduced to the traded
    assets (plus BTC, which the market features need) has other cross-sectional, market and track-record inputs."""
    cfg, eng, rec, history = live_run
    (model, asset, t), full = next(((k, v) for k, v in rec.rows.items() if k[0] == "RSI"))
    small = {a: f[f.index <= t] for a, f in bars.items() if a in TRADED + ("BTC",)}
    f3 = pt.binance_panel_features(small, d_star=panel.d_star)[asset].loc[t]
    assert f3["m_n_assets"] == 3.0 and full["m_n_assets"] == 4.0
    diff = [c for c in f3.index if c.startswith(("xr_", "x_", "m_")) and not c.startswith("m_n_")
            and np.isfinite(f3[c]) and np.isfinite(full[c]) and f3[c] != full[c]]
    assert len(diff) >= 10
    # own-asset families do not depend on the panel (compare un-oriented values: the event row is oriented by side)
    f4 = pt.binance_panel_features({a: f[f.index <= t] for a, f in bars.items()}, d_star=panel.d_star)[asset].loc[t]
    own = [c for c in f3.index if c.startswith(("v_", "t_", "cal_", "ffd_", "f_")) and np.isfinite(f3[c])]
    assert len(own) > 30 and all(f3[c] == f4[c] for c in own)
    from quant_forge.paper_trading import runtime

    small_cfg = _config(panel, cfg.inception, panel_assets=ASSETS).replace(virtual_assets=())
    with pytest.raises(pt.ConfigError, match="covers the whole panel"):   # shrinking the panel silently is refused
        runtime.require_valid(small_cfg, check_artifacts=False)


def test_a_replay_continued_past_the_training_data_reads_the_same_causal_inputs(bars, panel):
    """A model set is frozen at its data end; a replay that continues on newer bars needs inputs for the new
    decisions.  The continued event panel is the panel of the longer history: the entries the model set's panel
    already had keep their inputs exactly, new entries appear, and bars of the past that were revised are refused."""
    from quant_forge.paper_trading import prepare as P

    cut = pd.Timestamp("2019-10-01", tz="UTC")
    short = {a: f[f.index <= cut] for a, f in bars.items()}
    base = R.build_meta_panel(dataclasses.replace(panel.recipe, data_end="2019-10-01"), short, n_jobs=1, verbose=False)
    key = ["strategy", "asset", "decision_time"]
    ext = P.extended_events(base, bars, n_jobs=1).set_index(key)
    full, old = panel.events.set_index(key), base.events.set_index(key)
    cols = sorted(set().union(*panel.candidates.values()))
    assert len(ext) == len(full) > len(old) and (ext.index.get_level_values("decision_time") > cut).sum() >= 10
    np.testing.assert_array_equal(ext.loc[full.index, cols].to_numpy(float), full[cols].to_numpy(float))
    np.testing.assert_array_equal(ext.loc[old.index, cols].to_numpy(float), old[cols].to_numpy(float))
    # a position that was still open at the old data end is the same entry, now with its outcome
    was_open = old.index[old["trade_status"].eq("open_at_end")]
    assert len(was_open) >= 1 and ext.loc[was_open, "trade_status"].isin(["closed", "censored_data_break"]).all()
    # the past was revised: one close of one asset, long before the old data end
    revised = dict(bars)
    x = bars["ETH"].copy()
    i = int(np.searchsorted(x.index, pd.Timestamp("2019-06-01", tz="UTC")))
    x.iloc[i, x.columns.get_loc("close")] *= 1.02
    revised["ETH"] = x
    with pytest.raises(pt.ConfigError, match="differ from the training data"):
        P.extended_events(base, revised, n_jobs=1)


def test_frozen_models_of_the_recipe_predict_the_panel_rows(panel):
    """A vintage fitted by the recipe's worker predicts, from a live-style input row, the probability the
    walk-forward gave the same trade."""
    cfg = dataclasses.replace(panel.recipe.config, min_train=60, model_names=("LR",), pca_models=(),
                              feature_selection=False, train_assets=("BTC", "ETH"))
    tab = panel.training
    w0, w1 = pd.Timestamp("2019-09-01", tz="UTC"), pd.Timestamp("2020-01-01", tz="UTC")
    vint, pred = pt.fit_frozen_models(tab, "RSI", [(w0, w1)], panel.candidates["RSI"], cfg, n_jobs=1,
                                      recipe="meta_selection_v1")
    (v,) = vint
    assert v.recipe == "meta_selection_v1" and v.valid_from == w0 and v.n_train >= 60
    assert (tab.loc[tab["strategy"].eq("RSI") & tab["asset"].isin(["BTC", "ETH"]) & (tab["exit_time"] < w0)].shape[0]
            == v.n_train)
    for row, p in zip(pred["row"].head(25), pred["p"].head(25)):
        assert v.predict_one(tab.loc[row]) == pytest.approx(p, abs=1e-12)
