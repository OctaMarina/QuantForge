"""Decision-time model inputs: the feature sets of the paper-trading experiments and their batch / live sources.

A *feature set* is a named, versioned way of turning market history into the input row of a meta-model at a decision.
Every sleeve names one (``SleeveConfig.feature_set``); a model set names the one it was trained with and
:meth:`~.models.ModelRegistry.check_sleeve` refuses a mismatch.

``okx_elapsed_v1``     the meta-label transfer study's pipeline (family A).  Own families V, T, F, CAL in elapsed time
                       on the **signal instrument's** OKX bars; panel families M, R, X across the OKX X-USDT panel as
                       of the decision, the asset entering the cross-section through its signal instrument; stored as
                       float32 (the study's feature cache); the strategy's features of the signal bar as ``lib_*``.
``binance_panel_v1``   the economic-value study's pipeline (family B and the research reference).  Bar-count
                       families V, T, F, CAL, R, X, M on the **whole 40-asset Binance 4h panel**
                       (``features.bar_features``), fractional differentiation with the training-only pooled order,
                       raw levels, the strategy's ``lib_*`` features, the point-in-time track record ``S`` over the
                       virtual trades of every panel asset, all oriented by the trade side.

Each set has a **batch** source (computed once over full histories; the replay engine may only read rows at or before
its clock) and a **live** source (recomputed at the decision from the engine's buffers, which hold nothing later).
Their equality at replayed decisions is part of the validation.  Caches of the live sources are keyed by venue,
instrument, bar and time: a daily and a 4-hour decision at the same 00:00 UTC never share an entry.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from .. import features as qf
from ..features.trades import orient_by_side, relative_levels, track_record_features

__all__ = ["okx_meta_features", "okx_meta_features_at", "candidate_columns", "lib_columns", "event_inputs",
           "binance_panel_features", "pooled_ffd_order", "binance_event_inputs", "virtual_track_record", "FeatureError",
           "NotInResearchUniverse",
           "OkxElapsedBatch", "OkxElapsedLive", "BinancePanelBatch", "BinancePanelLive", "NoFeatures",
           "FEATURE_SETS", "feature_set_streams", "feature_set_columns", "S_COLUMNS", "BatchFeatureSource",
           "LiveFeatureSource"]

#: feature set id -> description
FEATURE_SETS = {
    "okx_elapsed_v1": "elapsed-time families on OKX bars, OKX X-USDT panel, float32 (meta-label transfer study)",
    "binance_panel_v1": "bar-count families on the 40-asset Binance 4h panel + FFD + LIB + point-in-time track record",
    "none": "no model inputs (uniform sizing only)",
}


class FeatureError(RuntimeError):
    """The model inputs of a decision cannot be produced from data available at the decision."""


class NotInResearchUniverse(FeatureError):
    """The opportunity is not a closed trade of the research panel (``data.replay_universe``)."""


# ================================================================================================ okx_elapsed_v1
def _f32(x: pd.DataFrame) -> pd.DataFrame:
    return x.astype({c: np.float32 for c in x.columns if c != "raw_close"})


def okx_meta_features(usdt: Mapping[str, pd.DataFrame], eur: Mapping[str, pd.DataFrame], *, panel_from,
                      n_jobs: int = 8) -> dict:
    """``{"USDT": {asset: frame}, "EUR": {asset: frame}}`` for one bar type (rows from ``panel_from`` on)."""
    from joblib import Parallel, delayed

    names = list(usdt)
    own_u = dict(zip(names, Parallel(n_jobs=n_jobs)(delayed(qf.elapsed_asset_features)(usdt[a]) for a in names)))
    own_e = {a: qf.elapsed_asset_features(b) for a, b in eur.items()}
    cut = lambda f: f.loc[f.index >= panel_from]          # noqa: E731
    base = {a: cut(f) for a, f in own_u.items()}
    pan_u = qf.asynchronous_panel_features(base)
    out = {"USDT": {a: pd.concat([base[a], pan_u[a]], axis=1) for a in names}, "EUR": {}}
    for a, f in own_e.items():
        d = dict(base)
        d[a] = cut(f)
        out["EUR"][a] = pd.concat([d[a], qf.asynchronous_panel_features(d)[a]], axis=1)
    return {q: {a: _f32(x) for a, x in v.items()} for q, v in out.items()}


def okx_meta_features_at(t, asset: str, quote: str, usdt: Mapping[str, pd.DataFrame], eur_frame: pd.DataFrame | None,
                         *, panel_from, own_cache: dict | None = None, cache_tag: str = "") -> pd.Series:
    """Feature row of ``asset`` (signal instrument ``<asset>-<quote>``) at decision time ``t`` from histories that
    end at ``t`` (bars ending after ``t`` are removed here, so nothing later can enter).

    ``own_cache`` reuses the panel's own-family features between decisions at the same ``t``; ``cache_tag`` must
    identify the venue and bar type (a 1Dutc and a 4H decision can share the same ``t`` at 00:00 UTC)."""
    t = pd.Timestamp(t)
    cut = lambda f: f.loc[f.index >= panel_from]          # noqa: E731
    own_cache = {} if own_cache is None else own_cache
    base = {}
    for a, b in usdt.items():
        k = (cache_tag, f"{a}-USDT", t)
        if k not in own_cache:
            own_cache[k] = cut(qf.elapsed_asset_features(b.loc[b.index <= t]))
        base[a] = own_cache[k]
    d = dict(base)
    if quote != "USDT":
        d[asset] = cut(qf.elapsed_asset_features(eur_frame.loc[eur_frame.index <= t]))
    row = _f32(pd.concat([d[asset], qf.asynchronous_panel_features(d)[asset]], axis=1))
    if t not in row.index:
        raise FeatureError(f"{asset}-{quote}: no signal bar ending at {t}")
    return row.loc[t]


def lib_columns(strategy: str) -> list[str]:
    import quant_forge.strategies as qs

    names = qs.get_strategy(strategy).spec.feature_names
    probe = pd.DataFrame({n: [1.0] for n in names} | {"raw_close": [1.0]})
    return list(relative_levels(probe, list(names), close_column="raw_close").columns)


def candidate_columns(feature_columns, strategy: str, excluded) -> list[str]:
    """Model candidates of the transfer study: elapsed model columns (no ``raw_close``, no excluded venue-specific
    columns) plus the strategy's LIB features without raw levels."""
    cols = [c for c in feature_columns if not c.startswith("_") and c != "raw_close"]
    lib = [c for c in lib_columns(strategy) if not c.endswith("_level")]
    return [c for c in cols if c not in set(excluded)] + lib


def event_inputs(feature_row: pd.Series, strategy_features: Mapping[str, float], strategy: str) -> pd.Series:
    """One event's model inputs: the bar features of the signal bar + the strategy's ``lib_*`` features."""
    import quant_forge.strategies as qs

    names = list(qs.get_strategy(strategy).spec.feature_names)
    probe = pd.DataFrame({n: [strategy_features.get(n, np.nan)] for n in names}
                         | {"raw_close": [float(feature_row["raw_close"])]})
    lib = relative_levels(probe, names, close_column="raw_close").iloc[0]
    return pd.concat([feature_row, lib])


class OkxElapsedBatch:
    """Rows of :func:`okx_meta_features` (``frames[bar][quote][asset]``); refuses rows after the engine clock."""

    mode = "batch"
    feature_set = "okx_elapsed_v1"

    def __init__(self, frames: Mapping):
        self.frames = frames

    def row(self, asset: str, quote: str, bar: str, t, market=None) -> pd.Series:
        t = pd.Timestamp(t)
        if market is not None and market.clock is not None and t > market.clock:
            raise AssertionError(f"feature row at {t} requested before the engine reached it ({market.clock})")
        f = self.frames[bar][quote][asset]
        if t not in f.index:
            raise FeatureError(f"{asset}-{quote} {bar}: no feature row at {t}")
        return f.loc[t]

    def inputs(self, sleeve, asset: str, t, srow, side: int, engine) -> pd.Series:
        return event_inputs(self.row(asset, sleeve.signal_quote, sleeve.signal_bar_code, t, engine),
                            srow.features if srow is not None else {}, sleeve.strategy)


class OkxElapsedLive:
    """Evaluates :func:`okx_meta_features_at` on the engine's bar buffers at a decision (the live path)."""

    mode = "live"
    feature_set = "okx_elapsed_v1"

    def __init__(self, config):
        self.config = config
        self._own: dict = {}

    def row(self, asset: str, quote: str, bar: str, t, market) -> pd.Series:
        t = pd.Timestamp(t)
        panel = self.config.data.panels.get("okx_usdt", ())
        usdt = {a: market.streams[("okx", f"{a}-USDT", bar)].frame() for a in panel
                if ("okx", f"{a}-USDT", bar) in market.streams and len(market.streams[("okx", f"{a}-USDT", bar)])}
        eur = market.streams[("okx", f"{asset}-{quote}", bar)].frame() if quote != "USDT" else None
        if len(self._own) > 4096:
            self._own.clear()
        return okx_meta_features_at(t, asset, quote, usdt, eur, panel_from=self.config.data.panel_from_ts,
                                    own_cache=self._own, cache_tag=f"okx|{bar}")

    def inputs(self, sleeve, asset: str, t, srow, side: int, engine) -> pd.Series:
        return event_inputs(self.row(asset, sleeve.signal_quote, sleeve.signal_bar_code, t, engine),
                            srow.features if srow is not None else {}, sleeve.strategy)


# ================================================================================================ binance_panel_v1
def pooled_ffd_order(bar_feats: Mapping[str, pd.DataFrame], *, train_end, grid, thresh: float = 1e-4,
                     bars_per_day: int = 6) -> float:
    """The research's pooled FFD order: the smallest order of ``grid`` that makes the log close stationary on the
    bars before ``train_end`` (``features.select_ffd_order``).  A training-only constant: serving reads it from the
    model manifest."""
    sel = qf.select_ffd_order({a: f["_log_close"] for a, f in bar_feats.items()}, train_end=train_end, grid=list(grid),
                              thresh=thresh, bars_per_day=bars_per_day)
    return float(sel.pooled)


def binance_panel_features(bars: Mapping[str, pd.DataFrame], *, d_star: float, bars_per_day: int = 6, btc: str = "BTC",
                           ffd_thresh: float = 1e-4, n_jobs: int = 1, base: Mapping | None = None) -> dict[str, pd.DataFrame]:
    """``{asset: frame}``: ``bar_features`` of the panel + FFD features of order ``d_star`` + raw levels (the bar
    features of ``meta_labeling_economic_value``; the panel is whatever assets ``bars`` holds - the research and the
    paper engine pass all 40).  ``base``: an already computed ``bar_features(bars)``."""
    feats = base if base is not None else qf.bar_features(bars, bars_per_day=bars_per_day, btc=btc, n_jobs=n_jobs)
    return qf.add_raw_levels(qf.add_ffd_features(feats, d_star, thresh=ffd_thresh, bars_per_day=bars_per_day), bars)


def binance_event_inputs(bar_row: pd.Series, strategy_features: Mapping[str, float], strategy: str, side: int,
                         track_record: Mapping[str, float]) -> pd.Series:
    """One event's inputs of the ``binance_panel_v1`` set: bar features of the signal bar, the strategy's ``lib_*``
    features (levels relative to the signal close), the track record, everything direction-carrying oriented by
    ``side`` - the row :func:`quant_forge.metalabeling.prepare_meta_dataset` builds for a trade of the panel."""
    import quant_forge.strategies as qs

    names = list(qs.get_strategy(strategy).spec.feature_names)
    probe = pd.DataFrame({n: [strategy_features.get(n, np.nan)] for n in names}
                         | {"raw_close": [float(bar_row["raw_close"])]})
    lib = relative_levels(probe, names, close_column="raw_close")
    frame = pd.concat([pd.DataFrame([bar_row.to_dict()]), lib,
                       pd.DataFrame([dict(track_record)])], axis=1).assign(side=int(side))
    return orient_by_side(frame).iloc[0].drop(labels=["side"])


class BinancePanelBatch:
    """Rows of the all-status event panel of a :class:`~.recipes.MetaPanel` (``panel.events``), keyed by
    ``(model id, asset, decision time)``; refuses rows after the engine clock.

    ``research_rows`` with ``research_only`` is the audit of a study's own trade list
    (``data.replay_universe: research_closed_trades``): only the closed trades of the research panel, with the very
    rows its models were evaluated on - for the ``directional`` recipe the closed-panel track record, which no causal
    system can compute.  Every other replay reads the point-in-time event panel only."""

    mode = "batch"
    feature_set = "binance_panel_v1"

    def __init__(self, events: pd.DataFrame, research_rows: pd.DataFrame | None = None, research_only: bool = False):
        self.research_only = bool(research_only and research_rows is not None)
        self._frames = [f for f in (research_rows, None if self.research_only else events) if f is not None]
        self._pos = [{(s, a, pd.Timestamp(t)): i for i, (s, a, t) in
                      enumerate(zip(f["strategy"], f["asset"], f["decision_time"]))} for f in self._frames]
        self.columns = list(events.columns)

    def inputs(self, sleeve, asset: str, t, srow, side: int, engine) -> pd.Series:
        t = pd.Timestamp(t)
        if engine is not None and engine.clock is not None and t > engine.clock:
            raise AssertionError(f"feature row at {t} requested before the engine reached it ({engine.clock})")
        for f, pos in zip(self._frames, self._pos):
            i = pos.get((sleeve.model or sleeve.key, asset, t))
            if i is not None:
                return f.iloc[i]
        if self.research_only:
            raise NotInResearchUniverse(f"{sleeve.model} {asset} at {t}: not a closed trade of the research panel")
        raise FeatureError(f"{sleeve.model} {asset}: no event row at {t} in the batch panel")


class BinancePanelLive:
    """The ``binance_panel_v1`` row recomputed at the decision from the engine's buffers and its virtual trade ledger
    (nothing after the decision exists in either).  The bar features of one barrier are computed once and shared by
    every entry decided at it (cache key: venue, bar, time)."""

    mode = "live"
    feature_set = "binance_panel_v1"

    def __init__(self, config, *, d_star: float, bars_per_day: int = 6, ffd_thresh: float = 1e-4, btc: str = "BTC",
                 n_jobs: int = 1):
        self.config, self.d_star, self.bpd, self.thresh, self.btc, self.n_jobs = (
            config, float(d_star), bars_per_day, ffd_thresh, btc, n_jobs)
        self._cache: dict = {}

    def panel_at(self, bar: str, t, engine) -> dict:
        key = ("binance", bar, pd.Timestamp(t))
        if key not in self._cache:
            self._cache.clear()                              # one barrier at a time
            bars = {}
            for a in self.config.data.panels.get("binance_usdt", ()):
                buf = engine.streams.get(("binance", f"{a}USDT", bar))
                if buf is not None and len(buf):
                    f = buf.frame()
                    bars[a] = f.loc[f.index <= key[2]]
            if self.btc not in bars:
                raise FeatureError(f"feature panel: no {self.btc} bars at {t}")
            self._cache[key] = binance_panel_features(bars, d_star=self.d_star, bars_per_day=self.bpd, btc=self.btc,
                                                      ffd_thresh=self.thresh, n_jobs=self.n_jobs)
        return self._cache[key]

    def inputs(self, sleeve, asset: str, t, srow, side: int, engine) -> pd.Series:
        t = pd.Timestamp(t)
        feats = self.panel_at(sleeve.signal_bar_code, t, engine)
        if asset not in feats or t not in feats[asset].index:
            raise FeatureError(f"{asset}: no Binance {sleeve.signal_bar_code} bar ending at {t} in the feature panel")
        row = feats[asset].loc[t, qf.model_columns(feats[asset])]
        rec = engine.ledger.track_record(sleeve.model or sleeve.key, asset, t, n_assets=float(row["m_n_assets"]))
        return binance_event_inputs(row, srow.features if srow is not None else {}, sleeve.strategy, side, rec)


class NoFeatures:
    """Feature set ``none``: an empty row (uniform sizing needs no inputs)."""

    mode = "none"
    feature_set = "none"

    def inputs(self, sleeve, asset, t, srow, side, engine) -> pd.Series:
        return pd.Series(dtype=float)


def virtual_track_record(table: pd.DataFrame, strategy: str, asset: str, t, n_assets: float) -> dict:
    """Family ``S`` of an entry of ``strategy`` on ``asset`` decided at ``t``, from a table of virtual trades
    (columns ``strategy``, ``asset``, ``decision_time``, ``entry_time``, ``exit_time``, ``trade_return``, ``y``,
    ``closed``) that already contains the entries decided at ``t`` (:func:`features.track_record_features` with
    ``closed=``: the same function as the research panel)."""
    t = pd.Timestamp(t)
    m = (table["strategy"].eq(strategy) & table["asset"].eq(asset) & table["decision_time"].eq(t)).to_numpy()
    if not m.any():
        raise FeatureError(f"track record: entry of {strategy} {asset} at {t} is not in the virtual ledger")
    tab = table.assign(m_n_assets=float(n_assets))
    out = track_record_features(tab, closed=tab["closed"].to_numpy())
    return out.loc[tab.index[m][-1]].to_dict()


_COLUMNS_CACHE: dict = {}
S_COLUMNS = ("s_swr_30", "s_mr_30", "s_swr_100", "s_mr_100", "s_awr_100", "s_wr_asset_10", "s_wr_asset_30",
             "s_open_positions", "s_signals_24h", "s_closed_30d")


def _probe_bars(n: int, freq: str, seed: int) -> pd.DataFrame:
    from ..data.bars import klines_to_bars

    rng = np.random.default_rng(seed)
    t0 = int(pd.Timestamp("2020-01-01", tz="UTC").timestamp() * 1000)
    step = int(pd.Timedelta(freq).total_seconds() * 1000)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[100.0, c[:-1]]
    v = rng.lognormal(3, 0.5, n)
    k = pd.DataFrame({"open_time": t0 + step * np.arange(n), "open": o, "high": np.maximum(o, c) * 1.002,
                      "low": np.minimum(o, c) * 0.998, "close": c, "volume": v, "quote_volume": v * c,
                      "n_trades": 100.0, "taker_buy_base": v * 0.5})
    return klines_to_bars(k, bar=pd.Timedelta(freq), warmup_days=0)


def feature_set_columns(feature_set: str, strategy: str, config=None, registry=None) -> list | None:
    """Names of the model inputs a feature set produces for a strategy (probed on a small synthetic panel: the
    column names do not depend on the data).  Used to check that every input of a model exists."""
    key = (feature_set, strategy)
    if key in _COLUMNS_CACHE:
        return _COLUMNS_CACHE[key]
    lib = [c for c in lib_columns(strategy) if not c.endswith("_level")]
    if feature_set == "none":
        cols = []
    elif feature_set == "okx_elapsed_v1":
        bars = {a: _probe_bars(260, "4h", i) for i, a in enumerate(("BTC", "AAA"))}
        own = {a: qf.elapsed_asset_features(b) for a, b in bars.items()}
        row = pd.concat([own["AAA"], qf.asynchronous_panel_features(own)["AAA"]], axis=1)
        cols = [c for c in row.columns if not c.startswith("_")] + lib
    elif feature_set == "binance_panel_v1":
        bars = {a: _probe_bars(260, "4h", i) for i, a in enumerate(("BTC", "AAA", "BBB"))}
        f = binance_panel_features(bars, d_star=0.3)["AAA"]
        cols = qf.model_columns(f) + lib + list(S_COLUMNS)
    else:
        return None
    _COLUMNS_CACHE[key] = cols
    return cols


def feature_set_streams(config, sleeve, asset: str) -> list:
    """Streams (besides the sleeve's own signal stream) whose bar at the decision the feature set needs."""
    bar = sleeve.signal_bar_code
    if sleeve.feature_set == "okx_elapsed_v1":
        return [("okx", f"{a}-USDT", bar) for a in config.data.panels.get("okx_usdt", ())]
    if sleeve.feature_set == "binance_panel_v1":
        return [("binance", f"{a}USDT", bar) for a in config.data.panels.get("binance_usdt", ())]
    return []


# names of the first engine version
BatchFeatureSource = OkxElapsedBatch
LiveFeatureSource = OkxElapsedLive
