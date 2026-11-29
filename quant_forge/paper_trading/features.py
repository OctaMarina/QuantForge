"""Decision-time meta-model inputs of an OKX event (the feature pipeline of the meta-label transfer study).

Own families (V, T, F, CAL) are computed on the **signal instrument's** bars; panel families (M, R, X) across the OKX
X-USDT panel as of the decision, with the asset entering the cross-section through its signal instrument (the EUR book
for EUR-signal sleeves).  Every column except ``raw_close`` is stored as float32 (as in the study's feature cache).  The
strategy's own features of the signal bar become ``lib_*`` inputs (levels as ratios to the close).

* :func:`okx_meta_features` - batch computation over full histories (identical code to the study's
  ``meta_transfer.okx_features`` + its float32 cast);
* :func:`okx_meta_features_at` - the same pipeline on histories truncated at the decision time (the live path);
* :class:`LiveFeatureSource` evaluates :func:`okx_meta_features_at` on the engine's buffers at a decision;
  :class:`BatchFeatureSource` serves rows of :func:`okx_meta_features` during a replay (never a row after the engine
  clock); ``paper_trading_replay_validation.ipynb`` shows both give identical rows at every replayed decision.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from .. import features as qf
from ..features.trades import relative_levels

__all__ = ["okx_meta_features", "okx_meta_features_at", "candidate_columns", "lib_columns", "event_inputs",
           "LiveFeatureSource", "BatchFeatureSource"]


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
    identify the bar type (a 1Dutc and a 4H decision can share the same ``t`` at 00:00 UTC)."""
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
        raise KeyError(f"{asset}-{quote}: no signal bar ending at {t}")
    return row.loc[t]


def lib_columns(strategy: str) -> list[str]:
    import quant_forge.strategies as qs

    names = qs.get_strategy(strategy).spec.feature_names
    probe = pd.DataFrame({n: [1.0] for n in names} | {"raw_close": [1.0]})
    return list(relative_levels(probe, list(names), close_column="raw_close").columns)


def candidate_columns(feature_columns, strategy: str, excluded) -> list[str]:
    """Model candidates of the study: elapsed model columns (no ``raw_close``, no excluded venue-specific columns)
    plus the strategy's LIB features without raw levels."""
    cols = [c for c in feature_columns if not c.startswith("_") and c != "raw_close"]
    lib = [c for c in lib_columns(strategy) if not c.endswith("_level")]
    return [c for c in cols if c not in set(excluded)] + lib


def event_inputs(feature_row: pd.Series, strategy_features: Mapping[str, float], strategy: str) -> pd.Series:
    """One event's model inputs: the elapsed features of the signal bar + the strategy's ``lib_*`` features."""
    import quant_forge.strategies as qs

    names = list(qs.get_strategy(strategy).spec.feature_names)
    probe = pd.DataFrame({n: [strategy_features.get(n, np.nan)] for n in names}
                         | {"raw_close": [float(feature_row["raw_close"])]})
    lib = relative_levels(probe, names, close_column="raw_close").iloc[0]
    return pd.concat([feature_row, lib])


class BatchFeatureSource:
    """Rows of :func:`okx_meta_features` (``frames[bar][quote][asset]``); refuses rows after the engine clock."""

    mode = "batch"

    def __init__(self, frames: Mapping):
        self.frames = frames

    def features(self, asset: str, quote: str, bar: str, t, market=None) -> pd.Series:
        t = pd.Timestamp(t)
        if market is not None and market.clock is not None and t > market.clock:
            raise AssertionError(f"feature row at {t} requested before the engine reached it ({market.clock})")
        f = self.frames[bar][quote][asset]
        if t not in f.index:
            raise KeyError(f"{asset}-{quote} {bar}: no feature row at {t}")
        return f.loc[t]


class LiveFeatureSource:
    """Evaluates :func:`okx_meta_features_at` on the engine's bar buffers at a decision (the live path)."""

    mode = "live"

    def __init__(self, config):
        self.config = config
        self._own: dict = {}

    def features(self, asset: str, quote: str, bar: str, t, market) -> pd.Series:
        t = pd.Timestamp(t)
        usdt = {a: market.streams[(f"{a}-USDT", bar)].frame() for a in self.config.panel_assets
                if (f"{a}-USDT", bar) in market.streams and len(market.streams[(f"{a}-USDT", bar)])}
        eur = market.streams[(f"{asset}-{quote}", bar)].frame() if quote != "USDT" else None
        if len(self._own) > 4096:
            self._own.clear()
        return okx_meta_features_at(t, asset, quote, usdt, eur, panel_from=self.config.panel_from,
                                    own_cache=self._own, cache_tag=bar)
