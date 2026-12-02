"""Model recipes of the paper-trading experiments: the declared, reproducible way each model set is built.

``meta_selection_v1`` (:class:`MetaSelectionRecipe`) is the META of ``meta_labeling_economic_value_quant_forge.ipynb``
and ``meta_labeling_portfolio_validation.ipynb``, extracted without change into library calls:

* 4h Binance spot bars of the 40 research assets (``quant_forge.data``), first 30 days dropped;
* bar features V, T, F, CAL, R, X, M on the **whole 40-asset panel** (``features.bar_features``), fractional
  differentiation of log open / close / volume with the pooled order chosen on bars before the first walk-forward
  window (``select_ffd_order``; 0.3 on the research data), raw levels;
* the four primary strategies on every asset at 5 bps per fill, no slippage (``metalabeling.build_trade_panel``): the
  **Binance training-label convention** ``y = 1[net trade return > 0]``;
* track record ``S``, orientation by side, candidates (``metalabeling.prepare_meta_dataset``);
* per strategy and 12-month window from 2019-03-01: ``metalabeling.fit_window`` on the ``SEEN`` assets' trades that
  exited before the window (coverage filter, purged calendar K-fold, redundancy clusters, placebos, clustered MDA
  selection, LR / RF / HGB on the full and the selected set + LR-PCA, lowest inner log loss = META, Platt
  calibration on the inner out-of-fold probabilities, sizing constants from the same training trades).

Two variants, two model sets (never one ambiguous name):

``directional``     the original experiment: SuperTrend long and short.  Reproduces the study's walk-forward cache
                    (same cache key, same predictions) - a research simulation, not executable on OKX spot.
``spot_long_flat``  the spot adaptation: SuperTrend with ``spot_long_flat=True`` (a short signal closes the long and
                    opens nothing).  The strategy path is **regenerated** (removing the shorts changes the cooldown and
                    therefore later longs), its labels with it, and every model is refitted on that panel (the
                    all-strategies win rate ``s_awr_100`` enters all four models).  The track record is the
                    point-in-time form (open positions = every entry that has not exited), which a refit at any later
                    date reproduces without knowing which positions close afterwards.

Training labels are always Binance outcomes under the research cost convention (the *source*); what an OKX EUR
portfolio realises (the *target*) is measured by the paper engine and never used as a historical label.
"""

from __future__ import annotations

import dataclasses
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import pandas as pd

from .. import __version__ as QF_VERSION
from .. import data as qd
from .. import metalabeling as ml
from .. import strategies as qs
from ..utils import DEFAULT_CACHE_ROOT, DiskCache, frame_fingerprint
from ..validation import calendar_windows
from .features import binance_panel_features, pooled_ffd_order
from .models import FrozenMetaModel, ModelRegistry, columns_hash

__all__ = ["MetaSelectionRecipe", "MetaPanel", "META_STRATEGIES", "meta_recipe", "build_meta_panel",
           "research_walk_forward_cache", "fit_meta_models", "compare_with_cache", "model_set_manifest",
           "EVENT_COLUMNS", "code_fingerprint"]

#: registered strategy -> model id (the short names of the research notebooks)
META_STRATEGIES = {"rsi_cross_above": "RSI", "donchian_breakout_continuation": "DONCHIAN",
                   "tis_btc_momentum_confluence": "TIS", "supertrend_regime_confluence": "SUPERTREND"}
OHLCV = ["open", "high", "low", "close", "volume"]
#: columns of the all-status event panel beyond the research trade columns
EVENT_COLUMNS = ml.TRADE_COLUMNS + ("trade_status", "event_id", "exit_decision_time", "exit_price", "sl_price",
                                    "tp_price", "exit_time_is_bar_end_proxy", "last_mark_price", "last_mark_time")


def code_fingerprint() -> dict:
    """Library version and git commit (``dirty`` when the tree has uncommitted changes) of the code that built an
    artifact."""
    root = Path(__file__).resolve().parents[2]
    out = {"quant_forge": QF_VERSION}
    try:
        out["git_commit"] = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                           text=True, timeout=10).stdout.strip() or None
        out["git_dirty"] = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "quant_forge"],
                                               capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:                       # no git available: the version alone
        out["git_commit"] = None
    return out


@dataclass(frozen=True)
class MetaSelectionRecipe:
    """Frozen parameters of ``meta_selection_v1`` (defaults = the research notebooks; nothing here is tuned)."""

    variant: str = "directional"                 # "directional" | "spot_long_flat"
    data_end: str = "2026-11-19"                 # exclusive end of the bars (the research DATA_END)
    interval: str = "4h"
    bars_per_day: int = 6
    warmup_days: float = 30.0
    fee_bps: float = 5.0                         # training-label cost convention: per fill, on the Binance fills
    slippage_ticks: int = 0
    wf_start: str = "2019-03-01"
    wf_years: int = 1
    ffd_grid: tuple = tuple(round(0.1 * i, 1) for i in range(0, 11))
    ffd_thresh: float = 1e-4
    seed: int = 0
    cover_all_events: bool = False               # the fold edges of the original notebook
    size_cap: float = 10.0
    recipe_id: str = "meta_selection_v1"
    feature_set: str = "binance_panel_v1"

    def __post_init__(self):
        if self.variant not in ("directional", "spot_long_flat"):
            raise ValueError("variant must be 'directional' or 'spot_long_flat'")

    # ---------------------------------------------------------------- derived
    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp(self.data_end, tz="UTC")

    @property
    def strategies(self) -> dict:
        """``{Strategies member: model id}`` in the research order."""
        return {qs.Strategies(k): v for k, v in META_STRATEGIES.items()}

    @property
    def strategy_params(self) -> dict:
        """Per-strategy config overrides of the variant (the long/flat adaptations of the strategy catalog)."""
        if self.variant == "directional":
            return {}
        from ..strategy_testing.catalog import strategy_info

        return {mid: dict(strategy_info(name).spot_overrides) for name, mid in META_STRATEGIES.items()
                if strategy_info(name).spot_overrides}

    @property
    def track_record(self) -> str:
        """``closed_panel`` (research: positions that never close in the data are unknown) or ``point_in_time``."""
        return "closed_panel" if self.variant == "directional" else "point_in_time"

    @property
    def windows(self) -> list:
        return calendar_windows(self.wf_start, end=self.end, years=self.wf_years)

    @property
    def config(self) -> ml.MetaLabelingConfig:
        return ml.MetaLabelingConfig(train_assets=tuple(qd.SEEN_ASSETS), seed=self.seed,
                                     cover_all_events=self.cover_all_events)

    @property
    def set_id(self) -> str:
        return f"{self.recipe_id}/{self.variant}"

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["strategy_params"] = self.strategy_params
        d["track_record"] = self.track_record
        d["train_assets"] = list(qd.SEEN_ASSETS)
        d["metalabeling_config"] = self.config.cache_key()
        return d


def meta_recipe(variant: str, **kw) -> MetaSelectionRecipe:
    return MetaSelectionRecipe(variant=variant, **kw)


@dataclass
class MetaPanel:
    """Everything a recipe derives from the bars before any model is fitted."""

    recipe: MetaSelectionRecipe
    bars: Mapping[str, pd.DataFrame]
    feats: Mapping[str, pd.DataFrame]          # bar features incl. FFD and raw levels, per asset
    d_star: float                              # pooled FFD order (training-only constant)
    feature_columns: list                      # model columns of the bar features
    closed: pd.DataFrame                       # training panel: closed trades, features, track record, y
    events: pd.DataFrame                       # every executed entry (closed, open, censored), point-in-time track record
    candidates: dict                           # {model id: candidate columns}
    family: dict
    timing: dict = field(default_factory=dict)

    @property
    def training(self) -> pd.DataFrame:
        """The table models are fitted on: the research closed-trade panel (``directional``) or the closed rows of
        the point-in-time event panel (``spot_long_flat``)."""
        if self.recipe.track_record == "closed_panel":
            return self.closed
        return self.events.loc[self.events["trade_status"].eq("closed")]

    def data_fingerprint(self) -> str:
        return frame_fingerprint(self.bars, columns=OHLCV)


def build_meta_panel(recipe: MetaSelectionRecipe, bars: Mapping[str, pd.DataFrame] | None = None, *, n_jobs: int = 8,
                     update: bool = False, verbose: bool = True) -> MetaPanel:
    """Bars -> features -> strategy runs -> the closed (training) and the all-status (decision) trade panels."""
    t0 = time.time()
    if bars is None:
        bars = qd.load_binance_bars(qd.ALL_ASSETS, end=recipe.end, interval=recipe.interval,
                                    warmup_days=recipe.warmup_days, update=update)
    t1 = time.time()
    from .. import features as qf

    base = qf.bar_features(bars, bars_per_day=recipe.bars_per_day, btc="BTC")
    d_star = pooled_ffd_order(base, train_end=recipe.windows[0][0], grid=list(recipe.ffd_grid),
                              thresh=recipe.ffd_thresh, bars_per_day=recipe.bars_per_day)
    feats = binance_panel_features(bars, d_star=d_star, bars_per_day=recipe.bars_per_day,
                                   ffd_thresh=recipe.ffd_thresh, base=base)
    cols = qf.model_columns(feats["BTC"])
    t2 = time.time()
    common = dict(feature_columns=cols, tick_sizes=qd.TICK_SIZES, fee_bps=recipe.fee_bps,
                  slippage_ticks=recipe.slippage_ticks, n_jobs=n_jobs, strategy_params=recipe.strategy_params or None)
    closed = ml.build_trade_panel(bars, feats, recipe.strategies, **common)
    closed["group"] = ml.assign_groups(closed, {"SEEN": qd.SEEN_ASSETS, "NEW": qd.NEW_ASSETS})
    ds = ml.prepare_meta_dataset(closed)
    events = ml.build_trade_panel(bars, feats, recipe.strategies, keep=EVENT_COLUMNS, statuses="all", **common)
    events["group"] = ml.assign_groups(events, {"SEEN": qd.SEEN_ASSETS, "NEW": qd.NEW_ASSETS})
    de = ml.prepare_meta_dataset(events)
    assert de.candidates == ds.candidates, "the event panel and the training panel must have the same candidates"
    cands = {s: ds.candidates_for(s) for s in recipe.strategies.values()}
    panel = MetaPanel(recipe, bars, feats, float(d_star), cols, ds.trades, de.trades, cands, ds.family,
                      {"bars_s": t1 - t0, "features_s": t2 - t1, "strategies_s": time.time() - t2})
    if verbose:
        print(f"[{recipe.set_id}] {len(bars)} assets, {sum(map(len, bars.values())):,} bars; pooled FFD order {d_star}; "
              f"{len(panel.closed):,} closed trades, {len(panel.events):,} executed entries "
              f"({time.time() - t0:.0f} s)")
    return panel


def research_walk_forward_cache(panel: MetaPanel) -> DiskCache:
    """The walk-forward cache of ``meta_labeling_economic_value_quant_forge.ipynb`` addressed with the notebook's own
    key (configuration, windows, strategies, fee, FFD order, data fingerprint, library version).  Only the
    ``directional`` variant has such a cache."""
    r = panel.recipe
    return DiskCache(DEFAULT_CACHE_ROOT / "meta_econ_qf", key={
        "config": r.config.cache_key(), "windows": [str(w) for w in r.windows], "strategies": list(r.strategies.values()),
        "fee": r.fee_bps, "ffd": [panel.d_star, r.ffd_thresh], "data": panel.data_fingerprint(),
        "quant_forge": QF_VERSION})


def _fit_one(g, w0, w1, cands, config, name, inner_n_jobs):
    return ml.fit_window(g, w0, w1, cands, config, name=name, n_jobs=inner_n_jobs, keep_models=True)


def fit_meta_models(panel: MetaPanel, windows=None, *, n_jobs: int = 8, inner_n_jobs: int = 2,
                    verbose: bool = True) -> tuple[ModelRegistry, pd.DataFrame, dict]:
    """Fit every ``(strategy, window)`` of the recipe and keep the META objects.

    Returns ``(registry, predictions, diagnostics)``: ``predictions`` hold the calibrated probability of every
    closed test trade (``row`` = index in ``panel.training``), ``diagnostics[(model id, w0)]`` the per-window
    summary (training size, META combination, inner log losses, selected clusters).
    """
    from joblib import Parallel, delayed

    r = panel.recipe
    cfg = r.config
    windows = list(windows) if windows is not None else r.windows
    table = panel.training
    months = 12 * r.wf_years
    tasks, frames = [], {}
    for s in r.strategies.values():
        cols = list(dict.fromkeys(cfg.required_columns() + list(panel.candidates[s])))
        frames[s] = table.loc[table["strategy"].eq(s), cols]
        tasks += [(s, w0, w1) for w0, w1 in windows]
    order = sorted(range(len(tasks)), key=lambda i: -int(tasks[i][1].value))      # largest training sets first
    t0 = time.time()
    res = Parallel(n_jobs=min(n_jobs, len(tasks)), backend="loky")(
        delayed(_fit_one)(frames[tasks[i][0]], tasks[i][1], tasks[i][2], list(panel.candidates[tasks[i][0]]), cfg,
                          tasks[i][0], inner_n_jobs) for i in order)
    out = dict(zip(order, res))
    vint, preds, diag = [], [], {}
    for i, (s, w0, w1) in enumerate(tasks):
        fit = out[i]
        if fit is None:
            continue
        d = fit.diagnostics
        m, t = d["models"][d["meta"]], d["tuning"][d["meta"]]
        vint.append(FrozenMetaModel(
            model_id=s, valid_from=pd.Timestamp(w0), valid_until=pd.Timestamp(w1),
            refit_due=pd.Timestamp(w0) + pd.DateOffset(months=months), combo=d["meta"], params=m["params"],
            columns=list(m["columns"]), estimator=m["estimator"], calibrator=m["calibrator"], pca=m["pca"],
            constants=d["constants"], n_train=int(d["n_train"]), recipe=r.recipe_id,
            info={"inner_ll": t["inner_ll"], "prior_inner_ll": d["prior_inner_ll"], "platt": list(d["platt"]),
                  "n_usable": d["n_usable"], "n_test": d["n_test"], "selected_clusters": len(d["selected"]),
                  "tuning": {k: {"inner_ll": v["inner_ll"], "params": v["params"]} for k, v in d["tuning"].items()}}))
        preds.append(fit.predictions[["row", "p", "prior", "window", "meta"]].assign(model=s))
        diag[(s, pd.Timestamp(w0))] = {"n_train": d["n_train"], "n_test": d["n_test"], "meta": d["meta"],
                                       "inner_ll": t["inner_ll"], "prior_inner_ll": d["prior_inner_ll"],
                                       "selected": d["selected"], "n_usable": d["n_usable"]}
    if verbose:
        print(f"[{r.set_id}] {len(tasks)} (strategy, window) pairs, {len(vint)} fitted, {time.time() - t0:.0f} s")
    return ModelRegistry(vint), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()), diag


def compare_with_cache(panel: MetaPanel, predictions: pd.DataFrame, diagnostics: dict) -> pd.DataFrame:
    """Refit against the research walk-forward cache (``directional`` only): per fitted window, whether the cache holds
    it, same training size, same META combination, same predicted rows and the largest probability difference."""
    cache = research_walk_forward_cache(panel)
    rows = []
    for (s, w0), d in diagnostics.items():
        key = ml.window_key(s, w0)
        row = {"model": s, "window": w0.date(), "in cache": key in cache}
        if key in cache:
            ref = cache.load(key)
            mine = predictions[(predictions["model"] == s) & (predictions["window"] == w0)].set_index("row")["p"]
            theirs = ref.predictions.set_index("row")["p"]
            row.update({"same n_train": int(ref.diagnostics["n_train"]) == int(d["n_train"]),
                        "same META": ref.diagnostics["meta"] == d["meta"],
                        "same rows": set(mine.index) == set(theirs.index),
                        "max |p - p_cache|": float((mine - theirs.reindex(mine.index)).abs().max())})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["cache_root"] = str(cache.root)
    return out


def model_set_manifest(panel: MetaPanel, registry: ModelRegistry, *, extra: Mapping | None = None) -> dict:
    """Metadata persisted next to the model bytes (see :mod:`quant_forge.paper_trading.models`)."""
    r = panel.recipe
    inv = {v: k for k, v in META_STRATEGIES.items()}
    tr = panel.training
    man = {
        "set_id": r.set_id, "recipe": r.recipe_id, "variant": r.variant, "feature_set": r.feature_set,
        "recipe_parameters": r.to_dict(),
        "models": {mid: {"strategy": inv[mid], "signal_bar": r.interval, "signal_venue": "binance",
                         "signal_quote": "USDT", "feature_set": r.feature_set,
                         "strategy_params": {"fee_bps": r.fee_bps, "slippage_ticks": r.slippage_ticks,
                                             **r.strategy_params.get(mid, {})},
                         "candidates": len(panel.candidates[mid]), "candidates_schema": columns_hash(panel.candidates[mid])}
                   for mid in r.strategies.values()},
        "training": {"universe": "SEEN (20 Binance spot assets)", "train_assets": list(qd.SEEN_ASSETS),
                     "label": "y = 1[net trade return > 0] on Binance fills (next 4h open), "
                              f"{r.fee_bps:g} bps per fill, no slippage",
                     "eligibility": "trades whose exit fill is before the vintage's cut-off (valid_from)",
                     "track_record": r.track_record, "data_end": r.data_end, "data_fingerprint": panel.data_fingerprint(),
                     "pooled_ffd_order": panel.d_star, "ffd_train_end": r.wf_start,
                     "panel_assets": list(panel.bars), "closed_trades": int(tr["strategy"].size)},
        "refit": {"months": 12 * r.wf_years, "anchor": r.wf_start,
                  "rule": "a new vintage at every anniversary of the anchor, trained on trades exited before it"},
        "feature_columns": list(panel.feature_columns), "feature_columns_schema": columns_hash(panel.feature_columns),
        "code": code_fingerprint(),
    }
    man.update(extra or {})
    return man
