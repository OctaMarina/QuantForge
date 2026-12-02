"""Reproducible preparation of the model sets (``python -m quant_forge.paper_trading prepare-models``).

``prepare_meta_set`` builds one ``meta_selection_v1`` model set from the local Binance kline cache with
:mod:`.recipes`, verifies it (the ``directional`` variant against the research walk-forward cache) and writes
``<models dir>/<name>.joblib`` + ``.manifest.json``.  The decision panel (every executed entry with its features) and
the test predictions are stored in the QuantForge cache for the validation notebook; they are derived data, rebuilt
by the same command.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import DEFAULT_CACHE_ROOT, DiskCache
from . import recipes as R

__all__ = ["MODELS_DIR", "META_FILES", "prepare_meta_set", "load_meta_panel", "panel_cache", "track_record_difference"]

MODELS_DIR = Path(__file__).resolve().parents[2] / "paper_trading" / "models"
META_FILES = {"directional": "meta_selection_v1_directional.joblib",
              "spot_long_flat": "meta_selection_v1_spot_long_flat.joblib"}


def panel_cache(recipe: R.MetaSelectionRecipe) -> DiskCache:
    return DiskCache(DEFAULT_CACHE_ROOT / "paper_trading" / "meta_panels",
                     key={"recipe": recipe.to_dict(), "code": "panel-v2"})


def load_meta_panel(recipe: R.MetaSelectionRecipe, *, n_jobs: int = 8, verbose: bool = True) -> R.MetaPanel:
    """The recipe's panel from the local kline cache (never downloads); the trade panels are cached on disk under a
    key of the recipe and checked against the bars' fingerprint."""
    from .. import data as qd

    bars = qd.load_binance_bars(qd.ALL_ASSETS, end=recipe.end, interval=recipe.interval,
                                warmup_days=recipe.warmup_days, update=False)
    from ..utils import frame_fingerprint

    cache = panel_cache(recipe)
    name = f"panel_{frame_fingerprint(bars, columns=R.OHLCV)}"
    if name in cache:
        d = cache.load(name)
        return R.MetaPanel(recipe, bars, d["feats"], d["d_star"], d["feature_columns"], d["closed"], d["events"],
                           d["candidates"], d["family"], d["timing"])
    panel = R.build_meta_panel(recipe, bars, n_jobs=n_jobs, verbose=verbose)
    cache.save(name, {"feats": panel.feats, "d_star": panel.d_star, "feature_columns": panel.feature_columns,
                      "closed": panel.closed, "events": panel.events, "candidates": panel.candidates,
                      "family": panel.family, "timing": panel.timing})
    return panel


def extended_events(panel: R.MetaPanel, bars, *, n_jobs: int = 8, verbose: bool = False) -> pd.DataFrame:
    """The all-status event panel of ``panel``'s recipe on ``bars`` that continue past the recipe's data end: what a
    replay continued beyond a model set's training data reads for the new decisions.

    Nothing is refitted and no constant moves: the pooled FFD order is estimated before the first walk-forward
    window and must come out the same.  Every input is a causal function of the bars and of the virtual trades known
    at the decision, so the entries decided before the old data end must have the old panel's inputs.  That is
    checked for every candidate input: a difference means the klines of the past were revised (or the code changed),
    and the frozen models would be fed other inputs than the ones they were validated on."""
    import dataclasses

    from .config import ConfigError

    end = max(f.index.max() for f in bars.values())
    recipe = dataclasses.replace(panel.recipe, data_end=pd.Timestamp(end).strftime("%Y-%m-%d %H:%M:%S"))
    ext = R.build_meta_panel(recipe, bars, n_jobs=n_jobs, verbose=verbose)
    if float(ext.d_star) != float(panel.d_star):
        raise ConfigError(f"continued panel: the pooled FFD order came out {ext.d_star}, the model set used "
                          f"{panel.d_star} - the early klines differ from the training data")
    key = ["strategy", "asset", "decision_time"]
    old, new = panel.events.set_index(key), ext.events.set_index(key)
    gone = old.index.difference(new.index)
    if len(gone):
        raise ConfigError(f"continued panel: {len(gone)} entries of the model set's panel no longer exist "
                          f"(first: {gone[0]}) - the klines of the past differ from the training data")
    cols = sorted((set().union(*panel.candidates.values()) | {"v_rvol_30d"}) & set(old.columns) & set(new.columns))
    a, b = old[cols].to_numpy(float), new.loc[old.index, cols].to_numpy(float)
    bad = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    if bad.any():
        i, j = np.argwhere(bad)[0]
        raise ConfigError(f"continued panel: {int(bad.any(axis=1).sum())} entries decided before the model set's data "
                          f"end have other inputs than in its panel (first: {old.index[i]}, column {cols[j]}: "
                          f"{b[i, j]!r} vs {a[i, j]!r}) - the klines of the past differ from the training data")
    return ext.events


def track_record_difference(panel: R.MetaPanel) -> dict:
    """How many closed trades have a different track record in the research (closed-trades-only) panel and in the
    point-in-time event panel, overall and among the training rows of the last vintage."""
    key = ["strategy", "asset", "decision_time"]
    s_cols = [c for c in panel.closed.columns if c.startswith("s_")]
    a = panel.closed.set_index(key)[s_cols]
    b = panel.events.loc[panel.events["trade_status"].eq("closed")].set_index(key)[s_cols].reindex(a.index)
    diff = ~((a.to_numpy() == b.to_numpy()) | (np.isnan(a.to_numpy()) & np.isnan(b.to_numpy())))
    rows = diff.any(axis=1)
    w0 = panel.recipe.windows[-1][0]
    train = (panel.closed["exit_time"] < w0).to_numpy() & panel.closed["asset"].isin(panel.recipe.config.train_assets).to_numpy()
    first = panel.closed.loc[rows, "decision_time"].min() if rows.any() else None
    return {"closed trades": int(len(a)), "rows with a different track record": int(rows.sum()),
            "columns that differ": sorted({s_cols[j] for j in np.flatnonzero(diff.any(axis=0))}),
            "first differing decision": str(first) if first is not None else None,
            "differing training rows of the last vintage": int((rows & train).sum())}


def prepare_meta_set(variant: str, *, out_dir=MODELS_DIR, n_jobs: int = 8, inner_n_jobs: int = 2, windows=None,
                     verbose: bool = True) -> dict:
    """Build, verify and persist one ``meta_selection_v1`` model set; returns its manifest."""
    t0 = time.time()
    recipe = R.meta_recipe(variant)
    panel = load_meta_panel(recipe, n_jobs=n_jobs, verbose=verbose)
    reg, pred, diag = R.fit_meta_models(panel, windows, n_jobs=n_jobs, inner_n_jobs=inner_n_jobs, verbose=verbose)
    extra = {"track_record_closed_vs_point_in_time": track_record_difference(panel)}
    if variant == "directional":
        cmp = R.compare_with_cache(panel, pred, diag)
        ok = bool(len(cmp) and cmp["in cache"].all() and cmp["same n_train"].all() and cmp["same META"].all()
                  and cmp["same rows"].all())
        extra["research_cache"] = {"root": cmp.attrs["cache_root"], "windows": int(len(cmp)),
                                   "windows in cache": int(cmp["in cache"].sum()),
                                   "same training sizes, META and predicted rows": ok,
                                   "max |p - p_cache|": float(cmp["max |p - p_cache|"].max()) if "max |p - p_cache|" in cmp else None}
        if verbose:
            print(cmp.to_string())
        if not ok:
            raise RuntimeError("the refit does not reproduce the research walk-forward cache: nothing written")
    out = Path(out_dir) / META_FILES[variant]
    man = reg.save(out, extra_manifest=R.model_set_manifest(panel, reg, extra=extra))
    cache = panel_cache(recipe)
    cache.save(f"predictions_{man['sha256'][:16]}", {"predictions": pred, "diagnostics": diag})
    if verbose:
        print(f"[{recipe.set_id}] {len(reg.vintages())} vintages -> {out} ({out.stat().st_size / 1e6:.1f} MB), "
              f"sha256 {man['sha256'][:16]}, {time.time() - t0:.0f} s")
        print(json.dumps(extra, indent=1, default=str))
    return man
