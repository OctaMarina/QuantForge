"""Frozen meta-models (one vintage per walk-forward window), their metadata and the registry the engine selects from.

A *model set* is one file: the fitted objects of every vintage of every model id of one recipe (``joblib``), next to a
JSON manifest that names what the bytes are: the recipe and its variant, the strategy and timeframe of every model id,
the feature set and the ordered input columns, the training cut-off of every vintage, the calibration and sizing
constants, data and code fingerprints and the refit schedule.  The sha256 of the bytes is pinned in the experiment
configuration; :meth:`ModelRegistry.load` refuses a different file and :meth:`ModelRegistry.check_sleeve` refuses a
model that does not belong to the sleeve's strategy, timeframe, recipe or feature set.

Recipes have explicit identities (they are different methods, never mixed under one name):

``lr_frequency_v1``    the frequency study's specification used by the Binance -> OKX meta-label transfer study (model
                       "B"): L2 logistic regression on all usable features, ``C`` by purged calendar K-fold, Platt
                       calibration, quarterly refits.
``meta_selection_v1``  the model-selection META of ``meta_labeling_economic_value`` / ``..._portfolio_validation``:
                       clustered-MDA feature selection, LR / RF / HGB on the full and the selected set (+ LR-PCA), the
                       combination with the lowest inner purged log loss, Platt calibration, yearly refits.

A vintage is valid for decisions in ``[valid_from, valid_until)`` and was trained on trades that **exited** before
``valid_from``; :meth:`ModelRegistry.select` implements the two declared policies (``walk_forward``, ``latest``) and
reports the vintage's age and whether its refit is due.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..models.factories import positive_proba

__all__ = ["FrozenMetaModel", "ModelRegistry", "ModelError", "fit_frozen_models", "file_sha256", "RECIPES",
           "columns_hash"]

FORMAT = "quantforge-paper-trading-models-v2"
_FORMATS = ("quantforge-paper-trading-models-v1", FORMAT)

#: model recipes the engine knows (id -> one-line description, refit cadence in months)
RECIPES = {
    "lr_frequency_v1": {"months": 3, "description": "frequency-study logistic regression (transfer study model B)"},
    "meta_selection_v1": {"months": 12, "description": "model-selection META of the economic-value study"},
}


class ModelError(RuntimeError):
    """A model file, vintage or model/sleeve pairing that must not be used."""


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def columns_hash(columns: Sequence[str]) -> str:
    """Identity of an ordered feature list (the model's input schema)."""
    return hashlib.sha256("\x1f".join(columns).encode()).hexdigest()[:16]


def _threaded_estimators(est, _depth: int = 0) -> list:
    """Estimators inside ``est`` (pipeline steps, wrapped estimators) that predict with more than one thread."""
    if est is None or _depth > 4:
        return []
    out = [est] if getattr(est, "n_jobs", None) not in (None, 1) else []
    for _, step in getattr(est, "steps", None) or ():
        out += _threaded_estimators(step, _depth + 1)
    for name in ("estimator", "base_estimator", "final_estimator"):
        sub = getattr(est, name, None)
        if sub is not None and sub is not est and not isinstance(sub, str):
            out += _threaded_estimators(sub, _depth + 1)
    return out


@contextmanager
def single_thread_inference(est):
    """Predict with one thread and leave the estimator as it was.

    A forest that adds up its trees' votes in several threads adds them in the order the threads finish: the last
    bit of a probability then changes from call to call, and a replay (or a crash recovery) is no longer a function
    of its inputs.  One thread sums in tree order.  The fitted object is not changed, so the model bytes stay what
    the configuration pins."""
    found = _threaded_estimators(est)
    before = [e.n_jobs for e in found]
    for e in found:
        e.n_jobs = 1
    try:
        yield
    finally:
        for e, n in zip(found, before):
            e.n_jobs = n


@dataclass
class FrozenMetaModel:
    model_id: str                      # "DONCHIAN", "RSI", ...
    valid_from: pd.Timestamp           # window start w0 = training cutoff (trades exited before it)
    valid_until: pd.Timestamp          # window end w1
    refit_due: pd.Timestamp            # w0 + the walk-forward cadence
    combo: str                         # "LR-FULL", "RF-SEL", ...
    params: dict
    columns: list                      # usable input columns, in the fitted order
    estimator: object                  # fitted sklearn pipeline
    calibrator: object                 # PlattCalibrator fitted on the inner out-of-fold probabilities
    pca: object | None
    constants: object                  # quant_forge.sizing.SizingConstants of the window
    n_train: int
    info: dict = field(default_factory=dict)
    recipe: str = "lr_frequency_v1"    # see RECIPES (v1 files hold the transfer study's model)

    def __setstate__(self, state):     # files written before a field existed
        self.__dict__.update(state)
        self.__dict__.setdefault("info", {})
        self.__dict__.setdefault("recipe", "lr_frequency_v1")

    @property
    def vintage(self) -> str:
        return f"{self.model_id}@{self.valid_from:%Y-%m-%d}"

    @property
    def schema(self) -> str:
        return columns_hash(self.columns)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xc = X[self.columns]
        if self.pca is not None:
            Xc = pd.DataFrame(self.pca.transform(Xc))
        with single_thread_inference(self.estimator):
            return self.calibrator.predict(positive_proba(self.estimator, Xc))

    def predict_one(self, inputs: Mapping | pd.Series) -> float:
        """Calibrated probability of one event (``inputs`` must hold every column of ``self.columns``)."""
        missing = [c for c in self.columns if c not in inputs]
        if missing:
            raise ModelError(f"{self.vintage}: {len(missing)} model inputs are not in the feature row, e.g. {missing[:4]}")
        row = pd.DataFrame({c: [float(inputs[c]) if pd.notna(inputs[c]) else np.nan] for c in self.columns})
        return float(self.predict_proba(row)[0])


def fit_frozen_models(table: pd.DataFrame, model_id: str, windows: Sequence[tuple], candidates: Sequence[str],
                      config, *, months: int = 3, n_jobs: int = 4, inner_n_jobs: int | None = 1,
                      recipe: str = "lr_frequency_v1", strategy_column: str | None = "strategy") -> tuple[list, pd.DataFrame]:
    """Refit every window of ``model_id`` with :func:`quant_forge.metalabeling.fit_window` (``keep_models=True``: same
    code, data and seed as the walk-forward of the study, so the predictions are the study's) and keep the fitted
    objects of the window's META combination.

    Returns ``(vintages, predictions)``; ``predictions`` are the windows' test predictions (``row`` = index in
    ``table``, ``p`` calibrated, ``window``, ``meta``) for comparison with a walk-forward cache.  Windows without enough
    training trades (``config.min_train``) or without a test trade give no vintage.
    """
    from joblib import Parallel, delayed

    from ..metalabeling import fit_window

    cols = list(dict.fromkeys(config.required_columns() + list(candidates)))
    g = table.loc[table[strategy_column].eq(model_id), cols] if strategy_column else table[cols]

    def one(w0, w1):
        return fit_window(g, w0, w1, list(candidates), config, name=model_id, n_jobs=inner_n_jobs, keep_models=True)

    if n_jobs == 1 or len(windows) == 1:
        res = [one(w0, w1) for w0, w1 in windows]
    else:
        res = Parallel(n_jobs=n_jobs, backend="loky")(delayed(one)(w0, w1) for w0, w1 in windows)
    vintages, preds = [], []
    for (w0, w1), r in zip(windows, res):
        if r is None:
            continue
        d = r.diagnostics
        m = d["models"][d["meta"]]
        t = d["tuning"][d["meta"]]
        vintages.append(FrozenMetaModel(
            model_id=model_id, valid_from=pd.Timestamp(w0), valid_until=pd.Timestamp(w1),
            refit_due=pd.Timestamp(w0) + pd.DateOffset(months=months), combo=d["meta"], params=m["params"],
            columns=list(m["columns"]), estimator=m["estimator"], calibrator=m["calibrator"], pca=m["pca"],
            constants=d["constants"], n_train=int(d["n_train"]), recipe=recipe,
            info={"inner_ll": t["inner_ll"], "prior_inner_ll": d["prior_inner_ll"], "platt": list(d["platt"]),
                  "n_usable": d["n_usable"], "n_test": d["n_test"], "selected_clusters": len(d.get("selected") or []),
                  "tuning": {k: {"inner_ll": v["inner_ll"], "params": v["params"]} for k, v in d["tuning"].items()}}))
        preds.append(r.predictions[["row", "p", "prior", "window", "meta"]].assign(model=model_id))
    return vintages, (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


class ModelRegistry:
    """Vintages per model id; :meth:`select` returns the vintage valid at a decision time."""

    def __init__(self, vintages: Sequence[FrozenMetaModel] = (), manifest: dict | None = None):
        self.by_model: dict[str, list] = {}
        for v in vintages:
            self.by_model.setdefault(v.model_id, []).append(v)
        for k in self.by_model:
            self.by_model[k].sort(key=lambda v: v.valid_from)
        self.manifest = manifest or {}

    def vintages(self) -> list:
        return [v for k in sorted(self.by_model) for v in self.by_model[k]]

    # ---------------------------------------------------------------- selection
    def select(self, model_id: str, t, policy: str = "walk_forward") -> tuple[FrozenMetaModel, dict]:
        """``walk_forward``: the vintage with ``valid_from <= t < valid_until`` (the research rule);
        ``latest``: the newest vintage fitted before ``t``.  The flags report ``stale`` (the refit date has passed),
        ``age_days`` and ``refit_due``."""
        t = pd.Timestamp(t)
        vs = self.by_model.get(model_id)
        if not vs:
            raise ModelError(f"no model {model_id!r} in the model file (ids: {sorted(self.by_model)})")
        if policy == "walk_forward":
            for v in vs:
                if v.valid_from <= t < v.valid_until:
                    return v, self._flags(v, t)
            raise ModelError(f"no {model_id} vintage valid at {t} (walk-forward policy)")
        if policy == "latest":
            ok = [v for v in vs if v.valid_from <= t]
            if not ok:
                raise ModelError(f"no {model_id} vintage fitted before {t}")
            return ok[-1], self._flags(ok[-1], t)
        raise ValueError(f"unknown model policy {policy!r}")

    @staticmethod
    def _flags(v: FrozenMetaModel, t: pd.Timestamp) -> dict:
        return {"stale": bool(t >= v.refit_due), "age_days": float((t - v.valid_from) / pd.Timedelta(days=1)),
                "refit_due": v.refit_due}

    # ---------------------------------------------------------------- compatibility
    def check_sleeve(self, sleeve, feature_columns: Sequence[str] | None = None, *, at=None,
                     policy: str = "walk_forward", recipe: str | None = None) -> list[str]:
        """Problems that forbid using model ``sleeve.model`` for ``sleeve`` (empty list = compatible).

        Checks: the model id exists; the manifest's strategy, bar and feature set of that id equal the sleeve's; the
        declared recipe equals the vintages' recipe; with ``feature_columns`` every model input is produced by the
        sleeve's feature set; with ``at`` a vintage exists at that time under ``policy``.
        """
        out = []
        mid = sleeve.model
        if mid not in self.by_model:
            return [f"sleeve {sleeve.key}: model {mid!r} is not in the model file (ids: {sorted(self.by_model)})"]
        meta = (self.manifest.get("models") or {}).get(mid, {})
        for name, want in (("strategy", sleeve.strategy), ("signal_bar", sleeve.signal_bar_code),
                           ("feature_set", sleeve.feature_set)):
            have = meta.get(name)
            if have is not None and have != want:
                out.append(f"sleeve {sleeve.key}: model {mid} was built for {name} {have!r}, the sleeve uses {want!r}")
        if not meta:
            out.append(f"sleeve {sleeve.key}: the manifest has no metadata for model {mid} (cannot verify compatibility)")
        recipes = sorted({v.recipe for v in self.by_model[mid]})
        if recipe is not None and recipes != [recipe]:
            out.append(f"sleeve {sleeve.key}: configuration declares recipe {recipe!r}, the vintages are {recipes}")
        if feature_columns is not None:
            have = set(feature_columns)
            for v in self.by_model[mid]:
                miss = [c for c in v.columns if c not in have]
                if miss:
                    out.append(f"{v.vintage}: {len(miss)} inputs not produced by feature set {sleeve.feature_set!r}, "
                               f"e.g. {miss[:3]}")
                    break
        if at is not None:
            try:
                self.select(mid, at, policy)
            except ModelError as exc:
                out.append(f"sleeve {sleeve.key}: {exc}")
        return out

    def status(self, t, policy: str = "latest") -> pd.DataFrame:
        """One row per model id: the vintage in force at ``t``, its age, its refit date and whether it is due."""
        rows = []
        for mid in sorted(self.by_model):
            try:
                v, fl = self.select(mid, t, policy)
                rows.append({"model": mid, "vintage": v.vintage, "recipe": v.recipe, "combo": v.combo,
                             "training_cutoff": v.valid_from, "age_days": round(fl["age_days"], 1),
                             "refit_due": v.refit_due, "refit_is_due": fl["stale"], "status": "stale" if fl["stale"] else "ok"})
            except ModelError as exc:
                rows.append({"model": mid, "vintage": None, "status": f"missing: {exc}"})
        return pd.DataFrame(rows)

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([{"vintage": v.vintage, "recipe": v.recipe, "valid_from": v.valid_from,
                              "valid_until": v.valid_until, "refit_due": v.refit_due, "combo": v.combo,
                              "params": json.dumps(v.params, default=str), "training trades": v.n_train,
                              "inputs": len(v.columns), "schema": v.schema, "training win rate": v.constants.prior,
                              "p_be": v.constants.p_be, "vol median": v.constants.vol_med} for v in self.vintages()])

    # ---------------------------------------------------------------- persistence
    def save(self, path, *, extra_manifest: Mapping | None = None) -> dict:
        import joblib
        import sklearn

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"format": FORMAT, "vintages": self.vintages()}, path, compress=3)
        man = {"format": FORMAT, "file": path.name, "sha256": file_sha256(path),
               "created_utc": str(pd.Timestamp.now(tz="UTC").floor("s")),
               "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
               "vintages": [{"vintage": v.vintage, "recipe": v.recipe, "valid_from": str(v.valid_from),
                             "valid_until": str(v.valid_until), "refit_due": str(v.refit_due), "combo": v.combo,
                             "params": v.params, "columns": len(v.columns), "schema": v.schema, "n_train": v.n_train,
                             "prior": v.constants.prior, "p_be": v.constants.p_be, "vol_med": v.constants.vol_med,
                             "norm": {k: v.constants.norm.get(k) for k in ("U", "D", "DxP", "DxF_be", "P")},
                             "platt": v.info.get("platt")} for v in self.vintages()]}
        man.update(extra_manifest or {})
        path.with_suffix(".manifest.json").write_text(json.dumps(man, indent=1, default=str))
        self.manifest = man
        return man

    @classmethod
    def load(cls, path, expected_sha256: str | None = None) -> "ModelRegistry":
        import joblib

        path = Path(path)
        if not path.exists():
            raise ModelError(f"model file {path} does not exist (see `python -m quant_forge.paper_trading "
                             "prepare-models`)")
        sha = file_sha256(path)
        if expected_sha256 and sha != expected_sha256:
            raise ModelError(f"model file {path} has sha256 {sha}, the configuration pins {expected_sha256}")
        mp = path.with_suffix(".manifest.json")
        man = json.loads(mp.read_text()) if mp.exists() else {}
        try:
            obj = joblib.load(path)
        except Exception as exc:              # fitted estimators are pickles: they need a compatible scikit-learn
            import sklearn

            raise ModelError(f"model file {path.name} cannot be loaded with scikit-learn {sklearn.__version__} "
                             f"(it was written with {man.get('sklearn', 'an unknown version')}): "
                             f"{type(exc).__name__}: {exc}") from exc
        if obj.get("format") not in _FORMATS:
            raise ModelError(f"unknown model file format {obj.get('format')!r}")
        if man.get("sha256") not in (None, sha):
            raise ModelError(f"manifest {mp} describes sha256 {man.get('sha256')}, the model file has {sha}")
        man["sha256"] = sha
        return cls(obj["vintages"], man)
