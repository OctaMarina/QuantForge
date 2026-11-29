"""Frozen meta-models (one vintage per walk-forward window) and the registry the engine selects them from.

The meta-label transfer study fitted the Binance model of each strategy at every quarterly cutoff ``w0`` on the
``SEEN`` Binance trades that exited before ``w0`` and used it for the OKX events decided in ``[w0, w1)``; it kept only
the predictions.  :func:`fit_frozen_models` refits the same windows with
:func:`quant_forge.metalabeling.fit_window` (``keep_models=True``: same code, same data, same seed, so the
predictions are the study's) and keeps the fitted pipeline, its Platt calibrator, the usable feature columns and
the sizing constants of every window as a :class:`FrozenMetaModel`.  :class:`ModelRegistry` persists them with a
manifest (sha256, library versions, cutoffs) and selects the vintage valid at a decision time.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..models.factories import positive_proba

__all__ = ["FrozenMetaModel", "ModelRegistry", "fit_frozen_models", "file_sha256"]

FORMAT = "quantforge-paper-trading-models-v1"


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class FrozenMetaModel:
    model_id: str                      # "DONCHIAN", "RSI"
    valid_from: pd.Timestamp           # window start w0 = training cutoff (trades exited before it)
    valid_until: pd.Timestamp          # window end w1
    refit_due: pd.Timestamp            # w0 + the walk-forward cadence (3 months)
    combo: str                         # "LR-FULL"
    params: dict
    columns: list                      # usable input columns, in the fitted order
    estimator: object                  # fitted sklearn pipeline
    calibrator: object                 # PlattCalibrator fitted on the inner out-of-fold probabilities
    pca: object | None
    constants: object                  # quant_forge.sizing.SizingConstants of the window
    n_train: int
    info: dict = field(default_factory=dict)

    @property
    def vintage(self) -> str:
        return f"{self.model_id}@{self.valid_from:%Y-%m-%d}"

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xc = X[self.columns]
        if self.pca is not None:
            Xc = pd.DataFrame(self.pca.transform(Xc))
        return self.calibrator.predict(positive_proba(self.estimator, Xc))

    def predict_one(self, inputs: Mapping | pd.Series) -> float:
        """Calibrated probability of one event (``inputs`` must hold every column of ``self.columns``)."""
        row = pd.DataFrame({c: [float(inputs[c]) if pd.notna(inputs[c]) else np.nan] for c in self.columns})
        return float(self.predict_proba(row)[0])


def fit_frozen_models(table: pd.DataFrame, model_id: str, windows: Sequence[tuple], candidates: Sequence[str],
                      config, *, months: int = 3, n_jobs: int = 4) -> tuple[list, pd.DataFrame]:
    """Refit every window of ``model_id`` and keep the fitted objects.

    Returns ``(vintages, predictions)``; ``predictions`` are the windows' test predictions (``row`` = index in
    ``table``, ``p`` calibrated, ``window``) for comparison with the original walk-forward output.
    """
    from joblib import Parallel, delayed

    from ..metalabeling import fit_window

    cols = list(dict.fromkeys(config.required_columns() + list(candidates)))
    g = table.loc[table["strategy"].eq(model_id), cols]

    def one(w0, w1):
        return fit_window(g, w0, w1, list(candidates), config, name=model_id, n_jobs=1, keep_models=True)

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
            constants=d["constants"], n_train=int(d["n_train"]),
            info={"inner_ll": t["inner_ll"], "prior_inner_ll": d["prior_inner_ll"], "platt": list(d["platt"]),
                  "n_usable": d["n_usable"], "n_test": d["n_test"]}))
        preds.append(r.predictions[["row", "p", "prior", "window"]].assign(model=model_id))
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

    def select(self, model_id: str, t, policy: str = "walk_forward") -> tuple[FrozenMetaModel, dict]:
        """``walk_forward``: the vintage with ``valid_from <= t < valid_until`` (the research rule);
        ``latest``: the newest vintage fitted before ``t``, flagged ``refit_due`` once its cadence has passed."""
        t = pd.Timestamp(t)
        vs = self.by_model[model_id]
        if policy == "walk_forward":
            for v in vs:
                if v.valid_from <= t < v.valid_until:
                    return v, {"stale": False}
            raise LookupError(f"no {model_id} vintage valid at {t} (walk-forward policy)")
        if policy == "latest":
            ok = [v for v in vs if v.valid_from <= t]
            if not ok:
                raise LookupError(f"no {model_id} vintage fitted before {t}")
            v = ok[-1]
            return v, {"stale": bool(t >= v.refit_due)}
        raise ValueError(f"unknown model policy {policy!r}")

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([{"vintage": v.vintage, "valid_from": v.valid_from, "valid_until": v.valid_until,
                              "refit_due": v.refit_due, "combo": v.combo, "C": v.params.get("C"),
                              "training trades": v.n_train, "usable features": len(v.columns),
                              "training win rate": v.constants.prior, "p_be": v.constants.p_be,
                              "vol median": v.constants.vol_med} for v in self.vintages()])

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
               "vintages": [{"vintage": v.vintage, "valid_from": str(v.valid_from), "valid_until": str(v.valid_until),
                             "refit_due": str(v.refit_due), "columns": len(v.columns), "n_train": v.n_train,
                             "C": v.params.get("C"), "p_be": v.constants.p_be} for v in self.vintages()]}
        man.update(extra_manifest or {})
        path.with_suffix(".manifest.json").write_text(json.dumps(man, indent=1, default=str))
        self.manifest = man
        return man

    @classmethod
    def load(cls, path, expected_sha256: str | None = None) -> "ModelRegistry":
        import joblib

        path = Path(path)
        sha = file_sha256(path)
        if expected_sha256 and sha != expected_sha256:
            raise ValueError(f"model file {path} has sha256 {sha}, expected {expected_sha256}")
        obj = joblib.load(path)
        if obj.get("format") != FORMAT:
            raise ValueError(f"unknown model file format {obj.get('format')!r}")
        mp = path.with_suffix(".manifest.json")
        man = json.loads(mp.read_text()) if mp.exists() else {"sha256": sha}
        man["sha256_loaded"] = sha
        return cls(obj["vintages"], man)
