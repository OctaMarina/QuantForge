"""Build / verify the model set of family A (``lr_frequency_v1/okx_transfer``) from the research pipeline.

    python build_paper_trading_artifacts.py      # verifies paper_trading/okx_eur/models/okx_frozen_models.joblib

The Donchian and RSI Binance models of every walk-forward window of the meta-label transfer study are refitted with
quant_forge.metalabeling.fit_window(keep_models=True) on the study's training table and cut-offs; their test
predictions must equal the study's walk-forward cache (else nothing is written).  If the persisted file already
reproduces the study it is kept (its sha256 is pinned in the configurations); otherwise a new file is written with the
schema-2 manifest metadata and must be re-pinned (``python paper_trading/configs/build_configs.py``).

The frozen version-1 configuration ``paper_trading/okx_eur/historical_reproduction.json`` was written by the first
version of this script and is not rewritten any more: the named configurations of ``paper_trading/configs`` derive from
it.  A refit at a later cut-off (next: 2027-01-01) needs the study's tables rebuilt on newer Binance data first
(meta_transfer.py with a later DATA_END) - a new model file, hence a new experiment version.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from quant_forge import paper_trading as pt  # noqa: E402

import meta_transfer as T  # noqa: E402
import meta_transfer_config as M  # noqa: E402
import paper_trading_reference as R  # noqa: E402

ART_DIR = pt.DEFAULT_ARTIFACT_DIR
MODEL_FILE = "models/okx_frozen_models.joblib"


def fit_models(REF: dict, n_jobs: int = 8):
    """Refit the windows; returns (registry, comparison frame with max |p - p_study| per model)."""
    vint, rows = [], []
    for m in R.MAIN:
        v, pred = pt.fit_frozen_models(REF["TAB"][m], m, REF["WINDOWS"], REF["CANDS"][m], M.MLCFG, n_jobs=n_jobs)
        ref = pd.concat([r.predictions for r in REF["RES"][m].values()], ignore_index=True)
        j = ref[["row", "p", "window"]].merge(pred[["row", "p", "window"]], on=["row", "window"], suffixes=("_study", "_refit"))
        assert len(j) == len(ref) == len(pred)
        rows.append({"model": m, "windows": len(v), "test predictions": len(j),
                     "max |p_refit - p_study|": float(np.max(np.abs(j["p_refit"] - j["p_study"])))})
        for vi in v:                                   # the constants are the study's
            k = REF["CONSTS"][m][(m, vi.valid_from)]
            assert k.p_be == vi.constants.p_be and k.vol_med == vi.constants.vol_med and k.norm == vi.constants.norm
        vint += v
    return pt.ModelRegistry(vint), pd.DataFrame(rows).set_index("model")


def persisted_predictions(REF: dict, reg) -> pd.DataFrame:
    """Probabilities of the persisted vintages on the study's test rows (Binance and OKX) vs the walk-forward cache."""
    rows = []
    for m in R.MAIN:
        tab = REF["TAB"][m]
        for v in reg.by_model[m]:
            ref = REF["RES"][m][(m, v.valid_from)].predictions
            p = v.predict_proba(tab.loc[ref["row"].to_numpy()])
            rows.append({"vintage": v.vintage, "test rows": len(ref),
                         "max |p_persisted - p_study|": float(np.max(np.abs(p - ref["p"].to_numpy())))})
    return pd.DataFrame(rows)


def persisted_matches(REF: dict, reg, tol: float = 1e-12) -> bool:
    return bool((persisted_predictions(REF, reg)["max |p_persisted - p_study|"] <= tol).all())


V2_MANIFEST = {
    "set_id": "lr_frequency_v1/okx_transfer", "recipe": "lr_frequency_v1", "variant": "okx_transfer",
    "feature_set": "okx_elapsed_v1",
    "models": {"DONCHIAN": {"strategy": "donchian_breakout_continuation", "signal_bar": "4H", "signal_venue": "okx",
                            "signal_quote": "USDT", "feature_set": "okx_elapsed_v1"},
               "RSI": {"strategy": "rsi_cross_above", "signal_bar": "1Dutc", "signal_venue": "okx",
                       "signal_quote": "EUR", "feature_set": "okx_elapsed_v1"}},
    "refit": {"months": 3, "anchor": "2024-01-01"},
}


def main():
    REF = R.build()
    reg, cmp = fit_models(REF)
    print(cmp)
    assert (cmp["max |p_refit - p_study|"] < 1e-12).all(), "refitted models do not reproduce the study"
    path = ART_DIR / MODEL_FILE
    if path.exists() and persisted_matches(REF, pt.ModelRegistry.load(path)):
        sha = pt.file_sha256(path)                       # keep the persisted file (same models)
        print("persisted models reproduce the study: kept", sha[:16])
        print(persisted_predictions(REF, pt.ModelRegistry.load(path)).to_string())
    else:
        sha = reg.save(path, extra_manifest={
            **V2_MANIFEST, "source": "research/primary_strategie/build_paper_trading_artifacts.py",
            "study": "binance_okx_meta_label_transfer.ipynb", "protocol": "meta_transfer_config.py",
            "max_abs_diff_vs_study": cmp["max |p_refit - p_study|"].to_dict()})["sha256"]
        print("new model file written: re-pin its sha256 (python paper_trading/configs/build_configs.py)")
    pinned = pt.historical_reproduction().models["transfer_lr"].sha256
    print("models ->", path, sha[:16], "| pinned in the frozen configuration:", pinned[:16], "| equal:", sha == pinned)


if __name__ == "__main__":
    main()
