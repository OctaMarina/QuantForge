"""Build the deployable artifacts of the OKX paper-trading engine from the research pipeline.

    python build_paper_trading_artifacts.py            # writes paper_trading/okx_eur/{historical_reproduction.json, models/}

1. Frozen models: the Donchian and RSI Binance models of every walk-forward window of the meta-label transfer study are
   refitted with quant_forge.metalabeling.fit_window(keep_models=True) on the study's training table and cutoffs; their
   test predictions must equal the study's walk-forward cache (else nothing is written).
2. historical_reproduction.json: the study's configuration (sleeves, 7 assets, per-asset trading starts = matched
   windows, inception = first calendar day, budget 14 x EUR 10,000, OKX fee 10 bps + hour-matched EUR book cost,
   next-candle-open fills, walk-forward model policy, the 39-asset OKX USDT feature panel).

paper_trading_replay_validation.ipynb re-derives both from the research pipeline and asserts they match.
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


def historical_config(REF: dict, model_sha: str = "") -> pt.EngineConfig:
    U = REF["UNIV"]
    sleeves = []
    for k in R.MAIN:
        c = M.CFG[k]
        params = tuple(sorted(T.spot_kwargs(c.strategy).items()))
        sleeves.append(pt.SleeveConfig(key=k, strategy=c.strategy, model=c.model, bar=c.okx_bar,
                                       signal_quote=c.signal_quote, exec_quote=c.exec_quote, strategy_params=params))
    starts = {k: {a: U[(U["config"] == k) & (U["asset"] == a)]["window_start"].iloc[0].isoformat()
                  for a in REF["EVAL"]} for k in R.MAIN}
    hourly = {a: {str(h): float(v) for (aa, h), v in sorted(REF["HOURLY"].items()) if aa == a} for a in REF["EVAL"]}
    panel = list(REF["OKX_USDT"]["4H"])
    assert panel == list(REF["OKX_USDT"]["1Dutc"]), "USDT panels differ between bar types"
    cost = pt.CostConfig(fee_bps=M.OKX_FEE_SCENARIOS["primary"],
                         fee_tier="OKX EEA regular, with X-Perps account (taker 0.10 %) - study primary scenario",
                         book_cost="hourly_table", hourly_bps=hourly,
                         instrument_bps={a: float(REF["INSTMED"][a]) for a in REF["EVAL"]}, cap_bps=M.COST_CAP_BPS)
    return pt.EngineConfig(
        name="historical_reproduction", sleeves=tuple(sleeves), assets=tuple(REF["EVAL"]), panel_assets=tuple(panel),
        inception=REF["CAL"][0], trading_start=starts, capital_eur=M.NOTIONAL * REF["K1"] * len(R.MAIN),
        unit_notional_eur=M.NOTIONAL, size_cap_units=M.SIZE_CAP, policies=("U", "D", "DxP"), cost=cost,
        execution=pt.ExecutionConfig(fill_source="candle_open"), model_policy="walk_forward",
        model_artifact=MODEL_FILE, model_artifact_sha256=model_sha, warmup_days=M.WARMUP_DAYS,
        empty_bars=M.OKX_EMPTY_BARS, panel_from=M.PANEL_FROM, excluded_feature_columns=tuple(M.EXCLUDED_COLUMNS),
        gap_policy="journal", data_end=M.DATA_END,
        notes=("binance_okx_meta_label_transfer.ipynb, configurations DONCHIAN and RSI, shared budget (section 15)",
               "trading starts = the transfer study's matched windows (entries filled at or after them are traded)",
               "stress scenario: same decisions with fee_bps = 35"))


def main():
    REF = R.build()
    reg, cmp = fit_models(REF)
    print(cmp)
    assert (cmp["max |p_refit - p_study|"] < 1e-12).all(), "refitted models do not reproduce the study"
    path = ART_DIR / MODEL_FILE
    if path.exists() and persisted_matches(REF, pt.ModelRegistry.load(path)):
        sha = pt.file_sha256(path)                       # keep the persisted file (same models)
        print("persisted models reproduce the study: kept", sha[:16])
    else:
        sha = reg.save(path, extra_manifest={
            "source": "research/primary_strategie/build_paper_trading_artifacts.py",
            "study": "binance_okx_meta_label_transfer.ipynb", "protocol": "meta_transfer_config.py",
            "max_abs_diff_vs_study": cmp["max |p_refit - p_study|"].to_dict()})["sha256"]
    man = {"sha256": sha}
    cfg = historical_config(REF, man["sha256"])
    path = cfg.save(ART_DIR / "historical_reproduction.json")
    print("models ->", ART_DIR / MODEL_FILE, man["sha256"][:16])
    print("config ->", path, cfg.fingerprint())


if __name__ == "__main__":
    main()
