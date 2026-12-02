"""Model sets: vintage selection, staleness and missing-vintage policies, compatibility with sleeves, persistence, and
what the engine does when model inputs or models are not available (entries are rejected with a reason, exits run)."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge.paper_trading.models import ModelError

from .helpers import ENTER, EXIT, H4, START, StubFeatures, bar, book, make_engine, okx_frame, scripted_config, stub_registry

T0 = START + 2 * H4
PORTS = (("U", "U"), ("D", "D"), ("M", "DxP"))


def _cfg(**model_kw):
    cfg = scripted_config(with_model=True, portfolios=PORTS, capital=10_000.0, K=4.0)
    if model_kw:
        cfg = cfg.replace(models={"stub": dataclasses.replace(cfg.models["stub"], **model_kw)})
    return cfg


def _hist():
    return {("okx", "AAA-EUR", "4H"): okx_frame([100, 100], [100, 100])}


def _drive(eng, codes, start=T0):
    """One bar per code (flat price 100) with a book after each barrier."""
    for i, code in enumerate(codes):
        t = start + i * H4
        eng.process(("bar", bar("AAA-EUR", t, 100, 100, code)))
        eng.process(("barrier", t + H4))
        eng.process(("quote", book("AAA-EUR", t + H4, 99.9, 100.1)))
        eng.process(("settle", t + H4))
        eng.process(("quote", book("AAA-EUR", t + H4, 99.9, 100.1)))


def _alloc(eng):
    return [{"t": r["clock"], "policy": r["policy"], **e} for r in eng.journal.records if r["type"] == "allocation"
            for e in r["entries"]]


# ------------------------------------------------------------------------------------------------ registry
def test_vintage_selection_and_staleness():
    reg = stub_registry(vintages=(("2024-01-01", "2024-04-01"), ("2024-04-01", "2024-07-01")), slopes=[0.1, 0.5])
    t = lambda s: pd.Timestamp(s, tz="UTC")          # noqa: E731
    v, f = reg.select("M", t("2024-02-10"), "walk_forward")
    assert v.vintage == "M@2024-01-01" and not f["stale"] and f["age_days"] == 40.0
    v, f = reg.select("M", t("2024-04-01"), "walk_forward")
    assert v.vintage == "M@2024-04-01"                # a boundary decision belongs to the new vintage
    with pytest.raises(ModelError, match="no M vintage valid"):
        reg.select("M", t("2024-08-01"), "walk_forward")
    v, f = reg.select("M", t("2024-08-01"), "latest")
    assert v.vintage == "M@2024-04-01" and f["stale"] and f["refit_due"] == t("2024-07-01")
    assert reg.select("M", t("2024-02-10"), "latest")[0].vintage == "M@2024-01-01"     # never a later vintage
    with pytest.raises(ModelError, match="fitted before"):
        reg.select("M", t("2023-12-31"), "latest")
    with pytest.raises(ModelError, match="no model 'X'"):
        reg.select("X", t("2024-02-10"))
    st = reg.status(t("2024-08-01"), "latest")
    assert st.loc[0, "status"] == "stale" and bool(st.loc[0, "refit_is_due"])


def test_model_and_sleeve_compatibility_is_checked():
    reg = stub_registry(strategies={"M": "rsi_cross_above"}, bars={"M": "1Dutc"})
    ok = pt.SleeveConfig("RSI", "rsi_cross_above", "M", "1Dutc", "EUR", "EUR", model_set="stub")
    assert reg.check_sleeve(ok, ["v_rvol_30d", "x1", "other"], recipe="lr_frequency_v1") == []
    wrong_strategy = dataclasses.replace(ok, strategy="donchian_breakout_continuation")
    assert "was built for strategy 'rsi_cross_above'" in " ".join(reg.check_sleeve(wrong_strategy))
    wrong_bar = dataclasses.replace(ok, bar="4H")
    assert "signal_bar '1Dutc'" in " ".join(reg.check_sleeve(wrong_bar))
    wrong_features = dataclasses.replace(ok, feature_set="binance_panel_v1")
    assert "feature_set 'okx_elapsed_v1'" in " ".join(reg.check_sleeve(wrong_features))
    assert "not in the model file" in " ".join(reg.check_sleeve(dataclasses.replace(ok, model="Z")))
    assert "declares recipe 'meta_selection_v1'" in " ".join(reg.check_sleeve(ok, recipe="meta_selection_v1"))
    assert "inputs not produced" in " ".join(reg.check_sleeve(ok, ["v_rvol_30d"]))          # x1 missing in the schema
    assert "no M vintage" in " ".join(reg.check_sleeve(ok, at=pd.Timestamp("2031-01-01", tz="UTC")))
    bare = pt.ModelRegistry(reg.vintages(), {"sha256": "x"})
    assert "no metadata" in " ".join(bare.check_sleeve(ok))                                # cannot be verified


def test_persistence_pins_the_bytes_and_keeps_the_predictions(tmp_path):
    reg = stub_registry(vintages=(("2024-01-01", "2024-04-01"), ("2024-04-01", "2024-07-01")), slopes=[0.1, 0.5])
    man = reg.save(tmp_path / "m.joblib", extra_manifest={"models": {"M": {"strategy": "rsi_cross_above"}},
                                                          "recipe": "lr_frequency_v1"})
    assert len(man["sha256"]) == 64 and man["vintages"][0]["schema"] == reg.vintages()[0].schema
    back = pt.ModelRegistry.load(tmp_path / "m.joblib", man["sha256"])
    x = pd.DataFrame({"v_rvol_30d": [0.3, 0.6], "x1": [0.2, 0.9]})
    for a, b in zip(reg.vintages(), back.vintages()):
        assert np.array_equal(a.predict_proba(x), b.predict_proba(x)) and a.constants.norm == b.constants.norm
        assert (a.vintage, a.recipe, a.columns) == (b.vintage, b.recipe, b.columns)
    assert back.manifest["models"]["M"]["strategy"] == "rsi_cross_above"
    with pytest.raises(ModelError, match="pins"):
        pt.ModelRegistry.load(tmp_path / "m.joblib", "0" * 64)
    with pytest.raises(ModelError, match="does not exist"):
        pt.ModelRegistry.load(tmp_path / "missing.joblib")
    m = json.loads((tmp_path / "m.manifest.json").read_text())
    m["sha256"] = "f" * 64
    (tmp_path / "m.manifest.json").write_text(json.dumps(m))
    with pytest.raises(ModelError, match="manifest"):
        pt.ModelRegistry.load(tmp_path / "m.joblib")
    with pytest.raises(ModelError, match="not in the feature row"):
        reg.vintages()[0].predict_one({"v_rvol_30d": 0.3})


def test_a_configuration_with_an_incompatible_model_file_does_not_validate(tmp_path):
    reg = stub_registry(strategies={"M": "rsi_cross_above"}, bars={"M": "1Dutc"})
    man = reg.save(tmp_path / "stub", extra_manifest={"models": reg.manifest["models"]})
    cfg = _cfg(sha256=man["sha256"])                         # scripted 4H sleeves pointing at an RSI 1Dutc model
    problems = " | ".join(pt.validate(cfg, check_artifacts=True, artifact_root=tmp_path))
    assert "was built for strategy 'rsi_cross_above'" in problems and "signal_bar '1Dutc'" in problems
    wrong_sha = " | ".join(pt.validate(_cfg(sha256="0" * 64), check_artifacts=True, artifact_root=tmp_path))
    assert "pins" in wrong_sha
    missing = " | ".join(pt.validate(_cfg(artifact="nowhere.joblib"), check_artifacts=True, artifact_root=tmp_path))
    assert "does not exist" in missing


# ------------------------------------------------------------------------------------------------ engine policies
def test_a_vintage_boundary_inside_a_run():
    boundary = T0 + 4 * H4
    reg = stub_registry(vintages=((str(START.date()), boundary.isoformat()), (boundary.isoformat(), "2030-01-01")),
                        slopes=[0.05, 0.6])
    eng = make_engine(_cfg(), _hist(), models={"stub": reg}, features={"okx_elapsed_v1": StubFeatures(vol=0.5, x1=0.9)})
    _drive(eng, [ENTER, 1, EXIT, ENTER, 1, EXIT])            # decisions at T0 + 1 bar and at the boundary itself
    ev = [r for r in eng.journal.records if r["type"] == "decision_entry"]
    assert [pd.Timestamp(e["decision_time"]) for e in ev] == [T0 + H4, boundary]
    assert [e["model_vintage"] for e in ev] == [f"M@{START:%Y-%m-%d}", f"M@{boundary:%Y-%m-%d}"]
    v0, v1 = reg.by_model["M"]
    x = {"v_rvol_30d": 0.5, "x1": 0.9}
    assert ev[0]["p"] == pytest.approx(v0.predict_one(x), abs=1e-15) and ev[1]["p"] == pytest.approx(v1.predict_one(x), abs=1e-15)
    assert ev[0]["p"] != ev[1]["p"] and (ev[0]["p_be"], ev[1]["p_be"]) == (v0.constants.p_be, v1.constants.p_be)
    # sizes use each vintage's own normalisation constants
    for e, v in zip(ev, (v0, v1)):
        k = v.constants
        d = np.clip(k.vol_med / 0.5, *k.vol_clip)
        assert e["requested"]["D"] == pytest.approx(d / k.norm["D"], abs=1e-12)
        assert e["requested"]["U"] == 1.0
    assert eng.health["models"]["stub/M"]["vintage"] == f"M@{boundary:%Y-%m-%d}"


@pytest.mark.parametrize("policy, expect", [("reject_entries", {"U": "ACCEPTED", "D": "MODEL_UNAVAILABLE", "M": "MODEL_UNAVAILABLE"}),
                                            ("halt", None)])
def test_missing_vintage_follows_the_declared_policy(policy, expect):
    reg = stub_registry(vintages=(("2025-01-01", "2030-01-01"),))          # nothing for decisions in 2024
    eng = make_engine(_cfg(on_missing=policy), _hist(), models={"stub": reg})
    if expect is None:
        with pytest.raises(pt.EngineHalt, match="no M vintage"):
            _drive(eng, [ENTER])
        assert eng.status()["halted"] and eng.journal.records[-1]["type"] == "engine_halt"
        with pytest.raises(pt.EngineHalt):
            eng.process(("barrier", T0 + 5 * H4))
        return
    _drive(eng, [ENTER, 1, EXIT])
    got = {a["policy"]: a["reason"] for a in _alloc(eng)}
    assert got == expect
    assert len(eng.portfolios["U"].positions) == 0 and eng.portfolios["U"].realized != 0     # U traded the round trip
    assert eng.portfolios["D"].cash == eng.portfolios["M"].cash == 10_000.0
    # the opportunity is on record for every portfolio, with the strategy's own outcome
    assert len(eng.ledger) == 1 and eng.ledger.frame()["status"].iloc[0] in ("closed", "exit_decided")


@pytest.mark.parametrize("policy", ["flag", "reject_entries", "halt"])
def test_stale_vintage_follows_the_declared_policy(policy):
    due = (T0 - H4).isoformat()
    reg = stub_registry(vintages=((str(START.date()), due),))                # its refit date has passed
    cfg = _cfg(policy="latest", on_stale=policy)
    eng = make_engine(cfg, _hist(), models={"stub": reg}, features={"okx_elapsed_v1": StubFeatures(vol=0.5, x1=0.99)})
    if policy == "halt":
        with pytest.raises(pt.EngineHalt, match="past its refit date"):
            _drive(eng, [ENTER])
        return
    _drive(eng, [ENTER])
    got = {a["policy"]: a["reason"] for a in _alloc(eng)}
    ev = [r for r in eng.journal.records if r["type"] == "decision_entry"][0]
    assert ev["model_stale"] and eng.status()["models"]["stub/M"]["stale"]
    if policy == "flag":
        assert got["U"] == got["D"] == "ACCEPTED" and got["M"] in ("ACCEPTED", "ML_ZERO")
    else:
        assert got == {"U": "ACCEPTED", "D": "ACCEPTED", "M": "MODEL_STALE"}


def test_status_names_the_vintage_in_force_before_any_opportunity():
    """An operator sees which vintage will be used, its age and its refit date from the first status on - not only
    after the first entry signal; a refit that is due, or a vintage that does not exist, is visible too."""
    boundary = T0 + 4 * H4
    reg = stub_registry(vintages=((str(START.date()), boundary.isoformat()), (boundary.isoformat(), "2030-01-01")))
    eng = make_engine(_cfg(), _hist(), models={"stub": reg})
    assert not [r for r in eng.journal.records if r["type"] == "decision_entry"]
    m = eng.status()["models"]["stub/M"]
    assert m["vintage"] == f"M@{START:%Y-%m-%d}" and not m["stale"] and m["refit_due"] == boundary.isoformat()
    assert eng.model_status(boundary)["stub/M"]["vintage"] == f"M@{boundary:%Y-%m-%d}"
    assert m["age_days"] == pytest.approx((eng.clock - pd.Timestamp(START)) / pd.Timedelta(days=1), abs=0.01)
    late = make_engine(_cfg(policy="latest"), _hist(), models={"stub": stub_registry(vintages=((str(START.date()), (T0 - H4).isoformat()),))})
    assert late.status()["models"]["stub/M"]["stale"]
    none = make_engine(_cfg(on_missing="reject_entries"), _hist(), models={"stub": stub_registry(vintages=(("2025-01-01", "2030-01-01"),))})
    m = none.status()["models"]["stub/M"]
    assert m["vintage"] is None and "no M vintage" in m["missing"]


def test_a_forest_fitted_with_several_threads_predicts_deterministically_and_keeps_its_bytes(tmp_path, monkeypatch):
    """A random forest that predicts with several threads sums its trees in the order the threads finish, so the last
    bit of a probability can change from call to call; a replay or a recovery would then not be a function of its
    inputs.  Frozen models predict with one thread - without changing the fitted object, hence the pinned bytes."""
    import pickle

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(600, 6)), columns=[f"x{i}" for i in range(6)])
    y = (X["x0"] + 0.5 * X["x1"] + rng.normal(size=600) > 0).astype(int)
    forest = RandomForestClassifier(n_estimators=300, max_depth=6, n_jobs=4, random_state=0)
    est = make_pipeline(StandardScaler(), forest).fit(X, y)
    base = stub_registry().vintages()[0]
    v = dataclasses.replace(base, combo="RF-FULL", columns=list(X.columns), estimator=est, pca=None)
    before = pickle.dumps(est)
    seen = []
    real = RandomForestClassifier.predict_proba
    monkeypatch.setattr(RandomForestClassifier, "predict_proba",
                        lambda self, Z: (seen.append(self.n_jobs), real(self, Z))[1])
    row = X.iloc[7]
    out = {repr(v.predict_one(row)) for _ in range(150)}
    assert len(out) == 1                              # one value, call after call
    assert set(seen) == {1} and len(seen) == 150      # predicted with one thread ...
    assert forest.n_jobs == 4 and pickle.dumps(est) == before      # ... and the fitted object is what it was
    batch = v.predict_proba(X.iloc[:50])
    assert float(batch[7]) == pytest.approx(float(next(iter(out))), abs=1e-12) and forest.n_jobs == 4
    # an error inside the prediction still restores the estimator
    monkeypatch.setattr(RandomForestClassifier, "predict_proba", lambda self, Z: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        v.predict_one(row)
    assert forest.n_jobs == 4


class FailingFeatures(StubFeatures):
    """Inputs fail from a given time on (a feature panel that stopped updating)."""

    def __init__(self, fail_from):
        super().__init__(vol=0.5, x1=0.9)
        self.fail_from = fail_from

    def inputs(self, sleeve, asset, t, srow, side, engine):
        if pd.Timestamp(t) >= self.fail_from:
            raise pt.FeatureError("feature panel is stale")
        return super().inputs(sleeve, asset, t, srow, side, engine)


@pytest.mark.parametrize("policy", ["reject_all", "reject_dependent"])
def test_missing_model_inputs_reject_entries_but_never_block_exits(policy):
    cfg = _cfg()
    cfg = cfg.replace(data=dataclasses.replace(cfg.data, on_missing_features=policy))
    fail_from = T0 + 2 * H4
    eng = make_engine(cfg, _hist(), features={"okx_elapsed_v1": FailingFeatures(fail_from)})
    _drive(eng, [ENTER, 1, 1, EXIT, ENTER])     # entry with inputs; exit and a second entry while inputs fail
    al = _alloc(eng)
    first = {a["policy"]: a["reason"] for a in al if pd.Timestamp(a["t"]) == T0 + H4}
    second = {a["policy"]: a["reason"] for a in al if pd.Timestamp(a["t"]) == T0 + 5 * H4}
    assert set(first.values()) <= {"ACCEPTED", "ML_ZERO"} and first["U"] == first["D"] == "ACCEPTED"
    if policy == "reject_all":
        assert second == {"U": "DATA_MISSING", "D": "DATA_MISSING", "M": "DATA_MISSING"}
    else:
        assert second == {"U": "ACCEPTED", "D": "DATA_MISSING", "M": "DATA_MISSING"}
    # the exit decided at T0 + 4 bars was executed for every portfolio that held the position
    exits = [r for r in eng.journal.records if r["type"] == "fill" and r["action"] == "exit"]
    assert {r["portfolio"] for r in exits} >= {"U", "D"} and all(pd.Timestamp(r["time"]) == T0 + 4 * H4 for r in exits)
    ev = [r for r in eng.journal.records if r["type"] == "decision_entry"]
    assert ev[1]["block"] == "DATA_MISSING" and "stale" in ev[1]["block_detail"] and ev[1]["inputs"] is None
    assert all(p.check() == [] for p in eng.portfolios.values())


def test_model_inputs_and_prediction_are_journalled_with_the_decision():
    eng = make_engine(_cfg(), _hist(), features={"okx_elapsed_v1": StubFeatures(vol=0.4, x1=0.7)})
    _drive(eng, [ENTER])
    ev = [r for r in eng.journal.records if r["type"] == "decision_entry"][0]
    assert ev["inputs"] == {"v_rvol_30d": 0.4, "x1": 0.7} and len(ev["inputs_sha"]) == 16
    assert ev["n_inputs_missing"] == 0 and ev["vol"] == 0.4 and 0 < ev["p"] < 1
    assert set(ev["requested"]) == {"U", "D", "M"} and ev["model_vintage"].startswith("M@")
    assert ev["available_at"] is not None and ev["late"] is False


# ------------------------------------------------------------------------------------------------ real artifacts
def test_shipped_model_sets_match_their_configurations():
    """The model files in the repository against the named configurations (skipped where a file is absent)."""
    import sklearn

    def loadable(m):
        if not m.path().exists():
            return False
        man = json.loads(m.path().with_suffix(".manifest.json").read_text())
        return man.get("sklearn", "").split(".")[:2] == sklearn.__version__.split(".")[:2]   # pickled estimators

    checked = 0
    for name in pt.list_configs():
        cfg = pt.load_named(name)
        if not all(loadable(m) for m in cfg.models.values()):
            # another scikit-learn: the file may not unpickle - then the configuration must say so, not crash
            if all(m.path().exists() for m in cfg.models.values()):
                problems = pt.validate(cfg, check_artifacts=True)
                assert problems == [] or all("cannot be loaded with scikit-learn" in p or "model set" in p for p in problems)
            continue
        assert pt.validate(cfg, check_artifacts=True) == [], name
        checked += 1
    if not checked:
        pytest.skip("no model file loadable with this scikit-learn version")
    a, b = pt.load_named("a_paper"), pt.load_named("b_paper")
    if all(loadable(m) for m in list(a.models.values()) + list(b.models.values())):
        # family B's sleeves with family A's (transfer study) model: recipe, strategy, bar and feature set all differ
        swapped = b.replace(models={"meta_long_flat": dataclasses.replace(a.models["transfer_lr"], recipe="meta_selection_v1")})
        problems = " | ".join(pt.validate(swapped, check_artifacts=True))
        assert "not in the model file" in problems or "was built for" in problems
        assert "vintages are ['lr_frequency_v1']" in problems or "not in the model file" in problems
        ra = pt.ModelRegistry.load(a.models["transfer_lr"].path(), a.models["transfer_lr"].sha256)
        rb = pt.ModelRegistry.load(b.models["meta_long_flat"].path(), b.models["meta_long_flat"].sha256)
        assert {v.recipe for v in ra.vintages()} == {"lr_frequency_v1"}
        assert {v.recipe for v in rb.vintages()} == {"meta_selection_v1"}
        assert rb.manifest["variant"] == "spot_long_flat" and rb.manifest["training"]["track_record"] == "point_in_time"
        assert rb.manifest["models"]["SUPERTREND"]["strategy_params"]["spot_long_flat"] is True
        assert sorted(rb.by_model) == ["DONCHIAN", "RSI", "SUPERTREND", "TIS"]
