"""The configuration schema: strict loading, validation rules, versioning, and extension by configuration alone."""

import dataclasses
import json

import pandas as pd
import pytest

from quant_forge import paper_trading as pt
from quant_forge.paper_trading.config import from_v1

from .helpers import ENTER, H4, START, bar, book, make_engine, okx_frame, research_config, scripted_config

T0 = START + 2 * H4


def test_round_trip_and_fingerprint(tmp_path):
    cfg = research_config(pd.Timestamp("2025-03-01", tz="UTC"))
    again = pt.load_config(cfg.save(tmp_path / "c.json"))
    assert again == cfg and again.sha256() == cfg.sha256() and len(cfg.sha256()) == 64
    assert cfg.fingerprint() == cfg.sha256()[:16]
    # every material field moves the hash
    for other in (cfg.replace(cost=dataclasses.replace(cfg.cost, fee_bps=35.0)),
                  cfg.replace(portfolios=cfg.portfolios[:2]),
                  cfg.replace(execution=dataclasses.replace(cfg.execution, max_entry_delay="5min")),
                  cfg.replace(version="2")):
        assert other.fingerprint() != cfg.fingerprint()


@pytest.mark.parametrize("path, key", [
    ((), "capital_eur"), (("cost",), "fee"), (("execution",), "fill"), (("data",), "panel"),
    (("sleeves", 0), "timeframe"), (("portfolios", 0), "leverage"), (("valuation",), "price"),
    (("risk",), "stop"), (("models", "stub"), "path"), (("storage",), "dir")])
def test_unknown_keys_fail_with_the_key_named(path, key):
    d = research_config(pd.Timestamp("2025-03-01", tz="UTC")).to_dict()
    node = d
    for k in path:
        node = node[k]
    node[key] = 1
    with pytest.raises(pt.ConfigError, match=key):
        pt.EngineConfig.from_dict(d)


@pytest.mark.parametrize("section, field, value", [
    ("cost", "fee_mode", "maker"), ("cost", "book_cost", "mid"), ("execution", "fill_source", "mid"),
    ("execution", "allocation", "later"), ("execution", "max_entry_delay", "soon"),
    ("data", "gap_policy", "ignore"), ("valuation", "snapshot", "noon")])
def test_invalid_values_fail(section, field, value):
    d = research_config(pd.Timestamp("2025-03-01", tz="UTC")).to_dict()
    d[section][field] = value
    with pytest.raises(pt.ConfigError):
        pt.EngineConfig.from_dict(d)


def test_missing_required_key_and_bad_json(tmp_path):
    d = research_config(pd.Timestamp("2025-03-01", tz="UTC")).to_dict()
    del d["portfolios"]
    with pytest.raises(pt.ConfigError, match="portfolios"):
        pt.EngineConfig.from_dict(d)
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(pt.ConfigError, match="not valid JSON"):
        pt.load_config(tmp_path / "bad.json")
    with pytest.raises(pt.ConfigError, match="no configuration"):
        pt.load_named("does_not_exist")


def _problems(cfg):
    return " | ".join(pt.validate(cfg))


def test_valid_configurations_have_no_problems():
    assert pt.validate(research_config(pd.Timestamp("2025-03-01", tz="UTC"))) == []
    assert pt.validate(scripted_config()) == []
    assert pt.validate(scripted_config(mode="research_reproduction")) == []


def test_paper_spot_refuses_research_conventions():
    cfg = scripted_config()
    short = cfg.replace(portfolios=(dataclasses.replace(cfg.portfolios[0], allow_short=True),))
    assert "never borrows or shorts" in _problems(short)
    nocash = cfg.replace(portfolios=(dataclasses.replace(cfg.portfolios[0], cash="unconstrained"),))
    assert "available cash" in _problems(nocash)
    candle = cfg.replace(execution=dataclasses.replace(cfg.execution, fill_source="candle_open"))
    assert "observed books" in _problems(candle)
    twice = cfg.replace(cost=dataclasses.replace(cfg.cost, book_cost="hourly_table"))
    assert "twice" in _problems(twice)
    norules = cfg.replace(execution=dataclasses.replace(cfg.execution, instruments={}))
    assert "lot / min_size" in _problems(norules)
    early = cfg.replace(execution=dataclasses.replace(cfg.execution, allocation="at_decision"))
    assert "after the barrier's exits" in _problems(early)
    # a strategy that opens shorts cannot be paper-traded on spot; its long/flat adaptation can
    st = dataclasses.replace(cfg.sleeves[0], strategy="supertrend_regime_confluence")
    assert "opens shorts" in _problems(cfg.replace(sleeves=(st,)))
    ok = dataclasses.replace(st, strategy_params=(("spot_long_flat", True),))
    assert "opens shorts" not in _problems(cfg.replace(sleeves=(ok,)))
    # a research trade list that knows the future is only for research replays
    assert "knows the future" in _problems(cfg.replace(data=dataclasses.replace(cfg.data, replay_universe="research_closed_trades")))


def test_incompatible_configurations_are_named():
    cfg = research_config(pd.Timestamp("2025-03-01", tz="UTC"))
    s0 = cfg.sleeves[0]
    assert "not registered" in _problems(cfg.replace(sleeves=(dataclasses.replace(s0, strategy="nope"), cfg.sleeves[1])))
    assert "no runner profile" in _problems(cfg.replace(sleeves=(dataclasses.replace(s0, strategy="obv_oscillator"), cfg.sleeves[1])))
    assert "invalid strategy parameters" in _problems(
        cfg.replace(sleeves=(dataclasses.replace(s0, strategy_params=(("no_such_parameter", 1),)), cfg.sleeves[1])))
    assert "same length" in _problems(cfg.replace(sleeves=(dataclasses.replace(s0, signal_bar="1H"), cfg.sleeves[1])))
    assert "model_set" in _problems(cfg.replace(sleeves=(dataclasses.replace(s0, model_set="other"), cfg.sleeves[1])))
    nomodel = cfg.replace(sleeves=(dataclasses.replace(s0, model="", model_set=""), cfg.sleeves[1]))
    assert "rule DxP needs a model" in _problems(nomodel)
    assert "unknown feature set" in _problems(cfg.replace(sleeves=(dataclasses.replace(s0, feature_set="x"), cfg.sleeves[1])))
    assert "binance_panel_v1 needs Binance" in _problems(
        cfg.replace(sleeves=(dataclasses.replace(s0, feature_set="binance_panel_v1"), cfg.sleeves[1])))
    assert "unknown recipe" in _problems(cfg.replace(models={"stub": pt.ModelSetConfig("stub", recipe="blend")}))
    unequal = (cfg.portfolios[0], dataclasses.replace(cfg.portfolios[1], capital=1.0), cfg.portfolios[2])
    assert "starting balances differ" in _problems(cfg.replace(portfolios=unequal))
    assert "duplicate portfolio keys" in _problems(cfg.replace(portfolios=cfg.portfolios + cfg.portfolios[:1]))
    assert "before the inception" in _problems(cfg.replace(trading_start={"RSI": {"AAA": "2020-01-01T00:00:00+00:00"}}))
    assert "not a traded asset" in _problems(cfg.replace(trading_start={"RSI": {"ZZZ": "2026-01-01T00:00:00+00:00"}}))
    trail = dataclasses.replace(s0, strategy="supertrend_regime_confluence", strategy_params=(("trailing_stop", True),))
    assert "trailing stops are not supported" in _problems(cfg.replace(sleeves=(trail, cfg.sleeves[1])))


def test_non_runnable_configuration_is_explicit_and_refused():
    cfg = scripted_config().replace(runnable=False, blocked_reason="model set meta_x was never fitted")
    assert "non-runnable: model set meta_x was never fitted" in _problems(cfg)
    with pytest.raises(pt.ConfigError, match="meta_x was never fitted"):
        make_engine(cfg, {("okx", "AAA-EUR", "4H"): okx_frame([100, 100], [100, 100])})


def test_version_1_file_upgrades_without_changing_the_experiment():
    v1 = json.loads((pt.DEFAULT_ARTIFACT_DIR / "historical_reproduction.json").read_text())
    cfg = from_v1(v1)
    assert cfg == pt.historical_reproduction() and cfg.mode == "research_reproduction"
    assert [p.key for p in cfg.portfolios] == v1["policies"] and cfg.assets == tuple(v1["assets"])
    p = cfg.portfolios[0]
    assert (p.capital, p.fixed_unit, p.budget_units, p.cash, p.constraint) == (140_000.0, 10_000.0, 14.0,
                                                                              "unconstrained", "committed_units")
    assert cfg.models["transfer_lr"].sha256 == v1["model_artifact_sha256"]
    assert cfg.cost.hourly_bps == v1["cost"]["hourly_bps"] and cfg.trading_start == v1["trading_start"]
    assert [(s.key, s.strategy, s.bar, s.signal_quote, s.exec_quote) for s in cfg.sleeves] == \
        [(s["key"], s["strategy"], s["bar"], s["signal_quote"], s["exec_quote"]) for s in v1["sleeves"]]
    assert pt.validate(cfg) == []


def test_named_configurations_declare_their_families():
    names = pt.list_configs()
    for n in ("a_research", "a_paper_replay", "a_paper", "b_research", "b_paper_replay", "b_paper", "r_research",
              "r_research_causal"):
        assert n in names
    cfgs = {n: pt.load_named(n) for n in names}
    assert all(pt.validate(c) == [] for c in cfgs.values())
    a, b, r = cfgs["a_paper"], cfgs["b_paper"], cfgs["r_research"]
    seven = ("BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "LTC")
    assert a.assets == b.assets == seven
    # A: Donchian 4h on OKX X-USDT signals, RSI on closed OKX X-EUR UTC daily candles, orders on X-EUR
    sa = {s.key: s for s in a.sleeves}
    assert (sa["DONCHIAN"].signal_venue, sa["DONCHIAN"].signal_quote, sa["DONCHIAN"].bar, sa["DONCHIAN"].exec_quote) == \
        ("okx", "USDT", "4H", "EUR")
    assert (sa["RSI"].signal_quote, sa["RSI"].bar, sa["RSI"].exec_quote) == ("EUR", "1Dutc", "EUR")
    assert [(p.key, p.rule) for p in a.portfolios] == [("A-U", "U"), ("A-D", "D"), ("A-M", "DxP")]
    assert all(p.budget_units == 14 and p.unit == "fixed" and p.fixed_unit == p.capital / 14 for p in a.portfolios)
    assert all(m.recipe == "lr_frequency_v1" for m in a.models.values())
    # B: four 4h strategies on Binance X-USDT signals, the whole 40-asset panel, orders on OKX X-EUR, META recipe
    assert [s.key for s in b.sleeves] == ["RSI", "DONCHIAN", "TIS", "SUPERTREND"]
    assert all((s.signal_venue, s.signal_bar_code, s.exec_venue, s.exec_quote, s.contract, s.feature_set) ==
               ("binance", "4h", "okx", "EUR", "signal_bars", "binance_panel_v1") for s in b.sleeves)
    assert dict(b.sleeves[3].strategy_params)["spot_long_flat"] is True
    assert len(b.data.panels["binance_usdt"]) == 40 and len(b.virtual_assets) == 33
    assert [(p.key, p.rule) for p in b.portfolios] == [("B-D", "D"), ("B-M", "DxP")]
    assert all(m.recipe == "meta_selection_v1" for m in b.models.values())
    assert a.models.keys() != b.models.keys()                       # the two model recipes never share a name
    for c in (a, b):
        assert c.mode == "paper_spot" and c.execution.fill_source == "book" and c.cost.fee_mode == "received_currency"
        assert all(p.cash == "available" and not p.allow_short for p in c.portfolios)
        assert len({p.capital for p in c.portfolios}) == 1
    # R: original universe and direction rules, SEEN / NEW as separate groups, labelled research simulation
    assert r.mode == "research_reproduction" and any("RESEARCH SIMULATION" in x for x in r.labels)
    assert {p.group for p in r.portfolios} == {"R-SEEN", "R-NEW"}
    assert all(p.unit == "compounding" and p.constraint == "gross_mtm" and p.budget_units == 40 and p.allow_short
               for p in r.portfolios)
    assert all("spot_long_flat" not in dict(s.strategy_params) for s in r.sleeves)
    seen = set(next(p for p in r.portfolios if p.key == "R-SEEN-D").assets)
    new = set(next(p for p in r.portfolios if p.key == "R-NEW-D").assets)
    assert len(seen) == len(new) == 20 and not seen & new


# ------------------------------------------------------------------------------------------------ extensibility
def test_adding_a_portfolio_and_changing_sources_needs_configuration_only(tmp_path):
    """A JSON edit - one more portfolio with another capital rule, another execution bar - changes what the engine
    does; no engine code is involved."""
    base = scripted_config(capital=1_000.0, K=4.0)
    d = base.to_dict()
    d["name"] = "edited"
    d["portfolios"].append({**d["portfolios"][0], "key": "HALF", "budget_units": 8.0, "group": "other"})
    d["sleeves"].append({**d["sleeves"][0], "key": "S_1H", "bar": "1H"})
    d["execution"]["instruments"]["BBB-EUR"] = dict(d["execution"]["instruments"]["AAA-EUR"])
    d["assets"].append("BBB")
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(d))
    cfg = pt.load_named(str(path))
    assert pt.validate(cfg) == []
    assert ("okx", "BBB-EUR", "1H") in cfg.streams() and ("okx", "AAA-EUR", "4H") in cfg.streams()
    hist = {("okx", f"{a}-EUR", "4H"): okx_frame([100, 100], [100, 100]) for a in ("AAA", "BBB")}
    hist.update({("okx", f"{a}-EUR", "1H"): okx_frame([100] * 8, [100] * 8, freq="1h", bar="1H") for a in ("AAA", "BBB")})
    eng = make_engine(cfg, hist)
    # hourly sleeve: an entry signal on the 08:00-09:00 bar of BBB, decided at 09:00
    eng.process(("bar", bar("BBB-EUR", T0, 100, 100, ENTER, bar_code="1H")))
    eng.process(("bar", bar("AAA-EUR", T0, 100, 100, 1.0, bar_code="1H")))
    t = T0 + pd.Timedelta(hours=1)
    eng.process(("barrier", t))
    eng.process(("settle", t))
    eng.process(("quote", book("BBB-EUR", t, 99.0, 100.0)))
    units = {k: [x.units for x in p.positions.values()] for k, p in eng.portfolios.items()}
    notional = {k: [x.notional for x in p.positions.values()] for k, p in eng.portfolios.items()}
    assert units == {"P": [1.0], "HALF": [1.0]}
    assert notional["P"] == [pytest.approx(250.0)] and notional["HALF"] == [pytest.approx(125.0)]   # unit = 1000 / 8
    assert next(iter(eng.portfolios["P"].positions.values())).sleeve == "S_1H"
    # the 4h sleeve of the same strategy is untouched by the hourly bar
    assert eng.runners[("S1", "BBB")].n == 2 and eng.runners[("S_1H", "BBB")].n == 9


def test_derive_fresh_start_restarts_flat_with_the_declared_balance():
    base = pt.load_named("a_paper_replay")
    cfg = pt.derive_fresh_start(base, "2026-12-01T00:00", capital=10_000.0, name="a_paper_x")
    assert cfg.inception == pd.Timestamp("2026-12-01", tz="UTC") and cfg.data_end is None
    assert all(pd.Timestamp(t) == cfg.inception for d in cfg.trading_start.values() for t in d.values())
    assert all(p.capital == 10_000.0 and p.fixed_unit == pytest.approx(10_000 / 14) for p in cfg.portfolios)
    assert cfg.fingerprint() != base.fingerprint() and cfg.sleeves == base.sleeves and cfg.cost == base.cost
