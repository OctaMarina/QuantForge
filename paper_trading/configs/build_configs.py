"""Write the named experiment configurations of paper_trading/configs (provenance of every number in them).

    python paper_trading/configs/build_configs.py [--refresh-instruments]

Inputs (nothing is typed in by hand that an artifact already states):

* ``paper_trading/okx_eur/historical_reproduction.json`` - the frozen version-1 configuration of family A (sleeves,
  assets, per-asset trading starts, hour-matched EUR book costs, the OKX X-USDT feature panel, model sha256);
* the model manifests of ``paper_trading/models`` (sha256, recipe, variant);
* OKX ``GET /api/v5/public/instruments?instType=SPOT`` for lot / minimum size / tick / maximum market amount of the
  seven EUR instruments (``--refresh-instruments`` queries eea.okx.com; otherwise the values stored in
  ``inputs/instruments_okx_eur.json`` next to this file are used).

Families
--------
A  Donchian 4h (signals OKX X-USDT) + RSI 1d (signals OKX X-EUR, closed 1Dutc candles), orders and marks on OKX X-EUR,
   portfolios A-U / A-D / A-M (uniform, inverse volatility, D x P with the Binance-trained transfer model B).
B  RSI, Donchian, TIS, SuperTrend long/flat on Binance X-USDT 4h signals and the 40-asset Binance feature panel,
   orders and marks on OKX X-EUR for the same seven assets, portfolios B-D / B-M (META of the economic-value study,
   refitted on the regenerated long/flat panel).
R  the original four-strategy Binance 4h experiment: 20 SEEN and 20 NEW assets as separate portfolio groups,
   SuperTrend long and short, D and D x P, K = 40, unit = value / K, gross exposure <= 100 % of value: a research
   simulation, not executable OKX spot performance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from quant_forge import data as qd  # noqa: E402
from quant_forge import paper_trading as pt  # noqa: E402

ASSETS = ("BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "LTC")
INSTRUMENT_FILE = HERE / "inputs" / "instruments_okx_eur.json"
MODELS = ROOT / "paper_trading" / "models"
PAPER_CAPITAL = 10_000.0          # example starting balance per portfolio (a configuration example, nothing more)
K_UNITS = 14.0                    # family A: 7 assets x 2 sleeves; adopted for the first B paper configuration
FEE_TIER_10 = "OKX EEA regular, with X-Perps account (taker 0.10 %) - configured assumption"
BINANCE_FEE_BPS = 5.0             # research label / cost convention of the four-strategy experiment


def instruments(refresh: bool) -> dict:
    if refresh or not INSTRUMENT_FILE.exists():
        from quant_forge.data.okx import OKX_EEA_REST_URL, fetch_okx_instruments

        df = fetch_okx_instruments("SPOT", base_url=OKX_EEA_REST_URL)
        df = df[df["instId"].isin([f"{a}-EUR" for a in ASSETS])].set_index("instId")
        out = {"source": f"{OKX_EEA_REST_URL}/api/v5/public/instruments?instType=SPOT",
               "retrieved_utc": str(pd.Timestamp.now(tz="UTC").floor("s")),
               "instruments": {i: {"lot": float(r["lotSz"]), "min_size": float(r["minSz"]), "tick": float(r["tickSz"]),
                                   "max_market_quote": float(r["maxMktAmt"]), "state": r["state"]}
                               for i, r in df.iterrows()}}
        INSTRUMENT_FILE.write_text(json.dumps(out, indent=1))
    return json.loads(INSTRUMENT_FILE.read_text())


def sha(name: str) -> str:
    return json.loads((MODELS / name).with_suffix(".manifest.json").read_text())["sha256"]


def rules(inst: dict) -> dict:
    return {i: {k: v[k] for k in ("lot", "min_size", "tick", "max_market_quote")} for i, v in inst["instruments"].items()}


def paper_execution(inst: dict) -> pt.ExecutionConfig:
    return pt.ExecutionConfig(fill_source="book", allocation="after_exits", max_entry_delay="15min",
                              max_quote_age="10s", min_latency="0s", on_insufficient_depth="partial",
                              intrabar_exit_fill="level_scaled", late_entry="reject", max_decision_age="30min",
                              enforce_instrument_rules=True,
                              instruments=rules(inst), min_order_quote=5.0, reserve_pct=5.0, exit_wait="120s")


def paper_cost(base: pt.CostConfig) -> pt.CostConfig:
    # the hourly table is kept only as the half-spread of the synthetic books of a historical re-run
    return pt.CostConfig(fee_bps=10.0, fee_tier=FEE_TIER_10, book_cost="in_price", hourly_bps=base.hourly_bps,
                         instrument_bps=base.instrument_bps, cap_bps=base.cap_bps, fee_mode="received_currency",
                         fee_source="account")


def family_a(v1: pt.EngineConfig, inst: dict) -> dict:
    sleeves = v1.sleeves
    models = {"transfer_lr": v1.models["transfer_lr"]}
    labels_res = ("research reproduction of binance_okx_meta_label_transfer.ipynb section 15: next-candle-open fills, "
                  "budget on entry notional (cash can go negative), fee + hour-matched book cost on the traded value",)

    def ports(capital, unit, cash, group):
        role = {"A-U": "comparison (uniform sizing)", "A-D": "initial operational reference (not a declared winner)",
                "A-M": "candidate: D x P with the frozen Binance-trained model B (no local recalibration)"}
        return tuple(pt.PortfolioConfig(key=k, rule=r, capital=capital, budget_units=K_UNITS, unit="fixed",
                                        unit_notional=unit, constraint="committed_units", cash=cash, group=group,
                                        role=role[k], currency="EUR")
                     for k, r in (("A-U", "U"), ("A-D", "D"), ("A-M", "DxP")))

    prov = {"study": "research/primary_strategie/binance_okx_meta_label_transfer.ipynb",
            "frozen_v1_config": "paper_trading/okx_eur/historical_reproduction.json",
            "reference": "paper_trading/okx_eur/reference (build_paper_trading_reference.py)",
            "selection": "research/primary_strategie/okx_transfer_selection.json"}
    research = v1.replace(
        name="a_research", version="1", family="A", portfolios=ports(140_000.0, 10_000.0, "unconstrained", "A"),
        models=models, labels=labels_res, provenance=prov, notes=(),
        description="Family A, research reproduction: Donchian 4h (OKX X-USDT signals) + RSI 1d (OKX X-EUR signals) "
                    "on OKX X-EUR, 2024-03-20 .. 2026-11-19, EUR 140,000 = 14 units of 10,000 per portfolio.")
    paper_replay = research.replace(
        name="a_paper_replay", mode="paper_spot", portfolios=ports(140_000.0, None, "available", "A"),
        cost=paper_cost(v1.cost), execution=paper_execution(inst),
        labels=("historical re-run under the paper_spot policies: cash-constrained, instrument rules, fees in the "
                "received currency, fills on SYNTHETIC books (execution-candle open +- the hour-matched 10k cost, "
                "unlimited depth) because no historical books exist",),
        description="Family A re-run on history with the paper policies (same opportunities, same models): what "
                    "correcting affordability and execution changes.")
    live = pt.derive_fresh_start(paper_replay, "2026-12-01", name="a_paper", capital=PAPER_CAPITAL).replace(
        models={"transfer_lr": pt.ModelSetConfig(artifact=models["transfer_lr"].artifact,
                                                 sha256=models["transfer_lr"].sha256, recipe="lr_frequency_v1",
                                                 policy="latest", on_stale="flag", on_missing="reject_entries")},
        data=pt.DataConfig(**{**_data_kwargs(v1.data), "gap_policy": "raise"}),
        labels=("paper trading: virtual balances, no order is sent to any exchange",
                f"example starting balance EUR {PAPER_CAPITAL:,.0f} per portfolio; fixed unit = balance / 14",
                "fee tier is a configured assumption (10 bps taker) unless account fees are resolved"),
        description="Family A live paper trading on OKX public data: portfolios start flat at the start given to "
                    "`init`, entries decided from then on are traded.")
    return {"a_research": research, "a_paper_replay": paper_replay, "a_paper": live}


def _data_kwargs(d: pt.DataConfig) -> dict:
    return {"warmup_days": d.warmup_days, "empty_bars": d.empty_bars, "seq_origin": d.seq_origin,
            "panel_from": d.panel_from, "panels": dict(d.panels), "gap_policy": d.gap_policy,
            "barrier_grace": d.barrier_grace, "on_missing_features": d.on_missing_features,
            "max_feature_staleness": d.max_feature_staleness}


B_ORDER = (("RSI", "rsi_cross_above"), ("DONCHIAN", "donchian_breakout_continuation"),
           ("TIS", "tis_btc_momentum_confluence"), ("SUPERTREND", "supertrend_regime_confluence"))


def b_sleeves(model_set: str, long_flat: bool, exec_venue: str, exec_quote: str, bar: str) -> tuple:
    out = []
    for key, strat in B_ORDER:
        params = [("fee_bps", BINANCE_FEE_BPS), ("slippage_ticks", 0)]
        if long_flat and strat == "supertrend_regime_confluence":
            params.append(("spot_long_flat", True))
        out.append(pt.SleeveConfig(key=key, strategy=strat, model=key, model_set=model_set, bar=bar,
                                   signal_quote="USDT", exec_quote=exec_quote, strategy_params=tuple(params),
                                   signal_venue="binance", signal_bar="4h", exec_venue=exec_venue,
                                   contract="signal_bars", feature_set="binance_panel_v1"))
    return tuple(out)


def family_b(v1: pt.EngineConfig, inst: dict) -> dict:
    name = "meta_selection_v1_spot_long_flat.joblib"
    models = {"meta_long_flat": pt.ModelSetConfig(artifact=f"models/{name}", sha256=sha(name),
                                                  recipe="meta_selection_v1", policy="walk_forward")}
    virtual = tuple(a for a in qd.ALL_ASSETS if a not in ASSETS)
    data = pt.DataConfig(warmup_days=30.0, empty_bars="flat", panels={"binance_usdt": tuple(qd.ALL_ASSETS)},
                         gap_policy="journal")

    def ports(capital, unit, cash):
        role = {"B-D": "reference (inverse volatility)",
                "B-M": "candidate: D x P with the META of the economic-value study refitted on the long/flat panel"}
        return tuple(pt.PortfolioConfig(key=k, rule=r, capital=capital, budget_units=K_UNITS, unit="fixed",
                                        unit_notional=unit, constraint="committed_units", cash=cash, group="B",
                                        role=role[k], currency="EUR") for k, r in (("B-D", "D"), ("B-M", "DxP")))

    adaptation = ("ADAPTATION, not an existing validated OKX result: the four-strategy Binance 4h experiment with "
                  "SuperTrend long/flat, executed on OKX X-EUR for seven assets with K = 14 fixed units",
                  "signals, features and training labels are Binance X-USDT (source); fills, costs and PnL are OKX "
                  "X-EUR (target); the model was never trained on an OKX outcome")
    prov = {"studies": ["research/meta-labeling/solid/meta_labeling_economic_value_quant_forge.ipynb",
                        "research/meta-labeling/solid/meta_labeling_portfolio_validation.ipynb"],
            "model_set": f"paper_trading/models/{name} (python -m quant_forge.paper_trading prepare-models "
                         "--variant spot_long_flat)",
            "execution_universe": "family A (okx_transfer_selection.json: 7 EUR books with a matched window)"}
    research = pt.EngineConfig(
        name="b_research", version="1", family="B", mode="research_reproduction",
        sleeves=b_sleeves("meta_long_flat", True, "okx", "EUR", "4H"), assets=ASSETS, virtual_assets=virtual,
        portfolios=ports(140_000.0, 10_000.0, "unconstrained"), inception=v1.inception,
        trading_start={k: dict(v1.trading_start["DONCHIAN"]) for k, _ in B_ORDER}, data_end=v1.data_end,
        cost=v1.cost, execution=pt.ExecutionConfig(fill_source="candle_open", allocation="at_decision",
                                                   intrabar_exit_fill="level_scaled"),
        data=data, models=models, valuation=pt.ValuationConfig("okx", "EUR", "1Dutc", "at_barrier"),
        labels=adaptation + ("research conventions of family A for comparability: next-candle-open fills on the EUR "
                             "4H candles, budget on entry notional (cash can go negative), fee 10 bps + hour-matched "
                             "book cost; stop / target exits found in a closed Binance bar fill at the level "
                             "translated with the previous bar's EUR / USDT close ratio",),
        provenance=prov,
        description="Family B on history under the research conventions of family A (same window, same costs).")
    paper_replay = research.replace(
        name="b_paper_replay", mode="paper_spot", portfolios=ports(140_000.0, None, "available"),
        cost=paper_cost(v1.cost), execution=paper_execution(inst),
        labels=adaptation + ("historical re-run under the paper_spot policies on SYNTHETIC books (execution-candle "
                             "open +- the hour-matched 10k cost, unlimited depth)",),
        description="Family B re-run on history with the paper policies.")
    live = pt.derive_fresh_start(paper_replay, "2026-12-01", name="b_paper", capital=PAPER_CAPITAL).replace(
        models={"meta_long_flat": pt.ModelSetConfig(artifact=f"models/{name}", sha256=sha(name),
                                                    recipe="meta_selection_v1", policy="latest", on_stale="flag",
                                                    on_missing="reject_entries")},
        data=pt.DataConfig(warmup_days=30.0, empty_bars="flat", panels={"binance_usdt": tuple(qd.ALL_ASSETS)},
                           gap_policy="raise"),
        labels=adaptation + ("paper trading: virtual balances, no order is sent to any exchange",
                             f"example starting balance EUR {PAPER_CAPITAL:,.0f} per portfolio; fixed unit = balance / 14",
                             "stops and targets are triggered by observed Binance prices after activation, never by "
                             "the high / low of an unfinished candle"),
        description="Family B live paper trading: Binance public klines for signals and the 40-asset feature "
                    "panel, OKX public books for fills.")
    return {"b_research": research, "b_paper_replay": paper_replay, "b_paper": live}


def family_r() -> dict:
    name = "meta_selection_v1_directional.joblib"
    assets = tuple(qd.ALL_ASSETS)
    K = 40.0
    order = sorted(B_ORDER)                      # strategy names in alphabetical order (the simulator's tie order)
    sleeves = tuple(s for key, _ in order for s in b_sleeves("meta_directional", False, "binance", "USDT", "4h")
                    if s.key == key)
    ports = tuple(pt.PortfolioConfig(key=f"R-{g}-{k}", rule=r, capital=K * 10_000.0, budget_units=K,
                                     unit="compounding", constraint="gross_mtm", gross_limit=1.0,
                                     cash="unconstrained", allow_short=True, assets=tuple(sorted(a_)), group=f"R-{g}",
                                     currency="USDT", role="research reference")
                  for g, a_ in (("SEEN", qd.SEEN_ASSETS), ("NEW", qd.NEW_ASSETS)) for k, r in (("D", "D"), ("M", "DxP")))
    cfg = pt.EngineConfig(
        name="r_research", version="1", family="R", mode="research_reproduction", sleeves=sleeves,
        assets=tuple(sorted(assets)), portfolios=ports, inception=pd.Timestamp("2019-03-01", tz="UTC"),
        data_end=pd.Timestamp("2026-11-19", tz="UTC"),
        cost=pt.CostConfig(fee_bps=BINANCE_FEE_BPS, fee_tier="research convention: 5 bps per fill on Binance",
                           book_cost="none", fee_mode="quote_on_notional"),
        execution=pt.ExecutionConfig(fill_source="candle_open", allocation="after_exits",
                                     intrabar_exit_fill="level_scaled", min_alloc_units=0.0),
        data=pt.DataConfig(warmup_days=30.0, panels={"binance_usdt": assets}, gap_policy="journal",
                           replay_universe="research_closed_trades"),
        models={"meta_directional": pt.ModelSetConfig(artifact=f"models/{name}", sha256=sha(name),
                                                      recipe="meta_selection_v1", policy="latest", on_stale="flag",
                                                      on_missing="reject_entries")},
        valuation=pt.ValuationConfig("binance", "USDT", "4h", "at_settle"),
        labels=("RESEARCH SIMULATION, not executable OKX spot performance: hypothetical shorts at the spot price "
                "(SuperTrend), no borrow cost, fills at Binance 4h opens, 5 bps per fill",
                "models are fitted on SEEN assets only; SEEN and NEW are separate portfolios of 400,000 USDT each",
                "budget: K = 40 units, unit = portfolio value / 40, gross exposure <= 100 % of value (the ex-ante "
                "budget of meta_labeling_portfolio_validation.ipynb)",
                "trade list of the study: closed trades only (data.replay_universe = research_closed_trades) - a "
                "position censored by a Binance outage or still open at the data end is not traded, which a causal "
                "system cannot know; r_research_causal drops that assumption"),
        provenance={"studies": ["research/meta-labeling/solid/meta_labeling_economic_value_quant_forge.ipynb",
                                "research/meta-labeling/solid/meta_labeling_portfolio_validation.ipynb"],
                    "model_set": f"paper_trading/models/{name} (reproduces the study's walk-forward cache)",
                    "continuation": "r_research is the audit of the study's trade list and ends with its data; "
                                    "the continuation on newer klines is r_research_causal"},
        description="Original four-strategy Binance 4h experiment, D and D x P, SEEN and NEW portfolio groups.")
    import dataclasses

    causal = cfg.replace(
        name="r_research_causal", data=dataclasses.replace(cfg.data, replay_universe="all"),
        labels=cfg.labels[:3] + ("every opportunity is traded as it arises, also positions that a Binance outage later "
                                 "censors (closed at the first open after the outage) or that are still open at the "
                                 "data end: the causal continuation of r_research",
                                 "model inputs are point-in-time throughout (the track record as it stood at each "
                                 "decision); the directional vintages were fitted on the study's closed-trades-only "
                                 "track record, which no causal system can compute - a declared train / serve "
                                 "difference in the S inputs, measured against r_research",
                                 "continue on newer klines with `replay --config r_research_causal --end <date> "
                                 "--update`: frozen vintages and constants, past inputs verified unchanged"),
        provenance={**cfg.provenance, "continuation": "this configuration: `replay --config r_research_causal --end "
                                                      "<date> --update`"},
        description="The research reference without its closed-trades-only trade list and with point-in-time "
                    "inputs (what a causal replay extended to new data does).")
    return {"r_research": cfg, "r_research_causal": causal}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--refresh-instruments", action="store_true")
    a = ap.parse_args()
    inst = instruments(a.refresh_instruments)
    v1 = pt.historical_reproduction()
    cfgs = {**family_a(v1, inst), **family_b(v1, inst), **family_r()}
    for name, cfg in cfgs.items():
        problems = pt.validate(cfg, check_artifacts=True)
        path = cfg.save(HERE / f"{name}.json")
        print(f"{name:16s} {cfg.mode:22s} {cfg.fingerprint()}  {'valid' if not problems else 'PROBLEMS: ' + '; '.join(problems)}"
              f"  -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
