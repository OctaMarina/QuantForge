"""Shared fixtures of the paper-trading tests: synthetic markets, a scripted strategy, stub models and features.

Nothing here needs market data, research caches or the network.

``qf_test_scripted`` is a registered strategy whose decisions are written into the bars: a bar with volume ``ENTER``
is an entry signal, a bar with volume ``EXIT`` an exit signal (next-open execution, one long position, the shared
``simulate_long_only`` state machine of RSI and TIS).  It lets a test choose every decision time and price, so cash,
fees and rounding can be checked by hand - and it shows what adding a strategy to the engine takes: a registered
strategy plus one ``RunnerProfile`` entry, no change to the event loop.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

import quant_forge.strategies as qs
from quant_forge import paper_trading as pt
from quant_forge import sizing as qz
from quant_forge.data.bars import klines_to_bars
from quant_forge.data.okx import okx_candles_to_bars
from quant_forge.models import PlattCalibrator
from quant_forge.paper_trading.signals import PROFILES, RunnerProfile
from quant_forge.strategies import registry
from quant_forge.strategies._long_only import simulate_long_only
from quant_forge.strategies.base import SignalSet, Strategy, StrategyConfig, check_execution_settings
from quant_forge.strategies.execution import CostModel
from quant_forge.strategies.implementations.rsi_cross_above import SPEC as RSI_SPEC
from quant_forge.strategies.spec import ColumnRequirement, FeatureSpec, param, parameters_from_config
from quant_forge.strategy_testing.venue import PRICE_FEATURES

START = pd.Timestamp("2024-01-01", tz="UTC")
ENTER, EXIT = 111.0, 222.0
#: codes of the second script channel (``ScriptedConfig.channel == 1``): a sleeve on channel 1 enters on ``ENTER2`` and
#: exits on ``EXIT2``; ``SWAP`` is one bar on which channel 0 exits and channel 1 enters (two sleeves on one
#: instrument deciding opposite things at the same barrier, as different strategies of one family do)
ENTER2, EXIT2, SWAP = 333.0, 444.0, 555.0
_ENTER_CODES = {0: (ENTER,), 1: (ENTER2, SWAP)}
_EXIT_CODES = {0: (EXIT, SWAP), 1: (EXIT2,)}
H4 = pd.Timedelta(hours=4)


# ====================================================================================================== scripted strategy
@dataclass(frozen=True)
class ScriptedConfig(StrategyConfig):
    initial_capital: float = param(100_000.0, "Starting equity.")
    fee_bps: float = param(0.0, "Fee per fill, bps.")
    slippage_ticks: int = param(0, "Slippage in ticks.")
    tick_size: float = param(0.01, "Tick.")
    execution: str = param("next_open", "'next_open' or 'signal_close'.")
    channel: int = param(0, "Script channel: which volume codes this sleeve reads (0 or 1).")

    def __post_init__(self):
        if self.channel not in _ENTER_CODES:
            raise ValueError("channel must be 0 or 1")
        check_execution_settings(execution=self.execution, initial_capital=self.initial_capital, fee_bps=self.fee_bps,
                                 slippage_ticks=self.slippage_ticks, tick_size=self.tick_size)


class Scripted(Strategy):
    name = "qf_test_scripted"
    config_class = ScriptedConfig
    spec = dataclasses.replace(
        RSI_SPEC, name="qf_test_scripted", title="Scripted test strategy", description="Decisions written in bar volume.",
        source="tests/paper_trading/helpers.py", indicators=(),
        inputs=RSI_SPEC.inputs + (ColumnRequirement("volume", True, "volume", "script code"),),
        features=(FeatureSpec("mark", True, "script code of the bar", "float64"),),
        parameters=parameters_from_config(ScriptedConfig))

    def volume_column(self, config):
        return "volume"

    def cost_model(self, config):
        return CostModel(config.fee_bps, config.slippage_ticks, config.tick_size)

    def min_segment_bars(self, config):
        return 1

    def compute_features(self, bars, config):
        return {"mark": np.asarray(bars.v, float).copy()}

    def generate_signals(self, bars, feats, config):
        m = feats["mark"]
        reason = np.where(np.isin(m, _EXIT_CODES[config.channel]), "SCRIPTED_EXIT", None).astype(object)
        return SignalSet(np.isin(m, _ENTER_CODES[config.channel]).astype(np.int8), {"exit_reason": reason})

    def simulate(self, bars, feats, signals, config):
        return simulate_long_only(bars, signals.entry_side > 0, signals.extras["exit_reason"],
                                  execution=config.execution, cost=self.cost_model(config),
                                  initial_capital=config.initial_capital, quantity_for=lambda idx, equity: 1.0)


def install_scripted() -> None:
    """Register the scripted strategy with everything the engine needs for a strategy (registry entry, runner
    profile, price-feature list).  Called by the package's ``conftest`` around each test module, never at import:
    other test packages enumerate the registry while they are collected."""
    if "qf_test_scripted" not in qs.list_strategies():
        registry.register(Scripted())
    PROFILES.setdefault("qf_test_scripted", RunnerProfile())
    PRICE_FEATURES.setdefault("qf_test_scripted", ())


def uninstall_scripted() -> None:
    if "qf_test_scripted" in qs.list_strategies():
        registry.unregister("qf_test_scripted")
    PROFILES.pop("qf_test_scripted", None)
    PRICE_FEATURES.pop("qf_test_scripted", None)


# ====================================================================================================== synthetic bars
def okx_frame(opens, closes, codes=None, *, start=START, freq="4h", bar="4H", highs=None, lows=None) -> pd.DataFrame:
    """OKX-format bar frame with chosen opens / closes (and script codes in ``volume``)."""
    n = len(opens)
    o, c = np.asarray(opens, float), np.asarray(closes, float)
    h = np.maximum(o, c) if highs is None else np.asarray(highs, float)
    lo = np.minimum(o, c) if lows is None else np.asarray(lows, float)
    v = np.full(n, 1.0) if codes is None else np.asarray(codes, float)
    t = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    candles = pd.DataFrame({"ts": t.as_unit("ns").asi8 // 10 ** 6, "open": o, "high": h, "low": lo, "close": c,
                            "volume": v, "volume_ccy": v * c, "volume_quote": v * c, "confirm": 1})
    return okx_candles_to_bars(candles, bar=bar, warmup_days=0)


def random_candles(n, freq, seed, scale=1.0, start=START, vol=0.012, drift=0.004):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    r = rng.normal(0, vol, n) + drift * np.sin(np.arange(n) / 37.0)
    c = 100 * np.exp(np.cumsum(r)) * scale
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.001, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    v = rng.lognormal(3, 0.5, n)
    return pd.DataFrame({"ts": t.as_unit("ns").asi8 // 10 ** 6, "open": o, "high": h, "low": lo, "close": c, "volume": v,
                         "volume_ccy": v * c, "volume_quote": v * c, "confirm": 1})


def okx_random(n, freq, bar, seed, scale=1.0, **kw):
    return okx_candles_to_bars(random_candles(n, freq, seed, scale, **kw), bar=bar, warmup_days=0)


def binance_random(n, seed, start=START, freq="4h", vol=0.012):
    c = random_candles(n, freq, seed, start=start, vol=vol)
    k = pd.DataFrame({"open_time": c["ts"], "open": c["open"], "high": c["high"], "low": c["low"], "close": c["close"],
                      "volume": c["volume"], "quote_volume": c["volume_quote"], "n_trades": 100.0,
                      "taker_buy_base": c["volume"] * 0.5})
    return klines_to_bars(k, bar=pd.Timedelta(freq), warmup_days=0)


def random_market(n4=2600, n1=433, seed=1):
    """One asset ``AAA`` on OKX: USDT 4H, EUR 4H (same path, other quote, slightly different opens), EUR 1Dutc."""
    usdt4 = okx_random(n4, "4h", "4H", seed)
    eur4 = okx_random(n4, "4h", "4H", seed, scale=0.92)
    eur4["open"] *= 1.0005
    eur1 = okx_random(n1, "1D", "1Dutc", seed + 1, scale=0.92)
    return {("okx", "AAA-USDT", "4H"): usdt4, ("okx", "AAA-EUR", "4H"): eur4, ("okx", "AAA-EUR", "1Dutc"): eur1}


# ====================================================================================================== stubs
class StubFeatures:
    """Deterministic inputs from the decision time (features ``v_rvol_30d``, ``x1``)."""

    mode = "stub"
    feature_set = "okx_elapsed_v1"

    def __init__(self, vol=None, x1=None):
        self.vol, self.x1 = vol, x1

    def inputs(self, sleeve, asset, t, srow, side, engine):
        x = (pd.Timestamp(t).value // 10 ** 9) % 997 / 997.0
        return pd.Series({"raw_close": 100.0, "v_rvol_30d": self.vol if self.vol is not None else 0.3 + 0.4 * x,
                          "x1": self.x1 if self.x1 is not None else x})


def stub_registry(model_ids=("M",), *, vintages=(("2020-01-01", "2030-01-01"),), seed=0, slopes=None,
                  strategies=None, bars=None, feature_set="okx_elapsed_v1", recipe="lr_frequency_v1"):
    """A registry of small logistic models on (``v_rvol_30d``, ``x1``); one vintage per ``(from, until)`` pair, the
    k-th vintage trained with slope ``slopes[k]`` on ``x1`` (so vintages give different probabilities)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = []
    slopes = slopes or [0.3] * len(vintages)
    for mid in model_ids:
        for k, (lo, hi) in enumerate(vintages):
            rng = np.random.default_rng(seed + k)
            X = pd.DataFrame({"v_rvol_30d": rng.uniform(0.2, 0.8, 400), "x1": rng.uniform(0, 1, 400)})
            y = (rng.uniform(size=400) < 0.35 + slopes[k] * X["x1"]).astype(int)
            est = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
            p = est.predict_proba(X)[:, 1]
            cal = PlattCalibrator().fit(p, y)
            r = np.where(y == 1, 0.04, -0.02)
            const = qz.fit_sizing_constants(cal.predict(p), y, r, X["v_rvol_30d"].to_numpy())
            lo_, hi_ = pd.Timestamp(lo, tz="UTC"), pd.Timestamp(hi, tz="UTC")
            out.append(pt.FrozenMetaModel(mid, lo_, hi_, hi_, "LR-FULL", {"C": 1.0}, ["v_rvol_30d", "x1"], est, cal,
                                          None, const, 400, recipe=recipe))
    meta = {mid: {"strategy": (strategies or {}).get(mid), "signal_bar": (bars or {}).get(mid),
                  "feature_set": feature_set} for mid in model_ids}
    meta = {k: {a: b for a, b in v.items() if b is not None} for k, v in meta.items()}
    return pt.ModelRegistry(out, {"sha256": f"stub-{seed}-{len(vintages)}", "models": meta})


# ====================================================================================================== configurations
def research_config(inception, *, fee_bps=10.0, capital=30_000.0, unit=10_000.0, assets=("AAA",), **changes):
    """Family-A-like research configuration on synthetic OKX data: Donchian 4H (USDT signals) + RSI 1Dutc (EUR)."""
    hourly = {a: {str(h): 3.0 + h % 5 for h in range(24)} for a in assets}
    raw = (("fee_bps", 0.0), ("slippage_ticks", 0))
    cfg = pt.EngineConfig(
        name="synthetic", mode="research_reproduction", family="T", assets=tuple(assets), inception=inception,
        sleeves=(pt.SleeveConfig("DONCHIAN", "donchian_breakout_continuation", "M", "4H", "USDT", "EUR", raw,
                                 model_set="stub"),
                 pt.SleeveConfig("RSI", "rsi_cross_above", "M", "1Dutc", "EUR", "EUR", raw, model_set="stub")),
        portfolios=tuple(pt.PortfolioConfig(k, r, capital, budget_units=capital / unit, unit_notional=unit, group="T")
                         for k, r in (("U", "U"), ("D", "D"), ("DxP", "DxP"))),
        cost=pt.CostConfig(fee_bps=fee_bps, book_cost="hourly_table", hourly_bps=hourly,
                           instrument_bps={a: 4.0 for a in assets}),
        data=pt.DataConfig(warmup_days=0.0, panels={"okx_usdt": tuple(assets)}),
        models={"stub": pt.ModelSetConfig(artifact="stub", recipe="lr_frequency_v1")})
    return cfg.replace(**changes) if changes else cfg


RULES = {"lot": 0.001, "min_size": 0.01, "tick": 0.01, "max_market_quote": 1e9}


def scripted_config(*, mode="paper_spot", assets=("AAA",), capital=1_000.0, K=4.0, portfolios=None, sleeves=("S1",),
                    fee_bps=10.0, inception=START + 2 * H4 + pd.Timedelta(minutes=1), rules=None, with_model=False,
                    bar="4H", channels=None, **changes):
    """Scripted sleeves on OKX ``X-EUR`` bars (signal = execution instrument).  ``paper_spot`` by default: book fills,
    available cash, instrument rules, fees in the received currency, entries sized after the barrier's exits.

    The default inception lies one minute after the second 4H bar of a history starting at ``START``: those two bars
    are the warm-up, the bar starting at ``START + 8 h`` is the first one delivered live.  ``channels`` maps a sleeve
    key to its script channel (default 0)."""
    paper = mode == "paper_spot"
    channels = channels or {}
    sl = tuple(pt.SleeveConfig(k, "qf_test_scripted", "M" if with_model else "", bar, "EUR", "EUR",
                               (("channel", int(channels[k])),) if channels.get(k) else (),
                               feature_set="okx_elapsed_v1" if with_model else "none",
                               model_set="stub" if with_model else "") for k in sleeves)
    if portfolios is None:
        portfolios = (("P", "U"),)
    ports = tuple(pt.PortfolioConfig(k, r, capital, budget_units=K, cash="available" if paper else "unconstrained",
                                     group="G") for k, r in portfolios)
    inst = {f"{a}-EUR": dict(rules or RULES) for a in assets}
    cfg = pt.EngineConfig(
        name="scripted", mode=mode, family="T", assets=tuple(assets), inception=inception, sleeves=sl, portfolios=ports,
        cost=pt.CostConfig(fee_bps=fee_bps, book_cost="in_price" if paper else "none",
                           fee_mode="received_currency" if paper else "quote_on_notional"),
        execution=pt.ExecutionConfig(fill_source="book" if paper else "candle_open",
                                     allocation="after_exits" if paper else "at_decision",
                                     enforce_instrument_rules=paper, instruments=inst if paper else {},
                                     max_entry_delay="15min" if paper else None),
        data=pt.DataConfig(warmup_days=0.0, panels={"okx_usdt": tuple(assets)} if with_model else {}),
        models={"stub": pt.ModelSetConfig(artifact="stub", recipe="lr_frequency_v1")} if with_model else {},
        valuation=pt.ValuationConfig("okx", "EUR", bar, "at_barrier"))
    return cfg.replace(**changes) if changes else cfg


def make_engine(cfg, history, *, models=None, features=None, journal=None, signals=None, durable=False):
    models = models if models is not None else ({"stub": stub_registry()} if cfg.models else {})
    feats = features if features is not None else {"okx_elapsed_v1": StubFeatures(), "none": pt.NoFeatures()}
    eng = pt.PaperTradingEngine(cfg, models, signals or pt.LiveSignalSource(cfg), feats, journal_path=journal,
                                durable=durable)
    eng.warm_start(history)
    return eng


def bar(inst, start, o, c, code=1.0, *, bar_code="4H", venue="okx", h=None, lo=None, received=None):
    return pt.Bar(inst, bar_code, pd.Timestamp(start), o, max(o, c) if h is None else h, min(o, c) if lo is None else lo,
                  c, code, code * c, received=received, venue=venue)


def book(inst, ts, bid, ask, bid_sz=1e9, ask_sz=1e9, *, bids=None, asks=None, received=None, venue="okx"):
    """A book observation; one level per side unless ``bids`` / ``asks`` give the ladders."""
    bids = bids if bids is not None else [(bid, bid_sz)]
    asks = asks if asks is not None else [(ask, ask_sz)]
    return pt.Quote(inst, pd.Timestamp(ts), (bids[0][0] + asks[0][0]) / 2, source="book", bid=bids[0][0],
                    ask=asks[0][0], bids=bids, asks=asks, received=received, venue=venue)


def comparable(records, kinds=("decision_entry", "decision_exit", "allocation", "order", "fill", "snapshot",
                               "order_cancelled", "order_expired", "order_rejected", "shadow_entry", "trigger")):
    """Journal records that describe decisions and money, without the running sequence number."""
    return [{k: v for k, v in r.items() if k != "seq"} for r in records if r["type"] in kinds]


def same_records(a, b) -> bool:
    """Equal journal records (compared in their on-disk JSON form: a record read back from the journal file holds
    ISO strings where the in-memory one holds timestamps)."""
    import json

    from quant_forge.paper_trading.engine import _json_default

    def norm(r):
        return json.dumps(r, default=_json_default, sort_keys=True)

    return len(a) == len(b) and all(norm(x) == norm(y) for x, y in zip(a, b))
