"""Experiment configuration of the paper-trading engine: a typed, validated, versioned schema.

Conventions (the repository's: immutable dataclasses serialised to canonical JSON, a fingerprint stored with every
state and journal).  One :class:`EngineConfig` is one *experiment*: strategy sleeves, the traded and the virtual-only
assets, the alternative portfolios, data sources, model sets, sizing / budget / capital rules, costs, fill and expiry
behaviour, data-freshness policies, risk limits, the start and warm-up, and where state and reports go.

* Loading is strict: an unknown key anywhere raises :class:`ConfigError` naming the key and the valid ones.
* :func:`validate` returns every incompatibility (strategy not supported by the runner, model / feature-set / bar
  mismatch, a paper configuration that allows shorts or negative cash, unequal balances inside a comparison group,
  ...); the engine refuses a configuration with problems, and one marked ``runnable: false`` (with its reason).
* ``mode`` names the policy family: ``research_reproduction`` keeps a reference experiment's timing, prices, fees,
  sizing and capital conventions (it may reproduce an identified unrealistic assumption for audit);
  ``paper_spot`` enforces available cash, reservations, instrument precision and minimums, quote-based fills at
  observed bid / ask and no borrowing or shorts.  Both run through the same engine; the differences are the policy
  fields below, never a second code path.
* The resolved configuration and its sha256 are recorded with every run.  A material change is a new ``version`` (or
  name): a persisted state refuses a configuration with a different fingerprint.

Named configurations live as JSON files in ``paper_trading/configs`` (:func:`load_named`, :func:`list_configs`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

__all__ = ["SCHEMA_VERSION", "MODES", "ConfigError", "SleeveConfig", "PortfolioConfig", "CostConfig", "ExecutionConfig",
           "DataConfig", "ModelSetConfig", "ValuationConfig", "RiskConfig", "StorageConfig", "EngineConfig",
           "POLICY_RULES", "MODEL_RULES", "VOL_RULES", "DEFAULT_ARTIFACT_DIR", "CONFIG_DIR", "ARTIFACT_ROOT",
           "load_config", "load_named", "list_configs", "validate", "historical_reproduction", "from_v1", "utc",
           "instrument_id", "bar_timedelta", "VENUES", "derive_fresh_start"]

SCHEMA_VERSION = 2
MODES = ("research_reproduction", "paper_spot")

#: portfolio sizing rule -> rule of :func:`quant_forge.sizing.rule_sizes` (the research names U, D, D x P)
POLICY_RULES = {"U": "U", "D": "D", "DxP": "DxP", "DxF": "DxF_be"}
MODEL_RULES = ("DxP", "DxF")               # need a meta-model probability
VOL_RULES = ("D", "DxP", "DxF")            # need the decision-time volatility (a feature row)

ARTIFACT_ROOT = Path(__file__).resolve().parents[2] / "paper_trading"
#: artifacts of the first engine version (frozen historical configuration, the transfer study's models)
DEFAULT_ARTIFACT_DIR = ARTIFACT_ROOT / "okx_eur"
CONFIG_DIR = ARTIFACT_ROOT / "configs"

#: venue -> how instruments and bars are named there
VENUES = {"okx": {"instrument": "{asset}-{quote}"}, "binance": {"instrument": "{asset}{quote}"}}


class ConfigError(ValueError):
    """An invalid or incompatible configuration (the message names the field)."""


def utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _iso(ts) -> str | None:
    return None if ts is None else utc(ts).isoformat()


def instrument_id(venue: str, asset: str, quote: str) -> str:
    try:
        return VENUES[venue]["instrument"].format(asset=asset, quote=quote)
    except KeyError:
        raise ConfigError(f"unknown venue {venue!r}; supported: {sorted(VENUES)}") from None


def bar_timedelta(venue: str, bar: str) -> pd.Timedelta:
    """Length of a bar code on its venue (``okx``: ``4H``, ``1Dutc``...; ``binance``: ``4h``, ``1d``...)."""
    if venue == "okx":
        from ..data.okx import okx_bar_timedelta

        return okx_bar_timedelta(bar)
    if venue == "binance":
        from ..data.binance import interval_timedelta

        return interval_timedelta(bar)
    raise ConfigError(f"unknown venue {venue!r}; supported: {sorted(VENUES)}")


def _strict(cls, d: Mapping, path: str) -> dict:
    if not isinstance(d, Mapping):
        raise ConfigError(f"{path}: expected an object, got {type(d).__name__}")
    names = [f.name for f in fields(cls)]
    unknown = sorted(set(d) - set(names))
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {unknown}; valid keys: {names}")
    return dict(d)


def _choice(path: str, value, choices) -> None:
    if value not in choices:
        raise ConfigError(f"{path} must be one of {list(choices)}, got {value!r}")


def _td(path: str, value) -> pd.Timedelta | None:
    if value in (None, ""):
        return None
    try:
        return pd.Timedelta(value)
    except (ValueError, TypeError):
        raise ConfigError(f"{path}: {value!r} is not a duration (e.g. '15min', '10s')") from None


# ====================================================================================================== components
@dataclass(frozen=True)
class SleeveConfig:
    """One strategy sleeve: a registered strategy, where its signals come from and where its orders go.

    contract   who owns the strategy's position state (it never depends on what a portfolio accepted or filled):
               ``"exec_bars"`` - signals and signal-driven exits come from the signal instrument, the strategy's own
               ``simulate`` runs on the **execution** instrument's bars (fills, bar counts, resting stops there): the
               ``strategy_testing.cross_venue_run`` convention of the Binance -> OKX studies (family A);
               ``"signal_bars"`` - the strategy runs entirely on the **signal** instrument's bars (the research run on
               that venue: its entries, exits and stop / target triggers are signal-price events), and every decision
               becomes an order on the execution instrument (family B, the research reference).
    """

    key: str                       # "DONCHIAN", "RSI", ... (also the label of the sleeve's virtual trades)
    strategy: str                  # registered quant_forge strategy
    model: str = ""                # model id inside ``model_set`` ("" = no model: U / D portfolios only)
    bar: str = "4H"                # bar code of the execution bars on the execution venue
    signal_quote: str = "USDT"     # instrument <asset>/<signal_quote> on the signal venue: indicators, signals, features
    exec_quote: str = "EUR"        # instrument <asset>/<exec_quote> on the execution venue: orders, costs, marks
    strategy_params: tuple = ()    # ((name, value), ...) overrides of the strategy config
    signal_venue: str = "okx"
    signal_bar: str = ""           # bar code on the signal venue ("" = ``bar``)
    exec_venue: str = "okx"
    contract: str = "exec_bars"
    feature_set: str = "okx_elapsed_v1"
    model_set: str = ""            # key of ``EngineConfig.models``

    def __post_init__(self):
        _choice(f"sleeve {self.key}: contract", self.contract, ("exec_bars", "signal_bars"))
        for v in (self.signal_venue, self.exec_venue):
            _choice(f"sleeve {self.key}: venue", v, tuple(VENUES))

    @property
    def signal_bar_code(self) -> str:
        return self.signal_bar or self.bar

    def signal_instrument(self, asset: str) -> str:
        return instrument_id(self.signal_venue, asset, self.signal_quote)

    def exec_instrument(self, asset: str) -> str:
        return instrument_id(self.exec_venue, asset, self.exec_quote)

    def signal_stream(self, asset: str) -> tuple:
        return (self.signal_venue, self.signal_instrument(asset), self.signal_bar_code)

    def exec_stream(self, asset: str) -> tuple:
        return (self.exec_venue, self.exec_instrument(asset), self.bar)

    def runner_stream(self, asset: str) -> tuple:
        """The bars the strategy's ``simulate`` runs on."""
        return self.signal_stream(asset) if self.contract == "signal_bars" else self.exec_stream(asset)

    @property
    def params(self) -> dict:
        return dict(self.strategy_params)

    @classmethod
    def from_dict(cls, d: Mapping, path: str = "sleeve") -> "SleeveConfig":
        d = _strict(cls, d, path)
        d["strategy_params"] = tuple(tuple(p) for p in d.get("strategy_params", ()))
        return cls(**d)


@dataclass(frozen=True)
class PortfolioConfig:
    """One independent paper portfolio: its own cash, reservations, orders, positions and equity.

    Portfolios of an experiment are *alternative experiments on the same opportunities*, not slices of one account:
    they never share cash or consume each other's observed liquidity.

    rule        sizing rule (:data:`POLICY_RULES`): requested units = rule / training mean of the rule, capped.
    unit        ``"fixed"``: one unit = ``unit_notional`` (default ``capital / budget_units``);
                ``"compounding"``: one unit = portfolio value / ``budget_units`` at the allocation.
    constraint  ``"committed_units"``: entry units of open positions + pending entries <= ``budget_units``;
                ``"gross_mtm"``: gross market value + new orders <= ``gross_limit`` x portfolio value.
    cash        ``"unconstrained"``: only the budget limits entries (a research convention: cash can go negative);
                ``"available"``: an entry must also be covered by cash not reserved for other orders.
    """

    key: str
    rule: str
    capital: float
    budget_units: float = 14.0
    unit: str = "fixed"
    unit_notional: float | None = None
    constraint: str = "committed_units"
    gross_limit: float = 1.0
    cash: str = "unconstrained"
    allow_short: bool = False
    size_cap_units: float = 10.0
    sleeves: tuple = ()             # () = every sleeve
    assets: tuple = ()              # () = every traded asset
    group: str = ""                 # comparison group: portfolios compared with each other share it
    role: str = ""                  # free text, e.g. "operational reference", "candidate"
    currency: str = "EUR"

    def __post_init__(self):
        p = f"portfolio {self.key}"
        _choice(f"{p}: rule", self.rule, tuple(POLICY_RULES))
        _choice(f"{p}: unit", self.unit, ("fixed", "compounding"))
        _choice(f"{p}: constraint", self.constraint, ("committed_units", "gross_mtm"))
        _choice(f"{p}: cash", self.cash, ("unconstrained", "available"))
        if not (self.capital > 0 and self.budget_units > 0 and self.size_cap_units > 0 and self.gross_limit > 0):
            raise ConfigError(f"{p}: capital, budget_units, size_cap_units and gross_limit must be > 0")
        if self.unit_notional is not None and not self.unit_notional > 0:
            raise ConfigError(f"{p}: unit_notional must be > 0")

    @property
    def fixed_unit(self) -> float:
        return float(self.unit_notional) if self.unit_notional is not None else self.capital / self.budget_units

    @classmethod
    def from_dict(cls, d: Mapping, path: str = "portfolio") -> "PortfolioConfig":
        d = _strict(cls, d, path)
        for k in ("sleeves", "assets"):
            d[k] = tuple(d.get(k, ()))
        return cls(**d)


@dataclass(frozen=True)
class CostConfig:
    """Fees and execution cost.

    fee_mode   ``"quote_on_notional"``: fee = ``fee_bps`` of the traded value at the reference price, charged in the
               quote currency on both fills (the research convention);
               ``"received_currency"``: OKX spot default (``feeType 0``): a buy receives ``qty x (1 - fee)`` base, a
               sell receives ``value x (1 - fee)`` quote.
    book_cost  ``"hourly_table"``: the research estimate - median 10k market-order cost of the EUR book at the fill's
               UTC hour (``hourly_bps[asset][hour]``, fallback ``instrument_bps[asset]``), capped at ``cap_bps``,
               charged like a fee;  ``"in_price"``: the fill price is the bid / ask actually walked, nothing is
               subtracted again;  ``"none"``.
    """

    fee_bps: float = 10.0
    fee_tier: str = "OKX EEA regular, with X-Perps account (taker 0.10 %)"
    book_cost: str = "hourly_table"
    hourly_bps: Mapping[str, Mapping[str, float]] = field(default_factory=dict)   # asset -> {"0".."23": bps}
    instrument_bps: Mapping[str, float] = field(default_factory=dict)
    cap_bps: float = 500.0
    fee_mode: str = "quote_on_notional"
    fee_source: str = "configured"          # "configured" | "account" (account fee when credentials exist, else configured)

    def __post_init__(self):
        _choice("cost.book_cost", self.book_cost, ("hourly_table", "in_price", "none"))
        _choice("cost.fee_mode", self.fee_mode, ("quote_on_notional", "received_currency"))
        _choice("cost.fee_source", self.fee_source, ("configured", "account"))
        if self.fee_bps < 0 or self.cap_bps < 0:
            raise ConfigError("cost.fee_bps and cost.cap_bps must be >= 0")

    @classmethod
    def from_dict(cls, d: Mapping) -> "CostConfig":
        return cls(**_strict(cls, d, "cost"))


@dataclass(frozen=True)
class ExecutionConfig:
    """When, at which price and under which limits an order fills.

    fill_source        ``"candle_open"``: an order decided at a bar close fills at the open of the first candle of
                       its bar series that starts at or after the decision (the research ``next_open`` rule, a replay
                       convention);  ``"book"``: fills come from order-book observations received after the decision
                       became available - buys walk the asks, sells the bids, never the mid.
    allocation         ``"at_decision"``: entries are sized at the barrier (a position frees its units when its exit
                       is decided);  ``"after_exits"``: entries are sized once the exits decided at the same barrier
                       have filled (their proceeds and value are then known).
    max_entry_delay    an entry not (fully) filled this long after its decision expires; exits never expire.
    max_quote_age      a book observation older than this when received is not used.
    min_latency        earliest fill = decision availability + this (computation / transport).
    on_insufficient_depth  ``"partial"``: fill what the observed book holds, the rest waits for the next observation;
                       ``"reject"``: an order the observed book cannot fill completely is cancelled.
    late_entry / max_decision_age  an entry decision that is processed after its own barrier (a backfilled
                       candle), or that became available more than ``max_decision_age`` after its bar closed
                       (downtime), is recorded with reason ``LATE_DATA`` and not traded (``late_entry: "reject"``);
                       the strategy's own position exists regardless.  Exits are always executed, however late.
    intrabar_exit_fill replay convention for a stop / target exit found in a closed bar (the tick path inside a
                       candle is unknown): ``"level_scaled"`` fills at the trigger level translated into the
                       execution instrument's price with the previous bar's close ratio; ``"next_open"`` fills at the
                       first execution open after the bar.  Live exits use observed triggers and books instead.
    instruments        explicit instrument assumptions of public-only operation, per execution instrument:
                       ``{"lot": ..., "min_size": ..., "tick": ..., "max_market_quote": ...}``.
    reserve_pct        extra share of an entry's notional that must be free cash (OKX freezes 5 % on market buys).
    """

    fill_source: str = "candle_open"
    allocation: str = "at_decision"
    max_entry_delay: str | None = None
    max_quote_age: str | None = None
    min_latency: str = "0s"
    on_insufficient_depth: str = "partial"
    intrabar_exit_fill: str = "level_scaled"
    late_entry: str = "reject"              # entry decisions that become known after their own barrier
    max_decision_age: str | None = None     # an entry whose decision became available later than this after its bar
                                            # closed (downtime, late candles) is not traded: the signal is stale
    enforce_instrument_rules: bool = False
    instruments: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    min_order_quote: float = 0.0
    min_alloc_units: float = 1e-9           # allocations at or below this are not traded (numerical dust)
    reserve_pct: float = 0.0
    exit_wait: str = "0s"                   # live: how long entries wait for the barrier's exits before being sized

    def __post_init__(self):
        _choice("execution.fill_source", self.fill_source, ("candle_open", "book"))
        _choice("execution.allocation", self.allocation, ("at_decision", "after_exits"))
        _choice("execution.on_insufficient_depth", self.on_insufficient_depth, ("partial", "reject"))
        _choice("execution.intrabar_exit_fill", self.intrabar_exit_fill, ("level_scaled", "next_open"))
        _choice("execution.late_entry", self.late_entry, ("reject", "trade"))
        for k in ("max_entry_delay", "max_quote_age", "min_latency", "exit_wait", "max_decision_age"):
            _td(f"execution.{k}", getattr(self, k))
        if self.min_order_quote < 0 or self.reserve_pct < 0 or self.min_alloc_units < 0:
            raise ConfigError("execution: min_order_quote, reserve_pct and min_alloc_units must be >= 0")
        for inst, r in self.instruments.items():
            unknown = sorted(set(r) - {"lot", "min_size", "tick", "max_market_quote"})
            if unknown:
                raise ConfigError(f"execution.instruments[{inst}]: unknown key(s) {unknown}")

    def source_tag(self, sleeve: SleeveConfig) -> str:
        return f"candle_open:{sleeve.bar}" if self.fill_source == "candle_open" else "book"

    def td(self, name: str) -> pd.Timedelta | None:
        return _td(f"execution.{name}", getattr(self, name))

    @classmethod
    def from_dict(cls, d: Mapping) -> "ExecutionConfig":
        return cls(**_strict(cls, d, "execution"))


@dataclass(frozen=True)
class DataConfig:
    """Bars, panels and what happens when data is missing or late.

    panels              feature panels by name: ``okx_usdt`` (assets of the OKX X-USDT cross-section) and
                        ``binance_usdt`` (the Binance panel of the research features).
    gap_policy          a candle missing inside a stream: ``"journal"`` (research semantics: the strategies restart
                        their indicator segment) or ``"raise"`` (the adapter must backfill first).
    barrier_grace       live: how long a barrier waits for the candles that close at it.
    on_missing_features an entry whose model inputs cannot be computed: ``"reject_all"`` (no portfolio takes it, so
                        portfolios keep sharing their opportunities) or ``"reject_dependent"`` (only the portfolios
                        whose rule needs the inputs).
    max_feature_staleness  a feature-panel stream may lag the decision by at most this (``"0s"``: every panel stream
                        must have its bar of the decision).
    replay_universe     ``"research_closed_trades"``: a replay takes only the opportunities that are closed trades of
                        the research panel - the study's trade list, which has no position that a data break censored
                        or that was still open at its data end.  That list knows the future; the option exists to
                        audit a reproduction, is refused in ``paper_spot`` and has no meaning outside a replay.
    """

    warmup_days: float = 30.0
    empty_bars: str = "flat"
    seq_origin: str = "2017-01-01"
    panel_from: str = "2023-01-01T00:00:00+00:00"
    panels: Mapping[str, tuple] = field(default_factory=dict)
    gap_policy: str = "journal"
    barrier_grace: str = "180s"
    on_missing_features: str = "reject_all"
    max_feature_staleness: str = "0s"
    replay_universe: str = "all"            # "all" | "research_closed_trades" (audit of a research trade list)

    def __post_init__(self):
        _choice("data.empty_bars", self.empty_bars, ("flat", "invalid"))
        _choice("data.gap_policy", self.gap_policy, ("journal", "raise"))
        _choice("data.on_missing_features", self.on_missing_features, ("reject_all", "reject_dependent"))
        _choice("data.replay_universe", self.replay_universe, ("all", "research_closed_trades"))
        _td("data.barrier_grace", self.barrier_grace)
        _td("data.max_feature_staleness", self.max_feature_staleness)
        unknown = sorted(set(self.panels) - {"okx_usdt", "binance_usdt"})
        if unknown:
            raise ConfigError(f"data.panels: unknown panel(s) {unknown}; valid: ['binance_usdt', 'okx_usdt']")

    @property
    def panel_from_ts(self) -> pd.Timestamp:
        return utc(self.panel_from)

    @classmethod
    def from_dict(cls, d: Mapping) -> "DataConfig":
        d = _strict(cls, d, "data")
        d["panels"] = {k: tuple(v) for k, v in d.get("panels", {}).items()}
        if "panel_from" in d:
            d["panel_from"] = _iso(d["panel_from"])
        return cls(**d)


@dataclass(frozen=True)
class ModelSetConfig:
    """One model file and how its vintages are used.

    policy      ``"walk_forward"``: the vintage whose ``[valid_from, valid_until)`` holds the decision (replays);
                ``"latest"``: the newest vintage fitted before the decision (live).
    on_stale    the vintage's refit date has passed: ``"flag"`` (keep using it, visible in status and journal),
                ``"reject_entries"`` (model portfolios take no new entry) or ``"halt"``.
    on_missing  no vintage for a decision: ``"reject_entries"`` or ``"halt"``.
    """

    artifact: str                           # path relative to ``paper_trading/``
    sha256: str = ""
    recipe: str = "lr_frequency_v1"
    policy: str = "walk_forward"
    on_stale: str = "flag"
    on_missing: str = "halt"

    def __post_init__(self):
        _choice("model set: policy", self.policy, ("walk_forward", "latest"))
        _choice("model set: on_stale", self.on_stale, ("flag", "reject_entries", "halt"))
        _choice("model set: on_missing", self.on_missing, ("reject_entries", "halt"))

    def path(self, root=ARTIFACT_ROOT) -> Path:
        return Path(root) / self.artifact

    @classmethod
    def from_dict(cls, d: Mapping, path: str = "models") -> "ModelSetConfig":
        return cls(**_strict(cls, d, path))


@dataclass(frozen=True)
class ValuationConfig:
    """Marks of the daily equity series and of the portfolio value used by compounding budgets.

    Daily snapshots value every position at the close of the ``bar`` candle of ``<asset>/<quote>`` on ``venue`` that
    ends at 00:00 UTC.  ``snapshot``: ``"at_barrier"`` books the day before any fill at that 00:00 (a fill at 00:00
    belongs to the new day: ``evaluation.expand_trade_days``); ``"at_settle"`` books it after the exits filled at that
    00:00 and before the entries (the portfolio-validation simulator).
    """

    venue: str = "okx"
    quote: str = "EUR"
    bar: str = "1Dutc"
    snapshot: str = "at_barrier"

    def __post_init__(self):
        _choice("valuation.snapshot", self.snapshot, ("at_barrier", "at_settle"))
        _choice("valuation.venue", self.venue, tuple(VENUES))

    def stream(self, asset: str) -> tuple:
        return (self.venue, instrument_id(self.venue, asset, self.quote), self.bar)

    @classmethod
    def from_dict(cls, d: Mapping) -> "ValuationConfig":
        return cls(**_strict(cls, d, "valuation"))


@dataclass(frozen=True)
class RiskConfig:
    """Limits applied to every portfolio on top of its budget (``None`` = off)."""

    max_asset_units: float | None = None        # units of open + pending entries per asset across sleeves
    halt_drawdown_pct: float | None = None      # no new entries while equity is this far (%) below its peak

    @classmethod
    def from_dict(cls, d: Mapping) -> "RiskConfig":
        return cls(**_strict(cls, d, "risk"))


@dataclass(frozen=True)
class StorageConfig:
    """Default locations of a run (the CLI's ``--state-dir`` overrides ``state_dir``)."""

    state_dir: str = ""
    report_dir: str = ""

    @classmethod
    def from_dict(cls, d: Mapping) -> "StorageConfig":
        return cls(**_strict(cls, d, "storage"))


# ====================================================================================================== experiment
@dataclass(frozen=True)
class EngineConfig:
    name: str
    mode: str
    sleeves: tuple                       # SleeveConfig, ...
    assets: tuple                        # traded assets (orders, positions)
    portfolios: tuple                    # PortfolioConfig, ...
    inception: pd.Timestamp              # portfolios start flat with their capital (first daily mark: that day)
    version: str = "1"
    family: str = ""                     # "A", "B", "R": experiments of one family share their opportunities
    description: str = ""
    labels: tuple = ()                   # statements a report must repeat (e.g. "research simulation: ...")
    virtual_assets: tuple = ()           # assets whose strategies run virtually only (track record, counterfactuals)
    trading_start: Mapping[str, Mapping[str, str]] = field(default_factory=dict)   # sleeve -> asset -> ISO time
    data_end: pd.Timestamp | None = None # replay end (exclusive) of a historical configuration
    initialization: str = "flat"         # the only implemented policy: start flat, never buy a virtual position late
    cost: CostConfig = field(default_factory=CostConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    data: DataConfig = field(default_factory=DataConfig)
    models: Mapping[str, ModelSetConfig] = field(default_factory=dict)
    valuation: ValuationConfig = field(default_factory=ValuationConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    runnable: bool = True
    blocked_reason: str = ""             # why a configuration is not runnable (precise, not a silent fallback)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple = ()
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        _choice("mode", self.mode, MODES)
        if self.schema_version != SCHEMA_VERSION:
            raise ConfigError(f"schema_version {self.schema_version} is not supported (this code reads "
                              f"{SCHEMA_VERSION}; version 1 files are upgraded by from_v1)")

    # ------------------------------------------------------------------ derived
    def sleeve(self, key: str) -> SleeveConfig:
        for s in self.sleeves:
            if s.key == key:
                return s
        raise KeyError(f"no sleeve {key!r}")

    def portfolio(self, key: str) -> PortfolioConfig:
        for p in self.portfolios:
            if p.key == key:
                return p
        raise KeyError(f"no portfolio {key!r}")

    @property
    def all_assets(self) -> tuple:
        """Traded assets followed by the virtual-only ones."""
        return tuple(self.assets) + tuple(a for a in self.virtual_assets if a not in self.assets)

    def start_of(self, sleeve: str, asset: str) -> pd.Timestamp:
        v = (self.trading_start.get(sleeve) or {}).get(asset)
        return utc(v) if v else self.inception

    def portfolio_takes(self, p: PortfolioConfig, sleeve: str, asset: str) -> bool:
        return (not p.sleeves or sleeve in p.sleeves) and (not p.assets or asset in p.assets)

    def streams(self) -> dict:
        """Bar streams the engine consumes: ``{(venue, instrument, bar): roles}`` (runner, signal, execution, mark,
        feature_panel)."""
        from .features import feature_set_streams

        out: dict = {}
        for s in self.sleeves:
            for a in self.all_assets:
                out.setdefault(s.runner_stream(a), set()).add(f"runner:{s.key}")
                out.setdefault(s.signal_stream(a), set()).add(f"signal:{s.key}")
            for a in self.assets:
                out.setdefault(s.exec_stream(a), set()).add(f"execution:{s.key}")
                for k in feature_set_streams(self, s, a):
                    out.setdefault(k, set()).add("feature_panel")
        for a in self.assets:
            out.setdefault(self.valuation.stream(a), set()).add("mark")
        return {k: tuple(sorted(v)) for k, v in sorted(out.items())}

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["sleeves"] = [dataclasses.asdict(s) | {"strategy_params": [list(p) for p in s.strategy_params]}
                        for s in self.sleeves]
        d["portfolios"] = [dataclasses.asdict(p) | {"sleeves": list(p.sleeves), "assets": list(p.assets)}
                           for p in self.portfolios]
        d["inception"], d["data_end"] = _iso(self.inception), _iso(self.data_end)
        d["trading_start"] = {s: dict(v) for s, v in self.trading_start.items()}
        for k in ("assets", "virtual_assets", "labels", "notes"):
            d[k] = list(getattr(self, k))
        d["cost"]["hourly_bps"] = {a: dict(v) for a, v in self.cost.hourly_bps.items()}
        d["cost"]["instrument_bps"] = dict(self.cost.instrument_bps)
        d["execution"]["instruments"] = {k: dict(v) for k, v in self.execution.instruments.items()}
        d["data"]["panels"] = {k: list(v) for k, v in self.data.panels.items()}
        d["models"] = {k: dataclasses.asdict(v) for k, v in self.models.items()}
        d["provenance"] = dict(self.provenance)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EngineConfig":
        if int(d.get("schema_version", 1)) == 1 and "policies" in d:
            return from_v1(d)
        d = _strict(cls, d, "config")
        for req in ("name", "mode", "sleeves", "assets", "portfolios", "inception"):
            if req not in d:
                raise ConfigError(f"config: required key {req!r} is missing")
        d["sleeves"] = tuple(SleeveConfig.from_dict(s, f"sleeves[{i}]") for i, s in enumerate(d["sleeves"]))
        d["portfolios"] = tuple(PortfolioConfig.from_dict(p, f"portfolios[{i}]") for i, p in enumerate(d["portfolios"]))
        d["cost"] = CostConfig.from_dict(d.get("cost", {}))
        d["execution"] = ExecutionConfig.from_dict(d.get("execution", {}))
        d["data"] = DataConfig.from_dict(d.get("data", {}))
        d["models"] = {k: ModelSetConfig.from_dict(v, f"models[{k}]") for k, v in d.get("models", {}).items()}
        d["valuation"] = ValuationConfig.from_dict(d.get("valuation", {}))
        d["risk"] = RiskConfig.from_dict(d.get("risk", {}))
        d["storage"] = StorageConfig.from_dict(d.get("storage", {}))
        d["inception"] = utc(d["inception"])
        d["data_end"] = utc(d["data_end"]) if d.get("data_end") else None
        for k in ("assets", "virtual_assets", "labels", "notes"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=1)

    def sha256(self) -> str:
        """Hash of the fully resolved configuration (canonical JSON)."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def fingerprint(self) -> str:
        return self.sha256()[:16]

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    def replace(self, **changes) -> "EngineConfig":
        return dataclasses.replace(self, **changes)

    def describe(self) -> pd.DataFrame:
        """One row per explicit assumption (for logs, reports and notebooks)."""
        ex, co = self.execution, self.cost
        rows = [("experiment", f"{self.name} v{self.version} (family {self.family or '-'})"),
                ("mode", self.mode), ("fingerprint", self.fingerprint()),
                ("runnable", "yes" if self.runnable else f"NO: {self.blocked_reason}"),
                ("labels", "; ".join(self.labels) or "-"),
                ("traded assets", ", ".join(self.assets)),
                ("virtual-only assets", f"{len(self.virtual_assets)}" + (f": {', '.join(self.virtual_assets[:6])}..."
                                                                         if self.virtual_assets else "")),
                ("inception (portfolios flat)", str(self.inception)), ("initialization", self.initialization),
                ("fee", f"{co.fee_tier}: {co.fee_bps:g} bps per fill, {co.fee_mode}"),
                ("book cost", co.book_cost + (f" (cap {co.cap_bps:g} bps)" if co.book_cost == "hourly_table" else "")),
                ("fills", ex.fill_source + (f", entries expire after {ex.max_entry_delay}" if ex.max_entry_delay else "")
                 + (f", books older than {ex.max_quote_age} unused" if ex.max_quote_age else "")
                 + f", depth: {ex.on_insufficient_depth}, allocation {ex.allocation}"),
                ("instrument rules", "enforced" if ex.enforce_instrument_rules else "not enforced"),
                ("daily marks", f"{self.valuation.venue} X-{self.valuation.quote} {self.valuation.bar} closes, "
                                f"snapshot {self.valuation.snapshot}"),
                ("data end (replay)", str(self.data_end) if self.data_end is not None else "open-ended (live)")]
        for s in self.sleeves:
            rows.append((f"sleeve {s.key}", f"{s.strategy} {dict(s.strategy_params)}; signals {s.signal_venue} "
                                            f"X-{s.signal_quote} {s.signal_bar_code}; orders {s.exec_venue} "
                                            f"X-{s.exec_quote} {s.bar}; contract {s.contract}; features "
                                            f"{s.feature_set}; model {s.model_set + '/' + s.model if s.model else '-'}"))
        for p in self.portfolios:
            unit = f"fixed {p.fixed_unit:,.2f}" if p.unit == "fixed" else f"value / {p.budget_units:g}"
            rows.append((f"portfolio {p.key}", f"rule {p.rule}; start {p.capital:,.2f} {p.currency}; K = "
                                               f"{p.budget_units:g} units; unit {unit}; limit {p.constraint}; cash "
                                               f"{p.cash}; shorts {'yes' if p.allow_short else 'no'}"
                                               + (f"; group {p.group}" if p.group else "")
                                               + (f"; {p.role}" if p.role else "")))
        for k, m in self.models.items():
            rows.append((f"model set {k}", f"{m.artifact} ({m.recipe}), policy {m.policy}, stale: {m.on_stale}, "
                                           f"missing: {m.on_missing}, sha256 {m.sha256[:16] or 'not pinned'}"))
        return pd.DataFrame(rows, columns=["assumption", "value"]).set_index("assumption")


# ====================================================================================================== validation
def validate(cfg: EngineConfig, *, check_artifacts: bool = False, artifact_root=ARTIFACT_ROOT) -> list[str]:
    """Every problem of ``cfg`` (empty list = valid).  ``check_artifacts`` also loads the model files and checks
    their sha256 and their compatibility with the sleeves (strategy, timeframe, recipe, feature columns)."""
    import quant_forge.strategies as qs

    from .features import FEATURE_SETS
    from .models import RECIPES
    from .signals import PROFILES

    out: list[str] = []
    if not cfg.runnable:
        out.append(f"configuration is marked non-runnable: {cfg.blocked_reason or 'no reason given'}")
    if cfg.initialization != "flat":
        out.append(f"initialization {cfg.initialization!r} is not implemented: portfolios start flat and a position "
                   "a strategy already holds is never bought late (a late-entry policy must be added under its own name)")
    for kind, keys in (("sleeve", [s.key for s in cfg.sleeves]), ("portfolio", [p.key for p in cfg.portfolios])):
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            out.append(f"duplicate {kind} keys {dup}")
        if not keys:
            out.append(f"no {kind} configured")
    if not cfg.assets:
        out.append("no traded assets")
    if cfg.data_end is not None and cfg.data_end <= cfg.inception:
        out.append("data_end must be after inception")
    registered = set(qs.list_strategies())
    for s in cfg.sleeves:
        p = f"sleeve {s.key}"
        try:
            st = qs.get_strategy(s.strategy)
        except Exception:
            out.append(f"{p}: strategy {s.strategy!r} is not registered (registered: {sorted(registered)})")
            continue
        if st.name not in PROFILES:
            out.append(f"{p}: strategy {st.name} has no runner profile: the engine supports {sorted(PROFILES)}")
        try:
            scfg = st.make_config(**s.params)
        except (TypeError, ValueError) as exc:
            out.append(f"{p}: invalid strategy parameters: {exc}")
            scfg = None
        if scfg is not None and getattr(scfg, "trailing_stop", False):
            out.append(f"{p}: trailing stops are not supported (the trigger monitor only knows fixed stop / target levels)")
        if scfg is not None and getattr(scfg, "execution", "next_open") != "next_open":
            out.append(f"{p}: only execution='next_open' strategies are supported")
        try:
            tds, tde = bar_timedelta(s.signal_venue, s.signal_bar_code), bar_timedelta(s.exec_venue, s.bar)
            if tds != tde:
                out.append(f"{p}: signal bars ({s.signal_bar_code}, {tds}) and execution bars ({s.bar}, {tde}) must "
                           "have the same length")
        except (ConfigError, ValueError) as exc:
            out.append(f"{p}: {exc}")
        if s.feature_set not in FEATURE_SETS:
            out.append(f"{p}: unknown feature set {s.feature_set!r}; known: {sorted(FEATURE_SETS)}")
        if s.feature_set == "okx_elapsed_v1" and (s.signal_venue != "okx" or not cfg.data.panels.get("okx_usdt")):
            out.append(f"{p}: feature set okx_elapsed_v1 needs OKX signal bars and data.panels.okx_usdt")
        if s.feature_set == "binance_panel_v1":
            panel = cfg.data.panels.get("binance_usdt") or ()
            if s.signal_venue != "binance" or s.signal_quote != "USDT" or not panel:
                out.append(f"{p}: feature set binance_panel_v1 needs Binance X-USDT signal bars and "
                           "data.panels.binance_usdt")
            missing = [a for a in panel if a not in cfg.all_assets]
            if missing:
                out.append(f"{p}: the track record of binance_panel_v1 covers the whole panel: {len(missing)} panel "
                           f"assets (e.g. {missing[:3]}) are neither traded nor virtual")
            if s.contract != "signal_bars":
                out.append(f"{p}: binance_panel_v1 was built from the research run on the signal venue: contract must "
                           "be 'signal_bars'")
        if s.model and s.model_set not in cfg.models:
            out.append(f"{p}: model_set {s.model_set!r} is not in models ({sorted(cfg.models)})")
        if bool(s.model) != bool(s.model_set):
            out.append(f"{p}: model and model_set must be given together")
    for k, m in cfg.models.items():
        if m.recipe not in RECIPES:
            out.append(f"model set {k}: unknown recipe {m.recipe!r}; known: {sorted(RECIPES)}")
    sleeve_keys = {s.key for s in cfg.sleeves}
    groups: dict = {}
    for p in cfg.portfolios:
        q = f"portfolio {p.key}"
        unknown = sorted(set(p.sleeves) - sleeve_keys)
        if unknown:
            out.append(f"{q}: unknown sleeves {unknown}")
        unknown = sorted(set(p.assets) - set(cfg.assets))
        if unknown:
            out.append(f"{q}: assets {unknown} are not traded assets")
        for s in cfg.sleeves:
            if p.sleeves and s.key not in p.sleeves:
                continue
            if p.rule in MODEL_RULES and not s.model:
                out.append(f"{q}: rule {p.rule} needs a model, sleeve {s.key} has none")
            if p.rule in VOL_RULES and s.feature_set == "none":
                out.append(f"{q}: rule {p.rule} needs the decision-time volatility, sleeve {s.key} has no feature set")
        if p.unit == "compounding" and p.unit_notional is not None:
            out.append(f"{q}: unit_notional is meaningless with unit 'compounding'")
        if cfg.mode == "paper_spot":
            if p.allow_short:
                out.append(f"{q}: paper_spot never borrows or shorts (allow_short must be false)")
            if p.cash != "available":
                out.append(f"{q}: paper_spot must enforce available cash (cash: 'available'); 'unconstrained' is a "
                           "research convention")
        if p.group:
            groups.setdefault(p.group, []).append(p)
    for g, ps in groups.items():
        if len({(p.capital, p.currency) for p in ps}) > 1:
            out.append(f"comparison group {g}: starting balances differ "
                       f"({ {p.key: p.capital for p in ps} }); compared portfolios need equal balances")
    ex, co = cfg.execution, cfg.cost
    if cfg.mode == "paper_spot":
        if ex.fill_source != "book":
            out.append("paper_spot fills only from observed books (execution.fill_source must be 'book')")
        if co.book_cost != "in_price":
            out.append("paper_spot: the spread and book impact are in the fill price (cost.book_cost must be "
                       "'in_price'; a modelled cost on top would count it twice)")
        if ex.allocation != "after_exits":
            out.append("paper_spot sizes entries after the barrier's exits have filled (execution.allocation: "
                       "'after_exits')")
        if not ex.enforce_instrument_rules:
            out.append("paper_spot enforces instrument precision and minimums (execution.enforce_instrument_rules)")
        for s in cfg.sleeves:
            if s.exec_venue != "okx":
                out.append(f"sleeve {s.key}: paper_spot executes on OKX spot")
            if any(k == "spot_long_flat" and v is False for k, v in s.strategy_params) or (
                    any(k == "allow_shorts" and v for k, v in s.strategy_params)
                    and not any(k == "spot_long_flat" and v for k, v in s.strategy_params)):
                out.append(f"sleeve {s.key}: a strategy that opens shorts cannot be paper-traded on spot")
            try:
                sc = qs.get_strategy(s.strategy).make_config(**s.params)
                if getattr(sc, "allow_shorts", False) and not getattr(sc, "spot_long_flat", False):
                    out.append(f"sleeve {s.key}: {s.strategy} opens shorts in this configuration; paper_spot needs "
                               "its long/flat adaptation (spot_long_flat)")
            except Exception:
                pass
    if cfg.data.replay_universe != "all" and (cfg.mode != "research_reproduction" or cfg.data_end is None):
        out.append("data.replay_universe 'research_closed_trades' uses a research trade list that knows the future: "
                   "only a research_reproduction replay (with a data end) may use it")
    if ex.fill_source == "book" and co.book_cost == "hourly_table":
        out.append("book fills with cost.book_cost 'hourly_table' would charge the spread twice")
    if ex.enforce_instrument_rules:
        need = sorted({s.exec_instrument(a) for s in cfg.sleeves for a in cfg.assets})
        missing = [i for i in need if i not in ex.instruments or "lot" not in ex.instruments[i]
                   or "min_size" not in ex.instruments[i]]
        if missing:
            out.append(f"execution.instruments lacks lot / min_size for {missing}")
    for sk, d in cfg.trading_start.items():
        if sk not in sleeve_keys:
            out.append(f"trading_start: unknown sleeve {sk!r}")
            continue
        for a, t in d.items():
            if a not in cfg.assets:
                out.append(f"trading_start[{sk}]: {a} is not a traded asset")
            elif utc(t) < cfg.inception:
                out.append(f"trading_start[{sk}][{a}] is before the inception")
    if check_artifacts and not out:
        out += _check_artifacts(cfg, artifact_root)
    return out


def _check_artifacts(cfg: EngineConfig, root) -> list[str]:
    from .engine import feature_columns_of
    from .models import ModelError, ModelRegistry

    out = []
    for k, m in cfg.models.items():
        try:
            reg = ModelRegistry.load(m.path(root), m.sha256 or None)
        except ModelError as exc:
            out.append(f"model set {k}: {exc}")
            continue
        if not m.sha256:
            out.append(f"model set {k}: sha256 is not pinned (file has {reg.manifest.get('sha256')})")
        for s in cfg.sleeves:
            if s.model_set == k and s.model:
                # a decision without a vintage is an error only under on_missing = "halt"; under "reject_entries"
                # it is a declared outcome (the research excluded strategy-windows without a fitted model)
                out += reg.check_sleeve(s, feature_columns_of(cfg, s, reg), recipe=m.recipe,
                                        at=cfg.inception if m.on_missing == "halt" else None, policy=m.policy)
    return out


# ====================================================================================================== named configs
HISTORICAL_FILE = "historical_reproduction.json"


def load_config(path) -> EngineConfig:
    try:
        d = json.loads(Path(path).read_text())
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: not valid JSON ({exc})") from None
    return EngineConfig.from_dict(d)


def list_configs(config_dir=CONFIG_DIR) -> list[str]:
    return sorted(p.stem for p in Path(config_dir).glob("*.json"))


def load_named(name: str, config_dir=CONFIG_DIR) -> EngineConfig:
    """A configuration of ``paper_trading/configs`` by file stem (or any path to a JSON file)."""
    p = Path(name)
    if not p.suffix:
        p = Path(config_dir) / f"{name}.json"
    if not p.exists():
        raise ConfigError(f"no configuration {name!r}; available: {list_configs(config_dir)}")
    return load_config(p)


def from_v1(d: Mapping[str, Any]) -> EngineConfig:
    """Upgrade a version-1 configuration (the first engine: OKX Donchian + RSI, portfolios U / D / D x P sharing
    ``capital_eur``) to the current schema without changing any decision or fill.  The frozen file
    ``paper_trading/okx_eur/historical_reproduction.json`` is read this way and never rewritten."""
    d = dict(d)
    sleeves = tuple(SleeveConfig(key=s["key"], strategy=s["strategy"], model=s["model"], bar=s["bar"],
                                 signal_quote=s["signal_quote"], exec_quote=s["exec_quote"],
                                 strategy_params=tuple(tuple(p) for p in s.get("strategy_params", ())),
                                 signal_venue="okx", exec_venue="okx", contract="exec_bars",
                                 feature_set="okx_elapsed_v1", model_set="transfer_lr")
                    for s in d["sleeves"])
    cap, unit = float(d.get("capital_eur", 140_000.0)), float(d.get("unit_notional_eur", 10_000.0))
    portfolios = tuple(PortfolioConfig(key=p, rule=p, capital=cap, budget_units=cap / unit, unit="fixed",
                                       unit_notional=unit, constraint="committed_units", cash="unconstrained",
                                       size_cap_units=float(d.get("size_cap_units", 10.0)), group="A",
                                       role={"D": "operational reference"}.get(p, ""))
                       for p in d.get("policies", ("U", "D", "DxP")))
    c, e = dict(d.get("cost", {})), dict(d.get("execution", {}))
    if e.get("fill_source", "candle_open") != "candle_open":
        raise ConfigError("version-1 'first_quote' configurations cannot be upgraded: write a paper_spot configuration")
    cost = CostConfig(fee_bps=c.get("fee_bps", 10.0), fee_tier=c.get("fee_tier", CostConfig.fee_tier),
                      book_cost=c.get("book_cost", "hourly_table"), hourly_bps=c.get("hourly_bps", {}),
                      instrument_bps=c.get("instrument_bps", {}), cap_bps=c.get("cap_bps", 500.0))
    execution = ExecutionConfig(fill_source="candle_open", allocation="at_decision",
                                max_entry_delay=e.get("max_fill_delay"), min_order_quote=d.get("min_order_eur", 0.0),
                                min_alloc_units=d.get("min_alloc_units", 1e-9))
    data = DataConfig(warmup_days=d.get("warmup_days", 30.0), empty_bars=d.get("empty_bars", "flat"),
                      seq_origin=d.get("seq_origin", "2017-01-01"), panel_from=_iso(d.get("panel_from", "2023-01-01")),
                      panels={"okx_usdt": tuple(d.get("panel_assets", ()))}, gap_policy=d.get("gap_policy", "journal"))
    models = {"transfer_lr": ModelSetConfig(artifact="okx_eur/" + d.get("model_artifact", ""),
                                            sha256=d.get("model_artifact_sha256", ""), recipe="lr_frequency_v1",
                                            policy=d.get("model_policy", "walk_forward"))}
    return EngineConfig(
        name=d["name"], mode="research_reproduction", family="A", version="1", sleeves=sleeves, assets=tuple(d["assets"]),
        portfolios=portfolios, inception=utc(d["inception"]), trading_start=d.get("trading_start", {}),
        data_end=utc(d["data_end"]) if d.get("data_end") else None, cost=cost, execution=execution, data=data,
        models=models, valuation=ValuationConfig(venue="okx", quote="EUR", bar="1Dutc", snapshot="at_barrier"),
        description="Version-1 configuration upgraded in memory (same decisions and fills).",
        labels=("research reproduction: next-candle-open fills, budget limits entry notional not cash "
                "(cash can go negative)",),
        provenance={"upgraded_from_schema": 1}, notes=tuple(d.get("notes", ())))


def historical_reproduction(artifact_dir=DEFAULT_ARTIFACT_DIR) -> EngineConfig:
    """The frozen research configuration of family A (version-1 file, upgraded in memory)."""
    return load_config(Path(artifact_dir) / HISTORICAL_FILE)


def derive_fresh_start(base: EngineConfig, start, *, name: str | None = None, capital: float | None = None,
                       version: str | None = None) -> EngineConfig:
    """``base`` restarted flat at ``start``: inception and every trading start = ``start``, no data end.  ``capital``
    replaces the starting balance of every portfolio (fixed units keep ``capital / K`` unless given explicitly)."""
    start = utc(start)
    ports = base.portfolios
    if capital is not None:
        ports = tuple(dataclasses.replace(p, capital=float(capital),
                                          unit_notional=None if p.unit == "fixed" else p.unit_notional) for p in ports)
    ts = {s.key: {a: start.isoformat() for a in base.assets} for s in base.sleeves}
    return dataclasses.replace(base, name=name or base.name, version=version or base.version, inception=start,
                               trading_start=ts, data_end=None, portfolios=ports)
