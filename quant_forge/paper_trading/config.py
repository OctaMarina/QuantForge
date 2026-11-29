"""Engine configuration: sleeves, portfolios, costs, execution and the named configurations.

Everything that changes a decision or a fill is a field of :class:`EngineConfig`; the config is immutable, serialises
to canonical JSON and has a fingerprint that is stored with every persisted engine state and every journal record, so
a restart with a different configuration is refused.

Named configurations
--------------------
* :func:`historical_reproduction` - the research setup of ``binance_okx_meta_label_transfer.ipynb`` (Donchian 4h on
  OKX X-USDT signals + RSI 1d on OKX X-EUR signals, execution and marks on OKX X-EUR, 7 assets, one budget of
  14 x EUR 10,000 per portfolio, OKX fee 10 bps + hour-matched EUR book cost per fill, fills at the next candle open of
  each sleeve's own bar series, per-asset trading starts = the matched windows).  Loaded from the frozen JSON written
  by the artifact builder and re-derived from the research pipeline in ``paper_trading_replay_validation.ipynb``.
* :func:`paper_fresh_start` - the same sleeves, models and sizing with an explicit start time, starting balance, fee
  tier and execution assumption; all portfolios start flat and only entries decided at or after ``start`` trade.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

__all__ = ["SleeveConfig", "CostConfig", "ExecutionConfig", "EngineConfig", "POLICY_RULES", "DEFAULT_ARTIFACT_DIR",
           "historical_reproduction", "paper_fresh_start", "load_config", "utc"]

#: portfolio policy -> rule of :func:`quant_forge.sizing.rule_sizes` (the research names U, D, D x P)
POLICY_RULES = {"U": "U", "D": "D", "DxP": "DxP", "DxF": "DxF_be"}   # DxF (break-even filter alone): optional

#: deployable artifacts of the OKX engine (frozen configuration, frozen models) at the repository root
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "paper_trading" / "okx_eur"


def utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _iso(ts) -> str | None:
    return None if ts is None else utc(ts).isoformat()


@dataclass(frozen=True)
class SleeveConfig:
    """One strategy sleeve: a registered strategy on one OKX bar type, signals from one quote, orders on another."""

    key: str                       # "DONCHIAN", "RSI"
    strategy: str                  # registered quant_forge strategy
    model: str                     # meta-model id (one Binance-trained model per strategy and timeframe)
    bar: str                       # OKX bar code of signal and execution bars: "4H", "1Dutc"
    signal_quote: str              # instrument <asset>-<signal_quote> generates indicators, signals and features
    exec_quote: str                # instrument <asset>-<exec_quote> receives the orders, costs and marks
    strategy_params: tuple = ()    # ((name, value), ...) overrides of the strategy config (raw fills: fee 0, slip 0)

    def signal_instrument(self, asset: str) -> str:
        return f"{asset}-{self.signal_quote}"

    def exec_instrument(self, asset: str) -> str:
        return f"{asset}-{self.exec_quote}"

    @property
    def params(self) -> dict:
        return dict(self.strategy_params)


@dataclass(frozen=True)
class CostConfig:
    """Cost per fill = taker fee + book cost, both in bps of the traded value at the reference price.

    book_cost   ``"hourly_table"``: the research estimate - median 10k market-order cost of the EUR book at the fill's
                UTC hour (``hourly_bps[asset][hour]``, fallback ``instrument_bps[asset]``), capped at ``cap_bps``;
                ``"order_book"``: walk the order book attached to the first quote after the decision for the order's
                notional (cost vs mid), falling back to the hourly table when the quote carries no book;
                ``"none"``: fee only.
    """

    fee_bps: float = 10.0
    fee_tier: str = "OKX EEA regular, with X-Perps account (taker 0.10 %)"
    book_cost: str = "hourly_table"
    hourly_bps: Mapping[str, Mapping[str, float]] = field(default_factory=dict)   # asset -> {"0".."23": bps}
    instrument_bps: Mapping[str, float] = field(default_factory=dict)
    cap_bps: float = 500.0

    def __post_init__(self):
        if self.book_cost not in ("hourly_table", "order_book", "none"):
            raise ValueError("book_cost must be 'hourly_table', 'order_book' or 'none'")


@dataclass(frozen=True)
class ExecutionConfig:
    """When and at which price an order fills.

    fill_source  ``"candle_open"``: historical reproduction - an order decided at a bar close fills at the open of the
                 first execution candle of the *sleeve's own bar series* that starts at or after the decision (the
                 research ``next_open`` rule; OKX's 1Dutc open differs from the 4H open on thin EUR books, so the
                 two sleeves can fill at different prices at 00:00 exactly as in the research).
                 ``"first_quote"``: live paper trading - the first quote / order-book observation of the execution
                 instrument at or after the decision fills every pending order of that instrument (mid price as the
                 reference price, book cost per :class:`CostConfig`).
    """

    fill_source: str = "candle_open"
    max_fill_delay: str | None = None        # e.g. "15min": later quotes cancel the entry (exits keep waiting)

    def __post_init__(self):
        if self.fill_source not in ("candle_open", "first_quote"):
            raise ValueError("fill_source must be 'candle_open' or 'first_quote'")

    def source_tag(self, sleeve: SleeveConfig) -> str:
        return f"candle_open:{sleeve.bar}" if self.fill_source == "candle_open" else "quote"


@dataclass(frozen=True)
class EngineConfig:
    name: str
    sleeves: tuple                       # SleeveConfig, ...
    assets: tuple                        # traded assets
    panel_assets: tuple                  # OKX X-USDT panel of the market / relative-strength features
    inception: pd.Timestamp              # portfolios start flat with ``capital_eur`` (first daily mark: that day)
    trading_start: Mapping[str, Mapping[str, str]]   # sleeve -> asset -> ISO time; entries decided before are shadow
    capital_eur: float = 140_000.0
    unit_notional_eur: float = 10_000.0
    size_cap_units: float = 10.0
    min_alloc_units: float = 1e-9        # allocations at or below this are not traded (numerical dust: 1e-9 units)
    min_order_eur: float = 0.0           # smallest entry notional sent (exchange minimum in live trading)
    policies: tuple = ("U", "D", "DxP")
    cost: CostConfig = field(default_factory=CostConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    model_policy: str = "walk_forward"   # "walk_forward": vintage whose [valid_from, valid_until) holds the decision;
                                         # "latest": the newest vintage (fresh start), flagged once its refit is due
    model_artifact: str = ""             # path of the frozen model file (relative to the artifact dir)
    model_artifact_sha256: str = ""
    warmup_days: float = 30.0            # days after each instrument's first candle dropped (research loader)
    empty_bars: str = "flat"             # zero-volume OKX candles stay valid flat bars (research convention)
    seq_origin: str = "2017-01-01"
    panel_from: pd.Timestamp = pd.Timestamp("2023-01-01", tz="UTC")
    excluded_feature_columns: tuple = ("f_taker_imb_1d", "f_taker_imb_7d", "f_ntrades_rel_1d_30d", "f_amihud_7d")
    gap_policy: str = "journal"          # a missing candle: "journal" (research semantics: segment break) or "raise"
    data_end: pd.Timestamp | None = None # replay end (exclusive) for the historical configuration
    notes: tuple = ()

    # ------------------------------------------------------------------ derived
    @property
    def budget_units(self) -> float:
        return self.capital_eur / self.unit_notional_eur

    def sleeve(self, key: str) -> SleeveConfig:
        return next(s for s in self.sleeves if s.key == key)

    def start_of(self, sleeve: str, asset: str) -> pd.Timestamp:
        return utc(self.trading_start[sleeve][asset])

    def streams(self) -> dict:
        """Bar streams the engine consumes: ``{(instrument, bar): roles}`` (signal, execution, mark, panel)."""
        out: dict = {}
        for s in self.sleeves:
            for a in self.assets:
                out.setdefault((s.signal_instrument(a), s.bar), set()).add(f"signal:{s.key}")
                out.setdefault((s.exec_instrument(a), s.bar), set()).add(f"execution:{s.key}")
        for a in self.assets:
            out.setdefault((f"{a}-EUR", "1Dutc"), set()).add("mark")
        for b in sorted({s.bar for s in self.sleeves}):
            for a in self.panel_assets:
                out.setdefault((f"{a}-USDT", b), set()).add("feature_panel")
        return {k: tuple(sorted(v)) for k, v in sorted(out.items())}

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["sleeves"] = [dataclasses.asdict(s) | {"strategy_params": [list(p) for p in s.strategy_params]}
                        for s in self.sleeves]
        for k in ("inception", "panel_from", "data_end"):
            d[k] = _iso(getattr(self, k))
        d["trading_start"] = {s: dict(v) for s, v in self.trading_start.items()}
        for k in ("assets", "panel_assets", "policies", "excluded_feature_columns", "notes"):
            d[k] = list(getattr(self, k))
        d["cost"]["hourly_bps"] = {a: dict(v) for a, v in self.cost.hourly_bps.items()}
        d["cost"]["instrument_bps"] = dict(self.cost.instrument_bps)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EngineConfig":
        d = dict(d)
        d["sleeves"] = tuple(SleeveConfig(**(dict(s) | {"strategy_params": tuple(tuple(p) for p in s.get("strategy_params", ()))}))
                             for s in d["sleeves"])
        d["cost"] = CostConfig(**d.get("cost", {}))
        d["execution"] = ExecutionConfig(**d.get("execution", {}))
        for k in ("inception", "panel_from"):
            d[k] = utc(d[k])
        d["data_end"] = utc(d["data_end"]) if d.get("data_end") else None
        for k in ("assets", "panel_assets", "policies", "excluded_feature_columns", "notes"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=1)

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    def replace(self, **changes) -> "EngineConfig":
        return dataclasses.replace(self, **changes)

    def describe(self) -> pd.DataFrame:
        """One row per explicit assumption (for notebooks and logs)."""
        rows = [("configuration", self.name), ("fingerprint", self.fingerprint()),
                ("sleeves", "; ".join(f"{s.key}: {s.strategy} {s.bar}, signals OKX X-{s.signal_quote}, orders OKX "
                                      f"X-{s.exec_quote}, model {s.model}" for s in self.sleeves)),
                ("assets", ", ".join(self.assets)), ("portfolios", ", ".join(self.policies)),
                ("starting balance per portfolio", f"EUR {self.capital_eur:,.2f}"),
                ("unit notional", f"EUR {self.unit_notional_eur:,.2f}"),
                ("budget (units, shared by all sleeves)", f"{self.budget_units:g}"),
                ("size cap (units)", f"{self.size_cap_units:g}"),
                ("minimum entry", f"{self.min_alloc_units:g} units and EUR {self.min_order_eur:g}"),
                ("inception (portfolios flat)", str(self.inception)),
                ("trading start", "; ".join(f"{s}: " + ", ".join(f"{a} {utc(t):%Y-%m-%d %H:%M}"
                                                                  for a, t in v.items())
                                            for s, v in self.trading_start.items())),
                ("fee tier", f"{self.cost.fee_tier}: {self.cost.fee_bps:g} bps per fill"),
                ("book cost", self.cost.book_cost + (f" (cap {self.cost.cap_bps:g} bps)" if self.cost.book_cost != "none" else "")),
                ("fill price", self.execution.fill_source + (f", max delay {self.execution.max_fill_delay}"
                                                              if self.execution.max_fill_delay else "")),
                ("model policy", f"{self.model_policy} ({self.model_artifact or 'no artifact'})"),
                ("bars", f"OKX confirmed candles, warm-up drop {self.warmup_days:g} days after the first candle, "
                         f"empty candles '{self.empty_bars}', gaps '{self.gap_policy}'"),
                ("data end (replay)", str(self.data_end) if self.data_end is not None else "open-ended (live)")]
        return pd.DataFrame(rows, columns=["assumption", "value"]).set_index("assumption")


# ====================================================================================================== named configs
HISTORICAL_FILE = "historical_reproduction.json"


def load_config(path) -> EngineConfig:
    return EngineConfig.from_dict(json.loads(Path(path).read_text()))


def historical_reproduction(artifact_dir=DEFAULT_ARTIFACT_DIR) -> EngineConfig:
    """The frozen research configuration (written by the artifact builder from the research pipeline)."""
    return load_config(Path(artifact_dir) / HISTORICAL_FILE)


def paper_fresh_start(start, *, capital_eur: float = 140_000.0, unit_notional_eur: float | None = None,
                      fee_bps: float = 10.0, fee_tier: str = "OKX EEA regular, with X-Perps account (taker 0.10 %)",
                      book_cost: str = "order_book", fill_source: str = "first_quote",
                      max_fill_delay: str | None = "15min", model_policy: str = "latest", gap_policy: str = "raise",
                      min_order_eur: float = 10.0,
                      assets=None, base: EngineConfig | None = None, artifact_dir=DEFAULT_ARTIFACT_DIR,
                      name: str = "paper_fresh_start") -> EngineConfig:
    """Fresh paper-trading start: research sleeves, models and sizing; flat portfolios with ``capital_eur`` each.

    start            UTC time from which entry decisions are traded (bar closes at or after it); earlier bars only
                     warm up indicators and the strategies' own state (positions they hold at ``start`` are virtual
                     and never bought late, as in the research event lists).
    unit_notional    default: ``capital_eur / 14`` (the research budget of 14 units: 7 assets x 2 sleeves).
    fee_bps          taker fee per fill (OKX EEA: 10 with an X-Perps account, 35 without).
    book_cost        ``"order_book"`` (walk the first book after the decision; table fallback) or ``"hourly_table"``.
    fill_source      ``"first_quote"`` (live) or ``"candle_open"`` (dry runs on candles).
    """
    base = base or historical_reproduction(artifact_dir)
    start = utc(start)
    assets = tuple(assets) if assets is not None else base.assets
    unit = unit_notional_eur if unit_notional_eur is not None else capital_eur / base.budget_units
    ts = {s.key: {a: start.isoformat() for a in assets} for s in base.sleeves}
    cost = dataclasses.replace(base.cost, fee_bps=float(fee_bps), fee_tier=fee_tier, book_cost=book_cost)
    return dataclasses.replace(
        base, name=name, assets=assets, inception=start.normalize() if start == start.normalize() else start,
        trading_start=ts, capital_eur=float(capital_eur), unit_notional_eur=float(unit), cost=cost,
        min_order_eur=float(min_order_eur),
        execution=ExecutionConfig(fill_source=fill_source, max_fill_delay=max_fill_delay), model_policy=model_policy,
        gap_policy=gap_policy, data_end=None,
        notes=("fresh start: all portfolios flat at inception; strategy state warmed up on history before start",))
