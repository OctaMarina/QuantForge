"""Configurable paper-trading system: strategy sleeves, alternative portfolios, replay and live operation.

    from quant_forge import paper_trading as pt

    cfg = pt.load_named("a_research")                      # or any file of paper_trading/configs
    problems = pt.validate(cfg, check_artifacts=True)
    run = pt.run_replay(cfg, state_dir="runs/a_research")  # historical replay on the local caches

Modules: :mod:`.config` (typed, validated schema; named configurations), :mod:`.market` (events, buffers, instrument
rules), :mod:`.signals` (point-in-time strategy rows, strategy state machine), :mod:`.features` (feature sets, batch
and live sources), :mod:`.models` (model sets, vintages, compatibility), :mod:`.recipes` / :mod:`.prepare` (how the
model sets are built), :mod:`.execution` / :mod:`.portfolio` (orders, book fills, cash, reservations, equity),
:mod:`.ledger` (virtual trades), :mod:`.engine`, :mod:`.replay` (history and chronological feed), :mod:`.runtime`
(building an engine from a configuration), :mod:`.service` and :mod:`.adapters` (live public data), :mod:`.storage`
(run-directory lock, checkpoint generations, durable logs), :mod:`.reconcile` (comparison with reference tables),
:mod:`.reports`.  CLI: ``python -m quant_forge.paper_trading
--help``.  Documentation: ``docs/paper_trading.md``.
"""

from .config import (ARTIFACT_ROOT, CONFIG_DIR, DEFAULT_ARTIFACT_DIR, MODES, POLICY_RULES, SCHEMA_VERSION, ConfigError,
                     CostConfig, DataConfig, EngineConfig, ExecutionConfig, ModelSetConfig, PortfolioConfig, RiskConfig,
                     SleeveConfig, StorageConfig, ValuationConfig, derive_fresh_start, historical_reproduction,
                     list_configs, load_config, load_named, utc, validate)
from .engine import REASONS, EngineFailure, EngineHalt, GapError, Journal, PaperTradingEngine
from .execution import BookFill, CostModel, DepthBook, Order, book_walk_bps, fill_buy, fill_sell
from .features import (BatchFeatureSource, BinancePanelBatch, BinancePanelLive, FeatureError, LiveFeatureSource,
                       NoFeatures, OkxElapsedBatch, OkxElapsedLive, binance_event_inputs, binance_panel_features,
                       candidate_columns, event_inputs, feature_set_columns, okx_meta_features, okx_meta_features_at)
from .ledger import VirtualLedger
from .market import Bar, BarBuffer, InstrumentRules, Quote, Tick, bars_from_frame, floor_to_step
from .models import FrozenMetaModel, ModelError, ModelRegistry, file_sha256, fit_frozen_models
from .portfolio import Allocation, Portfolio, Position, allocate_group
from .reconcile import Check, compare, engine_tables, first_divergence
from .replay import historical_events, load_market_history, run_events
from .signals import (PROFILES, BatchSignalSource, LiveSignalSource, MixedSignalSource, ReplaySignalSource, SignalRow,
                      StrategyRunner, precompute_signal_rows, signal_arrays, signal_row)
from .storage import CheckpointError, CheckpointStore, RunLock, RunLocked, checkpoint_dir

__all__ = [
    "EngineConfig", "SleeveConfig", "PortfolioConfig", "CostConfig", "ExecutionConfig", "DataConfig", "ModelSetConfig",
    "ValuationConfig", "RiskConfig", "StorageConfig", "ConfigError", "POLICY_RULES", "MODES", "SCHEMA_VERSION",
    "DEFAULT_ARTIFACT_DIR", "ARTIFACT_ROOT", "CONFIG_DIR", "historical_reproduction", "derive_fresh_start",
    "load_config", "load_named", "list_configs", "validate", "utc",
    "PaperTradingEngine", "Journal", "GapError", "EngineHalt", "EngineFailure", "REASONS",
    "RunLock", "RunLocked", "CheckpointStore", "CheckpointError", "checkpoint_dir",
    "Order", "CostModel", "book_walk_bps", "DepthBook", "BookFill", "fill_buy", "fill_sell",
    "Portfolio", "Position", "Allocation", "allocate_group", "VirtualLedger",
    "okx_meta_features", "okx_meta_features_at", "candidate_columns", "event_inputs", "binance_panel_features",
    "binance_event_inputs", "feature_set_columns", "FeatureError", "OkxElapsedBatch", "OkxElapsedLive",
    "BinancePanelBatch", "BinancePanelLive", "NoFeatures", "BatchFeatureSource", "LiveFeatureSource",
    "Bar", "Quote", "Tick", "BarBuffer", "bars_from_frame", "InstrumentRules", "floor_to_step",
    "FrozenMetaModel", "ModelRegistry", "ModelError", "fit_frozen_models", "file_sha256",
    "historical_events", "load_market_history", "run_events", "Check", "compare", "engine_tables",
    "first_divergence",
    "SignalRow", "signal_row", "signal_arrays", "LiveSignalSource", "ReplaySignalSource", "BatchSignalSource",
    "MixedSignalSource", "precompute_signal_rows", "StrategyRunner", "PROFILES",
]
