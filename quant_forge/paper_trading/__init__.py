"""Paper-trading engine for the OKX Donchian + RSI portfolio (U, D, D x P), callable from any long-running process.

    from quant_forge import paper_trading as pt

    cfg = pt.historical_reproduction()                     # or pt.paper_fresh_start("2026-12-01", capital_eur=...)
    models = pt.ModelRegistry.load(pt.DEFAULT_ARTIFACT_DIR / cfg.model_artifact, cfg.model_artifact_sha256)
    eng = pt.PaperTradingEngine(cfg, models, pt.LiveSignalSource(cfg), pt.LiveFeatureSource(cfg),
                                journal_path="state/journal.jsonl")
    eng.warm_start(pt.load_market_history(cfg, end=cfg.inception, include_panel=True))
    eng.on_bar(bar); eng.on_barrier(T); eng.on_quote(quote); eng.save_state("state")

Modules: :mod:`.config` (named configurations), :mod:`.market` (events, buffers), :mod:`.signals` (point-in-time
strategy rows, strategy state machine), :mod:`.features` (decision-time model inputs), :mod:`.models` (frozen
vintages), :mod:`.execution` / :mod:`.portfolio` (orders, costs, cash, equity), :mod:`.engine`, :mod:`.replay`
(history and chronological feed), :mod:`.reconcile` (comparison with research outputs).  CLI:
``python -m quant_forge.paper_trading --help``.  Documentation: ``docs/paper_trading.md``.
"""

from .config import (DEFAULT_ARTIFACT_DIR, POLICY_RULES, CostConfig, EngineConfig, ExecutionConfig, SleeveConfig,
                     historical_reproduction, load_config, paper_fresh_start, utc)
from .engine import GapError, Journal, PaperTradingEngine
from .execution import CostModel, Order, book_walk_bps
from .features import (BatchFeatureSource, LiveFeatureSource, candidate_columns, event_inputs, okx_meta_features,
                       okx_meta_features_at)
from .market import Bar, BarBuffer, Quote, bars_from_frame
from .models import FrozenMetaModel, ModelRegistry, file_sha256, fit_frozen_models
from .portfolio import Portfolio, Position, allocate_group
from .reconcile import Check, compare, engine_tables, first_divergence
from .replay import historical_events, load_market_history, run_events
from .signals import (LiveSignalSource, ReplaySignalSource, SignalRow, StrategyRunner, precompute_signal_rows,
                      signal_arrays, signal_row)

__all__ = [
    "EngineConfig", "SleeveConfig", "CostConfig", "ExecutionConfig", "POLICY_RULES", "DEFAULT_ARTIFACT_DIR",
    "historical_reproduction", "paper_fresh_start", "load_config", "utc",
    "PaperTradingEngine", "Journal", "GapError",
    "Order", "CostModel", "book_walk_bps", "Portfolio", "Position", "allocate_group",
    "okx_meta_features", "okx_meta_features_at", "candidate_columns", "event_inputs", "BatchFeatureSource",
    "LiveFeatureSource",
    "Bar", "Quote", "BarBuffer", "bars_from_frame",
    "FrozenMetaModel", "ModelRegistry", "fit_frozen_models", "file_sha256",
    "historical_events", "load_market_history", "run_events", "Check", "compare", "engine_tables",
    "first_divergence",
    "SignalRow", "signal_row", "signal_arrays", "LiveSignalSource", "ReplaySignalSource", "precompute_signal_rows",
    "StrategyRunner",
]
