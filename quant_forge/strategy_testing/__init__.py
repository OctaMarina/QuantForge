"""Primary-strategy testing: run one, several or all registered strategies on one dataset or on a research universe
under three execution views, with summaries, ledgers, calendar / stability analysis, plots and recommendations.

    import quant_forge.strategies as qs
    import quant_forge.strategy_testing as qt
    from quant_forge import data as qd

    bars = qd.load_bars(["BTC"], qd.BarConfig("time", 6), end="2026-11-19")["BTC"]
    res = qt.test_strategies(bars, "all", asset="BTC", bar="time_4h")
    res.summary("spot")                                   # one row per strategy (incompatible runs kept)
    res.plot(qs.Strategies.OBV_OSCILLATOR, view="directional")

Views (see :mod:`.ledger`): ``native`` (the strategy's own rules, sizing and fees; for TradingView ports "Pine rules
with QuantForge execution"), ``directional`` (fixed notional, long and short, shorts = hypothetical spot-price
diagnostics with financing unmodelled) and ``spot`` (long/flat adaptation, one account, affordability checks).
"""

from .catalog import (ALTERED, CATALOG, COMPATIBLE, INCOMPATIBLE, INSUFFICIENT, StrategyInfo, compatibility,
                      label_of, resolve_strategies, strategy_info, timeframe_role)
from .ledger import (BASE_COSTS, HIGH_COSTS, VIEW_LABELS, VIEWS, CostAssumptions, Ledger, Sizing, build_ledger,
                     buy_and_hold)
from .metrics import (calendar_table, drawdown_series, drawdown_stats, reconcile, rolling_performance, sharpe,
                      summarize, trade_distribution)
from .runner import (DatasetTest, StrategyRun, UniverseTest, Windows, assemble_universe, compact_dataset,
                     run_strategy_views, run_universe, test_strategies)
from .analysis import (RecommendationCriteria, asset_matrix, calendar_sleeve, common_vs_full, cross_asset_table,
                       evaluate_cells, heatmap_frame, holm, incremental_contribution, overlap_and_correlation,
                       recommend, rolling_sleeve_sharpe, runs_table, seed_sensitivity, sleeve_returns,
                       yearly_sleeve_returns)
from .plots import plot_heatmap, plot_lines, plot_overview, plot_small_multiples, plot_strategy
from .venue import PRICE_FEATURES, CrossVenueRun, cross_venue_run, match_signals, rebase_trades, signal_match_summary

__all__ = [
    "test_strategies", "run_universe", "assemble_universe", "run_strategy_views", "compact_dataset", "DatasetTest", "UniverseTest",
    "StrategyRun", "Windows", "CostAssumptions", "Sizing", "BASE_COSTS", "HIGH_COSTS", "VIEWS", "VIEW_LABELS",
    "Ledger", "build_ledger", "buy_and_hold", "summarize", "calendar_table", "rolling_performance",
    "trade_distribution", "reconcile", "sharpe", "drawdown_stats", "drawdown_series",
    "CATALOG", "StrategyInfo", "strategy_info", "resolve_strategies", "label_of", "compatibility", "timeframe_role",
    "COMPATIBLE", "INCOMPATIBLE", "ALTERED", "INSUFFICIENT",
    "RecommendationCriteria", "recommend", "evaluate_cells", "cross_asset_table", "runs_table", "heatmap_frame",
    "asset_matrix", "yearly_sleeve_returns", "calendar_sleeve", "rolling_sleeve_sharpe", "common_vs_full",
    "overlap_and_correlation", "incremental_contribution", "seed_sensitivity", "sleeve_returns", "holm",
    "plot_strategy", "plot_overview", "plot_small_multiples", "plot_heatmap", "plot_lines",
    "rebase_trades", "match_signals", "signal_match_summary", "cross_venue_run", "CrossVenueRun", "PRICE_FEATURES",
]
