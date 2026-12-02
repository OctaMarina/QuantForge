# QuantForge

Systematic-trading research library (import name `quant_forge`): primary strategies, point-in-time features,
purged validation, meta-labeling, bet sizing and economic evaluation for crypto markets.

```bash
pip install -e ".[dev]"          # library + pytest + scikit-learn, scipy, statsmodels, joblib (all tests)
pip install -e ".[research]"     # + pyarrow, matplotlib, catboost, numba, notebook tooling
pytest                           # tests/ (synthetic data)
```

| Package | Purpose | Guide |
|---|---|---|
| `quant_forge.data` | time bars from Binance klines and OKX candles (`load_okx_bars`), volume / dollar bars from the aggTrades archive (`load_bars`, `BarConfig`), sampling diagnostics; research universes | [docs/data.md](docs/data.md) |
| `quant_forge.features` | bar features (V, T, F, CAL, M, R, X) in bar counts or elapsed time (asynchronous panels), fractional differentiation, trade-level features | [docs/features.md](docs/features.md) |
| `quant_forge.strategies` | ten primary strategies: four reference strategies and six verified TradingView ports (specs, signals, execution, results) | [docs/strategies.md](docs/strategies.md) |
| `quant_forge.strategy_testing` | test one / several / all strategies on one dataset or a universe under source-native, directional and spot views: summaries, ledgers, calendar and stability analysis, plots, recommendations | [docs/strategy_testing.md](docs/strategy_testing.md) |
| `quant_forge.validation` | `PurgedKFold`, `CalendarPurgedKFold` (panels), walk-forward windows | [docs/validation.md](docs/validation.md) |
| `quant_forge.feature_selection` | clustering, placebos, clustered MDA / MDI, selection | [docs/feature_selection.md](docs/feature_selection.md) |
| `quant_forge.models` | LR / RF / HGB specs, purged tuning by log loss, Platt calibration | [docs/models.md](docs/models.md) |
| `quant_forge.sizing` | AFML bet sizing, rule set, training constants, capital budget | [docs/sizing.md](docs/sizing.md) |
| `quant_forge.evaluation` | Δ log loss / AUC / IC / calibration; Sharpe, bootstrap, permutation, exposure; daily mark-to-market portfolios | [docs/evaluation.md](docs/evaluation.md) |
| `quant_forge.metalabeling` | trade panels, walk-forward meta-labeling worker (parallel, cached), reports | [docs/metalabeling.md](docs/metalabeling.md) |
| `quant_forge.paper_trading` | configurable paper-trading system: strategy sleeves, alternative portfolios (U, D, D×P), research reproduction and cash-constrained paper mode through one engine, replay, live public-data service with journal and crash recovery, reports; CLI `python -m quant_forge.paper_trading` | [docs/paper_trading.md](docs/paper_trading.md) |
| `quant_forge.utils` | `DiskCache`, hashing helpers | [docs/README.md](docs/README.md#quant_forgeutils) |

Start with [docs/README.md](docs/README.md) (conventions and an end-to-end example).

```python
import quant_forge.strategies as qs
from quant_forge import data as qd, features as qf

bars = qd.load_binance_bars(["BTC", "ETH"], end="2026-11-19", interval="4h")
feats = qf.bar_features(bars, bars_per_day=6)
result = qs.run_strategy(bars["BTC"].join(feats["BTC"][["v_rvol_30d"]]), qs.Strategies.RSI_CROSS_ABOVE,
                         fee_bps=5, context_columns=["v_rvol_30d"])
result.closed_trades_frame()      # closed trades + decision-time features + returns + labels
```

Research notebooks using the library: `research/meta-labeling` (strategies
vs the reference notebook), `research/cross-validation/test_purged_kfold_quantforge.ipynb` (purged K-fold audit),
`research/meta-labeling` (full meta-labeling and bet-sizing study),
`research/bar_types/bar_type_frequency_meta_labeling.ipynb` (bar type and sampling frequency vs the primary strategies and
the value of meta-labeling; event bars built by `research/bar_types/scripts/build_event_bars.py`),
`research/primary_strategie/primary_strategy_evaluation.ipynb` (all ten primary strategies across 40 assets, four time-bar
timeframes and event bars; recommendations for paper trading),
`research/primary_strategie/binance_okx_strategy_transfer.ipynb` (Binance → OKX transfer of all ten primary strategies:
moving execution, then signals, to OKX spot from the EEA; selected universe, conventions and per-strategy decisions in
`okx_transfer_selection.json`),
`research/primary_strategie/paper_trading_replay_validation.ipynb` (the first paper-trading engine, family A only,
replayed against the research implementation; kept with its outputs as the record of that version),
`research/primary_strategie/paper_trading_system_validation.ipynb` (the configurable paper-trading system: families A
and B and the research reference reconciled with frozen references, paper vs research policies, readiness matrix).

Paper trading (no orders are sent anywhere; public market data only):

```bash
python -m quant_forge.paper_trading list-configs
python -m quant_forge.paper_trading validate-config --config a_paper
python -m quant_forge.paper_trading replay --config a_research --state-dir runs/a_research --check-reference
python -m quant_forge.paper_trading init --config a_paper --start 2026-12-01T00:00 --state-dir runs/a_paper
python -m quant_forge.paper_trading run --state-dir runs/a_paper      # stop: Ctrl-C or `stop --state-dir runs/a_paper`
python -m quant_forge.paper_trading status --state-dir runs/a_paper
python -m quant_forge.paper_trading report --state-dir runs/a_paper
```
