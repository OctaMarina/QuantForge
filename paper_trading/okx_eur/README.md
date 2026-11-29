# OKX EUR paper-trading artifacts

Deployable inputs of `quant_forge.paper_trading` (see `docs/paper_trading.md`):

* `historical_reproduction.json` — the named configuration `pt.historical_reproduction()`: Donchian 4h (signals OKX
  X-USDT) + RSI 1d (signals OKX X-EUR), execution and marks on OKX X-EUR, 7 assets, U / D / D×P portfolios with one
  budget of 14 × EUR 10,000 each, OKX fee 10 bps + hour-matched EUR book cost, next-candle-open fills, per-asset trading
  starts, walk-forward model policy. `pt.paper_fresh_start(...)` derives the live configuration from it.
* `models/okx_frozen_models.joblib` (+ `.manifest.json`) — the Donchian and RSI Binance meta-models of every quarterly
  walk-forward window (2024-01-01 … 2026-10-01): fitted pipeline, Platt calibrator, usable columns and sizing constants.
  The sha256 is pinned in the configuration; `ModelRegistry.load` refuses a different file.

Both are written by `research/primary_strategie/build_paper_trading_artifacts.py` from the meta-label transfer study's
pipeline and re-derived and verified in `research/primary_strategie/paper_trading_replay_validation.ipynb`.
