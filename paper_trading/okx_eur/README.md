# OKX EUR artifacts of family A

* `historical_reproduction.json` — the frozen version-1 configuration of the first engine (Donchian 4h on OKX X-USDT
  signals + RSI 1d on OKX X-EUR signals, execution and marks on OKX X-EUR, 7 assets, U / D / D×P with one budget of
  14 × EUR 10,000 each, fee 10 bps + hour-matched EUR book cost, next-candle-open fills, per-asset trading starts,
  walk-forward model policy). It is never rewritten: `pt.historical_reproduction()` upgrades it in memory to the
  current schema, and `paper_trading/configs/a_*.json` are derived from it.
* `models/okx_frozen_models.joblib` (+ `.manifest.json`) — the Donchian and RSI Binance meta-models of every quarterly
  walk-forward window (2024-01-01 … 2026-10-01): fitted pipeline, Platt calibrator, usable columns and sizing
  constants. The sha256 is pinned in the configurations; `ModelRegistry.load` refuses a different file.
* `reference/` — events, positions and daily series of the research replay at float64 for the 10 bps and the 35 bps
  scenario, written by `research/primary_strategie/build_paper_trading_reference.py` from the meta-label transfer
  study's own code. `python -m quant_forge.paper_trading replay --config a_research --state-dir runs/a_research
  --check-reference` reconciles the engine with it.
