# Paper-trading artifacts

Deployable inputs of `quant_forge.paper_trading` (guide: `docs/paper_trading.md`). Run directories (`runs/`) are not
kept in git.

| path | content | written by |
|---|---|---|
| `configs/*.json` | the named experiment configurations (`a_*`, `b_*`, `r_*`), schema version 2 | `configs/build_configs.py` (documents the source of every number) |
| `configs/inputs/instruments_okx_eur.json` | lot / minimum size / tick / maximum market amount of the seven OKX EUR instruments, with the retrieval time | `build_configs.py --refresh-instruments` (public endpoint) |
| `okx_eur/historical_reproduction.json` | the frozen version-1 configuration of family A (never rewritten; upgraded in memory) | `research/primary_strategie/build_paper_trading_artifacts.py` (first engine version) |
| `okx_eur/models/okx_frozen_models.joblib` (+ manifest) | model set `lr_frequency_v1/okx_transfer`: the transfer study's Donchian and RSI models, 24 quarterly vintages | same; the manifest gained schema-2 metadata, the bytes are unchanged |
| `okx_eur/reference/*.parquet`, `reference.json` | full-precision research reference of family A (events, positions, days; 10 and 35 bps) | `research/primary_strategie/build_paper_trading_reference.py` (the study's own code, not the engine) |
| `models/meta_selection_v1_directional.joblib` (+ manifest) | META of the economic-value study, original long / short SuperTrend; reproduces the study's walk-forward cache | `python -m quant_forge.paper_trading prepare-models --variant directional` |
| `models/meta_selection_v1_spot_long_flat.joblib` (+ manifest) | the same recipe refitted on the regenerated long/flat panel (family B) | `python -m quant_forge.paper_trading prepare-models --variant spot_long_flat` |
| `reference/r_research/*.parquet`, `reference.json` | full-precision reference of the shared-capital study (per trade and per day, D and D×P, SEEN and NEW) | `research/meta-labeling/solid/build_portfolio_reference.py` (executes the notebook's own cells) |

After rebuilding a model set, re-pin its sha256 with `python paper_trading/configs/build_configs.py` — the
configurations change fingerprint, i.e. they are new experiments.
