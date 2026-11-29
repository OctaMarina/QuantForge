# `quant_forge.paper_trading` — the OKX paper-trading engine

Event-driven engine for the portfolio selected by the Binance → OKX studies: **Donchian breakout continuation 4h**
(signals OKX `X-USDT`) and **RSI cross-above 1d** (signals OKX `X-EUR`, closed UTC daily bars), both executed and marked
on OKX `X-EUR`, seven assets, and three independent portfolios — **U**, **D** (inverse volatility) and **D×P**
(inverse volatility × the frozen Binance meta-model's AFML probability size) — each with one budget shared by both
sleeves. It runs in any Python process (no notebook state); `research/primary_strategie/paper_trading_replay_validation.ipynb`
shows that it reproduces the research implementation decision by decision and euro by euro.

```python
from quant_forge import paper_trading as pt

cfg = pt.historical_reproduction()                       # or pt.paper_fresh_start("2026-12-01", capital_eur=140_000)
models = pt.ModelRegistry.load(pt.DEFAULT_ARTIFACT_DIR / cfg.model_artifact, cfg.model_artifact_sha256)
eng = pt.PaperTradingEngine(cfg, models, pt.LiveSignalSource(cfg), pt.LiveFeatureSource(cfg),
                            journal_path="runs/paper/journal.jsonl")
eng.warm_start(pt.load_market_history(cfg, end=cfg.inception, include_panel=True))
# live loop (adapter):
eng.on_bar(pt.Bar("BTC-EUR", "4H", start, o, h, l, c, vol, vol_quote))   # every confirmed candle of every stream
orders = eng.on_barrier(T)                                               # once every stream closing at T delivered
fills = eng.on_quote(pt.Quote("BTC-EUR", ts, mid, bid=b, ask=a, bids=[...], asks=[...]))  # first book after a decision
eng.save_state("runs/paper")                                             # restart: PaperTradingEngine.load_state(...)
```

CLI:

```bash
python -m quant_forge.paper_trading replay --state-dir runs/historical          # historical reproduction (~3 min cold)
python -m quant_forge.paper_trading replay --state-dir runs/stress --fee-bps 35 # same decisions re-priced
python -m quant_forge.paper_trading init --start 2026-12-01 --capital 140000 --state-dir runs/paper [--update]
python -m quant_forge.paper_trading status --state-dir runs/paper
```

## Modules

| module | content |
|---|---|
| `config` | `EngineConfig` (immutable, canonical JSON, fingerprint), `SleeveConfig`, `CostConfig`, `ExecutionConfig`; named configurations `historical_reproduction()` and `paper_fresh_start(...)` |
| `market` | `Bar`, `Quote`, `BarBuffer` (append-only stream history; duplicate / conflict / gap detection) |
| `signals` | `signal_row` (canonical point-in-time strategy evaluation), `LiveSignalSource`, `ReplaySignalSource` + `precompute_signal_rows`, `StrategyRunner` (the strategy's own `simulate`, anchored) |
| `features` | `okx_meta_features` (batch) / `okx_meta_features_at` (live, truncated histories), `event_inputs`, `BatchFeatureSource`, `LiveFeatureSource` |
| `models` | `FrozenMetaModel` (pipeline + Platt + sizing constants of one walk-forward window), `ModelRegistry` (selection, persistence with sha256 manifest), `fit_frozen_models` |
| `execution`, `portfolio` | `Order`, `CostModel` (hour-matched book table or order-book walk), `Portfolio` (cash, positions, committed budget, daily snapshots), `allocate_group` (pro rata) |
| `engine` | `PaperTradingEngine`, `Journal` (JSON lines), `GapError` |
| `replay` | `load_market_history`, `historical_events` (the chronological feed), `run_events` |
| `reconcile` | `engine_tables` (events / positions / days from the journal), `Check`, `compare`, `first_divergence` |

## Decision cycle

At a barrier `T` the engine, in this order:

1. books the **daily snapshot** of every portfolio for the UTC day that ended at `T` (marks = EUR 1Dutc closes ending at
   `T`) *before* any fill at `T` — a fill at 00:00 belongs to the new day, as in `quant_forge.evaluation.expand_trade_days`;
2. runs every strategy whose execution candle closed at `T`: the signal row of the bar (`signal_row` = the strategy's
   `compute_features` + `generate_signals` on the signal history ending with that bar), aligned to the execution bar as
   in `strategy_testing.cross_venue_run`, then the strategy's own `simulate` from its **anchor** (the last bar at which it
   was flat with nothing pending, or the signal bar of the position it holds — `simulate`'s state there depends on
   nothing earlier). An entry order left pending at the last bar is an entry decision, an exit order pending at the last
   bar an exit decision. A flat strategy without an entry candidate on the new bar is skipped (state cannot change);
3. turns exit decisions into exit orders for every portfolio holding that trade;
4. sizes every entry decided at `T` whose sleeve's trading start has passed (earlier ones are *shadow*: the strategy's own
   position, never bought): decision-time features of the signal instrument, the model vintage valid at `T`, its
   probability and sizing constants, the requested units of each policy (`sizing.rule_sizes` divided by the training
   mean of the rule, capped at 10), then each portfolio allocates its free budget **pro rata across all entries decided
   at `T`** — a daily RSI entry and 4h Donchian entries at 00:00 UTC are one group. A position's units are free again
   once its exit is decided (the exit fills at the same instant as the entries).

`on_quote` fills pending orders of the quote's instrument (exits first): entries are notional orders
(`units × unit_notional`), exits sell the whole quantity; fee and book cost are charged on the traded value at the
reference price (research convention). In the historical replay a quote is the open of the execution candle starting at
the decision (`candle_open:4H`, `candle_open:1Dutc`: each sleeve fills at its own series' open, as in the research — the
two opens differ at 00:00 on thin EUR books). Live, the first quote of the instrument fills every sleeve.

## Point in time

* Signals: in live mode `signal_row` runs on the engine's buffer at each bar close. For a replay,
  `precompute_signal_rows` applies the same function to every truncated history in parallel (disk cache), and the engine
  checks each row was computed from exactly as many bars as its buffer holds.
* Features: `LiveFeatureSource` recomputes the elapsed-time families on histories cut at the decision; `BatchFeatureSource`
  (replay speed) never serves a row later than the engine clock. The validation notebook shows both give identical rows
  at every replayed decision.
* Model: `ModelRegistry.select(model, T, "walk_forward")` returns the vintage whose `[valid_from, valid_until)` holds
  `T` (trained on Binance trades exited before `valid_from`); `"latest"` (fresh start) the newest vintage, flagged once
  `refit_due` (valid_from + 3 months) has passed.

## Configurations and assumptions

`historical_reproduction` (file `paper_trading/okx_eur/historical_reproduction.json`, written by
`research/primary_strategie/build_paper_trading_artifacts.py`): inception 2024-03-20, per-asset trading starts = the
transfer study's matched windows, EUR 140,000 = 14 units of 10,000 per portfolio, OKX fee 10 bps + hour-matched EUR book
cost, candle-open fills, walk-forward models, data end 2026-11-19.

`paper_fresh_start(start, capital_eur, fee_bps, book_cost="order_book", fill_source="first_quote", max_fill_delay="15min",
min_order_eur=10, model_policy="latest", gap_policy="raise")`: all portfolios flat at `start`; unit = capital / 14.

| assumption | historical | fresh start (default) |
|---|---|---|
| fill | next candle open of the sleeve's series | first quote at/after the decision; entries cancelled after 15 min |
| book cost | hour-matched median 10k cost (table) | walk of the first book for the order's notional (table fallback) |
| fee | 10 bps (35 = stress) | configurable (10 with X-Perps, 35 without) |
| minimum entry | 1e-9 units (numerical dust) | EUR 10 |
| missing candle | journalled (research semantics: segment break) | `GapError` (adapter backfills) |
| model | vintage of the decision's window | newest vintage, refit flag |

## Persistence and restart

`save_state(dir)` writes `state.json` (config and fingerprint, model sha256, clock, portfolios, positions, orders, strategy
anchors and emitted decisions), parquet buffers of every stream and strategy, and the journal (`journal.jsonl`, appended
continuously when a path is given). `load_state(dir, config, models, signal_source, feature_source)` refuses a different
configuration or model file. Re-delivered candles and barriers at or before the clock are ignored (journalled), so a
restarted process can replay from its last saved clock.

## Journal

One JSON record per step: `warm_start`, `engine_start`, `decision_entry` (model vintage, p, p_be, volatility, requested
units per policy, model inputs and their hash), `shadow_entry`, `decision_exit` (reason), `allocation` (per portfolio:
committed, free budget, group total, scale, requested / allocated / reason for zero per entry), `order`, `fill` (price,
source, delay, fee and book cost in bps and EUR, quantity, trade PnL, cash after), `snapshot` (equity, cash, positions,
committed units, drawdown), `strategy_entry_fill` / `strategy_exit_fill` (the strategy's own view of its fills, a
consistency check), and warnings (`gap`, `conflicting_bar_ignored`, `duplicate_*_ignored`, `order_cancelled`).
`reconcile.engine_tables(journal.records)` turns it into event, position and daily tables.
