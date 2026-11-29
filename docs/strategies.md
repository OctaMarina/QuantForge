# `quant_forge.strategies` — primary strategies

Ten primary (rule-based) strategies with an inspectable specification, signal generation, execution accounting and
results that keep decision-time features apart from outcomes: the four reference-notebook strategies
(`qs.REFERENCE_STRATEGIES`) and six TradingView ports (`qs.PINE_STRATEGIES`, "Pine rules with QuantForge execution",
see [below](#tradingview-ports-pine-rules-with-quantforge-execution)).

```python
import quant_forge.strategies as qs

list(qs.Strategies)    # RSI_CROSS_ABOVE, DONCHIAN_BREAKOUT_CONTINUATION (alias STRATEGY_432_BTC),
                       # TIS_BTC_MOMENTUM_CONFLUENCE, SUPERTREND_REGIME_CONFLUENCE,
                       # CONNORS_3DAY_HIGH_LOW, NR7_INSIDE_DAY_LONG, VWAP_MEAN_REVERSION_2CANDLE,
                       # LIQUIDITY_SWEEP_VWAP_REVERSAL, OBV_OSCILLATOR, CANDLE_BREAKOUT
print(qs.Strategies.DONCHIAN_BREAKOUT_CONTINUATION.spec.describe())   # inputs, indicators, rules, warm-up, ...

S = qs.Strategies      # members are str subclasses: plain strings such as "rsi_cross_above" still work
result = qs.run_strategy(bars, S.STRATEGY_432_BTC, fee_bps=5, context_columns=["aggr_imbalance_notional"])
trades = result.closed_trades_frame()       # closed trades + decision-time features + returns + labels
result.model_input_columns                  # known at decision time -> eligible ML inputs
result.post_decision_columns                # execution/outcome columns, never model inputs

candidates = S.RSI_CROSS_ABOVE.run(bars, evaluate=False)   # events + features, no outcomes
```

## Input

`bars` is a DataFrame of OHLC bars with microsecond timestamps (`bar_start_us`, `bar_end_us`; optional
`first_trade_ts_us`, `bar_available_us`, `decision_time_us`, `complete`, `bar_seq`, `segment_id`; SuperTrend also needs a
volume column). It is never modified. `quant_forge.data.klines_to_bars` produces exactly this format.

* A bar is *valid* when OHLC is finite and consistent and `complete` (if present) is truthy.
* Two bars are *adjacent* when both are valid, `bar_seq` increases by one and `segment_id` is unchanged; a maximal run of
  adjacent bars is a *segment*. Indicators restart in every segment; positions and pending orders do not survive a break.
* The decision time of a signal is `max(bar_end_us, bar_available_us, decision_time_us)` of the signal bar.

## Layout and pipeline

`quant_forge/strategies/implementations/` holds the strategies (one module each: config, spec, features, signals,
position handling); the framework (pipeline, results, indicators, execution accounting, enum, registry) is in
`quant_forge/strategies/`.

Pipeline of every strategy (`strategies/base.py`): `prepare_bars -> compute_features -> generate_signals -> simulate ->
assemble`. A `StrategyResult` holds:

| attribute | content |
|---|---|
| `events` | candidate events (rule signals) with stable `event_id`, source-bar references and a `status` (executed, skipped_position_open, skipped_cooldown, order_discarded_data_break, order_unfilled_end_of_data, ...) |
| `features` | decision-time features of the events (+ requested `context_columns`, copied from the signal bar) |
| `trades` | executed entries with decision / entry / exit times kept apart; `closed`, `censored_data_break` or `open_at_end` — only closed trades carry a label |
| `diagnostics`, `metadata` | counters (data breaks, censoring, discarded orders, equity-path completeness) and the configuration/assumptions of the run |

Configuration: every strategy has a frozen config dataclass (`qs.Strategies.X.config_class`); keyword overrides are
validated (`run_strategy(bars, S.RSI_CROSS_ABOVE, rsi_length=10, fee_bps=5)`). Costs: `fee_bps` per fill and
`slippage_ticks × tick_size` adverse slippage (`CostModel`). Execution: `next_open` (default) or `signal_close`.

## Using strategy output as a meta-labeling dataset

`closed_trades_frame()` tags every column with a role (`attrs["column_roles"]`): `feature` (decision time, model input),
`reference`, `execution`, `outcome`. Bar-level features computed elsewhere (e.g. `quant_forge.features`) are attached with
`context_columns` – they are copied from the signal bar, so nothing after the decision enters. For many assets and
strategies at once use `quant_forge.metalabeling.build_trade_panel`.

## Behaviour relative to the reference notebook

The strategies reproduce `../research/meta-labeling` (`strategy_events`): feature arrays,
signals, fills, exit reasons, returns and labels are compared with a frozen copy of it in `tests/strategies`.
Intentional differences:

* **HTF confirmation correction (TIS strategy).** The reference binary-searched confirmation times that are not
  monotone when bars become available out of order, which made its result depend on the array length and the numpy
  version. The library takes a running maximum first. It changes nothing when confirmations are monotone (e.g.
  `bar_available_us == bar_end_us`, as in the BTCUSDT dataset). Validated in `tests/strategies/test_htf_correction.py`.
* Naming only: `signal_time -> decision_time`, `entry_side -> side`, Donchian `ema200 -> ema_trend` and
  `dc_adx_min/dc_equity_pct/ema200_length -> adx_min/equity_pct/ema_length`, SuperTrend `st_risk_pct -> risk_pct`.
* `net return` is computed as `pnl / entry notional` for every strategy (the reference used `gross - fees/notional` for
  RSI/TIS): equal up to 1e-16.
* Results contain what the strategy produced, not the input columns; bar columns used as model inputs are requested with
  `context_columns`. Non-closed trades and non-executed events are reported instead of being dropped.
* Preserved quirks (documented in each spec): SuperTrend uses a zero-filled-warm-up ADX that differs from the Donchian
  ADX, EMAs are not masked during warm-up, HTF candles of volume bars are approximate.

* SuperTrend has one added parameter, `spot_long_flat` (default `False` = reference behaviour): a short signal closes an
  open long and opens nothing. It exists for the spot execution view of `quant_forge.strategy_testing`.

## TradingView ports: Pine rules with QuantForge execution

| enum member | script (author, Pine version) | sides | orders |
|---|---|---|---|
| `CONNORS_3DAY_HIGH_LOW` | Larry Connors 3 Day High/Low (EdgeTools, v5) | long | next open; exit close > SMA5 |
| `NR7_INSIDE_DAY_LONG` | NR7ID: Narrow Range + Inside Day (ChartArt, v2) | long | next open; exit on the next bullish close |
| `VWAP_MEAN_REVERSION_2CANDLE` | VWAP Mean Reversion, 2 Candle Rejection (Spencer1976, v6) | long/short, reversals | next open; bracket at VWAP / 4-ATR stop, updated by same-side signals |
| `LIQUIDITY_SWEEP_VWAP_REVERSAL` | Liquidity Sweep + VWAP Reversal (ReneHerkert, v6) | long/short | on close; ATR exits recomputed every bar from the average price |
| `OBV_OSCILLATOR` | On Balance Volume Oscillator (QuantNomad, v4) | long/short, always in market | next open; opposite crossover reverses |
| `CANDLE_BREAKOUT` | Candle Breakout (hashem-trader, v5) | long/short | next open; bracket from the 13:00 UTC range and the signal close |

* **Provenance.** `quant_forge.strategies.pine_sources.verify_pine_sources()` downloads each script's TradingView payload
  and checks `sha256(payload["source"].encode("utf-8"))` against the recorded digest (payloads cached byte-for-byte
  in `~/.cache/quantforge/pine_sources`; the Pine code is not stored in the repository).
* **Defaults = the source.** Every config default is the Pine input default or the `strategy()` declaration / language
  default of the script's version (v6 *Declaration statements* manual: fixed 1 unit, 1,000,000 capital, margin 100;
  v5: margin 0; v4 reference: 100,000 capital, margin 100; v2: capital and margin undocumented).
* **Broker-emulator rules reproduced** (`strategies/_pine.py`): next-open or on-close fills, reversals, pyramiding 1,
  brackets active from the fill, modified by a new `strategy.exit` with the same id, waiting for the entry fill;
  intrabar path open → nearer extreme → other extreme → close; gaps through a level fill at the open; on-close price
  orders fill only if the close satisfies them.
* **Not reproduced:** margin calls and rejection of unaffordable entries. Trades carry `affordability` (`ok`,
  `unaffordable`, `commission_boundary`, `unknown`) and `margin_sensitive` flags instead; the outcome TradingView would
  have produced there is unknown (e.g. the sweep's declared 10,000 capital cannot buy 1 BTC above ≈ 10,000).
* **Time semantics.** Exchange time zone of BINANCE symbols is `Etc/UTC`; VWAP resets on the first bar of each UTC
  day (`ta.vwap` default anchor) and is NaN before the first reset; `time(tf, session)` membership uses the bar OPEN
  time; `request.security(..., "D", high[1], lookahead_off)` returns the high of two days back on intraday bars except
  the day's last bar (`previous_day_levels`); the VWAP MR session uses `America/New_York` hours (DST-aware).
* **EMA initialisation.** `pine_ema(seed="sma" | "first")`: the v4 reference documents an SMA seed (OBV); v6 is ambiguous
  (VWAP MR / sweep expose `ema_seed`, default `"first"` from the v6 reference example).
* **Spot adaptation.** Strategies with shorts have `direction="long_flat"`: a short signal closes a long (or consumes
  the setup) and never opens a short.
* Tests: `tests/strategies/test_pine_ports.py` (deterministic fixtures for every case where a plausible port would
  trade differently; no TradingView trade export was available for an independent comparison).
