# `quant_forge.strategy_testing` — testing primary strategies

Run one strategy, a list, or the whole registry on one dataset or on a research universe, under three execution views,
and get summaries, trade ledgers, mark-to-market equity, calendar and stability tables, plots and recommendations.

## One dataset

```python
import quant_forge.strategies as qs
import quant_forge.strategy_testing as qt
from quant_forge import data as qd

bars = qd.load_bars(["BTC"], qd.BarConfig("time", 6), end="2026-11-19")["BTC"]
res = qt.test_strategies(bars, "all", asset="BTC", bar="time_4h")      # or one member, or a list
res.summary("spot")                    # one row per strategy (incompatible / zero-trade rows kept, with status)
res.trades(qs.Strategies.OBV_OSCILLATOR, "directional")                 # standardized trade ledger
res.plot(qs.Strategies.OBV_OSCILLATOR, view="directional")              # price + fills, equity vs B&H, drawdown
res.plot_overview("spot"); qt.plot_small_multiples(res, view="spot")
res.calendar(qs.Strategies.RSI_CROSS_ABOVE, "spot", "M"); res.reconcile()
```

`windows=qt.Windows(data_end, dev_end, preroll_days=90)` sets the evaluation periods (strategies always run on the full
history; trades are counted from the end of the pre-roll; `dev_end` splits development and final windows).

## Views

| view | sizing / costs | use |
|---|---|---|
| `native` | the strategy's own capital, order size, fees (TradingView ports: *Pine rules with QuantForge execution*) | does the port behave like the source? `capital_feasible` flags entries TradingView would refuse and margin-sensitive shorts |
| `directional` | fixed notional per trade (default 10,000), long and short as generated, fee + slippage per fill | signal quality; long and short ledgers separately (`side=1/-1`); shorts are spot-price diagnostics, financing unmodelled |
| `spot` | long/flat adaptation (`StrategyInfo.spot_overrides`), one account fully invested after fees, minimum order, compounding | spot paper-trading decisions |

Costs: `qt.BASE_COSTS` (10 bps fee + 2 bps slippage per fill) and `qt.HIGH_COSTS` (20 + 10). Standardized views re-cost
the raw fills of a run made with `fee_bps=0, slippage_ticks=0`, so trade timing is exactly the strategy's.

## Metric definitions

Closed-trade statistics exclude positions open at the end (which are marked to market in equity); zero closed trades
give NaN win rates / expectancy / profit factor; returns are measured on calendar days (elapsed-time annualisation, also
for volume / dollar bars); directional drawdown is relative to the fixed capital; calendar tables attribute positions
crossing a boundary by mark-to-market. See `quant_forge/strategy_testing/metrics.py`.

## Cross-venue execution (`venue.py`)

```python
raw = qs.run_strategy(binance_bars, S.DONCHIAN_BREAKOUT_CONTINUATION, fee_bps=0, slippage_ticks=0)
fills = qt.rebase_trades(raw.trades, okx_bars)           # Binance decides, OKX fills and marks
led = qt.build_ledger(fills, okx_bars, "directional", window=w, costs=qt.BASE_COSTS)
m = qt.match_signals(t_binance, t_okx, bar=pd.Timedelta("4h"), tolerance=3, labels=("Binance", "OKX"))
qt.signal_match_summary(m, labels=("Binance", "OKX"))   # same bar / delayed (who first) / exclusive / without data
```

For strategies with resting orders, use the generic hybrid run:

```python
run = qt.cross_venue_run(S.SUPERTREND_REGIME_CONFLUENCE, binance_bars, okx_bars, fee_bps=0, slippage_ticks=0,
                         spot_long_flat=True)
run.trades            # trades on the OKX bars (StrategyResult.trades layout) -> qt.build_ledger(run.trades, okx_bars, ...)
run.signal_events     # rule-level candidates decided on the Binance bars
```

`cross_venue_run` computes features and signals on the signal bars and aligns them onto the execution bars by UTC
bar start. It translates every price level the strategy's `simulate` reads (`qt.PRICE_FEATURES`: stops, targets,
bands) by the ratio of the two closes on the decision bar. The strategy's own simulator then runs on the execution
bars: fills, stop/target triggers with the simulator's intrabar convention, position state and marks all come from
the execution venue. A unit test checks, for all ten registered strategies, that identical bars reproduce
`run_strategy` and that a venue quoting the same path ×0.9 yields the same trades at 0.9× the prices.

`rebase_trades` keeps every decision (entry, signal-driven exit, max-hold count) on the signal venue and fills each
order at the open of the first valid execution bar starting at or after the decision time. A missing execution bar
delays the fill; trades decided before the execution venue's first bar are dropped (`attrs["rebase_report"]`).
`fill_prices` replaces the open by a later price (fill-delay sensitivity). Neither reference strategy has a resting
protective order; one would have to live on the execution venue. Used by
`research/primary_strategie/binance_okx_strategy_transfer.ipynb`.

## Universe

```python
U = qt.run_universe(qd.ALL_ASSETS, [qd.BarConfig("time", n) for n in (48, 24, 6, 1)], "all",
                    end=end, windows=W, n_jobs=8, cache_dir="~/.cache/quantforge/primary_strategy_eval")
qt.cross_asset_table(U, "spot", period="dev")          # coverage, trades, dispersion, sleeve portfolio + bootstrap
qt.plot_heatmap(qt.heatmap_frame(tab, "port_sharpe"), annot=qt.heatmap_frame(tab, "trades"))
qt.common_vs_full(U, "directional"); qt.yearly_sleeve_returns(U, "spot", "time_4h")
qt.overlap_and_correlation(U, cand, base, bar); qt.incremental_contribution(U, cand, base, bar)
qt.seed_sensitivity(U)                                 # EMA-seed variants of the Pine v6 ports
rec, cells = qt.recommend(U, qt.RecommendationCriteria())
```

Runs are processed one bar configuration at a time, in parallel over assets, cached per (bar configuration, asset)
under a key of every input that matters. A cell is (strategy, bar configuration, view); its *sleeve portfolio* is the
equal-weight average of the live assets' daily returns. Independent runs and sleeves never share capital across
strategies. Compatibility (`qt.compatibility`): structural incompatibility (e.g. no bar at 13:00 UTC), semantics not
preserved on event bars, insufficient history; every status is kept in tables and rankings.
