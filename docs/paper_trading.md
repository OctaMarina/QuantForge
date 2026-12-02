# `quant_forge.paper_trading` — the paper-trading system

A configurable, single-process paper-trading system for the experiments selected by the QuantForge research: strategy
sleeves from `quant_forge.strategies`, decision-time features and meta-models from the library's own pipelines, and
several **independent** paper portfolios per experiment. One engine serves a historical replay and a live process;
what differs between reproducing a study and trading on paper is a set of explicit policies in the configuration.

**Nothing in this package sends an order to an exchange.** Market data comes from public endpoints; portfolios are
virtual. An OKX *demo* client exists, is isolated, and is never constructed by the engine, the service, the tests or
any setup command (see [Adapters](#adapters)).

Contents: [experiments](#experiments) · [commands](#commands) · [operator guide](#operator-guide) ·
[two modes](#two-modes) · [decision cycle](#decision-cycle) · [time](#time-and-point-in-time-rules) ·
[accounting and execution](#accounting-and-execution) · [models](#models) · [configuration](#configuration) ·
[persistence and recovery](#persistence-and-recovery) · [verification](#verification) ·
[traceability](#traceability) · [support boundaries](#support-boundaries)

## Experiments

Named configurations live in `paper_trading/configs/*.json` (written by `paper_trading/configs/build_configs.py`, which
documents where every number comes from). Portfolios of one experiment are *alternative experiments on the same
opportunities* — each has its own cash, reservations, orders, positions and equity; they are not slices of one account.

| family | configurations | sleeves | signals → execution | portfolios |
|---|---|---|---|---|
| **A** | `a_research`, `a_paper_replay`, `a_paper` | Donchian breakout continuation 4h; RSI cross-above 1d | Donchian: OKX `X-USDT` 4H; RSI: OKX `X-EUR` closed UTC daily candles (`1Dutc`) → OKX `X-EUR` | `A-U` uniform, `A-D` inverse volatility (initial operational reference, not a declared winner), `A-M` D×P with the Binance-trained transfer model B |
| **B** | `b_research`, `b_paper_replay`, `b_paper` | RSI, Donchian, TIS, SuperTrend **long/flat**, all 4h | Binance `X-USDT` 4h, features on the 40-asset Binance panel → OKX `X-EUR` | `B-D`, `B-M` (D×P with the META of the economic-value study refitted on the long/flat panel) |
| **R** | `r_research` (audit of the study's trade list), `r_research_causal` (causal, continuable) | the original four 4h strategies, SuperTrend long **and short** | Binance `X-USDT` 4h → Binance (simulation) | `R-SEEN-D`, `R-SEEN-M`, `R-NEW-D`, `R-NEW-M`: 20 + 20 assets as separate portfolios |

Traded assets of A and B: BTC, ETH, SOL, XRP, ADA, DOGE, LTC. Family B is an **adaptation**, not an existing validated
OKX result; family R is a **research simulation** (hypothetical shorts at spot prices), not executable OKX spot
performance. Each configuration carries these statements in its `labels`, and every report repeats them.

| suffix | mode | purpose |
|---|---|---|
| `*_research` | `research_reproduction` | the study's own timing, prices, fees, sizing and capital conventions, reconciled with frozen references |
| `*_paper_replay` | `paper_spot` | the same opportunities and models on history under the paper policies (what the corrections change) |
| `*_paper` | `paper_spot` | live paper trading from a start you choose (`init --start ...`), example balance EUR 10,000 per portfolio |

Model recipes have separate identities and are never mixed under one name: `lr_frequency_v1` (the frequency-study
logistic regression of the Binance → OKX transfer study, family A) and `meta_selection_v1` (the model-selection META of
the economic-value / portfolio-validation studies, families B and R; variants `spot_long_flat` and `directional`).

## Commands

All commands are `python -m quant_forge.paper_trading <command>`; `--config` takes a name from
`paper_trading/configs` or a path to a JSON file.

```bash
python -m quant_forge.paper_trading list-configs
python -m quant_forge.paper_trading validate-config --config a_paper          # schema, rules, model files, sha256
python -m quant_forge.paper_trading prepare-models --variant spot_long_flat   # build + verify a META model set
python -m quant_forge.paper_trading replay --config a_research --state-dir runs/a_research --check-reference
python -m quant_forge.paper_trading replay --config a_paper_replay --state-dir runs/a_paper_replay
python -m quant_forge.paper_trading check-reference --state-dir runs/a_research  # reconcile a saved run again
python -m quant_forge.paper_trading init   --config a_paper --start 2026-12-01T00:00 --state-dir runs/a_paper
python -m quant_forge.paper_trading run    --state-dir runs/a_paper           # start or resume; Ctrl-C to stop
                                               # (--trigger-feed range|last, --poll-s, --tick-poll-s, --until ...)
python -m quant_forge.paper_trading stop   --state-dir runs/a_paper           # from another shell
python -m quant_forge.paper_trading status --state-dir runs/a_paper
python -m quant_forge.paper_trading report --state-dir runs/a_paper
python -m quant_forge.paper_trading smoke  --config a_paper --out runs/smoke  # public-data connectivity (network)
```

`replay` options: `--end DATE` (another data end), `--update` (download missing public candles first),
`--fee-bps X` (a full causal re-run with another fee), `--pit traded|all|none` (which `(sleeve, asset)` pairs get
point-in-time signal rows; the virtual-only panel uses one batch evaluation by default), `--check-reference`
(reconcile with the frozen reference: families A research and `r_research`; exit status 1 and the first divergence
when something differs). `check-reference --state-dir DIR` does the same for a run that is already on disk.

## Operator guide

**Prerequisites.** Python ≥ 3.11 with `pip install -e ".[research]"` (numpy, pandas, scikit-learn, pyarrow, numba,
joblib). The model files were written with scikit-learn 1.7.2. The family A file (logistic regressions) also loads
on newer versions, with a warning; the META files of families B and R contain gradient-boosting models that
**scikit-learn 1.8+ cannot unpickle** — `validate-config` and every command that loads them then stop with a
`ModelError` naming the version to install (`scikit-learn==1.7.*`) or the command to rebuild them (`prepare-models`,
a new model file and therefore a new experiment). Family A
needs `paper_trading/okx_eur/models/okx_frozen_models.joblib`; families B and R need the model sets of
`paper_trading/models` (rebuild with `prepare-models`, which needs the Binance 4h kline cache up to the recipe's data
end). Public internet access to `eea.okx.com` (and `api.binance.com` for family B). **No credentials.**

**Fee assumptions.** The paper configurations assume the OKX EEA taker fee **10 bps** (regular tier with an X-Perps
account); without that account the regular spot taker fee is 35 bps. The fee is a *configured assumption*
(`cost.fee_bps`, `cost.fee_tier`) unless you resolve your account's rate yourself; change it in a copy of the
configuration (a new experiment). Fees are charged in the received currency (OKX default: a buy pays in base, a sell
in quote). Spread and book impact are in the fill prices and are not charged again.

**Start.**

```bash
python -m quant_forge.paper_trading validate-config --config a_paper
python -m quant_forge.paper_trading init --config a_paper --start 2026-12-01T00:00 --state-dir runs/a_paper
python -m quant_forge.paper_trading run --state-dir runs/a_paper
```

`init` downloads the public candles the configuration needs (unless `--no-update`), warms every indicator and every
strategy's *virtual* state on the full history, and persists a flat run: portfolios hold only cash; positions a
strategy already holds at the start are virtual and are **never bought late**. `--capital` sets the starting balance of
every portfolio (equal inside a comparison by construction; EUR 10,000 is an example, not advice); the fixed unit is
balance / 14. The start time and the resolved configuration (with its sha256) are recorded in the state directory.

**Run, stop, resume.** `run` processes one barrier per bar boundary: it waits for the confirmed candles (up to
`data.barrier_grace`, 180 s), decides, polls order books for the instruments with paper orders, and checkpoints. Stop
with Ctrl-C, `kill -TERM`, or `stop --state-dir ...`; the service checkpoints and exits. Start `run` again to resume:
it restores the last committed checkpoint and re-processes the logged inputs after it. After downtime it catches up
bar by bar: exits that were decided meanwhile are executed at books observed now; entries whose decision is older than
`execution.max_decision_age` (30 min) are recorded as `LATE_DATA` and not traded; an entry that was decided but not yet
sized when the service stopped is sized at the restart and filled only by a book observed after it - or expires if
`max_entry_delay` has passed.

**One owner per run directory.** `run` takes an exclusive lock on the directory (`run.lock`, a kernel `flock`)
*before* it recovers anything and holds it until the process ends. A second `run` on the same directory exits with
status 3 and the message `not started: ... is already being run by process N ... nothing was changed` - it has not
read, repaired or rewritten any file of the running service. The lock belongs to the process, not to the file: it
disappears with the process however it dies (`kill -9`, power loss), the file may stay, and a process id written in it
is never trusted (ids are reused). `init` and `replay --state-dir` take the same lock; `replay` also refuses a
directory that holds a live run (`inputs.jsonl`). `status`, `report`, `check-reference` and `stop` only read (or drop
the `STOP` file) and can be used at any time. Supported on POSIX systems (Linux, macOS); keep run directories on a
local file system.

**Monitor.** `status` shows whether a process holds the lock (`RUNNING (pid N), heartbeat 12 s ago (wait)` /
`not running`; `** UNRESPONSIVE **` when the owner has not written a heartbeat for five intervals), the clock, the
last complete barrier, streams missing at it and streams that wait for a candle the exchange has not returned, the
model vintage in force for every sleeve with its age and refit date (`** REFIT DUE **`,
`** NO VINTAGE AVAILABLE **`) - from the first status on, before any entry signal - balances, reservations, pending
orders, the offset between the exchange clocks and this machine's (`** CLOCK OFFSET **` beyond 2 s: synchronise with
NTP), the last feed error, `HALTED: ...`, and `** FAILED **` when an input raised (see below). Accounting failures
must be none: one halts the engine at the next barrier. Files of a run directory:

| file | content |
|---|---|
| `run.lock` | the ownership lock (who took it last; held only while that process lives) |
| `config.json`, `config.sha256` | the resolved configuration, written once |
| `inputs.jsonl` | every market input and every settle with its wall time, fsynced before it is processed (append-only) |
| `journal.jsonl` | every decision, order (with its timeline), fill, snapshot and warning (append-only) |
| `checkpoints/CURRENT`, `checkpoints/gen-N/` | the committed checkpoint generation and the previous one (`MANIFEST.json`, `state.json`, `streams/`, `runners/`, `ledger.parquet`); `checkpoints/legacy/` holds the files of a directory written before generations existed |
| `errors.jsonl` | inputs whose processing raised: time, input, error, traceback (append-only, survives recovery) |
| `status.json`, `heartbeat.json` | what `status` prints: the last checkpoint's view, and the loop's state every 60 s |
| `report/` | after `report` |

A stream that is missing at a barrier is journalled (`missing_streams`); one that has never delivered a candle is
reported once, when the set of such streams changes (`never_delivered`), not at every barrier. A run directory is
self-contained: it can be copied or moved (stop the service first) and resumed from the new place.

**When something goes wrong.**

| what you see | what happened | what to do |
|---|---|---|
| `not started: ... already being run by process N` | another `run` owns the directory | nothing was changed; use `stop` if you want that one to end |
| `** FAILED ** input K raised ...` in `status`, a record in `errors.jsonl`, the process exited with a traceback | an input raised in the middle of its processing; **no checkpoint was written after it** | read the traceback; `run` again: it recovers from the last checkpoint and processes the logged input again. A transient cause is gone; a deterministic one fails again at the same input (nothing is ever skipped) and has to be fixed in the code |
| `HALTED: accounting failure: ...` | an accounting invariant of a portfolio broke; the engine takes no further barrier | the run's books cannot be trusted from that point: investigate with the journal, start a new experiment |
| `HALTED: model ... (policy: halt)` | a declared model policy | see *Model refresh* |
| `streams waiting for a candle the exchange has not returned` / `feed_gap` in the journal | `gap_policy: raise`: the exchange returned candles with a hole; nothing after the hole is delivered | wait - the stream catches up in order when the candle exists (its late decisions: entries `LATE_DATA`, exits executed). While it is missing, the strategies on that stream do not advance (their open positions are not exited by signals) and, if it is a feature-panel stream, no entry has valid inputs |
| `checkpoint_fallback` in the journal | the committed generation did not verify (a damaged file); the previous one was loaded, the inputs after it were processed again, the damaged one is kept as `gen-N.damaged` | check the disk |
| `CheckpointError: ... input log holds K records, the checkpoint consumed M` | inputs are missing from the log | the run cannot be continued from this directory |

**Change something.** Copy a configuration file, edit it, give it a new `name` / `version`, `validate-config`, and
`init` a **new** state directory. A running record cannot be continued with a different configuration or model file:
the fingerprint is checked at every restart.

**Model refresh.** Vintages are valid from their training cut-off; `status` and the journal flag a vintage whose refit
date has passed. Policy per model set: `on_stale` = `flag` (keep trading, visibly stale; default of the paper
configurations), `reject_entries` or `halt`; `on_missing` likewise. Refit schedule: family A quarterly (next:
2027-01-01), families B / R yearly on 1 March (next: 2027-03-01). A refit is a new model file and therefore a new
experiment version: rebuild the set on data up to the cut-off (`prepare-models` for the META sets), re-pin the sha256
(`build_configs.py`), `init` a new state directory. Nothing is ever refitted, recalibrated or re-thresholded on paper
PnL, and no preprocessing is fitted on paper observations.

**Reports.** `report` writes `report/report.md`, `summary.json` and CSV tables: net equity and PnL, return, Sharpe,
drawdown (% of peak equity, and separately drawdown / fixed budget), cash, exposure, turnover, realised execution costs
(fees, modelled book cost, slippage inside fill prices), opportunities by reason code, model coverage, realised PnL by
strategy / asset / month, and the comparisons `A-M − A-D`, `A-D − A-U`, `B-M − B-D` on common days with a paired
monthly block bootstrap. A comparison with fewer than 365 common days or 100 opportunities is labelled an inadequate
sample. Families are never differenced: they trade different opportunity sets.

## Two modes

Both modes run the same engine; the mode is the family of policies a configuration may use (`validate` enforces it).

| | `research_reproduction` | `paper_spot` |
|---|---|---|
| fills | next candle open of the sleeve's own bar series (`fill_source: candle_open`) — the research `next_open` convention | order-book observations received after the decision became available (`book`): buys walk asks, sells walk bids |
| execution cost | fee + modelled book cost (hour-matched table) on the traded value | fee in the received currency; spread / impact already in the price (`book_cost: in_price`) |
| capital | the study's budget; `cash: unconstrained` (A, B: notional budget only — cash can go negative; R: gross exposure ≤ value) | `cash: available`: an entry needs unreserved cash (+ 5 % exchange reservation on market buys) |
| sizing time | A, B: at the decision; R: after the barrier's exits | after the barrier's exits have filled (their proceeds exist) |
| instruments | no rounding | lot, minimum size, maximum market amount (orders above it are sliced into child orders) |
| shorts | only where the study had them (R) | refused |
| stop / target found in a closed bar | replay convention `intrabar_exit_fill` | live: observed trigger → next book; a replay on history uses the replay convention |

**What correcting affordability changes** is measured, not hidden: `a_paper_replay` against `a_research`
(`validation.compare_runs`, the validation notebook, and the report of each run). The research reference stays frozen
(`paper_trading/okx_eur/reference`) and is reconciled exactly by `a_research`.

## Decision cycle

At a barrier `T` (`PaperTradingEngine.on_barrier`):

1. entry orders that waited longer than `max_entry_delay` expire (reservation released);
2. the daily snapshot of the UTC day that ended at `T` is booked (`valuation.snapshot: at_barrier`: before any fill at
   `T`; `at_settle`: after the exits at `T`, before the entries — the portfolio-validation simulator);
3. every strategy whose bar closed at `T` advances — traded and virtual-only assets — on point-in-time signal rows;
   the virtual trade ledger is updated; streams without their bar are journalled and only the strategies that need them
   skip the barrier;
4. exit decisions become exit orders of every portfolio that holds the trade (never blocked by entry data);
5. entry decisions of traded assets become **opportunities**: model inputs, vintage, probability, sizing constants and
   the units every portfolio's rule requests — recorded for every portfolio with a reason code (`ACCEPTED`,
   `BUDGET_CUT`, `CASH_LIMITED`, `ML_ZERO`, `BUDGET_FULL`, `CASH_NONE`, `MIN_SIZE`, `DATA_MISSING`,
   `MODEL_UNAVAILABLE`, `MODEL_STALE`, `LATE_DATA`, `RISK_*`, `RESEARCH_UNIVERSE`);
6. entries are sized jointly per portfolio: all entries of the barrier in a canonical order, one common pro-rata
   scale = min(budget scale, cash scale) — independent of the order in which sleeves or assets are visited. A daily
   RSI entry and 4h Donchian entries at 00:00 UTC are one group.

`on_tick` (trigger monitor), `on_quote` (fills; exits first) and `settle` (deferred sizing) complete the cycle.

7. `settle(T, wall time)`: the entries of the barrier are sized once its exits have filled (or `execution.exit_wait`
   passed) on the cash that exists then. Their orders are eligible **from that moment**: no book that was received
   before the sizing - the one that filled the exit which funded them, one cached from an earlier poll, one restored
   from a checkpoint - can fill them. The service reads the wall time when it issues the settle and logs it with the
   event.

**Strategy state is virtual.** A strategy's position comes from its own `simulate` (`StrategyRunner`), bar by bar from
an anchor whose state is known (for SuperTrend: the previous entry's signal bar, because its cooldown outlives the
position). It never depends on what a portfolio accepted, filled or could afford, so a rejected entry does not change
any later opportunity; the counterfactual outcome of every opportunity is kept in the virtual ledger. Sleeve
`contract`: `exec_bars` (family A: signals on the signal instrument, `simulate` on the execution instrument's bars —
`strategy_testing.cross_venue_run`) or `signal_bars` (families B, R: the strategy runs entirely on the signal
instrument; every decision becomes an order on the execution instrument).

**Stops and targets (SuperTrend).** The trigger series is the **signal** instrument's price; the fill is at the
**execution** instrument's price. Live, the monitor polls the trigger instrument every `tick_poll_s` (30 s) - only for
positions a portfolio holds or entries that are waiting - and reads **range observations**: the 1-minute candles since
the bracket's activation, the last barrier or the last poll (the forming minute included), i.e. the lowest and highest
price of *every* trade since it last looked (`--trigger-feed range`, the default). A stop or target that was crossed
after the position's activation triggers at the next poll, also when the price is back inside by then; the paper
order is filled by a book observed after that. When one window holds both the stop and the target the stop is taken
(the order the strategy itself assumes inside a bar) and the trigger is flagged `ambiguous`. The extremes only say
*that* a level was hit: a fill is never priced at the level or at the extreme, and never dated before the
observation. If the service was down, the first poll reaches back to the last barrier and a level crossed meanwhile
is acted on now, at the book observed now. If nothing was observed, the exit becomes known when the candle that
crossed the level has closed and is filled by a book after that barrier - never back-dated. The high or low of an
unfinished 4-hour candle is never used for a *decision* of the strategy.

Why ranges: on the 53 stop / target exits of the family B paper replay (7 assets, 2024-04 ... 2026-10) the first
crossing lasted under 30 s in 49 cases and under 5 s in 42 (1-second Binance klines of each trigger bar, all 30
phases of a 30 s poll). A monitor that looks at the last traded price only (`--trigger-feed last`, the first service
version) would not have seen 10.9 % of them before the 4-hour bar closed - 19.7 % of the stop-losses, 3.1 % of the
take-profits - and would have detected the others 22.5 min late on average (median 54 s, worst 195 min). The missed
stops are the wicks that recovered (bar close on average 120 bps above the stop): a paper portfolio that sells them
hours later at the recovered price reports a better result than a resting stop order would have had. With range
observations every crossing is seen within one polling interval (14.5 s on average). What remains: the paper sell
happens seconds after a wick, at the then observed EUR book, which for a wick that recovers is better than the level
a resting stop-market order would have got; closing that gap would need back-dated fills, which this system never
makes.

In a replay the tick path inside a candle is unknown: a gap through the level at a candle open exits at that open
(the open tick is part of the feed); otherwise `intrabar_exit_fill` decides - `level_scaled` (default: the level
translated with the previous bar's execution / signal close ratio, at the bar-end proxy time: the strategy's own OHLC
convention) or `next_open` (the first execution open after the bar). An end of data is never an exit: positions stay
open and carry no label.

## Time and point-in-time rules

Kept apart for every observation: candle start and end, event time, receive time. Kept apart for every order (all in
its journal record):

| time | meaning |
|---|---|
| `decision_time` | signal time: the close of the bar that produced the decision (for a trigger: its observation) |
| `inputs_at` | input availability: when the last candle of the barrier (the trigger observation) was received |
| `funded_at` | entries: when the cash the order was sized on last changed - the receive time of the book that filled the exit before it |
| `allocated_at` | entries: when the sizing completed (the settle's wall time) |
| `available_at` | eligibility = max(`inputs_at`, `allocated_at`) + `execution.min_latency`; exits: `inputs_at` + latency |
| `expires_at` | entries: `inputs_at` + `max_entry_delay` (an entry sized after it expires at once) |
| fill `time`, `quote_received` | event time and receive time of the book that filled it |

A book fills an order only if its event time **and** its receive time are at or after `available_at`, it is not stale
(`max_quote_age` between event and receive time), it is not older than the last book of its instrument (an older one
arriving late is refused: `out_of_order_quote_ignored`), and the order has not expired. A book that is delivered
twice gives its depth once; what each portfolio has consumed from the last book of an instrument is part of the
checkpoint. The engine never reads a clock - every time arrives with an input and is in the input log - so a
recovery re-derives the same timeline. The service compares the exchange clocks with the local one at start and at
every barrier (`clock_offset` in the journal when beyond 2 s).

Replay conventions are named and separate from the live path: research next-open timing (`fill_source:
candle_open`), and the **same-timestamp settle** of every historical replay - a replay has no wall clock, its feed
stamps every event of a barrier with the barrier's time and issues `("settle", T)` without a wall time, so the exits
of a barrier and the entries they fund fill at the one synthetic observation of that timestamp. The live service
always issues `("settle", T, wall time)`.

* Only confirmed, closed candles are delivered; exchange open-time milliseconds are translated to UTC start / end;
  daily bars are OKX `1Dutc` (the plain `1D` opens at 16:00 UTC and is rejected by the loader).
* Duplicates are ignored, a different candle for a delivered start is rejected, a candle older than the buffer is
  rejected (history is append-only). A hole: `gap_policy: journal` (research and replay configurations) appends the
  candle after it and journals the gap - the strategies restart their indicator segment, as in the research data;
  `gap_policy: raise` (live configurations) never lets it in: the service delivers a stream's candles only in
  unbroken order and holds back everything after a hole in what the exchange returned (`feed_gap`), and the engine
  refuses such a candle before it changes anything.
* Indicator seeds, warm-up, segment breaks and no-trade candles are the strategy library's and the loaders' (`flat`
  empty candles on OKX, `n_trades > 0` on Binance); warm-up uses the full cached history because the recursions
  (EMA, Wilder) have no finite window.
* Feature caches are keyed by venue, instrument, bar and time: the 00:00 collision between daily RSI and 4h Donchian
  features cannot occur (`test_live_feature_cache_separates_bar_types_at_midnight`).
* Family B's feature panel is the **whole 40-asset Binance panel**, and the track record covers the virtual trades of
  all 40 assets; a configuration that shrinks the panel to the traded assets does not validate.
* Training, feature selection, imputers / scalers, calibration, break-even win rates, volatility references and rule
  normalisations of a vintage use only trades that **exited** before its cut-off
  (`test_a_vintage_uses_only_trades_that_exited_before_its_cutoff`).
* The track-record features (`S`) of families B / R exist in two forms. The study's form
  (`track_record_features(trades)`, closed trades only, unstable sort of simultaneous exits) is kept bit for bit for
  the research reference and cannot be produced causally: which trades end up "closed" is known only later, and the
  order of exits that share a timestamp depends on rows that do not exist yet. The point-in-time form
  (`track_record_features(trades, closed=mask)`) counts every trade as it stood at the decision, orders simultaneous
  exits by a stable canonical key, and gives a trade censored by a data break an end at the first bar after the break.
  The `spot_long_flat` model set is trained on the point-in-time form, so batch training rows and live inputs are the
  same function of the same ledger.

## Accounting and execution

* `equity = cash + Σ side × qty × mark + dust`; reserved cash stays in equity but cannot fund another order. Daily
  marks: OKX `X-EUR` `1Dutc` closes (A, B); a snapshot booked before the day's closing candle of a held instrument
  arrived uses its last close and is journalled (`stale_marks`, listed among the report's warnings). Realised PnL of a (partial) exit = cash received for the part sold + the
  share of the entry's cash flow it closes. `Portfolio.check()` runs after every book fill; a failure is journalled
  (`accounting_failure`) and halts the engine at the next barrier.
* `drawdown_pct` (fall of equity from its own peak, %) and `drawdown_on_budget` (the same fall in currency over
  `K × unit`) are different numbers under different names.
* Unit and budget rules are fields of the portfolio and never interchanged: A / B `unit: fixed` (= C0 / 14) with
  `constraint: committed_units` (K = 14 — for B an explicitly proposed adaptation); R `unit: compounding`
  (value / 40) with `constraint: gross_mtm`.
* Book fills: a market buy is a quote-amount order, a market sell a base-amount order; quantity is floored to the lot;
  below the minimum size nothing trades (`MIN_SIZE`); the unsellable remainder of a position becomes `dust` (valued at
  marks). Orders of one portfolio on one instrument consume the same copy of the observed book one after the other;
  every portfolio has its own copy. Insufficient depth → `partial` (the rest waits for the next observation; entries
  expire after `max_entry_delay`, exits never - the policy of every shipped configuration) or `reject`: an **entry**
  the observed book cannot fill completely is cancelled and gives back exactly what that attempt took (all its
  child orders), nothing that earlier orders of the portfolio consumed from the same observation; exits are never
  cancelled and take what the book holds under either policy. No fill at the mid, no fill because a candle touched a
  price.
* Available cash (`cash: available`) covers what an entry takes from the account, not just its notional: the
  notional, `reserve_pct`, and the costs charged in quote on top of it — the fee when it is charged that way and,
  with reference-price fills, the modelled book cost of that asset and hour. The same amount is reserved by the
  entry order and released on fill, cancellation, rejection and expiry, proportionally on a partial fill.

## Models

`ModelRegistry` holds the vintages of a model set; the manifest next to the bytes names recipe, variant, strategy and
bar of every model id, the feature set and ordered inputs, training universe and label convention, data and code
fingerprints, calibration and sizing constants and the refit schedule. The sha256 is pinned in the configuration.
`validate-config` loads the file and refuses a model whose strategy, bar, recipe or feature set differs from the
sleeve's, or whose inputs the feature set does not produce.

* **Family A** (`lr_frequency_v1`): the frozen file of the transfer study (24 quarterly vintages, 2024-01 … 2026-10),
  model B, no local recalibration.
* **Family B** (`meta_selection_v1/spot_long_flat`): `python -m quant_forge.paper_trading prepare-models --variant
  spot_long_flat` regenerates the strategy paths with SuperTrend long/flat (deleting shorts from the long/short ledger
  would be wrong: without them the cooldown and exits of the longs change), rebuilds labels and the track record,
  and refits all four models on SEEN assets with the unchanged recipe. **Training labels are Binance outcomes at
  5 bps per fill (source); realised outcomes are OKX `X-EUR` (target)** and are never turned into historical labels.
  `B-M` is fragile to construction details: only changing the order of simultaneous exits in the track record (the
  stable-sort correction above, with a refit) moved the historical `B-M` Sharpe of `b_research` from 0.56 to 0.69
  while `B-D` stayed at 0.56. Read `B-M − B-D` as noise of that size, not as an estimate of model value.
* **Family R** (`meta_selection_v1/directional`): the same command with `--variant directional`; it refuses to write
  unless the refit reproduces the study's walk-forward cache (same cache key, training sizes, META choice, predicted
  rows; largest probability difference 1.3e-15).

## Configuration

Typed, validated, versioned (`schema_version: 2`); immutable dataclasses ↔ canonical JSON; `sha256()` of the resolved
configuration is recorded with every run. Unknown keys fail with the key named; `validate` lists every incompatibility;
`runnable: false` + `blocked_reason` makes a configuration explicitly non-runnable. Sections: experiment
(`name`, `version`, `family`, `mode`, `labels`), `sleeves` (strategy, parameters, signal / execution venue, quote and
bar, `contract`, `feature_set`, model), `assets` / `virtual_assets`, `portfolios` (rule, capital, K, unit, constraint,
cash, sleeves / assets subset, comparison `group`), `cost`, `execution`, `data` (panels, gaps, grace, missing
features), `models` (file, sha256, recipe, selection and staleness policies), `valuation`, `risk`
(`max_asset_units`, `halt_drawdown_pct`), `inception` / `trading_start` / `data_end`, `initialization` (`flat` only),
`storage`, `provenance`.

Adding a portfolio, changing assets, parameters, bars or sources of a supported strategy is a JSON change
(`test_adding_a_portfolio_and_changing_sources_needs_configuration_only`).

## Persistence and recovery

Inputs are appended to `inputs.jsonl` and fsynced before the engine sees them; the journal is fsynced per record.

**A checkpoint is one generation.** Its files only make sense together - bar buffers, the strategies' aligned
arrays, the virtual ledger, and the state with its input and journal counters. They are written into a directory of
their own (`checkpoints/gen-N.tmp`), every file and directory is fsynced, a manifest lists each file with size and
sha256, the directory is renamed to `gen-N`, and only then the pointer `checkpoints/CURRENT` is replaced (the commit
point; the directory is fsynced again). A process that dies anywhere in between leaves the previous generation
committed; what it left behind is removed by the next checkpoint. Recovery loads the generation the pointer names
after verifying it against its manifest, and nothing else. The newest two generations are kept: if the committed one
does not verify, the previous one is loaded with the input log, the journal says so (`checkpoint_fallback`) and the
damaged one is set aside. (Replacing the files one by one, each atomically - the first version - left, after a crash
between two of them, new strategy arrays next to old counters: recovery then ran without an error and traded
differently from the uninterrupted run.) A checkpoint of family B is about 150 MB; two are kept.

**Recovery.** `recover` (inside `run`, under the directory's lock) cuts a torn last line off `inputs.jsonl` (in
place), restores the committed generation, cuts the journal back to the length that generation covers (in place) and
processes the logged inputs after it again; only those are parsed, so a restart does not slow down as the log grows.
The engine is deterministic in its inputs, so the same records are re-derived once (frozen models predict with one
thread for that reason: a forest fitted with several threads otherwise sums its trees in the order the threads
finish, and the last bit of a probability changes from call to call). Restored: cash, reservations, orders (pending
and partial) with their timelines, positions, dust, entries waiting for sizing, the last book of every instrument and
the depth each portfolio consumed from it, virtual strategy state and ledger, model identity, bar histories, the
consumed-input count. Identities are stable: event id `<sleeve>|<asset>|<strategy>:<signal bar start>:<side>`, order
ids from a persisted counter. The journal read is the one in the run directory itself (the first version recorded the
path it had been started with: a copied directory then cut and appended to the journal of the original).

**An input that fails is never consumed.** The input counter advances only when an input was processed completely.
If one raises, the engine holds part of its effects: it is marked failed, refuses further inputs and cannot be
saved; the service writes no checkpoint, records the failure (`errors.jsonl`, `status.json`) and ends. The next
start processes the logged input again from the last checkpoint. (The first version checkpointed on its way out: a
barrier that raised half-way was recorded as done, and its entries never happened.) A declared halt (`EngineHalt`)
is a completed input and is checkpointed.

This is paper trading: there is no external execution, so exactly-once is a property of the local log, not a claim
about an exchange.

## Adapters

`OkxPublic` (default host `https://eea.okx.com`) and `BinancePublic`: confirmed candles, order books, last prices,
server time, public instrument rules. Verified against the live endpoints by `smoke` and against the EEA documentation
for hosts, the demo header, `tgtCcy` defaults (`quote_ccy` for buys, `base_ccy` for sells), fee currency (`feeType 0`:
the currency received) and the 5 % market-buy reservation; the market-data sections of the documentation page could
not be retrieved (truncated), so candle and book layouts are validated against live responses only.

`OkxDemo` (demo trading, `x-simulated-trading: 1` on every request, credentials from `OKX_DEMO_API_*`, needs
`enable=True` **and** `QF_OKX_DEMO=1`) can read the account's fee rates and tradable instruments and place a demo
market order when called deliberately. It was **not exercised against the exchange** (no credentials were available);
only its switches, headers and signature are tested.

## Verification

`pytest tests/paper_trading` (synthetic data, no network, no artifacts required except where a test says so):

| file | what it establishes |
|---|---|
| `test_paper_spot.py` | hand-derived cash / fee / lot / reservation numbers; pro-rata affordability; order-invariant allocation; partial fills, expiry, depth policies, child orders; depth shared inside and not across portfolios; a rejected order gives back only its own depth (child orders included); delayed availability and stale books; virtual state vs rejected orders; flat start |
| `test_execution_timeline.py` | service on scripted books and a controlled clock: an entry funded by an exit that completes later, sized when the exit wait ends, or left unsized by a stopped service is filled only by a book observed after its sizing (never by a cached one) and expires when its window has passed; rejected books (too early, stale, out of order, repeated) followed by the first valid one; every time of the order timeline, also across a checkpoint; the replay feed keeps its same-timestamp convention |
| `test_research_mode.py` | chronological engine = batch `cross_venue_run`; research costs; negative cash reproduced and reported; midnight 4h + daily group; restart; duplicates / conflicts / out-of-order / gaps; cache collision |
| `test_triggers.py` | bar-by-bar runner = batch strategy for RSI, Donchian, TIS, SuperTrend (long/flat, directional, reversals, data breaks); long/flat ≠ directional minus shorts; replay conventions; causal live triggers; range observations: a wick between two polls triggers at the next poll (service level, against the last-price monitor), extremes from before the activation do not count, stop before target inside one window, only stops a portfolio holds are polled |
| `test_service_recovery.py` | service on fake feeds; crash at arbitrary inputs + recovery = uninterrupted; restart at every cut point with pending / partial orders; lock held by another process; catch-up; late streams |
| `test_checkpoint_recovery.py` | **real child processes** killed (`os._exit`) before every file-system operation of a checkpoint: the production recovery always loads one complete generation and continues exactly like an uninterrupted engine; debris is ignored and removed; a damaged generation falls back to the previous one; an input log shorter than the checkpoint is refused; an input that raised is not checkpointed, is on record and is processed again |
| `test_run_lock.py` | **real processes** through the `run` command: a second start is refused before it touches a file of the running one (file identities unchanged, the run stays recoverable); five simultaneous starts leave one owner; the lock dies with a killed owner and the next start recovers; a stale lock file naming a live process id does not block; `init`, `replay` and `recover` respect the owner |
| `test_service_faults.py` | a hole in the exchange's candles is held back and never appended, the stream catches up in order; feed errors counted and shown; a daily snapshot without the day's closing candle says so; a copied run directory recovers with its own journal; a directory of the first version is resumed and migrated; the input log is repaired in place and read from where recovery starts; depth consumed before a restart is not available again; an accounting failure halts |
| `test_no_lookahead.py` | mutating or truncating the future changes no earlier decision, signal row, feature row or fitted constant; label eligibility; no end-of-data liquidation |
| `test_models.py` | vintage selection, boundary, stale / missing policies, sleeve compatibility, sha pinning, missing inputs reject entries but not exits |
| `test_binance_panel.py` | recipe panels; **live inputs = batch event panel** (bar features, track record from the virtual ledger, orientation); shrinking the panel changes inputs and is refused; a panel continued past the training data keeps past inputs exactly and refuses revised klines |
| `test_config.py` | strict schema, validation rules, v1 upgrade, named configurations, extension by JSON |
| `test_integration.py` | several portfolios, scarce capital, 4h + daily, vintage boundary, restart, reports; paper vs research on the same opportunities |
| `test_adapters.py` | recorded responses, timestamp translation, 1-minute candles as range observations, demo isolation, smoke on fake feeds (`QF_NETWORK=1`: real endpoints) |
| `test_reference_parity.py` | frozen references = saved study numbers; `QF_REFERENCE=1`: family A replay vs reference at event / position / day level (10 and 35 bps); `QF_REFERENCE=2`: research reference vs the notebook simulator, family B strategy parity, real history through the live sources vs the replay sources (A and B) |

`validation.live_sources_check(config, start, end)` is the real-data counterpart of `test_binance_panel`: one window
of history through the engine with the live sources (signals, model inputs and track record evaluated at each decision
from the engine's buffers and virtual ledger, as the service does) and with the replay sources (precomputed
point-in-time rows), from a flat start; every opportunity, position and portfolio-day is compared.

Results, attribution tables and the readiness matrix: `research/primary_strategie/paper_trading_system_validation.ipynb`.

## Traceability

| behaviour | library implementation | research source | configuration / artifact | verification |
|---|---|---|---|---|
| Donchian 4h (OKX USDT signals) + RSI 1d (OKX EUR `1Dutc`) on EUR books, 7 assets | `strategies` (unchanged), `paper_trading.signals.StrategyRunner` (`exec_bars`) | `binance_okx_strategy_transfer.ipynb` (selection), `primary_strategy_evaluation.ipynb` (strategy choice) | `a_*.json` ← `okx_eur/historical_reproduction.json`, `okx_transfer_selection.json` | `test_research_mode`, reference parity (events) |
| U / D / D×P sizes, training normalisation, cap 10 | `sizing.rule_sizes`, `engine._opportunity` | `binance_okx_meta_label_transfer.ipynb` §11 | portfolio `rule`; vintage constants | reference parity (requested units ≤ 1e-12) |
| model B (frequency-study LR, quarterly, no recalibration C) | `paper_trading.models`, `metalabeling.fit_window(keep_models=True)` | `binance_okx_meta_label_transfer.ipynb` §8; spec from `bar_type_frequency_meta_labeling.ipynb` | `okx_eur/models/okx_frozen_models.joblib` (sha pinned) | reference parity (p ≤ 1e-12) |
| OKX elapsed features, USDT panel as-of | `paper_trading.features` (`okx_elapsed_v1`), `features.elapsed` | transfer study §4 | `data.panels.okx_usdt` | `test_no_lookahead`, cache collision test |
| K = 14, unit 10,000, pro-rata simultaneous entries, daily MTM | `portfolio.allocate`, `engine` | transfer study §15 (`meta_transfer.allocate`, `Book`) | `a_research` portfolios | reference parity (positions, days) |
| negative cash of the research replay | reproduced under `cash: unconstrained`, journalled `cash_negative` | `paper_trading_replay_validation.ipynb` (finding) | `a_research` vs `a_paper_replay` | `test_research_budget_can_drive_cash_negative...`, `compare_runs` |
| four 4h strategies, long/flat SuperTrend | `strategies` (`spot_long_flat`), runner (`signal_bars`, cooldown anchor) | `meta_labeling_economic_value(_quant_forge).ipynb`; spot view of `primary_strategy_evaluation.ipynb` | `b_*.json` sleeves | `test_triggers`, B strategy parity |
| META features (168 candidates: LIB, FFD, V, T, F, CAL, M, R, X, S) on the 40-asset panel | `features.bar_features`, `add_ffd_features`, `metalabeling.build_trade_panel(strategy_params, statuses)`, `features.track_record_features(closed=)`, `paper_trading.features` (`binance_panel_v1`), `ledger` | economic-value study §3–5 | `data.panels.binance_usdt`, manifest `feature_columns` | `test_binance_panel` (live = batch), frozen-original regression of the track record |
| META selection, tuning, Platt, break-even sizing, training-only constants | `metalabeling.fit_window` (unchanged), `paper_trading.recipes`, `prepare` | economic-value study §6–9 | `models/meta_selection_v1_*.joblib` + manifests | cache reproduction (28 / 28 windows, Δp ≤ 1.3e-15), `test_a_vintage_uses_only...` |
| SEEN-only fitting, SEEN / NEW groups | `MetaLabelingConfig(train_assets=SEEN)`, portfolio `assets` | economic-value study; `cross_asset_transfer_meta_labeling.ipynb` (20 assets × 4 strategies in its run; its narrative still says five) | `r_research.json` | reference parity R |
| shared portfolio: K = 40, unit = value / 40, gross ≤ 100 %, 5 bps, daily value at 00:00 | `portfolio.allocate` (`compounding`, `gross_mtm`), `engine.settle` | `meta_labeling_portfolio_validation.ipynb` §4 (the corrected +0.17 result; the earlier +0.07 capital replay is not the reference) | `r_research.json`, `reference/r_research` | reference parity R |
| Binance → OKX execution, fees, book costs | `execution`, `replay`, `cost` | transfer studies (hour-matched 10k cost) | `cost.hourly_bps` | reference parity (costs), `test_paper_spot` |
| volume / dollar bars | not used (time bars only) | `bar_type_frequency_meta_labeling.ipynb` (verdict: keep 4h time bars) | — | — |

## Support boundaries

* Strategies: `rsi_cross_above`, `donchian_breakout_continuation`, `tis_btc_momentum_confluence`,
  `supertrend_regime_confluence` (a strategy needs a `RunnerProfile`; others are refused by `validate`). Next-open
  execution only; no trailing stops.
* Venues: OKX (signals, execution, marks) and Binance (signals, features). Execution in `paper_spot` is OKX spot,
  long or flat. Signal and execution bars must have the same length. Time bars only.
* Feature sets: `okx_elapsed_v1`, `binance_panel_v1`, `none`. Initialization policy: `flat` only.
* Live fills use polled REST books (default every 5 s, 50 levels). Stops and targets are monitored with range
  observations every 30 s (see *Stops and targets*): a crossing is seen within one polling interval and filled at the
  book observed after it, which for a wick that recovers is a better price than a resting stop order would have got.
  Historical re-runs under `paper_spot` use **synthetic** books (candle open ± the hour-matched 10k cost, unlimited
  depth): depth-limited behaviour is tested with explicit books, not estimated from history.
* Starting balance. The historical paper replays use EUR 140,000 per portfolio (unit 10,000, the size the hour-matched
  cost table was measured for), the live examples EUR 10,000 (unit 714.29). Replayed at EUR 10,000 with the same
  opportunities, synthetic books and policies (2024-03 ... 2026-11): family A orders the same 913 positions, trade
  returns within 1 bp (mean -0.005 bp), portfolio returns equal to the third decimal of a per cent; family B orders
  2,102 of the 2,134 positions - the 32 others are what was left of a cash-limited group, 0.0005 to 0.0065 units,
  i.e. EUR 0.4 to 4.7 at this balance, below `min_order_quote` (EUR 5): `MIN_SIZE`; together they had made EUR 5 at
  the large balance - with trade returns within 1.5 bp and portfolio returns of 44.49 % / 55.01 % against 44.50 % /
  55.01 %. At neither balance was an order rejected at the fill for an instrument's minimum size or a remainder
  dropped, and the dust left by lot rounding is worth EUR 0.06 (A) and 0.20 (B) after 2.7 years. The real EUR books
  are thinner than these numbers suggest only for sizes the small balance does not reach (50 levels of ADA-EUR or
  LTC-EUR hold about EUR 15,000 per side).
* The service checkpoints (and rewrites `status.json`) at every barrier, at start and at stop; `heartbeat.json` is
  rewritten every 60 s in between. `inputs.jsonl` and `journal.jsonl` are append-only and not rotated; a restart
  parses only the inputs after the last checkpoint. Trigger observations are logged only for positions a portfolio
  holds (about 0.7 MB a day per such instrument); order books only while a paper order is pending.
* Data outages. A stream whose candle has not arrived `barrier_grace` after a barrier is skipped at that barrier and
  processed when it arrives (at the next barrier: its exits execute then, its entries are `LATE_DATA`). With
  `gap_policy: raise` a candle the exchange never publishes stalls its stream for good - visibly (`status`,
  `missing_streams`), not silently: the strategies on it stop advancing, and a missing feature-panel stream (one
  delisted asset of the 39 OKX or 40 Binance panel assets) leaves every entry of the family without valid inputs
  (`DATA_MISSING`) while exits keep working. Continuing without that asset is a new configuration, i.e. a new
  experiment.
* A halted engine (`HALTED`) takes no further barrier: open paper positions are then not exited by strategy signals.
* `cost.fee_source: "account"` is recorded in the paper configurations but nothing reads it: the fee is always the
  configured `cost.fee_bps` (see *Fee assumptions*).
* **Continuing on new data.** Families A and B continue through the live service (`a_paper`, `b_paper`: newest
  vintage, flagged when its refit is due). Their `*_research` / `*_paper_replay` configurations pin the study window:
  walk-forward vintages, and a replay beyond the last vintage's window halts by declared policy. Family R continues
  as a deterministic replay, not as a live service (it has shorts and candle-open fills):
  `replay --config r_research_causal --end <date> --update`. The event panel is rebuilt on the longer history with
  the frozen vintages and constants, and the inputs of every entry the model set's panel already held are verified
  unchanged (a revised past kline is refused). `r_research` is the audit of the study's own trade list and ends with
  its data.
* `r_research` and `r_research_causal` differ in two declared ways: the trade list (closed trades only vs every
  opportunity as it arises) and the track-record inputs (the study's closed-panel rows vs point-in-time rows). The
  directional vintages were fitted on the study's form, so the causal variant serves them slightly different `S`
  inputs than they were trained on — measured in the validation notebook, not hidden.
* Model refits are manual, versioned steps (see the operator guide); the system reports that one is due, it does not
  refit by itself.
