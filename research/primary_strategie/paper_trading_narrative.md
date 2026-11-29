## 13. Conclusions

**Decisions and money are reproduced.** Replaying the research window chronologically, the engine generates the same 306
events as the research (217 Donchian, 89 RSI) from the strategy implementations themselves, and every checked quantity of
every event, of every position in each of the three portfolios and of every day agrees with the full-precision research
reference within the tolerances fixed in section 7: signal, decision and fill times, sides, fill prices, exit reasons,
model vintages and probabilities (largest difference ~1e-16), requested and allocated units (~1e-14), fees, book costs,
trade PnL, cash, open positions, daily equity and drawdown (largest difference below EUR 1e-9). The combined Sharpe ratios
are those of the study — U 1.114138, D 1.257820, D×P 1.246546 — to ~1e-14, and the 35 bps stress replay re-prices the same
decisions to the study's stress numbers. **First divergence: none.**

**Point in time.** Every strategy row was computed from the history ending at its bar and equals one full-history
evaluation (no indicator uses a later bar); the live feature pipeline, recomputed from histories cut at each of the 306
decisions, equals the rows the replay used; the frozen models, rebuilt from the original configuration and cutoffs, give
the study's walk-forward probabilities exactly, and the persisted file does too.

**Restart.** Stopped after a barrier where every portfolio held nine positions and two entry orders were still unfilled,
persisted, discarded, restarted from disk and fed the last candle and the barrier a second time, the engine ignored both
duplicates and wrote exactly the same subsequent decisions, allocations, orders, fills and daily snapshots as the
uninterrupted run (bit-identical), ending with identical cash and equity. The restart point is a pro-rata cut of several
simultaneous entries, so the shared budget was binding there.

**Live code path.** The fresh-start mode, run from 2026-07-01 on the live sources (strategies evaluated on the engine's
own buffers at each bar close, features recomputed from the buffered X-USDT panel at each decision, all 92 streams fed bar
by bar), takes exactly the replay's decisions with the same probabilities and requested sizes; its allocations differ only
because it starts flat, and the journal reconstructs every difference. The first execution of this notebook caught a
defect on exactly this path: the live feature cache was keyed by instrument and time but not by bar type, so a daily RSI
and a 4h Donchian decision at the same 00:00 UTC barrier shared the panel's own-family features (p off by 9e-5). The key
now includes the bar type and a regression test covers it (`tests/paper_trading`).

<!-- cell -->
### Discrepancies and open decisions

*Unresolved discrepancies in decisions or money: none.*

Explained, by an explicit rule:

1. **Research float dust.** The research allocator's running sum of open units drifts by ~1e-15, which gave two D×P entries
   positions of ~1e-15 units (EUR ~1e-11, PnL ~1e-12). The engine does not trade allocations at or below
   `min_alloc_units = 1e-9`; the reference tables apply the same rule (section 7.3).
2. **Two price series at 00:00 (a convention, kept).** OKX's 1Dutc open differs from the 4H open at 00:00 on many days on
   the thin EUR books; the research filled RSI at the former and Donchian at the latter, and so does the historical
   replay. Live, the first quote after the decision fills both.

Open before trading (not validated by a replay, or a decision that belongs to the user):

* **Cash under the research budget rule.** The budget caps entry notional, not cash: after losses cash went below zero on
  three portfolio-days (D twice, D×P once, lowest about EUR −1,036 in November 2024). Keep the research rule for the
  paper record, or cap entries by available cash — this changes sizes in drawdowns relative to the research.
* **Fills and costs from live order books.** `first_quote` fills and `order_book` costs cannot be replayed (no per-fill
  historical books); the replay validates the hour-matched cost table. Book walks must be compared with that table once
  live data accumulates.
* **Fee tier.** 10 bps assumes an OKX EEA account with X-Perps; without it 35 bps (the stress numbers apply).
* **Model refresh.** The newest vintage is trained on Binance trades exited before 2026-10-01; its quarterly refit is due
  2027-01-01 and needs fresh Binance data. Until a new vintage is registered the fresh-start policy keeps using it and
  flags it in the journal. Per the meta-label study, D is the traded policy; U and D×P run beside it as paper records.

<!-- cell -->
### Section 18 correction (meta-label transfer study)

The combined portfolio's C-versus-B log-loss comparison on the common eligibility window (decisions from 2025-10-01, the
98 events of its economic comparison): **Δ log loss C − B = +0.0179 [−0.0605, +0.0757]** on 98 labelled events, instead of
the published +0.0226 [−0.0217, +0.0608] on 175 events. The 6-digit CSV gives the same value. The decision is unchanged: C
is not preferred to B.

<!-- cell -->
### Reproduction

```bash
cd research/primary_strategie                     # conda env "disertatie"
python build_paper_trading_artifacts.py           # optional: re-derive config + frozen models (kept when identical)
python build_paper_trading_notebook.py && python run_paper_trading_notebook.py
# the engine alone, outside Jupyter (from the repository root):
python -m quant_forge.paper_trading replay --state-dir runs/historical
python -m quant_forge.paper_trading init --start 2026-12-01 --capital 140000 --fee-bps 10 --state-dir runs/paper --update
```

### Verdict

**The OKX engine is ready to receive live market data.** Its decision path — strategy signals, exits, warm-up, model
vintages, sizing, the shared budget with pro-rata allocation, costs, cash, positions and daily equity — reproduces the
research implementation exactly on the full research window, survives a restart with open positions and pending orders,
and gives the same decisions on the live code path. What remains is outside the validated engine: the OKX market-data
adapter (candle delivery with REST backfill, the decision barrier, first order-book observation after each decision, per
section 10.3), the cash-policy and fee-tier decisions above, and the 2027-01-01 model refit. A few days of the adapter in
journal-only mode, with its delivered candles compared against the REST history, should precede the first paper fill.
