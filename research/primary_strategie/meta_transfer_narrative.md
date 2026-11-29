## 19. Conclusions

All numbers come from the outputs above (primary scenario unless stated: OKX fee 10 bps + hour-matched EUR book cost;
daily mark-to-market Sharpe on 974 days, 2024-03-20 → 2026-11-18; 95 % paired month-block intervals). The protocol
in §3 was not amended after the results.

### Decision rows

| configuration | test events | Sharpe U / D / D×P(B) | **D×P(B) − D** | B log loss − training win rate | C − B, D×P (dates where C runs) | C log loss − B | decision |
|---|---|---|---|---|---|---|---|
| **Donchian 4h** (USDT → EUR) | 217 | 0.93 / 1.01 / 0.78 | **−0.23 [−0.45, +0.02]** no material improvement | +0.004 [−0.008, +0.017] | +0.04 [−0.42, +0.37] (from 2025-01, 148 events) | +0.013 [−0.026, +0.048] | primary strategy, **no meta-model**, size D |
| **RSI 1d** (EUR → EUR) | 89 | 1.01 / 1.13 / 1.13 | **+0.00 [−0.01, +0.02]** equivalent (the model is inert) | −0.000 [−0.003, +0.003] | −0.14 [−0.41, +0.61] (from 2025-10, 27 events) | +0.073 [−0.045, +0.130] | primary strategy, **no meta-model**, size D |
| **Donchian + RSI**, one budget | 306 | 1.11 / 1.26 / 1.25 | **−0.01 [−0.11, +0.10]** too thin to decide | +0.003 [−0.006, +0.012] | −0.14 [−0.53, +0.11] (from 2025-10, 98 signals) | +0.023 [−0.022, +0.061] | **freeze the primary pair with D; run U beside it** |
| TIS 4h, EUR signals (targeted) | 176 | 1.00 / 1.19 / 1.24 | +0.05 [−0.02, +0.23] no material deterioration | +0.002 [−0.010, +0.016] | −0.29 [−0.62, +0.06] (108) | **+0.037 [+0.004, +0.077]** | no meta-model |
| TIS 4h, USDT signals (targeted) | 173 | 1.12 / 1.28 / 1.31 | +0.04 [−0.04, +0.19] no material deterioration | −0.000 [−0.014, +0.013] | −0.39 [−1.03, +0.03] (118) | +0.024 [−0.010, +0.053] | no meta-model |
| OBVOSC 1d (exploratory, kept apart) | 163 | 0.33 / 0.53 / 0.59 | +0.07 [−0.06, +0.19] no material deterioration | −0.005 [−0.020, +0.009] | +0.16 [−0.11, +0.46] (95) | +0.015 [−0.027, +0.056] | no meta-model |

The rule frozen in §3 returns *carry the primary strategy without a meta-model, sized with D* for every row (B adds
value nowhere; C is preferred nowhere; no `D×P − D` is a deterioration, so the rule would still allow B to run in
shadow).

### Answers

**1. Did the frozen Binance-trained model add economic value over D on actual OKX events?** No. For Donchian,
`D×P(B) − D` is −0.23 Sharpe [−0.45, +0.02]; the upper bound is below the +0.10 material margin, so a useful
improvement is ruled out on this history (−0.27 [−0.50, +0.01] at 35 bps). For RSI it is +0.003 [−0.009, +0.022]:
equivalent to D because the model hardly varies its probabilities (standard deviation of p_B 0.005, sizes within ±3 %
of D). For the shared portfolio it is −0.01 [−0.11, +0.10]. Two facts explain this:

* **Filtering contributed nothing.** No OKX event ever had `p_B < p_be` (lowest p_B 0.44 against `p_be` ≈ 0.36 for
  Donchian, 0.32 against ≈ 0.18 for RSI), so `D×F ≡ D` and the strategy-level switch `D×S` never fired. The whole of
  `D×P − D` is probability-based resizing.
* **The model is the training win rate in disguise.** The inner purged CV chose the strongest shrinkage
  (`C = 0.003`) in 48 of 48 fits and beat the constant model in 6 of 48. On OKX, B's log loss is not distinguishable
  from the Binance training win rate for any configuration, and AUC is 0.52 (Donchian) and 0.41 (RSI).

This is **not a transfer failure**. The features mean the same thing on OKX: matched OKX and Binance events have
feature correlations of 0.98–1.00 in the volatility, trend, market and relative-strength families
(0.92–1.00 for ranks), and B's probabilities for Donchian twins
correlate 0.97. On Binance itself, over the same dates and the same seven assets, `D×P − D` is −0.05 [−0.21, +0.10]
for Donchian and −0.00 [−0.02, +0.01] for RSI. There was no signal to transfer. Donchian's loss is mostly the cost of
resizing noise. Shuffling B's probabilities within windows gives a mean of −0.13 (95 % of shuffles −0.28 to +0.01),
and the observed −0.23 sits inside that range (P(shuffle ≥ observed) = 0.91). Larger requested sizes also hit the
budget more often (45 cut trades against 32 for D). The loss is concentrated: it is +0.00 without BTC, and 2024
accounts for −0.68 of the −0.85-unit PnL gap.

**2. Did earlier OKX data improve calibration, trading results, both, or neither?** Neither.

* **Calibration.** On the windows where it ran, C's log loss was **above** B's in all five configurations,
  significantly for TIS-E (+0.037 [+0.004, +0.077]). It was also above the plain OKX settled win rate (e.g. TIS-E
  +0.029 [+0.005, +0.053]). The mechanism is visible in §9: a Platt map fitted to an almost constant score is
  ill-conditioned. The slopes were −15 to −27 for RSI and −11 for TIS-E, and they changed sign between quarters for
  Donchian (−0.98 in 2025-Q1 to +0.65 in 2026-Q2). The map adds spread without information: for RSI the standard
  deviation of the probability rises from 0.005 to 0.075.
* **Trading.** `D×P(C) − D×P(B)` was +0.04 [−0.42, +0.37] for Donchian, −0.14 [−0.41, +0.61] for RSI (27 events
  over 13.5 months) and −0.14 [−0.53, +0.11] for the portfolio. For TIS-U, `D×P(C) − D` is a material deterioration
  (−0.26 [−0.62, −0.01]).
* **What the OKX data did reveal.** OKX win rates were below the Binance training rates: Donchian 0.49 against 0.53,
  TIS about 0.31 against 0.34, OBVOSC 0.35 against 0.41, reflecting costs and venue. With `p_be` far below, that
  level shift cannot change a filter decision. It only rescales D×P.

**3. For TIS, did the conclusion depend on generating signals from EUR or USDT?** No. `D×P(B) − D` is +0.05
[−0.02, +0.23] with EUR signals and +0.04 [−0.04, +0.19] with USDT signals. The paired difference is −0.01
[−0.07, +0.02]: same verdict, no improvement in either. The primary strategy itself did better with USDT signals
(U 1.12 against 1.00; paired +0.12 [−0.15, +0.47], not significant). That is consistent with the transfer study:
94 % of the USDT-signalled trades have a same-bar Binance twin, against 60 % of the EUR-signalled ones.

**4. Which configuration to freeze for comparative paper trading, and which baseline beside it?**

* **Freeze:** Donchian 4h (OKX `X-USDT` signals, `X-EUR` execution) and RSI 1d (`X-EUR` signals and execution), as
  primary strategies **without a meta-model**. They share one budget of 14 units and are sized with **D**: inverse
  volatility, with the reference volatility and normalisation frozen from the last Binance cutoff, 2026-10-01.
* **Baseline beside it:** **U**, the same signals at fixed size. D − U is the sizing question this history leaves
  open: +0.14 [−0.08, +0.37] for the pair, +0.07 [−0.29, +0.33] for Donchian and +0.12 [−0.01, +0.34] for RSI. D is
  the repository's standing choice (portfolio validation: keep D).
* **The meta-model** should not decide anything. If a forward record is wanted, B's probability can be logged for
  every signal at no capital cost. These results give little reason to expect it to matter: Donchian's interval
  already excludes a material gain, and RSI's model is inert.

**5. Where is the sample too small to distinguish a useful improvement from deterioration?**

* **Donchian + RSI, `D×P(B) − D`.** The interval [−0.11, +0.10] spans both margins. About 3 years of data would be
  needed for a ±0.10 half-width.
* **Every C-versus-B comparison.** These rest on 27–148 events, with intervals 0.6–1.1 Sharpe wide. RSI's rests on 27
  events.
* **D − U for every configuration.** Donchian's interval [−0.29, +0.33] is the widest. RSI's and TIS's lower bounds
  sit just below zero.
* **TIS and OBVOSC, `D×P(B) − D`.** Their intervals reach +0.19 to +0.23, so a material improvement is neither
  confirmed nor excluded. A paired forward comparison would need about 2 years to detect +0.20 with 80 % power.
* **RSI's narrow interval is not evidence.** It is narrow because the model changes almost nothing; it says nothing
  about whether some other meta-model could help.
* **Donchian's question is not power.** Its data already rule out a material gain from this model. The question is
  whether any model has a signal there.

### What would change the decision

The missing evidence is a meta-model that beats its own training win rate out of sample. This specification never did,
on Binance or on OKX. Before any forward comparison of `D×P` against `D` is worth running, a candidate model should
show three things on settled OKX events: log loss below the OKX settled win rate, a filter that actually rejects
trades, and rejected trades that do worse than accepted ones. None of these could even be observed here, because
nothing was rejected. If such a model appears, a paired forward comparison on Donchian + RSI would need about 1.5
years to detect a true +0.20 Sharpe gain with 80 % power, at the variability of the difference seen here.
<!-- cell -->
## 20. Limits of this historical replay

* **Calendar already examined.** The 974 days (33 months) are the window in which the transfer study already
  examined these primary trades and their returns. The strategies, parameters, universe and calendar were chosen
  earlier on Binance. Only the meta-model results are new: no meta-model had been fitted to or evaluated on these OKX
  events, and the protocol was frozen before. This is a historical replay, not an out-of-sample test of the
  strategies.
* **Retrospective liquidity selection.** The 8 eligible EUR books were chosen from order-book samples spread over
  2024-01 → 2026-11, including dates after many of the trades, and from today's listing status. That favours books
  that turned out liquid. Only the 7 with a matched window are tested. All 7 are Binance training assets, so
  cross-asset transfer is untested (ZEC, the one unseen asset, has 2–9 events after its pre-roll).
* **Sampled order-book costs.** OKX book costs are medians of 15-minute L2 snapshots on 10 sample days, matched by UTC
  hour, not costs observed on the trade days. The Binance cost in the training labels comes from one current snapshot
  applied to 2017–2026. The fee tier (10 bps with X-Perps against 35 bps without) is an account assumption. The
  stress keeps the same decisions, but the labels and C's calibration used the 10 bps tier.
* **Execution.** Fills at the next bar open with no latency; the transfer study measured the +1 / +5 minute
  sensitivity. Fixed capital in EUR. No EUR/RON or USDC conversion, deposit or withdrawal costs.
* **One model, one schedule.** The frequency study's logistic regression on the features that can be measured on both
  venues: the track-record family and four flow / illiquidity columns that OKX cannot supply or that depend on the venue
  are excluded (§3). Quarterly refits, and one predeclared calibration-eligibility threshold (50 events, 15 per
  class). Other models, feature sets, cadences or a regularised recalibration were deliberately not searched on this
  window: searching them here would reuse the same 33 months.
* **Multiplicity.** Five configurations, one portfolio and several contrasts per row. Nothing passes even before any
  correction, so the correction would not change a conclusion.
