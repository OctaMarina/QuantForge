## 23. Conclusions of Part II — all ten strategies

All numbers come from the outputs above. *Identical costs* means 12 bps per fill for every variant. *Venue costs*
means the OKX X-Perps fee tier plus fill-hour-matched book costs, against Binance's fee plus its current book. The
*eligible universe* is the 8 liquid EUR books (BTC, ETH, SOL, XRP, ADA, DOGE, LTC, ZEC), 7 of them with a matched
window. Transfer stability and strategy quality are separate columns, as required.

### Decision table (summary)

| strategy | original verdict | moving execution: B − A on the eligible universe, venue costs | moving signals: C − B / CU − B, EUR, identical costs | signal source → execution | transfer stability | strategy quality (USDT window, A / C) |
|---|---|---|---|---|---|---|
| DONCHIAN 4h | advance | −0.09 [−0.23, +0.02] | C −0.30 *material deterioration*; CU −0.06 | OKX X-USDT → X-EUR | venue-sensitive | positive on both (1.31 / 1.33) |
| RSI 1d | advance | +0.02 [−0.04, +0.05] *equivalent* | C −0.01; CU +0.00 *equivalent* | OKX X-EUR → X-EUR | venue-sensitive | positive on both (0.80 / 0.81) |
| TIS 4h | retain | +0.06 [−0.04, +0.16] | C −0.47 *insufficient evidence*; CU +0.02 *equivalent* | OKX X-EUR → X-EUR | venue-sensitive | positive on both (0.84 / 0.81) |
| SUPERTREND 4h | retain | +0.09 [−0.12, +0.36] *insufficient* | C −0.45 *material deterioration*; CU −0.18 | OKX X-USDT → X-EUR | venue-sensitive | weak / mixed (0.51 / 0.41) |
| OBVOSC 1d | retain | +0.03 [−0.10, +0.13] | C −0.28; CU −0.03 | OKX X-EUR → X-EUR | signals differ, no performance change detected | positive on both (0.73 / 0.78) |
| CONNORS3D 1d | deprioritize | +0.01 [−0.10, +0.17] *insufficient* | C +0.26 *insufficient*; CU +0.04 | OKX X-EUR → X-EUR | insufficient evidence | weak / mixed (0.24 / 0.22) |
| NR7ID 1d | deprioritize | −0.20 [−0.34, −0.03] *material deterioration* | C +0.67 *insufficient*; CU −0.14 | OKX X-EUR → X-EUR | insufficient evidence | negative on both (−0.52 / −0.34) |
| VWAPMR 30m | deprioritize | −0.26 [−0.68, +0.36] *insufficient* | C +0.34, CU −1.11, both *insufficient* | OKX X-EUR → X-EUR | insufficient evidence | negative on both (−0.73 / −0.52) |
| SWEEP 30m | deprioritize | −0.34 [−1.01, +0.55] *insufficient* | C −0.91; CU +0.06 | OKX X-USDT → X-EUR | venue-sensitive | negative on both (−0.17 / −0.31) |
| CANDLEBO 1h | deprioritize | −1.10 [−1.53, −0.69] *material deterioration* | C −1.28 *material deterioration*; CU −0.04 | OKX X-USDT → X-EUR | venue-sensitive | negative on both (−2.21 / −2.17) |

Signal sources follow the amended OKX-first rule. The literal pre-registered rule gives Binance instead for
Donchian, SuperTrend and CANDLEBO, and agrees for the other seven. Every execution-book comparison favours EUR: on the
assets eligible on either book, the fill-hour-matched median cost is EUR 14.6–15.1 bps against USDC 15.4–17.7.

### What the evidence says

**1. Grounding and reproduction.** The given mapping of strategies, timeframes, best cells and verdicts matches
`primary_strategy_evaluation.ipynb` §6.3 exactly, as recomputed from its cache. Part I re-executes to the frozen
outputs exactly: 0 differing cells in 12 tables, with the same decisions and artifact. Part II's generic cross-venue
simulator reproduces Part I's trades exactly for Donchian and RSI.

**2. On the same quote currency, moving execution changes nothing measurable.** On the OKX USDT book over
2018–2026 (39 assets, 227–245 asset-years), B − A is *equivalent* or *not materially different* for all ten
strategies. Moving the signals is also neutral there. Exact-bar entry-signal agreement is 72–96 % for eight
strategies. That includes SuperTrend (73 %) and SWEEP (72 %), which read volume only through a filter. The two
strategies whose signals are *built* from volume are the exceptions: **OBVOSC (25 %)** and **VWAPMR (6 %)**. Each
venue's volume is a different series, so their signals differ even where prices agree, though OBVOSC's performance
does not (C − B +0.07 [−0.04, +0.18]).

**3. On the EEA EUR book, "gains" at identical costs are artefacts; real costs reverse them.** At identical costs B
beats A on EUR for Donchian (+0.19), TIS (+0.30), SuperTrend (+0.26), SWEEP (+1.31) and CANDLEBO (+0.86). Four checks
show these are not execution edges:

* they disappear when zero-volume bars break segments (Donchian +0.03, TIS +0.02, SWEEP +0.42 *insufficient*,
  CANDLEBO −0.16);
* B and CU *improve* when fills move one minute later, while A and C barely change. The thin book's bar open is a
  first trade that can come long after the boundary;
* the currency chain locates them in the EUR-book basis (CU − TR: Donchian +0.16, TIS +0.25, SWEEP +1.39, CANDLEBO
  +1.03), not in FX translation;
* RSI's, TIS's and SuperTrend's gains are carried by 2024, the EUR books' first and thinnest year.

Under venue costs on every comparison asset, B − A is a *material deterioration* for all ten: from −0.16 (OBVOSC) to
−8.45 (CANDLEBO). On the liquid eligible universe the low-turnover strategies lose little:

| strategy | eligible universe, venue costs | Binance (A) |
|---|---|---|
| Donchian (CU) | 0.91 | 0.99 |
| RSI (C) | 1.00 | 1.04 |
| TIS (C) | 1.00 | 1.08 |

The high-turnover intraday strategies lose heavily (CANDLEBO B − A −1.10).

**4. Moving the signals: OKX USDT signals stand in for Binance's; EUR-book signals do not.** With execution held on
the EUR book:

* CU − B is *equivalent* or *not materially different* for every strategy with a usable interval.
* C, the EUR book's own signals, is *materially worse* for Donchian (−0.30), SuperTrend (−0.45) and CANDLEBO (−1.28),
  with point estimates of −0.28 to −0.91 for TIS, OBVOSC and SWEEP.
* The mechanism is the thin book. EUR 4H books trade in a median 84 % of bars, 30m books in 54 %, and the 13:00 UTC
  candle that CANDLEBO needs trades on only 70 % of EUR days. Stale and gappy prices create breakouts, flips and
  stops that the liquid books never see.
* Example: CRV-EUR printed 0.069, from about 0.44, in May 2024. EUR-signalled SWEEP and CANDLEBO trades opened on
  2024-05-22 10:00 and 2024-05-20 23:00 UTC were stopped there at −84 %.

**5. The currency effect is small.** Translating identical OKX-USDT trades into EUR or USDC moved Sharpe by −0.12
to +0.08, and no interval excludes 0. EUR/USDT was flat over the EUR window. The USDC books are too young (0.9 years) to show
anything: nearly every USDC comparison is *insufficient evidence*.

**6. Coverage of the original universe.**

| comparison | assets | share of the original asset-days | per-strategy detail |
|---|---|---|---|
| USDT | 39/40 | 81–87 % | section 21 |
| EUR | 29/40 | 25 % | section 21 |
| USDC | 19/40 | 6 % | section 21 |

The eligible universe is 8 of 40 assets for every strategy, and the same 8 for all ten.

**7. Uncertainty.** On the EUR book, intervals of C − B are 0.4 to 3.4 Sharpe wide. Five strategies have at least one
*insufficient evidence* verdict there (TIS, Connors, NR7ID, VWAPMR, SWEEP), and VWAPMR has only 55–109 EUR-window
trades. The decision rests on the long same-quote comparison, which says the venue itself is neutral. The short EUR
window adds that thin books and their costs are what change results.

### Implications for the next meta-labeling stage

These are implications about *which trades* a meta-model would see. Whether a meta-model transfers must be tested by
an experiment on the meta-model itself.

* **Candidates (positive on both venues): Donchian, RSI, TIS, OBVOSC.**
  * Under the selected signal sources, the trades that would be taken match Binance's entries on 79 % (Donchian, OKX
    USDT signals), 59 % (RSI), 32 % (TIS) and 8 % (OBVOSC; EUR-book signals) of signals.
  * Binance's long history can supply training labels for Donchian with a transfer test. For the others, the labels
    must come from the signalling venue, whose history is short. Alternatively, switching their signals to OKX USDT
    restores the overlap; the rule did not require that, since CU was not better than C by the margin.
  * Labels must carry OKX EUR execution costs, because those are what reverse the identical-cost gains.
* **SuperTrend (weak / mixed):** only if its weak primary edge is worth the effort; it transfers like Donchian.
* **Not candidates:** NR7ID, VWAPMR, SWEEP and CANDLEBO are negative on both venues. Connors is weak and
  deprioritized. Their transfer results do not change their original verdicts.

### Limits

* **Costs are estimates.** Book costs come from 10 sample days (15-minute L2 snapshots, matched by hour), not from
  the trade days. Binance's cost is one current snapshot. The fee tier (10 vs 35 bps taker) remains an account
  assumption.
* **Intrabar order** from OHLC follows each simulator's documented convention. Only 14 trades had both levels inside
  one bar, all of them CANDLEBO (EUR: A 3, C 1; USDT: A 5, B 1, C 4).
* **SWEEP's on-close entry** fills at the decision instant on the execution venue. Moving it one minute later costs
  0.01–0.10 Sharpe.
* **Same calendar.** The strategies and calendar were selected earlier on Binance, so this is a historical transfer
  across exchanges over the same dates, not an out-of-sample test. The 40-asset universe still exists on Binance
  (survivorship).
