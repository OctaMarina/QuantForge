## 11. Conclusions of Part I (original study, as written on 2026-11-27)

### Decision per strategy

| | Donchian breakout continuation, 4h | RSI cross-above, 1d |
|---|---|---|
| **signal venue / instrument** | **OKX `X-USDT`** 4H candles (public market data, also served on `eea.okx.com`) | **OKX `X-EUR`** `1Dutc` candles (the traded book) |
| **execution instrument, quote** | **OKX `X-EUR`**, account in EUR | **OKX `X-EUR`**, account in EUR |
| **eligible universe** | BTC, ETH, SOL, XRP, ADA, DOGE, LTC, ZEC (8 of 40) | the same 8 |
| **evidence for the signal choice** | same quote: OKX and Binance signals are interchangeable (8.5 years). On the EUR book's own prices the signals degrade (B − C +0.30 [+0.02, +0.69]); OKX-USDT signals do not (B − CU +0.06 [−0.03, +0.17]) | no detectable difference anywhere (B − C +0.01 [−0.09, +0.35] on EUR; ±0.07 over 8.5 years on USDT) |
| **material unresolved assumption** | the fee tier (10 vs 35 bps taker), which moves the selected-universe Sharpe from 0.91 to 0.60 | the fee tier (Sharpe 1.00 vs 0.92) |

OKX signals with OKX execution are therefore preferred for both strategies, as the evidence allows. For Donchian, the
signals should come from OKX's deep USDT book rather than the thin EUR book that is traded. Binance signals are an
equivalent fallback, not a better choice.

**Amendments made after the results** (both readings are in section 10 and the artifact):

1. The literal pre-registered signal rule gives **Binance** for Donchian, because B beats C and CU does not
   significantly beat C. The rule did not cover the case where B and CU cannot be told apart. The OKX-first reading
   picks OKX USDT.
2. The literal execution-book statistic gives **USDC**, because its all-asset median (59.9 vs 35.8 bps) is set by books
   the eligibility rule excludes. Over the 10 assets eligible on either book it is EUR 13.5 vs USDC 12.9 bps, a tie,
   and EUR also has 2.7 years of evidence against 0.9.

### What the evidence says

**1. Coverage.** 39 of the 40 assets have OKX books in USDT, EUR and USDC. VET is not listed. Actual history (first
candle served, not `listTime`):

* **USDT:** 4H back to 2018-01-11 for BTC/ETH; `1Dutc` mostly from 2020-01-01. Not tradeable from the EEA.
* **EUR:** 13 books from 2023-11-21, 14 from 2024-03-14, the other 12 from 2025-10 to 2026-03.
* **USDC:** unified USD books (USDG, USD, USDC, RLUSD quotes) from 2025-08-21 to 2026-03.
* **Relistings:** ZEC and DASH were relisted on OKX in November 2025, and no earlier history is served.

Data-quality findings:

* OKX never leaves holes in the candle grid. Thin books publish zero-volume candles instead: the median EUR 4H book
  trades in 84 % of bars, the thinnest in 11 %.
* Before 2022-06 OKX's USDT `1Dutc` and 4H histories disagree on 25 % of days, including 45 stale DOGE daily candles.
  After that date 99.8 % agree. Every EUR/USDC difference is a no-trade 4H bar.

**2. The pure venue effect is nil.** On the same quote currency, 87 % (Donchian) and 96 % (RSI) of entry signals fall
on the same bar. Over 2018–2026 on 39 assets, C − B is −0.003 [−0.20, +0.16] and +0.003 [−0.07, +0.07]. The result
holds in the consistent window from 2022-06 (−0.04 [−0.14, +0.06]; −0.004 [−0.03, +0.02]) and when zero-volume bars
break segments. Generating signals on OKX instead of Binance costs nothing that can be measured, at least on a book as
deep as Binance's.

**3. Thin books, not OKX, are the problem for Donchian.** On the EUR books only 52 % of Donchian signals coincide with
Binance, and 37 % are EUR-only. C trades 963 times against 789 for B, at 157 instead of 218 bps per trade. The 372
EUR-only trades lose 15,200 per 10k slot in total, although the largest single one won (HBAR, 2024-11-16, +86 %). On
the 7 liquid books of the selected universe the gap disappears (C − B +0.03 [−0.38, +0.44]). RSI on daily closes is
not affected (59 % same bar plus 13 % within two days; no performance difference).

**4. The currency effect is small over this window, and partly an artefact.**

* Translating identical OKX-USDT trades into EUR adds +0.06 Sharpe for Donchian [−0.03, +0.13] and +0.03 for RSI.
  EUR/USDT was flat over 2024–2026 (−0.2 % per year, 7.3 % volatility).
* The "EUR-book basis" step (CU − TR +0.16 [+0.08, +0.26] for Donchian) is mostly a fill-price artefact. In 64–74 % of
  EUR-book fills the 4H open is not the first-minute price, because the first trade comes later. The move from that
  open to the price one minute after the decision averages 61–70 bps, against 15 on Binance. This is also why B and
  CU look better when fills are delayed. B's lead over A on the EUR window should not be read as an edge.
* For a EUR-funded account, a USD-quoted book adds EUR/USD exposure while flat: Donchian's Sharpe in EUR falls from
  1.11 to 1.03, RSI's from 0.75 to 0.71.
* USDC itself de-pegged to 0.870 USDT on 2023-03-11, before the OKX USDC books existed.

**5. Execution cost decides the universe.** A 10,000 market order against mid (historical L2 snapshots at 4h
boundaries, 10 sample days) costs:

| book | median cost |
|---|---|
| BTC, ETH (EUR or USDC) | ≈ 1 bp |
| SOL, XRP | 3–5 bps |
| ADA, DOGE, LTC, ZEC | 12–21 bps |
| most other EUR/USDC books | 28 bps to several hundred |
| ETC, ENJ, DASH, COMP, IOTA, ZIL, QTUM (EUR) | unfillable in most snapshots |
| OKX USDT, the 10 largest assets | 1–4 bps |

Liquidity also varies by day. On 2026-05-13 the 400-level books of many EUR pairs held under 10k. On all comparison
assets at measured costs, Donchian on EUR drops to 0.42–0.48 (CU, B) and C to −0.05. On the selected universe:

| | Binance (A) | OKX, with X-Perps | OKX, without X-Perps |
|---|---|---|---|
| Donchian (CU) | 0.99 | 0.91 | 0.60 |
| RSI (C) | 1.04 | 1.00 | 0.92 |

Turnover is about 24 (Donchian) and 10 (RSI) notionals per asset-year. The break-even all-in cost per fill is
84–119 bps for Donchian and 133–200 bps for RSI at sleeve level.

**6. How much of the original universe the comparison represents.**

* USDT comparison: 39/40 assets, 87 % (Donchian) and 81 % (RSI) of the original asset-days.
* EUR comparison: 29/40 assets, 25 %.
* USDC comparison: 19/40 assets, 6 %.
* Selected universe: 8/40 assets (7 with matched history), 6.5 % of the asset-days, and 6.3 % (Donchian) and
  4.7 % (RSI) of A's original trades.

The signal-venue conclusion rests on the long USDT comparison. The EUR window only shows where thin books and currency
change it.

**7. Uncertainty.** On the EEA-tradeable book, the B − C interval half-width is 0.34 (Donchian) and 0.22 (RSI). The
overlap is too thin to resolve a ±0.10 Sharpe difference: about 30 and 13 years of overlap would be needed. On the
selected universe the half-width is about ±0.4. The USDC books (0.9 years) are uninformative on their own.

### Unresolved and next steps

* **Account-specific checks.** With the account's key, check `GET /api/v5/account/instruments` (are the 8 EUR books
  tradeable?) and the fee tier. Without an X-Perps account, Donchian keeps only about 0.6 Sharpe on OKX.
* **Measured costs are a sample.** Paper trading should log the book mid at each decision and the realised fill, to
  replace the 10-day estimate. Limit orders could save part of the 12–21 bps on ADA/DOGE/LTC/ZEC.
* **Liquidity re-check.** Repeat the book sample before adding assets. AAVE and NEAR already pass on the USDC book
  (about 19 bps). TRX, UNI and LINK miss the EUR threshold by 4–10 bps.
* **Binance dataset.** It is unchanged (fingerprints in the artifact) and remains the long-history research
  dataset. Signals there are interchangeable with OKX USDT signals.
* **Evidence status.** OKX prices were new to QuantForge, but the strategies, universe and calendar were selected
  earlier. The decision is about *where* to run frozen rules, not whether the rules work.
