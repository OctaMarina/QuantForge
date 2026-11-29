### What the evidence says (time bars, development period, base costs, sleeve portfolios across 40 assets)

**None of the six TradingView strategies earns paper trading.** The only spot cells that pass every pre-registered
development check and stay positive in the final window belong to two *reference* strategies:

| strategy | cell (spot view) | dev. sleeve Sharpe [95 % CI] | trades | assets profitable | high-cost Sharpe | final-window Sharpe |
|---|---|---|---|---|---|---|
| Donchian breakout | 4h (its native timeframe) | 1.35 [0.66, 2.03] | 2,748 | 75 % | 1.12 | 1.22 |
| RSI cross above | 1d (a timeframe transfer; on its native 4h the sleeve is −0.11) | 1.30 [0.73, 1.91] | 1,498 | 80 % | 1.15 | 0.78 |

Both verdicts are **exploratory**. These two strategies, the universe and the whole calendar were already used by
earlier QuantForge research, so the final window is a chronological check, not independent validation. Over the whole
evaluation window, restricting to the common history (from September 2021, when all 40 assets are live) lowers their
directional sleeve Sharpe from 1.27 to 0.94 (Donchian 4h) and from 1.08 to 0.65 (RSI 1d). The 2017-2021 bull market carries part of the full-history figure.

**Retain for a targeted experiment.**
* **OBV oscillator (new).** It is the only port with real signal. On daily bars the directional (long/short) sleeve
  passes every development check: Sharpe 0.89, 82 % of assets profitable, Holm-adjusted p 0.03. It is positive in the
  final window (0.43). The edge is the **long leg**: long sleeve 1.12, short sleeve −0.22. So the next step is the spot
  long/flat version on 1d, not a short-side test on perpetuals. That spot version reaches Sharpe 0.95 in development
  but fails the multiplicity test (adjusted p 0.20) and the drawdown floor (−57 %), and its final window is flat
  (−0.08). Against the catalog, a 50/50 blend with SuperTrend on 1d raises the sleeve Sharpe by +0.42 [−0.07, 0.91]
  (overlap 0.67, daily correlation 0.14). It adds nothing over RSI 1d (correlation 0.43, Δ −0.09). OBV's 30m and 1h
  versions lose heavily after costs.
* **TIS** (reference): passes the directional checks on 4h, but its spot 4h sleeve misses the multiplicity threshold
  (adjusted p 0.058) and its final window is ≈ 0 (0.08 directional, 0.13 spot). On daily bars it is year-concentrated.
* **SuperTrend** (reference): spot 4h sleeve 0.70 fails significance, breadth and the drawdown floor; final window 0.10.
  Its short leg is weak (0.10 at 4h), so there is no case for perpetual-futures validation.

**Deprioritize.**
* **Connors 3-day:** 0.27 on daily bars, its native timeframe, and negative everywhere else.
* **NR7ID:** negative on every timeframe; a 50/50 blend with Donchian lowers the sleeve Sharpe (Δ −0.17, interval
  below 0).
* **VWAP mean reversion:** the source's reward/risk rule admits only closes in a 0.1-ATR band, so it trades rarely
  (290 spot trades over 40 assets at 30m, 59 at 1h, none on 4h/1d) and loses (−0.47 directional at 30m, final −1.41).
* **Liquidity sweep:** −0.02 spot at 30m, its native timeframe; final −1.32.
* **Candle breakout:** −2.1 to −3.0; tens of thousands of short trades are eaten by costs.

None of them has a short leg with positive evidence, so no perpetual-futures validation is recommended.

**Volume and dollar bars (secondary family, reported only).** Donchian on daily-equivalent dollar and volume bars and
OBV on dollar bars at 1/day echo the time-bar results, but none passes the multiplicity test. Connors looks best on
volume bars at 6/day (development Sharpe 1.10), but the result does not survive the high-cost check (−0.18) and the
final window (−0.97). It is a cost-fragile hypothesis, not a candidate.

**Timeframes.** Positive evidence lives on 4h and 1d bars. At 30m and 1h only a few spot sleeves are positive at base
costs: Donchian 1h 0.60, SuperTrend 1h 0.33 and 30m 0.09, OBV 1h 0.24. Every one of them turns negative at high costs
(Donchian 1h −0.41, SuperTrend 1h −0.18, OBV 1h −1.22).

**EMA initialisation (Pine v6).** VWAP MR: no trade differs after the pre-roll. Sweep: 572 of 29,373 trades differ.
The differences come from indicator restarts at data breaks (QuantForge segment convention) and from the slow decay
of EMA200 on 1h/4h bars. The largest sleeve Sharpe change is 0.11 (4h spot, −0.09 → 0.02). The verdict is unchanged.

**Source-native runs (Pine rules with QuantForge execution).** These were used only to check the ports.
* Sweep (10,000 capital, 1 unit): its BTC runs open 1 BTC above the available funds (444 flagged entries).
* OBV (100,000 capital, 1 unit, margin 100): 4,407 unaffordable BTC entries and 2,289 margin-sensitive shorts.
* NR7ID (v2): 541 BTC entries have undocumented affordability.

These runs are capital-infeasible; the outcome TradingView would have produced there is unknown, and they play no
part in any recommendation.

### Verification limits

* **Fidelity is checked against documentation, not TradingView trade exports.** No TradingView trade export was
  available, so the ports are verified against TradingView's documentation and deterministic fixtures
  (`tests/strategies/test_pine_ports.py`).
* **Fixture-only checks.** The following were verified on fixtures only: HTF availability under `lookahead_off`,
  session membership by bar open time, New York DST, VWAP reset and warm-up, on-close fills and exit timing, bracket
  updates, reversals, the intrabar path and gap rules, and the 13:00 UTC reference candle.
* **Not emulated.**
  * Margin calls, rejection of unaffordable entries and quantity rounding (flagged instead).
  * The undocumented intrabar tie (open exactly mid-range): adverse level first, flagged.
  * TradingView's daily bars for the requested previous-day levels: rebuilt from the chart bars, so an incomplete
    first day is unknown.
  * TradingView has no data breaks: QuantForge restarts indicators and censors positions at each break.
* **Documentation conflicts.** The v6 manual and TradingView's v6 reference data disagree on default sizing; the
  manual was followed. The v2 account defaults are undocumented. The v6 EMA seed is ambiguous, so both seeds were run.
* **Volume and short-side assumptions.**
  * Binance spot base-asset volume is assumed to equal TradingView's BINANCE volume. It drives VWAP and the OBV
    oscillator.
  * Directional shorts are unfinanced spot-price diagnostics.
  * The spot view has no market-impact model beyond the fixed slippage.
