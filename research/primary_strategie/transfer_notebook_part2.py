"""Cells of Part II of binance_okx_strategy_transfer.ipynb: all ten primary strategies (imported by the builder)."""

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


# =====================================================================================================================
md(r"""
# Part II — all ten primary strategies

Part I answered the question for the two strategies advanced to paper trading. Part II asks the same two questions
for every strategy evaluated in `primary_strategy_evaluation.ipynb`, on its best-cell timeframe and spot
configuration (section P):

1. **Execution moves, signals stay:** B − A. Binance signals, now filled and marked on OKX.
2. **Signals move too:** C − B and CU − B. With execution held on the OKX book, the signals come from that book (C)
   or from OKX's USDT book (CU).

Every strategy keeps its original verdict. This part measures the **historical transfer across exchanges over
overlapping dates**, not the quality of a strategy and not the transfer of a meta-model.
""")

md(r"""
## 12. Decision rules: original, amended, and the rule for the eight added strategies

**Original rule (pre-registered for Part I, `transfer_config.py`).**

* *Signal source:* C is preferred unless B beats C by more than 0.10 Sharpe with the paired month-block interval
  excluding 0. The same test between CU and C decides whether the execution book supplies the signals.
* *Execution book:* the median measured 10k cost over all assets both EEA books share; EUR on ties within 2 bps.
* *Universe:* a live book with a median 10k cost of at most 25 bps over at least 12 snapshots.

**Amendments made after Part I's results** (section 10):

1. Execution book: the median over the assets eligible on either book.
2. Signal source, OKX-first: candidates in the order C ≻ CU ≻ B; choose the most preferred candidate that no
   less-preferred candidate beats by the rule.

**Rule applied to the eight added strategies, fixed here before any aggregate result for them was computed.** A
one-asset smoke test (ETH) was run first, to check the code.

* *Signal source:* amendment 2 (OKX-first), on the EUR book; the literal rule is reported beside it.
* *Execution book:* amendment 1, with each strategy's own cost estimate (below).
* *Universe:* as before. The 10k book cost is matched to the UTC hours at which the strategy actually fills (15-minute
  L2 snapshots), because intraday strategies trade at hours other than the 4h boundaries.
* *Transfer verdict* on a paired Sharpe difference d with interval [lo, hi], margin m = 0.10:

| interval | verdict |
|---|---|
| lo < −m and hi > +m | **insufficient evidence** (permits both material deterioration and material improvement) |
| lo > 0 | *material improvement* if d > m, else *improvement* |
| hi < 0 | *material deterioration* if d < −m, else *deterioration* |
| −m ≤ lo and hi ≤ +m | *equivalent (within ±0.10)* |
| otherwise | *no material deterioration* (lo ≥ −m) or *no material improvement* (hi ≤ +m) |

* *Transfer stability* combines B − A and C − B on the EUR book with exact-bar entry agreement on the same-quote
  (USDT) comparison:
  * **venue-sensitive** if either difference is significant;
  * **insufficient evidence** if both are *insufficient evidence*;
  * **stable** if neither is significant and same-quote agreement is at least 80 %;
  * **signals differ, no performance change detected** otherwise.
* *Strategy quality* is a separate column: A and C on the long same-quote window at identical costs, and the original
  verdict. *Positive on both venues* needs Sharpe ≥ 0.5 with the interval above 0 on both. *Negative on both
  venues* means Sharpe ≤ 0 on both. Anything else is *weak / mixed*.
""")

code(r"""
import gc
import transfer_extended as X
EXT = list(C.EXTENDED_BARS)
XL = C.EXTENDED_LABELS
display(pd.DataFrame({"Binance bars": {XL[s]: C.EXTENDED_BARS[s][0] for s in EXT},
                      "OKX bars": {XL[s]: C.EXTENDED_BARS[s][1] for s in EXT},
                      "matching tolerance (bars)": {XL[s]: C.EXTENDED_TOLERANCE_BARS[C.EXTENDED_BARS[s][0]] for s in EXT},
                      "tolerance (hours)": {XL[s]: C.EXTENDED_TOLERANCE_BARS[C.EXTENDED_BARS[s][0]] * 24 / C.EXTENDED_BARS[s][2]
                                            for s in EXT},
                      "spot configuration": {XL[s]: ", ".join(f"{k}={v}" for k, v in qt.strategy_info(s).spot_overrides.items())
                                             or "long-only rules (no adaptation)" for s in EXT},
                      "price levels translated in B / CU": {XL[s]: ", ".join(qt.PRICE_FEATURES[s]) or "none (close-based)"
                                                           for s in EXT}}))
print("verdict examples:", {f"[{lo:+.2f}, {hi:+.2f}]": X.classify_difference((lo + hi) / 2, lo, hi)
                            for lo, hi in ((-0.3, 0.3), (0.02, 0.4), (-0.05, 0.08), (-0.05, 0.3), (-0.4, -0.15))})
""")

# =====================================================================================================================
md(r"""
## 13. Inputs, timing and mechanics of every strategy

### 13.1 Data coverage of the intraday timeframes

The 30m and 1H OKX candles were downloaded like the 4H and `1Dutc` ones (same loader, same conventions: UTC bar
grid asserted, confirmed candles only, zero-volume candles kept as flat bars). The Binance 30m and 1h klines are the
existing QuantForge caches, read-only. The table repeats the coverage checks of section 2 for those timeframes.
""")

code(r"""
cov = []
for iv, ob in (("30m", "30m"), ("1h", "1H")):
    td = pd.Timedelta(iv)
    for a in C.ASSETS:
        bb = dict(qd.load_binance_bars([a], end=C.DATA_END, interval=iv, warmup_days=C.WARMUP_DAYS, update=False)).get(a)
        cov.append({"venue": "Binance", "quote": "USDT", "bar": iv, "asset": a, **H.coverage_row(bb, td)})
        for q in C.OKX_QUOTES:
            ob_ = dict(qd.load_okx_bars([a], end=C.DATA_END, quote=q, bar=ob, warmup_days=C.WARMUP_DAYS,
                                        update=False)).get(a)
            cov.append({"venue": "OKX", "quote": q, "bar": ob, "asset": a, **H.coverage_row(ob_, td)})
COV_INTRA = pd.DataFrame(cov)
del bb, ob_; gc.collect()
display(COV_INTRA.groupby(["venue", "quote", "bar"], sort=False).agg(
    assets=("bars", lambda s: int((s > 0).sum())), earliest=("first_bar", "min"), median_first=("first_bar", "median"),
    missing_bars=("missing_bars", "sum"), gap_episodes=("gap_episodes", "sum"), longest_gap_bars=("longest_gap_bars", "max"),
    zero_volume_bars=("zero_volume_bars", "sum"), median_traded_share=("traded_share", "median"),
    min_traded_share=("traded_share", "min")))
display(Markdown("**Traded share of the OKX intraday books** (bars with trades / bars on the grid), by asset:"))
display(COV_INTRA[COV_INTRA.venue == "OKX"].pivot_table(index="asset", columns=["quote", "bar"],
                                                       values="traded_share").reindex(C.ASSETS).round(2).T)
""")

md(r"""
### 13.2 When a decision becomes knowable and when its order can fill

The table is generated from each strategy's registered specification. The last two columns describe how B and CU
split the work between the signal and execution instruments (`quant_forge.strategy_testing.cross_venue_run`):

* indicators, entry candidates and signal-driven exits are computed on the signal instrument;
* those signals are aligned onto the execution bars by UTC bar start;
* every price level an order uses (stop, target, band) is computed on the signal instrument and translated into the
  execution instrument's price space with the ratio of the two closes on the decision bar;
* the strategy's own simulator then runs on the execution bars. Fills, stop and target triggers, position state and
  marks are the execution venue's.

A unit test checks that a venue quoting the same path ×0.9 yields the same trades at 0.9× the prices for all ten
strategies, which would fail if a price level were missed.
""")

code(r"""
MECH = []
for s in EXT:
    st_ = qs.get_strategy(s)
    cfg_ = st_.make_config(None, **X.spot_kwargs(s))
    ex_ = getattr(cfg_, "execution", "next_open")
    inputs = ["OHLC"] + (["volume"] if st_.volume_column(cfg_) else [])
    MECH.append({
        "strategy": XL[s],
        "inputs": " + ".join(inputs),
        "decision known": f"at the close of the {C.EXTENDED_BARS[s][0]} bar (bar end, UTC)",
        "earliest fill": ("the same close (Pine process_orders_on_close; fill at the decision instant)"
                          if ex_ == "signal_close" else "the next bar's open on the execution venue"),
        "exit rules": " | ".join(st_.spec.exit_rules)[:240],
        "resting orders evaluated on the execution venue": ", ".join(qt.PRICE_FEATURES[s]) or "none",
        "intrabar convention": ("Pine path: open first, then the nearer extreme; tie -> adverse level first (flagged)"
                                if qt.strategy_info(s).is_pine and qt.PRICE_FEATURES[s] else
                                "gap through a level fills at the open; stop before target when both are touched"
                                if s == "supertrend_regime_confluence" else "not applicable (close-based)"),
    })
display(pd.DataFrame(MECH).set_index("strategy"))
""")

md(r"""
### 13.3 Sessions, volume units and cost observations of the intraday strategies

* **Sessions and clocks.** SWEEP's 09:30–16:00 session and daily levels, VWAPMR's daily VWAP anchor and New York
  hour, and CANDLEBO's 13:00 UTC reference candle are all computed from bar *timestamps* (UTC; New York hour via
  `zoneinfo`). They are identical on both venues when the bars sit on the same UTC grid. The checks below confirm
  that every OKX 30m and 1H book has the bars these rules need.
* **Volume.** OBV, VWAP and SuperTrend's volume filter read base-currency volume. That is OKX's `vol` and Binance's
  `volume`: the same unit, but different traders. A thin book's volume is a different series, not a rescaled one.
* **Cost observations.** The 15-minute L2 snapshots of the 10 sample days cover every 30m and 1h boundary. They are
  observations from *those days*, not from the trade days. Every per-trade cost below is therefore an
  **estimate matched by hour of day**.
""")

code(r"""
chk = []
for q in C.OKX_QUOTES:
    for iv, ob, s in (("30m", "30m", "liquidity_sweep_vwap_reversal"), ("1h", "1H", "candle_breakout")):
        for a in C.ASSETS:
            ob_ = dict(qd.load_okx_bars([a], end=C.DATA_END, quote=q, bar=ob, warmup_days=C.WARMUP_DAYS,
                                        update=False)).get(a)
            bb = dict(qd.load_binance_bars([a], end=C.DATA_END, interval=iv, warmup_days=C.WARMUP_DAYS,
                                           update=False)).get(a)
            if ob_ is None or bb is None:
                continue
            minute = (ob_["bar_start"].dt.hour * 60 + ob_["bar_start"].dt.minute)
            status, reason = qt.compatibility(s, f"time_{iv}", ob_)
            days = ob_["bar_start"].dt.floor("D").nunique()
            ref = (minute == 13 * 60) & (ob_["volume"] > 0)
            sess = (minute >= 570) & (minute < 960)
            j = bb.set_index("bar_start")[["volume"]].join(ob_.set_index("bar_start")[["volume"]], rsuffix="_o", how="inner")
            chk.append({"quote": q, "bar": ob, "asset": a, "compatible": status == qt.COMPATIBLE,
                        "days with a traded 13:00 UTC bar" if ob == "1H" else "days with traded session bars":
                            (ref.groupby(ob_["bar_start"].dt.floor("D")).any().mean() if ob == "1H" else
                             (sess & (ob_["volume"] > 0)).groupby(ob_["bar_start"].dt.floor("D")).any().mean()),
                        "OKX / Binance base volume (sum over common bars)": float(j["volume_o"].sum() / j["volume"].sum())})
SESS = pd.DataFrame(chk)
del ob_, bb, j; gc.collect()
display(SESS.groupby(["quote", "bar"]).agg(books=("asset", "count"), all_compatible=("compatible", "all"),
                                           traded_13h_days=("days with a traded 13:00 UTC bar", "median"),
                                           traded_session_days=("days with traded session bars", "median"),
                                           median_volume_ratio=("OKX / Binance base volume (sum over common bars)", "median")).round(4))
""")

# =====================================================================================================================
md(r"""
## 14. Runs, and a check of the cross-venue mechanics

`transfer_extended.run_all` computes every (strategy, asset) digest in parallel (8 workers, cached on disk): A, B, C, CU
on each book, the currency chain on the EUR and USDC books, and A over its original evaluation window. It does this
for both zero-volume conventions. The first check below compares Part II's mechanics with Part I's for Donchian and
RSI. The generic cross-venue simulator should reproduce the trades of Part I's `rebase_trades` exactly for these
close-based strategies.
""")

code(r"""
t = time.time()
XD = X.run_all(EXT, n_jobs=C.EXTENDED_N_JOBS, verbose=True)                 # primary convention (flat bars)
XD_INV = X.run_all(EXT, empty_bars=C.EMPTY_BARS_SENSITIVITY, n_jobs=C.EXTENDED_N_JOBS, verbose=False)
print(f"digests loaded / computed in {(time.time() - t) / 60:.1f} min")
chk = []
for s in STRATS:                                                            # Donchian, RSI: Part I vs Part II
    for q in C.OKX_QUOTES:
        for r in RUNS[(s, q)]:
            bd = XD[s][r.asset]["books"].get(q)
            if not bd or not bd.get("in_comparison"):
                continue
            for v in ("A", "B", "C") + (("CU",) if q != "USDT" else ()):
                old = r.trades[v]
                old = old[(old.entry_time >= r.window[0]) & (old.entry_time < r.window[1])]
                new = bd["trades"][v]
                same = (len(old) == len(new) and (old.entry_time.values == new.entry_time.values).all()
                        and np.allclose(old.entry_price.to_numpy(float), new.entry_price.to_numpy(float)))
                chk.append({"strategy": LBL[s], "book": q, "variant": v, "asset": r.asset, "identical": same,
                            "trades Part I": len(old), "trades Part II": len(new)})
CHK = pd.DataFrame(chk)
display(CHK.groupby(["strategy", "book", "variant"]).agg(assets=("asset", "count"), identical=("identical", "mean"),
                                                         trades_I=("trades Part I", "sum"), trades_II=("trades Part II", "sum")))
print("all identical:", bool(CHK.identical.all()))
""")

code(r"""
amb = []
for s in EXT:
    for q in ("EUR", "USDT"):
        for v in ("A", "B", "C", "CU"):
            tr = [bd["trades"][v] for bd in X.book_digests(XD[s], q).values() if v in bd["trades"]]
            if not tr:
                continue
            tt = pd.concat(tr)
            br = tt["exit_reason"].isin(X.BRACKET_EXITS)
            amb.append({"strategy": XL[s], "book": q, "variant": v, "trades": len(tt), "stop/target exits": int(br.sum()),
                        "ambiguous intrabar (both levels in one bar)": int(tt["ambiguous_intrabar"].sum())})
AMB = pd.DataFrame(amb)
display(Markdown("**Trades exited by a resting stop / target, and trades whose bar touched both levels** (the OHLC "
                 "order is unknown there; the simulator's documented convention decides):"))
display(AMB[AMB["stop/target exits"] > 0].pivot_table(index=["strategy", "book"], columns="variant",
        values=["stop/target exits", "ambiguous intrabar (both levels in one bar)"], aggfunc="sum").fillna(0).astype(int))
""")

# =====================================================================================================================
md(r"""
## 15. Signals and trades: what changes on each venue

Two signal lists are compared on every book: Binance's (the signals of A and B) and the book's own (C). The shares
below are of distinct signal events, pooled over the assets of each comparison.

* **Exact** means the same bar on both venues.
* **Within tolerance** adds pairs within ±12 h (4h), ±2 days (1d) or ±6 h (30m and 1h), fixed in section 12.
* **Venue-exclusive** signals have no partner within the tolerance.
* A signal at a time where the other venue had **no bar**, or only a **bar without trades**, is a missing observation,
  not a genuine absence of a signal. It is counted apart.
""")

code(r"""
rows = []
for s in EXT:
    for q in ("EUR", "USDC", "USDT"):
        bd = X.book_digests(XD[s], q)
        if not bd:
            continue
        days = sum((d["window"][1] - d["window"][0]).days for d in bd.values())
        sig = {k: sum(d["signals"][k] for d in bd.values()) for k in ("Binance", "OKX")}
        ms, mt = X.match_summary(XD[s], q, "match_signals"), X.match_summary(XD[s], q, "match_trades")
        ex = X.exit_agreement(XD[s], q)
        rows.append({"strategy": XL[s], "book": q, "assets": len(bd), "asset-years": days / 365,
                     "first window start": min(d["window"][0] for d in bd.values()).date(),
                     "signals / asset-yr Binance": sig["Binance"] / (days / 365), "signals / asset-yr OKX": sig["OKX"] / (days / 365),
                     "signal events": ms["events"], "exact": ms["exact"], "within tolerance": ms["within tolerance"],
                     "Binance only": ms["Binance only"], "OKX only": ms["OKX only"],
                     "OKX bar without trades": ms["OKX: bar without trades"], "OKX no bar": ms["OKX: no bar"],
                     "Binance no bar / no trades": ms["Binance: no bar"] + ms["Binance: bar without trades"],
                     "entries exact": mt["exact"], "entries within tol.": mt["within tolerance"],
                     "same exit (same-bar entries)": ex["same exit"],
                     **{f"trades {v}": (sum(len(d["trades"][v]) for d in bd.values() if v in d["trades"])
                                        if any(v in d["trades"] for d in bd.values()) else np.nan)
                        for v in ("A", "B", "C", "CU")}})
XSIG = pd.DataFrame(rows)
for q in ("EUR", "USDT", "USDC"):
    display(Markdown(f"**OKX {q} book**" + (" (same quote: the pure venue effect)" if q == "USDT" else
                                             " (EEA-tradeable)")))
    display(XSIG[XSIG.book == q].drop(columns="book").set_index("strategy").round(3))
""")

# =====================================================================================================================
md(r"""
## 16. Net performance of A, B, C and CU at identical costs

Every variant pays 12 bps per fill (fee-like), so only signals and prices differ. Trades have a fixed notional of
10,000 in the execution book's quote currency, and the sleeve is the equal-weight average of the live assets. The
paired intervals resample whole calendar months, identically for all variants. **B − A** is the effect of moving
execution with the signals held fixed. **C − B** and **CU − B** are the effect of moving the signals with execution
held on the OKX book.
""")

code(r"""
XPERF, XPAIR = [], []
PAIRS_X = [("B", "A"), ("C", "B"), ("CU", "B"), ("C", "CU"), ("C", "A")]
for s in EXT:
    for q in ("EUR", "USDC", "USDT"):
        if not X.book_digests(XD[s], q):
            continue
        for v in ("A", "B", "C", "CU"):
            if q == "USDT" and v == "CU":
                continue
            XPERF.append({"strategy": XL[s], "book": q, "variant": v, **X.sleeve_row(XD[s], q, v)})
        pt = X.paired(XD[s], q, [p for p in PAIRS_X if not (q == "USDT" and "CU" in p)]).reset_index()
        XPAIR.append(pt.assign(strategy=XL[s], book=q))
XPERF = pd.DataFrame(XPERF)
XPAIR = pd.concat(XPAIR, ignore_index=True)
show = ["assets", "days", "trades", "ann_return", "sharpe", "sharpe_lo", "sharpe_hi", "max_dd"]
for q in ("EUR", "USDT", "USDC"):
    display(Markdown(f"**OKX {q} book: sleeve Sharpe by variant** (identical costs)"))
    display(XPERF[XPERF.book == q].pivot_table(index="strategy", columns="variant", values="sharpe", sort=False)
            .reindex([XL[s] for s in EXT]).round(2))
    display(Markdown(f"**OKX {q} book: paired differences and verdicts**"))
    display(XPAIR[XPAIR.book == q].set_index(["strategy", "comparison"])[["Δ Sharpe", "CI low", "CI high", "days", "verdict"]].round(3))
display(Markdown("**Net return, Sharpe and drawdown per variant** (EUR book):"))
display(XPERF[XPERF.book == "EUR"].set_index(["strategy", "variant"])[show + ["ambiguous_intrabar"]].round(3))
""")

code(r"""
fig, axes = plt.subplots(2, 5, figsize=(17, 6.4))
for ax, s in zip(axes.ravel(), EXT):
    for v in ("A", "B", "C", "CU"):
        x = X.sleeve(XD[s], "EUR", v)
        if len(x):
            ax.plot(x.index, x.cumsum(), color=COL[v], lw=1.2 if v in ("B", "C") else 0.9, ls="--" if v == "CU" else "-",
                    label=v)
    ax.axhline(0, color="#bdbdbd", lw=0.6)
    ax.set_title(XL[s], loc="left", fontsize=9)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("EUR book (2024-03 → 2026-11), identical costs: cumulative sleeve return of A, B, C, CU", x=0.01, ha="left")
fig.tight_layout(); plt.show()
""")

md(r"""
### 16.1 Sensitivity: zero-volume bars as segment breaks

The same comparison with the Binance-kline rule for OKX bars without trades. On thin books this restarts the
indicators of C and CU often, and B's fills wait for a traded bar.
""")

code(r"""
sens = []
for s in EXT:
    for q in ("EUR", "USDT"):
        for name, D_ in (("flat bars (primary)", XD), ("segment breaks", XD_INV)):
            if not X.book_digests(D_[s], q):
                continue
            pt = X.paired(D_[s], q, [("B", "A"), ("C", "B")])
            row = {"strategy": XL[s], "book": q, "convention": name,
                   **{f"Sharpe {v}": X.sleeve_row(D_[s], q, v, ci=False)["sharpe"] for v in ("A", "B", "C")}}
            for comp in pt.index:
                row[comp] = f"{pt.loc[comp, 'Δ Sharpe']:+.2f} [{pt.loc[comp, 'CI low']:+.2f}, {pt.loc[comp, 'CI high']:+.2f}]"
                row[f"{comp} verdict"] = pt.loc[comp, "verdict"]
            sens.append(row)
display(pd.DataFrame(sens).set_index(["strategy", "book", "convention"]).round(2))
""")

# =====================================================================================================================
md(r"""
## 17. Is a difference carried by one asset or one period?

For B − A and C − B on the EUR and USDT books:

* **leave-one-asset-out:** the range of the Sharpe difference with each asset removed in turn, and the asset whose
  removal moves it most;
* **largest-gap asset:** the share of the summed daily sleeve gap that comes from the asset with the largest
  contribution;
* **largest-gap year:** the same share for the calendar year with the largest contribution.

The flag is computed only for differences that are significant (an improvement or a deterioration in section 16).
For those, a difference counts as carried by one asset when a single asset supplies more than half of the gap, or
when removing one asset changes its sign. It counts as carried by one year when one year supplies more than two
thirds: the EUR window spans only three calendar years, so half would be expected by chance. Differences close to
zero are not flagged, because shares of a gap near zero are meaningless.
""")

code(r"""
inf = []
for s in EXT:
    for q in ("EUR", "USDT"):
        for x_, y_ in (("B", "A"), ("C", "B")):
            r = X.influence(XD[s], q, x_, y_)
            if r:
                inf.append({"strategy": XL[s], "book": q, "difference": f"{x_} − {y_}", **r})
XINF = pd.DataFrame(inf)
verd = XPAIR.set_index(["strategy", "book", "comparison"])["verdict"]
XINF["verdict"] = [verd.get((r.strategy, r.book, r.difference), "") for r in XINF.itertuples()]
signif = XINF["verdict"].isin(["material improvement", "improvement", "material deterioration", "deterioration"])
one_asset = (XINF["largest asset share of |gap|"] > 0.5) | (np.sign(XINF["LOO min"]) != np.sign(XINF["LOO max"]))
one_year = XINF["largest year share of |gap|"] > 2 / 3
XINF["carried by"] = np.where(~signif, "n/a (not significant)",
                              np.where(one_asset & one_year, "one asset and one year",
                                       np.where(one_asset, "one asset", np.where(one_year, "one year", "broad"))))
display(XINF.set_index(["strategy", "book", "difference"]).round(3))
""")

# =====================================================================================================================
md(r"""
## 18. Venue costs and fill delays

**Costs matched to fill hours.** For every trade fill on an OKX book, the 10k market-order cost is the median of that
instrument's 15-minute L2 snapshots at the same UTC hour, over the 10 sample days. Unfillable snapshots count as
unaffordable, and costs are capped at 500 bps. A trade on Binance (A) pays the asset's cost in the current Binance
snapshot. Both are **estimates**: neither venue's book is observed on the trade days. The scenarios are those of
section 6. Fees are 10 bps (Binance), 10 bps (OKX with an X-Perps account) or 35 bps (OKX without one), plus the
book cost. Because profit is linear in a fee-like cost under fixed notional, every scenario recombines the cached
runs exactly.
""")

code(r"""
from transfer_warm_cache import book_tasks
BK15 = pd.concat([H.book_snapshots(inst, day, step_minutes=15) for inst, day in book_tasks()], ignore_index=True)
BK15["asset"], BK15["quote"] = BK15.inst.str.split("-").str[0], BK15.inst.str.split("-").str[1]
BK15["unfillable"] = BK15[["buy_cost_bps", "sell_cost_bps"]].isna().any(axis=1)
BK15["cost_bps"] = BK15[["buy_cost_bps", "sell_cost_bps"]].mean(axis=1).where(~BK15.unfillable, np.inf)
BK15["hour"] = BK15.ts.dt.hour
HOURLY = BK15.groupby(["quote", "asset", "hour"]).cost_bps.median().clip(upper=COST_CAP)
INSTMED = BK15.groupby(["quote", "asset"]).cost_bps.median().clip(upper=COST_CAP)
print(f"{BK15.inst.nunique()} books, {len(BK15):,} snapshots at 15-minute spacing; "
      f"unfillable share {BK15.unfillable.mean():.1%}")
prof = BK15[BK15.asset.isin(["BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "LTC", "ZEC"])].groupby(["quote", "hour"]).cost_bps.median().unstack("quote")
display(Markdown("**Median 10k cost by UTC hour** (the 8 assets selected in Part I; bps):"))
display(prof.round(1).T)


HOURLY_D, INSTMED_D, QMED_D = HOURLY.to_dict(), INSTMED.to_dict(), qmed.to_dict()


def fill_cost(q, a, times):
    # mean hour-matched book cost of a list of fill times on book q (fallbacks: instrument median, quote median)
    base = INSTMED_D.get((q, a), QMED_D.get(q, np.nan))
    if not len(times):
        return float(base)
    hc = pd.Series(pd.DatetimeIndex(times).hour).value_counts()
    c = np.array([HOURLY_D.get((q, a, h), base) for h in hc.index], float)
    return float(np.nansum(np.minimum(c, COST_CAP) * hc.to_numpy()) / hc.sum())


XCOST = {}                                     # (strategy, book, variant, asset) -> book cost per fill (bps)
for s in EXT:
    for q in ("EUR", "USDC", "USDT"):
        for a, bd in X.book_digests(XD[s], q).items():
            for v, tr in bd["trades"].items():
                e, x_ = X.market_fill_times(tr)
                fills = pd.concat([tr["entry_time"], tr["exit_time"].dropna()])
                XCOST[(s, q, v, a)] = (COST_BIN.get(a, C.BASE_SLIPPAGE_BPS) if v == "A" else
                                       fill_cost(q if v != "CUSD" else "USDT", a, fills))


def scen_cost(s, q, name):
    if name == "identical 10+2":
        return lambda v, a: 12.0
    fee = C.FEES_BPS["okx_eea_xperps_taker"] if name == "OKX with X-Perps" else C.FEES_BPS["okx_eea_plain_taker"]
    return lambda v, a: (C.FEES_BPS["binance_regular_taker"] + XCOST[(s, q, v, a)] if v == "A"
                         else fee + XCOST.get((s, q, v, a), qmed.get(q, np.nan)))


XSCEN, XSCEN_PAIR = [], []
for s in EXT:
    for q in ("EUR", "USDC"):
        if not X.book_digests(XD[s], q):
            continue
        for name in ("identical 10+2", "OKX with X-Perps", "OKX without X-Perps"):
            f = scen_cost(s, q, name)
            for v in ("A", "B", "C", "CU"):
                XSCEN.append({"strategy": XL[s], "book": q, "scenario": name, "variant": v,
                              **X.sleeve_row(XD[s], q, v, f, ci=False)})
            pt = X.paired(XD[s], q, [("B", "A"), ("C", "B"), ("CU", "B")], f)
            for comp in pt.index:
                XSCEN_PAIR.append({"strategy": XL[s], "book": q, "scenario": name, "comparison": comp,
                                   **pt.loc[comp, ["Δ Sharpe", "CI low", "CI high", "verdict"]].to_dict()})
XSCEN, XSCEN_PAIR = pd.DataFrame(XSCEN), pd.DataFrame(XSCEN_PAIR)
display(Markdown("**Sharpe by cost scenario, all assets of each comparison** (EUR book):"))
display(XSCEN[XSCEN.book == "EUR"].pivot_table(index=["strategy", "scenario"], columns="variant", values="sharpe",
                                               sort=False).round(2))
be = []
for s in EXT:
    for v in ("A", "B", "C", "CU"):
        p0, p10 = X.panel(XD[s], "EUR", v, lambda v_, a: 0.0), X.panel(XD[s], "EUR", v, lambda v_, a: 10.0)
        if len(p0.columns):
            r0, r10 = p0.mean(axis=1).dropna(), p10.mean(axis=1).dropna()
            slope = (r10 - r0).mean() / 10
            be.append({"strategy": XL[s], "variant": v, "break-even cost per fill (bps)": -r0.mean() / slope if slope < 0 else np.nan,
                       "gross Sharpe (0 bps)": qt.sharpe(r0.to_numpy())})
display(Markdown("**Break-even all-in cost per fill and gross Sharpe** (EUR window, all comparison assets):"))
display(pd.DataFrame(be).pivot_table(index="strategy", columns="variant", values=["break-even cost per fill (bps)",
                                     "gross Sharpe (0 bps)"], sort=False).round(1))
""")

md(r"""
### 18.1 Fill timing on the EUR book

The market-order fills of every variant on the EUR window are moved 1 and 5 minutes after the decision, using each
venue's 1-minute candles. Stop and target fills keep their level. Costs are identical. For SWEEP, whose entry fills at
the signal close itself, this is the measure of how optimistic that convention is.
""")

code(r"""
from joblib import Parallel, delayed
need = {}
for s in EXT:
    for a, bd in X.book_digests(XD[s], "EUR").items():
        for v in ("A", "B", "C", "CU"):
            if v not in bd["trades"]:
                continue
            e, x_ = X.market_fill_times(bd["trades"][v])
            k = ("Binance", f"{a}USDT") if v == "A" else ("OKX", f"{a}-EUR")
            need.setdefault(k, set()).update(pd.concat([e, x_]))
print("fill times to price:", sum(len(v) for v in need.values()), "on", len(need), "instruments")
MINUTES = {k: H.minute_fills(k[0], k[1], sorted(t)) for k, t in need.items()}
miss = {k: int(m["close_1m"].isna().sum()) for k, m in MINUTES.items()}
print("fill times without a 1-minute candle (kept at the bar open):", sum(miss.values()))
jobs, keys = [], []
for s in EXT:
    for a, bd in X.book_digests(XD[s], "EUR").items():
        for d in C.FILL_DELAYS_MIN:
            tr, mn = {}, {}
            for v in ("A", "B", "C", "CU"):
                if v not in bd["trades"]:
                    continue
                t_ = bd["trades"][v].copy()
                t_.attrs["window"] = bd["window"]
                tr[v] = t_
                k = ("Binance", f"{a}USDT") if v == "A" else ("OKX", f"{a}-EUR")
                mn[v] = MINUTES[k][f"close_{d}m"].dropna()
            jobs.append(delayed(X.delay_daily)(s, a, "EUR", tr, mn))
            keys.append((s, a, d))
res = Parallel(n_jobs=C.EXTENDED_N_JOBS, backend="loky")(jobs)
DELAYED = {k: r for k, r in zip(keys, res)}
rows = []
for s in EXT:
    for d in (0,) + tuple(C.FILL_DELAYS_MIN):
        for v in ("A", "B", "C", "CU"):
            if d == 0:
                x = X.sleeve(XD[s], "EUR", v, lambda v_, a: 12.0)          # bar-open fills (fee-like 12 bps)
            else:
                cols = {a: DELAYED[(s, a, d)][v] for a in X.book_digests(XD[s], "EUR") if v in DELAYED.get((s, a, d), {})}
                x = pd.DataFrame(cols).mean(axis=1).dropna() if cols else pd.Series(dtype=float)
            if len(x):
                rows.append({"strategy": XL[s], "fill": "bar open" if d == 0 else f"+{d} min", "variant": v,
                             "sharpe": qt.sharpe(x.to_numpy()), "ann_return": x.mean() * 365})
XDELAY = pd.DataFrame(rows)
display(XDELAY.pivot_table(index=["strategy", "fill"], columns="variant", values="sharpe", sort=False).round(2))
""")

# =====================================================================================================================
md(r"""
## 19. Currency: translation, EUR-book basis and signal currency for every strategy

The chain of section 7 applied to all ten strategies, at identical costs, on the EUR-window assets (and on the USDC
books). **TR − CUSD** is the FX translation of identical trades. **CU − TR** is the EUR (or USDC) book's basis to the
translated USDT book. **C − CU** is the effect of computing the signals on the book's own prices. Each step is
visible separately from execution costs (section 18) and from signal differences (section 15).
""")

code(r"""
cur = []
for s in EXT:
    for q in ("EUR", "USDC"):
        if not X.book_digests(XD[s], q):
            continue
        pt = X.paired(XD[s], q, [("TR", "CUSD"), ("CU", "TR"), ("C", "CU")])
        row = {"strategy": XL[s], "book": q, **{f"Sharpe {v}": X.sleeve_row(XD[s], q, v, ci=False)["sharpe"]
                                                  for v in ("CUSD", "TR", "CU", "C")}}
        for comp in pt.index:
            row[comp] = f"{pt.loc[comp, 'Δ Sharpe']:+.2f} [{pt.loc[comp, 'CI low']:+.2f}, {pt.loc[comp, 'CI high']:+.2f}]"
        cur.append(row)
XCUR = pd.DataFrame(cur)
display(XCUR.set_index(["strategy", "book"]).round(2))
""")

# =====================================================================================================================
md(r"""
## 20. Representative trades

For each of the eight added strategies, the A/C trade pair (or exclusive trade) with the largest P&L difference per
10,000 on the EUR book, at identical costs. The row shows the UTC decision times on both venues, the fill prices, the
exit reasons and the strategy's own indicator values on that bar on both venues, which is why the variants diverged.
""")

code(r"""
KEYF = {"tis_btc_momentum_confluence": ["atr_value"], "supertrend_regime_confluence": ["st_direction", "st_band", "adx_value"],
        "obv_oscillator": ["obv_ema1", "obv_ema2"], "connors_3day_high_low": ["sma_trend", "sma_fast"],
        "nr7_inside_day_long": ["bar_range", "sma_change"], "vwap_mean_reversion_2candle": ["vwap", "lower_band", "lower_stop"],
        "liquidity_sweep_vwap_reversal": ["prev_day_low", "vwap", "ema_value"], "candle_breakout": ["range_high", "range_low"]}
rep = []
for s in EXT:
    if s in STRATS:
        continue
    best = None
    for a, bd in X.book_digests(XD[s], "EUR").items():
        ta, tc = bd["trades"]["A"], bd["trades"]["C"]
        m = qt.match_signals(ta.decision_time, tc.decision_time, bar=X.bar_td(s),
                             tolerance=C.EXTENDED_TOLERANCE_BARS[C.EXTENDED_BARS[s][0]], labels=("A", "C"))
        ia, ic = ta.set_index("decision_time"), tc.set_index("decision_time")
        for r in m.itertuples():
            ra = ia.loc[r.time_A] if pd.notna(r.time_A) else None
            rc = ic.loc[r.time_C] if pd.notna(r.time_C) else None
            ret = lambda t: (t.exit_price / t.entry_price - 1) if (t is not None and t.trade_status == "closed") else 0.0
            dp = 1e4 * (ret(rc) - ret(ra))
            if best is None or abs(dp) > abs(best["Δ gross P&L per 10k (C − A)"]):
                best = {"strategy": XL[s], "asset": a, "pairing": r.category, "A decision": r.time_A, "C decision": r.time_C,
                        "A fill in → out": f"{ra.entry_price:.6g} → {ra.exit_price:.6g} ({ra.exit_reason})" if ra is not None else "",
                        "C fill in → out": f"{rc.entry_price:.6g} → {rc.exit_price:.6g} ({rc.exit_reason})" if rc is not None else "",
                        "Δ gross P&L per 10k (C − A)": dp, "_t": r.time_A if pd.notna(r.time_A) else r.time_C}
    if best is None:
        continue
    b_ = X.load_bars(s, best["asset"])
    ib, io = H.indicator_series(b_["bin"], s), H.indicator_series(b_["EUR"], s)
    t_ = best.pop("_t")
    for f in KEYF[s]:
        best[f"{f}: Binance / OKX EUR"] = (f"{ib[f].get(t_, np.nan):.5g} / {io[f].get(t_, np.nan):.5g}"
                                           if f in ib and f in io else "")
    best["close: Binance / OKX EUR"] = f"{ib['close'].get(t_, np.nan):.6g} / {io['close'].get(t_, np.nan):.6g}"
    rep.append(best)
    del b_, ib, io
XREP = pd.DataFrame(rep)
display(XREP.set_index("strategy").T)
""")

# =====================================================================================================================
md(r"""
## 21. Identical history and the share of the original universe

For each strategy the original reference is A over the evaluation window of `primary_strategy_evaluation.ipynb`: 40
assets, each from its first bar + 90 days to the data end, at identical costs. The OKX comparisons cover the part
of it shown below.
""")

code(r"""
fr = []
for s in EXT:
    full_days = sum(d["full"]["days"] for d in XD[s].values() if d["full"])
    full_tr = sum(d["full"]["trades"] for d in XD[s].values() if d["full"])
    full_s = pd.DataFrame({a: d["full"]["daily"] for a, d in XD[s].items() if d["full"]}).mean(axis=1).dropna()
    for q in ("USDT", "EUR", "USDC"):
        bd = X.book_digests(XD[s], q)
        days = sum((d["window"][1] - d["window"][0]).days for d in bd.values())
        n_a = sum(len(d["trades"]["A"]) for d in bd.values())
        fr.append({"strategy": XL[s], "comparison": f"OKX {q}", "assets": f"{len(bd)} / {len(C.ASSETS)}",
                   "asset-days": days / full_days if full_days else np.nan,
                   "A trades": n_a / full_tr if full_tr else np.nan,
                   "A Sharpe (window, 12 bps)": X.sleeve_row(XD[s], q, "A", ci=False)["sharpe"],
                   "A Sharpe (original window)": qt.sharpe(full_s.to_numpy())})
XFRAC = pd.DataFrame(fr)
display(XFRAC.set_index(["strategy", "comparison"]).round(3))
""")

# =====================================================================================================================
md(r"""
## 22. Decision table

One row per strategy. **Transfer stability** and **strategy quality** are separate columns, defined in section 12. A
strategy can transfer stably and still be poor on both exchanges.

* *Eligible universe* uses the EUR book with the strategy's fill-hour-matched cost.
* *Net on the eligible universe* is the selected signal source against A at OKX X-Perps costs, on the eligible
  assets that have a matched EUR window.
* Signals follow the amended OKX-first rule, with the literal rule in brackets.
""")

code(r"""
dec = []
XDEC = {}
SNAPS = BK15.inst.value_counts().to_dict()
for s in EXT:
    q = "EUR"
    pt = X.paired(XD[s], q, [("B", "A"), ("C", "B"), ("CU", "B"), ("C", "CU")])
    lit, amd = X.okx_first_choice(pt, q)
    ptu = X.paired(XD[s], "USDT", [("B", "A"), ("C", "B")])
    agree_usdt = X.match_summary(XD[s], "USDT")["exact"]
    agree_eur = X.match_summary(XD[s], q)
    v = lambda comp: pt.loc[comp, "verdict"] if comp in pt.index else "not estimable"
    fmt = lambda t, comp: (f"{t.loc[comp, 'Δ Sharpe']:+.2f} [{t.loc[comp, 'CI low']:+.2f}, {t.loc[comp, 'CI high']:+.2f}]"
                           if comp in t.index else "n/a")
    sig_ = lambda vv: vv in ("material improvement", "improvement", "material deterioration", "deterioration")
    if sig_(v("B − A")) or sig_(v("C − B")):
        stab = "venue-sensitive"
    elif v("B − A") == "insufficient evidence" and v("C − B") == "insufficient evidence":
        stab = "insufficient evidence"
    elif agree_usdt >= 0.8:
        stab = "stable"
    else:
        stab = "signals differ, no performance change detected"
    ra, rc = X.sleeve_row(XD[s], "USDT", "A"), X.sleeve_row(XD[s], "USDT", "C")
    if min(ra["sharpe"], rc["sharpe"]) >= 0.5 and min(ra["sharpe_lo"], rc["sharpe_lo"]) > 0:
        qual = "positive on both venues"
    elif max(ra["sharpe"], rc["sharpe"]) <= 0:
        qual = "negative on both venues"
    else:
        qual = "weak / mixed"
    # eligible universe on the EUR book with the strategy's fill-hour-matched cost
    fills_h = pd.concat([pd.concat([bd["trades"]["C"]["entry_time"], bd["trades"]["C"]["exit_time"].dropna()])
                         for bd in X.book_digests(XD[s], q).values()] or [pd.Series(dtype="datetime64[ns, UTC]")])
    hours = pd.DatetimeIndex(fills_h).hour.value_counts(normalize=True)
    cost_h = lambda qq, a: (sum(w * HOURLY_D.get((qq, a, h), INSTMED_D.get((qq, a), np.inf)) for h, w in hours.items())
                            if len(hours) else INSTMED_D.get((qq, a), np.inf))
    # execution book: amended statistic with this strategy's fill-hour-matched costs (EUR on ties within 2 bps)
    sh_ = [a for a in C.ASSETS if SNAPS.get(f"{a}-EUR", 0) and SNAPS.get(f"{a}-USDC", 0)]
    either = [a for a in sh_ if min(cost_h("EUR", a), cost_h("USDC", a)) <= C.MAX_BOOK_COST_BPS]
    med_e = np.median([cost_h("EUR", a) for a in either]) if either else np.inf
    med_u = np.median([cost_h("USDC", a) for a in either]) if either else np.inf
    book_s = "EUR" if med_e <= med_u + 2.0 else "USDC"
    elig, excl = [], {}
    for a in C.ASSETS:
        inst = f"{a}-{book_s}"
        if inst not in U.index or U.loc[inst, "state"] != "live":
            excl[a] = "no live book"
            continue
        n_snap = int(SNAPS.get(inst, 0))
        if n_snap < C.MIN_BOOK_SNAPSHOTS:
            excl[a] = "too few snapshots"
            continue
        c_ = cost_h(book_s, a)
        if not c_ <= C.MAX_BOOK_COST_BPS:
            excl[a] = f"{c_:.0f} bps" if np.isfinite(c_) else "unfillable"
            continue
        elig.append(a)
    net = XSCEN[(XSCEN.strategy == XL[s]) & (XSCEN.book == q) & (XSCEN.scenario == "OKX with X-Perps")].set_index("variant")
    fx_ = scen_cost(s, q, "OKX with X-Perps")
    vp = XSCEN_PAIR[(XSCEN_PAIR.strategy == XL[s]) & (XSCEN_PAIR.book == q) & (XSCEN_PAIR.scenario == "OKX with X-Perps")
                    ].set_index("comparison")
    fmt_v = lambda comp: (f"{vp.loc[comp, 'Δ Sharpe']:+.2f} [{vp.loc[comp, 'CI low']:+.2f}, {vp.loc[comp, 'CI high']:+.2f}]: "
                          f"{vp.loc[comp, 'verdict']}" if comp in vp.index else "n/a")
    code_of = {"Binance X-USDT": "B", "OKX X-USDT": "CU"}.get(amd, "C")
    # net results on the eligible universe (assets with a matched EUR window), OKX X-Perps costs
    el_bd = X.book_digests(XD[s], q, elig)
    sel_net = X.sleeve_row(XD[s], q, code_of, fx_, assets=elig) if el_bd else {}
    a_net = X.sleeve_row(XD[s], q, "A", fx_, assets=elig) if el_bd else {}
    pe = X.paired(XD[s], q, [("B", "A"), (code_of, "A")] if code_of != "B" else [("B", "A")], fx_, assets=elig) \
        if el_bd else pd.DataFrame()
    # overlap of the trades that would be taken (selected signal source) with Binance's trades
    agree_sel = (X.match_summary(XD[s], "USDT", "match_trades")["exact"] if code_of == "CU" else
                 1.0 if code_of == "B" else X.match_summary(XD[s], q, "match_trades")["exact"])
    unc = []
    if v("C − B") == "insufficient evidence" or v("B − A") == "insufficient evidence":
        unc.append("EUR overlap too short to resolve ±0.10")
    if agree_eur["exact"] < 0.6:
        unc.append(f"EUR-book signals differ ({agree_eur['exact']:.0%} exact)")
    if s in ("vwap_mean_reversion_2candle",):
        unc.append("very few trades (spot 290 < 300 in the source study)")
    if qt.PRICE_FEATURES[s]:
        unc.append("intrabar order of stops/targets from OHLC")
    if C.EXTENDED_BARS[s][0] in ("30m", "1h"):
        unc.append("book costs at fill hours are sample-day estimates")
    unc.append("fee tier (10 vs 35 bps)")
    if qual == "negative on both venues":
        impl = "not a meta-labeling candidate: the primary edge is negative on both venues"
    elif qual == "weak / mixed" and REC_EVAL.loc[s, "verdict"] == "deprioritize":
        impl = "low priority: weak on both venues and deprioritized; meta-labeling cannot be judged on transfer alone"
    else:
        same_set = agree_sel >= 0.8
        impl = (f"the trades it would take (signals from {amd}) match Binance's entries on {agree_sel:.0%} of signals: "
                + ("largely the same trade set, so Binance's long history can supply training labels, but the "
                   "meta-model's own transfer must be tested on OKX-signalled trades"
                   if same_set else
                   "a different trade set, so labels must come from the signalling venue (short OKX history) and "
                   "the meta-model must be evaluated there")
                + "; labels must include OKX EUR execution costs, which reverse the identical-cost gains")
    row = {"strategy": XL[s], "original verdict": REC_EVAL.loc[s, "verdict"],
           "execution moves (B − A, EUR)": (f"identical costs {fmt(pt, 'B − A')}: {v('B − A')}; "
                                             f"venue costs (X-Perps) {fmt_v('B − A')}"),
           "signals move (C − B / CU − B, EUR)": f"C {fmt(pt, 'C − B')}: {v('C − B')}; CU {fmt(pt, 'CU − B')}: {v('CU − B')}",
           "same-quote check (USDT)": (f"B − A {fmt(ptu, 'B − A')}: {ptu.loc['B − A', 'verdict'] if 'B − A' in ptu.index else 'n/a'}; "
                                       f"C − B {fmt(ptu, 'C − B')}: {ptu.loc['C − B', 'verdict'] if 'C − B' in ptu.index else 'n/a'}; "
                                       f"{agree_usdt:.0%} exact-bar entry signals"),
           "signal source (amended) [literal]": f"{amd} [{lit}]",
           "execution book": f"OKX X-{book_s} (median cost over {len(either)} assets: EUR {med_e:.1f}, USDC {med_u:.1f} bps)",
           "eligible universe": f"{len(elig)}: {', '.join(elig)}",
           "transfer stability": stab, "strategy quality": f"{qual} (A {ra['sharpe']:.2f}, C {rc['sharpe']:.2f} on USDT window)",
           "net on the eligible universe, X-Perps": (
               f"{code_of} {sel_net['sharpe']:.2f} [{sel_net['sharpe_lo']:+.2f}, {sel_net['sharpe_hi']:+.2f}] vs A "
               f"{a_net['sharpe']:.2f} ({sel_net['assets']} assets); B − A "
               + (f"{pe.loc['B − A', 'Δ Sharpe']:+.2f} [{pe.loc['B − A', 'CI low']:+.2f}, {pe.loc['B − A', 'CI high']:+.2f}]: "
                  f"{pe.loc['B − A', 'verdict']}" if 'B − A' in pe.index else "n/a")) if sel_net else "n/a",
           "main remaining uncertainty": "; ".join(unc),
           "implication for the next meta-labeling experiment": impl}
    dec.append(row)
    XDEC[s] = {**row, "eligible": elig, "excluded": excl, "signal_source_amended": amd, "signal_source_literal": lit,
               "execution_book": f"OKX X-{book_s}", "execution_book_costs_bps": {"EUR": med_e, "USDC": med_u},
               "pairs_eur": {k: {**pt.loc[k, ["Δ Sharpe", "CI low", "CI high"]].astype(float).to_dict(),
                                 "verdict": pt.loc[k, "verdict"]} for k in pt.index},
               "pairs_usdt": {k: {**ptu.loc[k, ["Δ Sharpe", "CI low", "CI high"]].astype(float).to_dict(),
                                  "verdict": ptu.loc[k, "verdict"]} for k in ptu.index},
               "signal_agreement": {"usdt_exact": agree_usdt, "eur": agree_eur, "selected_source_vs_binance_entries": agree_sel},
               "net_eligible_universe_xperps": {"selected": {k: sel_net.get(k) for k in ("sharpe", "sharpe_lo", "sharpe_hi", "assets")},
                                                "A": {k: a_net.get(k) for k in ("sharpe", "assets")},
                                                "pairs": {k: {**pe.loc[k, ["Δ Sharpe", "CI low", "CI high"]].astype(float).to_dict(),
                                                              "verdict": pe.loc[k, "verdict"]} for k in pe.index}}}
XDECTAB = pd.DataFrame(dec).set_index("strategy")
with pd.option_context("display.max_colwidth", 400):
    display(XDECTAB)
""")

md(r"""
### 22.1 Extended selection artifact

`okx_transfer_selection.json` keeps every key of the original artifact unchanged: the selection of the two advanced
strategies, their universes, conventions and Binance fingerprints. It gains `schema_version: 2` and
`transfer_study_all_strategies`, which holds one row per strategy with the verdicts, intervals, signal agreement and
the EUR-book eligibility under the rule of section 12. Existing consumers that read `strategies` see the same content
as before.
""")

code(r"""
art = json.loads(C.ARTIFACT.read_text())
orig_keys = set(art)
art["schema_version"] = 2
art["transfer_study_all_strategies"] = {
    "created_utc": str(pd.Timestamp.now(tz="UTC").floor("s")),
    "scope": "historical transfer across exchanges over overlapping dates; not a meta-model transfer result",
    "rule": "section 12 of the notebook: amended OKX-first signal rule, amended execution-book statistic, "
            "fill-hour-matched 10k book cost <= 25 bps, transfer verdict margin 0.10 Sharpe",
    "timeframes": {s: {"binance": C.EXTENDED_BARS[s][0], "okx": C.EXTENDED_BARS[s][1]} for s in EXT},
    "matching_tolerance_bars": C.EXTENDED_TOLERANCE_BARS,
    "provenance": PROV.set_index("strategy").to_dict(orient="index"),
    "strategies": {s: {k: (v_ if not isinstance(v_, (np.floating, np.bool_)) else v_.item()) for k, v_ in XDEC[s].items()}
                   for s in EXT},
}
assert orig_keys <= set(art) and art["strategies"] == json.loads(C.ARTIFACT.read_text())["strategies"]
C.ARTIFACT.write_text(json.dumps(art, indent=2, default=str))
print("wrote", C.ARTIFACT, f"({C.ARTIFACT.stat().st_size / 1024:.1f} KB); original keys preserved:",
      sorted(orig_keys)[:4], "...")
print(f"notebook runtime: {(time.time() - T0) / 60:.1f} min")
""")

md("__NARRATIVE_EXT__")
