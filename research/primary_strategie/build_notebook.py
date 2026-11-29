"""Write research/primary_strategie/primary_strategy_evaluation.ipynb from the cell sources below.

    python build_notebook.py        # then: python warm_cache.py (optional) and python run_notebook.py
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


# =====================================================================================================================
md(r"""
# Primary strategies: which deserve paper-trading evaluation?

**Research question.** Which primary strategies produce economically meaningful results after costs, how consistent
are those results across time, assets and timeframes, and what does each new strategy add beyond the existing QuantForge
baselines?

**What is tested.** Every strategy registered in `quant_forge.strategies`: the four reference strategies (RSI cross
above, Donchian breakout continuation, TIS momentum confluence, SuperTrend regime confluence) and six TradingView
strategies ported from their verified Pine source (Larry Connors 3-day high/low, NR7 + inside day, VWAP mean reversion,
liquidity sweep + VWAP reversal, OBV oscillator, candle breakout). The 40-asset Binance spot USDT universe of the earlier
QuantForge research is used, with time bars of 30m, 1h, 4h and 1d. A separate evaluation uses volume and dollar bars where
the strategy's semantics survive.

**Three execution views (never mixed in one number).**

| view | what it answers | sizing and costs |
|---|---|---|
| **source-native**: *Pine rules with QuantForge execution* for the ports, reference rules for the baselines | does the port behave like the author's strategy? | the script's declared / language-default capital, order size, commission; no margin-call emulation. Entries TradingView would refuse and margin-sensitive shorts are **flagged**, and their P&L is never used in a recommendation |
| **directional research** | signal quality across assets and timeframes | 10,000 USDT notional per trade, long **and** short exactly as the strategy trades them (OBV reversals included), 10 bps fee + 2 bps slippage per fill. Long and short reported separately. **Shorts are hypothetical spot-price diagnostics: financing (borrow / funding) is not modelled** |
| **spot execution** (an *adaptation*) | what could be paper-traded on spot | long/flat: a short signal closes a long and the account stays flat until the next eligible long. One 10,000 USDT account per run, fully invested at each entry after fees (affordability check, 10 USDT minimum order), 10 + 2 bps per fill, compounding |

A higher-cost sensitivity (20 bps fee + 10 bps slippage per fill) is reported for both standardized views.
No perpetual funding or borrow rate is added to spot-price fills.

**Evidence status (read before the results).** All cached history (2017-2026) has already been used by earlier QuantForge
research on the four reference strategies (meta-labeling, bar types, cross-asset transfer), and the six new strategies
were chosen by inspecting their published descriptions. There is **no untouched period**. The development period
(first trade after a 90-day pre-roll → 2025-06-30) is where the recommendation criteria are applied. The final window
(2025-07-01 → 2026-11-19) is a chronological check, **not an independent validation**. The evidence is therefore
**exploratory**: a positive verdict means *worth forward observation / paper trading*, not *validated*.
""")

md("## 0. Configuration, sources and registry")

code(r"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, time, warnings, dataclasses, importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def find_project_root():
    for path in [Path.cwd(), *Path.cwd().parents]:
        if (path / "quant_forge/strategies").exists():
            return path
    raise FileNotFoundError("QuantForge project root not found")


ROOT = find_project_root()
for p in (str(ROOT), str(ROOT / "research/primary_strategie")):
    if p not in sys.path:
        sys.path.insert(0, p)

import quant_forge
import quant_forge.strategies as qs
import quant_forge.strategy_testing as qt
from quant_forge import data as qd
from quant_forge.strategies.pine_sources import PINE_SOURCES, verify_pine_sources
import study_config as C                      # the single place where the experiment is configured

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.4g}")
matplotlib.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "font.size": 9})
S = qs.Strategies
T0 = time.time()
print("quant_forge", quant_forge.__version__, "| pandas", pd.__version__, "| numpy", np.__version__,
      "| python", sys.version.split()[0])
cfg_rows = {
    "data end": C.DATA_END, "assets": f"{len(C.ASSETS)}: {', '.join(C.ASSETS)}",
    "bar configurations": ", ".join(b.key for b in C.BAR_CONFIGS),
    "development period ends (exclusive)": C.DEV_END, "pre-roll days": C.PREROLL_DAYS,
    "costs": " | ".join(c.describe() for c in C.COSTS), "sizing": C.SIZING.describe(),
    "single-dataset demo": f"{C.DEMO_ASSET} {C.DEMO_BAR.key}", "cache": str(C.CACHE_DIR), "workers": C.N_JOBS,
}
display(pd.Series(cfg_rows, name="value").to_frame())
""")

md(r"""
### 0.1 The six TradingView sources: verified, byte-exact

Each payload is downloaded from TradingView and `sha256(payload["source"].encode("utf-8"))` is compared with the expected
digest. The comparison runs on the decoded JSON string, with CRLF and final-newline status untouched. The Pine code is
authoritative for the ports. Earlier research notes with proposed adaptations were **not** used.
""")

code(r"""
src = verify_pine_sources()
display(src[["title", "author", "pine", "published", "line_endings", "final_newline", "status", "computed_sha256"]])
assert src["match"].all(), "a Pine source checksum differs: stop (hard-stop rule)"
print("all six checksums match")
""")

md(r"""
### 0.2 Strategies discovered from the registry

The list below comes from `qs.list_strategies()`, not from a hard-coded list. The *source-native* columns are the
defaults of each strategy's config class, i.e. what `qs.run_strategy(bars, S.X)` does.
""")

code(r"""
reg = []
for name in qs.list_strategies():
    st, info = qs.get_strategy(name), qt.strategy_info(name)
    cfg = st.default_config()
    acct = getattr(cfg, "account", None)
    src_ = PINE_SOURCES.get(name)
    reg.append({
        "strategy": name, "label": info.label, "family": info.family,
        "source": (f"TradingView {src_.author}, Pine {src_.pine_version}, sha256 {src_.sha256[:10]}…" if src_
                   else "reference notebook (behavioural oracle in tests/strategies/reference)"),
        "sides": "long/short" if info.has_shorts else "long only",
        "spot adaptation": ", ".join(f"{k}={v}" for k, v in info.spot_overrides.items()) or "none needed",
        "native timeframes": ", ".join(info.native_timeframes), "EMA-seed variants": ", ".join(info.seed_variants),
        "capital": cfg.initial_capital,
        "order size": (f"{acct.qty_value:g} unit" if acct and acct.sizing == "fixed" else
                       f"{acct.qty_value:g}% equity" if acct else "strategy-specific"),
        "margin %": acct.margin_long if acct else None, "fee bps/fill": cfg.fee_bps,
        "slippage ticks": cfg.slippage_ticks, "execution": cfg.execution,
    })
REG = pd.DataFrame(reg).set_index("strategy")
display(REG)
display(pd.DataFrame({n: {"warm-up": qs.get_strategy(n).spec.warmup,
                          "native timeframe rationale": qt.strategy_info(n).native_note}
                      for n in qs.list_strategies()}).T)
""")

md(r"""
### 0.3 Pine defaults: what the source-native configurations use and why

* **Language defaults vs saved chart properties.** A published chart's saved *Properties* are not part of the script;
  only the `strategy()` declaration and the language defaults of the script's Pine version apply.
* **v6** (VWAP mean reversion, liquidity sweep). The v6 *Declaration statements* manual gives `default_qty_type =
  strategy.fixed`, `default_qty_value = 1`, `initial_capital = 1,000,000`. The v6 migration guide gives the 100 % default
  margin: "the strategy does not open entries that require more money than is available, and short orders are margin
  called if too much money is lost". (TradingView's v6 language-reference data contains a conflicting percent-of-equity /
  100,000 description. The manual was followed, as decided.)
  * VWAP MR declares nothing: 1 unit, 1,000,000 capital. One BTC (≤ 126k) is always affordable, so it is never flagged.
  * The sweep declares `initial_capital = 10000` and 0.01 % commission and omits the order size, so it trades 1 unit.
    **One BTC cannot be opened whenever BTC trades above ≈ 10,000**: those entries are flagged `unaffordable` (TradingView
    would refuse them), shorts whose available funds would turn negative are flagged `margin_sensitive`, and such runs
    are *capital-infeasible*.
* **v5** (Connors, candle breakout): margin default 0 (no funds check). Connors uses 1 unit and 1,000,000 capital;
  the candle breakout declares 10,000 capital and 100 % of equity.
* **v4** (OBV oscillator; checked separately in the v4 reference): 100,000 capital, fixed size (1 unit), margin 100.
  1 BTC above available funds is flagged, and shorts are flagged when a rally would exhaust the funds.
* **v2** (NR7ID; v1-v3 reference): 1 unit is documented; initial capital and margin are **undocumented**. 1,000,000 is
  used for display, and entries with notional > 100,000 (the lowest documented later default) are flagged affordability
  `unknown`.
* **EMA initialisation.** The v4 reference documents an SMA seed (OBV oscillator: established). For v6 the reference
  example seeds with the first value, but its remark implies an SMA seed, so it is ambiguous. VWAP MR and the sweep are
  run with **both** seeds on the same pre-roll and window (section 4.4).

Exact TradingView broker-emulator parity (margin calls, order rejection, quantity rounding) is outside this experiment.
""")

md(r"""
## 1. What was tested: universe, data and coverage

The universe is fixed from data coverage **before any return is computed**. It is the 40 assets of the earlier
QuantForge cross-asset research (20 `SEEN` + 20 `NEW`), all quoted in USDT on Binance **spot**. Time bars come from
cached Binance klines, with the first 30 days after listing dropped as in the earlier research. Volume and dollar
bars were built from the complete aggTrades archive (threshold = trailing 30 complete UTC days of volume / target bars
per day, fixed at bar open). Timestamps are UTC. A bar-sequence jump (missing klines) or an event-bar gap > 4 h
starts a new segment: indicators restart there and an open position is censored.
""")

code(r"""
cov_rows = []
for cfg in C.BAR_CONFIGS:
    bars_all = qd.load_bars(C.ASSETS, cfg, end=C.DATA_END, update=False)
    for a, b in bars_all.items():
        first = pd.Timestamp(int(b["bar_start_us"].iloc[0]), unit="us", tz="UTC")
        last = pd.Timestamp(int(b["bar_end_us"].iloc[-1]), unit="us", tz="UTC")
        days = (last - first).total_seconds() / 86400
        if "segment_id" in b:
            gaps = int(b["segment_id"].nunique() - 1)
        else:
            gaps = int((np.diff(b["bar_seq"].to_numpy()) != 1).sum())
        cov_rows.append({"bar": cfg.key, "asset": a, "first_bar": first, "last_bar": last, "bars": len(b),
                         "bars_per_day": len(b) / days, "segment_breaks": gaps})
    del bars_all
DATA_COV = pd.DataFrame(cov_rows)
agg = DATA_COV.groupby("bar", sort=False).agg(
    assets=("asset", "nunique"), earliest_start=("first_bar", "min"), latest_start=("first_bar", "max"),
    end=("last_bar", "max"), median_bars=("bars", "median"), bars_per_day_median=("bars_per_day", "median"),
    bars_per_day_min=("bars_per_day", "min"), bars_per_day_max=("bars_per_day", "max"),
    breaks_median=("segment_breaks", "median"), breaks_max=("segment_breaks", "max"))
display(agg)
starts = DATA_COV[DATA_COV.bar == "time_1d"].set_index("asset")["first_bar"].dt.date.sort_values()
print("first daily bar per asset (after the 30-day listing warm-up):")
print(starts.to_string())
""")

md(r"""
**Instrument and execution assumptions.** Prices are Binance spot USDT pairs. Long trades are executable on spot.
Short results appear only in the directional view, as hypothetical spot-price diagnostics with financing unmodelled.
For event bars, *bars per day* above is the achieved activity level (the thresholds target 48 / 24 / 6 / 1 bars per day
on average), and annualisation always uses elapsed calendar days.

### 1.1 Run the universe (one bar configuration at a time, 8 workers, cached)
""")

code(r"""
t = time.time()
U = qt.run_universe(C.ASSETS, C.BAR_CONFIGS, "all", end=C.DATA_END, windows=C.WINDOWS, costs=C.COSTS,
                    sizing=C.SIZING, n_jobs=C.N_JOBS, cache_dir=C.CACHE_DIR, keep_trades="variants", verbose=False)
print(f"{len(U.coverage)} strategy runs ({len(C.ASSETS)} assets x {len(C.BAR_CONFIGS)} bar configurations x "
      f"{len(U.config['strategies'])} strategies) loaded in {time.time() - t:.0f} s")
TIME = [b.key for b in C.TIME_BARS]
EVENT = [b.key for b in C.EVENT_BARS]
LBL = {n: qt.label_of(n) for n in U.config["strategies"]}
NEW = list(qs.PINE_STRATEGIES)
REF = list(qs.REFERENCE_STRATEGIES)
""")

md(r"""
### 1.2 Coverage matrix

Statuses: *completed* (≥ 1 entry after the pre-roll), *zero trades* (a valid run without entries), *insufficient history*,
*structurally incompatible* (e.g. no bar opens at 13:00 UTC for the candle breakout on 4h/1d bars; no bar opens inside the
09:30-16:00 session for the sweep on daily bars), *semantics not preserved* (event bars where a rule relies on calendar-
aligned bars or on bar volume). Cells show how many of the 40 assets have each status.
""")

code(r"""
cv = U.coverage.copy()
cv["label"] = cv.strategy.map(LBL)
mat = cv.pivot_table(index="label", columns=["bar"], values="asset", aggfunc="count")
status_mat = (cv.groupby(["label", "bar"]).status.agg(lambda s: " / ".join(f"{k} {v}" for k, v in s.value_counts().items()))
              .unstack()[TIME + EVENT].reindex([LBL[n] for n in U.config["strategies"]]))
display(status_mat[TIME])
display(status_mat[EVENT])
reasons = cv[cv.reason.astype(bool)].groupby(["label", "status", "reason"]).bar.agg(lambda s: ", ".join(sorted(set(s))))
display(reasons.to_frame("bar configurations"))
roles = pd.DataFrame({LBL[n]: {b: qt.timeframe_role(n, b) for b in TIME} for n in U.config["strategies"]}).T
display(Markdown("**Native vs timeframe-transfer runs** (native = timeframe implied by the source or used in earlier "
                 "QuantForge research; e.g. SMA200 on 4h bars is 200 four-hour bars, not a 200-day filter):"))
display(roles)
""")

# --------------------------------------------------------------------------------------------- single dataset
md(r"""
## 2. What does each strategy do on the same dataset?

### 2.1 The public API on one dataset

`qt.test_strategies(bars, "all", ...)` runs every registered strategy (or one, or a list) on one bar frame and returns
summaries, trade ledgers, calendar tables and plots. The whole single-dataset workflow is the next cell.
""")

code(r"""
bars = qd.load_bars([C.DEMO_ASSET], C.DEMO_BAR, end=C.DATA_END, update=False)[C.DEMO_ASSET]
res = qt.test_strategies(bars, "all", asset=C.DEMO_ASSET, bar=C.DEMO_BAR, windows=C.WINDOWS, costs=C.COSTS,
                         sizing=C.SIZING)
COLS = ["label", "status", "role", "signals", "entries", "closed_trades", "open_at_end", "long_entries",
        "short_entries", "net_pnl", "total_return", "cagr", "sharpe", "max_drawdown", "max_dd_days", "win_rate",
        "profit_factor", "expectancy", "exposure", "turnover", "fees", "slippage", "bh_return", "capital_feasible"]
display(Markdown(f"**Spot execution view** ({C.DEMO_ASSET} {C.DEMO_BAR.key}, {res.window[0].date()} → "
                 f"{res.window[1].date()}, base costs)"))
display(res.summary("spot")[[c for c in COLS if c in res.summary("spot")]])
""")

code(r"""
display(Markdown("**Directional research view** (fixed 10,000 notional per trade; shorts are hypothetical spot-price "
                 "diagnostics, financing unmodelled)"))
sd = res.summary("directional")
display(sd[[c for c in COLS if c in sd]])
display(Markdown("**Source-native view**: *Pine rules with QuantForge execution* (ports) / reference rules (baselines). "
                 "Capital, order size and fees are each script's own. **`capital_feasible = False` marks runs whose P&L "
                 "TradingView could not have produced (entries above available funds, margin-sensitive shorts, "
                 "undocumented v2 account): never used in a recommendation.**"))
sn = res.summary("native")
display(sn[[c for c in COLS + ["entries_unaffordable", "entries_commission_boundary", "entries_affordability_unknown",
                               "margin_sensitive_trades"] if c in sn]])
""")

md(r"""
### 2.2 Positions, sides, durations and costs (directional view)

Denominators: win rates use closed trades only (net P&L > 0 counts as a win; undefined when there is no closed trade);
open positions are marked to market in equity but excluded from closed-trade statistics; durations are entry to exit, in
bars and in elapsed hours.
""")

code(r"""
pos_cols = ["label", "signals", "entries", "closed_trades", "open_at_end", "long_entries", "short_entries", "pct_long",
            "win_rate", "long_win_rate", "short_win_rate", "avg_win", "avg_loss", "long_expectancy",
            "short_expectancy", "median_hold_bars", "mean_hold_bars", "median_hold_hours", "mean_hold_hours",
            "fees", "slippage", "funding"]
display(sd[[c for c in pos_cols if c in sd]])
dist_cols = ["label", "ret_q05", "ret_q25", "ret_q50", "ret_q75", "ret_q95", "pnl_q05", "pnl_q50", "pnl_q95",
             "hold_h_q05", "hold_h_q50", "hold_h_q95", "top5_share", "top10pct_share"]
display(Markdown("**Distributions**: net trade return and P&L quantiles, holding-time quantiles (hours), share of total "
                 "net P&L from the 5 best trades / best 10 % of trades (undefined when the total is not positive)."))
display(sd[[c for c in dist_cols if c in sd]])
""")

md(r"""
### 2.3 Equity versus buy & hold, and drawdown: every strategy on the demo dataset

The first figures give the overview: one panel per family (≤ 6 curves each) and small multiples so that every curve stays
inspectable. They are followed by one synchronized figure per strategy: price with the **actual fills** (▲ long entry,
▼ short entry, × exit), strategy equity against buy & hold, and drawdown.
""")

code(r"""
fig = res.plot_overview("spot"); plt.show()
fig = qt.plot_small_multiples(res, view="spot"); plt.show()
fig = qt.plot_small_multiples(res, view="directional"); plt.show()
""")

code(r"""
for name, r in res.runs.items():
    if r.status != qt.COMPATIBLE:
        display(Markdown(f"*{r.label}: {r.status} on {res.bar_key} ({r.reason}); see its native-timeframe run below.*"))
        continue
    for view in (("spot", "directional") if qt.strategy_info(name).has_shorts else ("spot",)):
        led = r.ledger(view)
        if len(led.trades) == 0:
            display(Markdown(f"*{r.label} ({view}): zero trades on {res.bar_key}.*"))
            continue
        fig = res.plot(name, view=view, figsize=(12, 6.5)); plt.show()
""")

md(r"""
### 2.4 Each strategy on its native timeframe (BTC)

Several strategies do not trade, or are incompatible, on 4h bars. Each one is shown here on BTC at its first native
timeframe: daily for Connors and NR7ID, and 30m for the VWAP MR, sweep, candle breakout and OBV ports (OBV fixes no
timeframe). The baselines are shown above on 4h.
""")

code(r"""
NATIVE_DEMO = {}
for name in U.config["strategies"]:
    nat = qt.strategy_info(name).native_timeframes[0]
    if nat == C.DEMO_BAR.key:
        continue
    cfgb = next(b for b in C.TIME_BARS if b.key == nat)
    b = qd.load_bars([C.DEMO_ASSET], cfgb, end=C.DATA_END, update=False)[C.DEMO_ASSET]
    NATIVE_DEMO[name] = qt.test_strategies(b, name, asset=C.DEMO_ASSET, bar=cfgb, windows=C.WINDOWS,
                                           costs=C.COSTS, sizing=C.SIZING)
rows = []
for name, dt_ in NATIVE_DEMO.items():
    for view in ("spot", "directional", "native"):
        s = dt_.summary(view).iloc[0]
        rows.append({"label": LBL[name], "bar": dt_.bar_key, "view": view,
                     **{k: s.get(k) for k in ["status", "entries", "closed_trades", "long_entries", "short_entries",
                                              "net_pnl", "total_return", "sharpe", "max_drawdown", "win_rate",
                                              "profit_factor", "median_hold_hours", "capital_feasible"]}})
display(pd.DataFrame(rows))
for name, dt_ in NATIVE_DEMO.items():
    r = dt_.run(name)
    if r.status != qt.COMPATIBLE:
        continue
    for view in (("spot", "directional") if qt.strategy_info(name).has_shorts else ("spot",)):
        if len(r.ledger(view).trades):
            fig = dt_.plot(name, view=view, figsize=(12, 6.5)); plt.show()
""")

md(r"""
### 2.5 Calendar P&L on the demo dataset, and accounting reconciliation

Calendar tables use **mark-to-market attribution**: a position crossing a month or year end contributes its unrealized
change to each period. The reconciliation checks, for every strategy × view:
* closed-trade net P&L + open-position mark = equity change;
* calendar P&L sums to the total;
* gross − fees − slippage = net for every closed trade.
""")

code(r"""
yr = {}
for name, r in res.runs.items():
    if r.status == qt.COMPATIBLE:
        yr[r.label] = res.calendar(name, "spot", "Y")["return"]
display(Markdown(f"**Yearly returns, spot view, {C.DEMO_ASSET} {C.DEMO_BAR.key}** (buy & hold for reference)"))
bh = res.buy_and_hold("spot")
bh_y = bh.groupby(bh.index.year).last() / bh.groupby(bh.index.year).last().shift(1).fillna(bh.iloc[0]) - 1
tab = pd.DataFrame(yr).T
tab.columns = tab.columns.astype(str)
tab.loc["buy & hold"] = bh_y.values[:tab.shape[1]]
display(tab.style.format("{:+.1%}").background_gradient(cmap="RdBu", vmin=-1, vmax=1, axis=None))
best = res.summary("spot").query("status == 'compatible'")["sharpe"].idxmax()
m = res.calendar(best, "spot", "M")["return"]
grid_ = pd.DataFrame({"year": m.index.year, "month": m.index.month, "r": m.values}).pivot(index="year", columns="month", values="r")
fig = qt.plot_heatmap(grid_, title=f"Monthly returns · {LBL[best]} · spot view · {C.DEMO_ASSET} {C.DEMO_BAR.key}",
                      fmt="{:+.1%}", vmax=0.3); plt.show()
REC_DEMO = res.reconcile()
display(REC_DEMO.groupby(["view", "costs"])[["calendar_matches", "no_open_means_equity_equals_closed",
                                             "gross_minus_costs_equals_net"]].all())
assert REC_DEMO[["calendar_matches", "no_open_means_equity_equals_closed", "gross_minus_costs_equals_net"]].all().all()
print("ledger, open-position, cost and calendar reconciliation: all identities hold")
""")

# --------------------------------------------------------------------------------------------- transfer
md(r"""
## 3. Does performance transfer across assets and timeframes?

The unit is a **cell** = strategy × bar configuration × view. Every compatible asset is an independent run with its own
capital. The **sleeve portfolio** of a cell averages, each day, the daily returns of the assets that are live (each
from the end of its own pre-roll). Tables keep trade counts, coverage and dispersion beside every performance figure.
Sections 3-4 use the **development period** unless stated otherwise. Sharpe ratios are computed on calendar days
(365/year), with a month-block bootstrap for intervals.
""")

code(r"""
CA = {}
for view in ("directional", "spot"):
    for costs in ("base", "high"):
        CA[(view, costs)] = qt.cross_asset_table(U, view, costs, "dev", bars=TIME)
show = ["label", "bar", "role", "compatible", "assets_with_trades", "trades", "trades_median", "median_sharpe",
        "iqr_sharpe", "profitable_share", "port_sharpe", "port_sharpe_lo", "port_sharpe_hi", "port_return_ann",
        "port_max_dd", "best_year_share", "top_asset_share", "loo_min_sharpe"]
for view in ("directional", "spot"):
    display(Markdown(f"**{qt.VIEW_LABELS[view]}**: development period, base costs"))
    display(CA[(view, "base")][show])
""")

code(r"""
for view in ("directional", "spot"):
    t_ = CA[(view, "base")]
    fig = qt.plot_heatmap(qt.heatmap_frame(t_, "port_sharpe", TIME),
                          annot=qt.heatmap_frame(t_, "trades", TIME).map(lambda x: "" if pd.isna(x) else f"n={int(x)}"),
                          title=f"Sleeve-portfolio Sharpe (development, base costs) · {view} view · cell text: trades",
                          vmax=2.0, cbar_label="Sharpe"); plt.show()
    fig = qt.plot_heatmap(qt.heatmap_frame(t_, "profitable_share", TIME), center=0.5,
                          annot=qt.heatmap_frame(t_, "assets_with_trades", TIME).map(lambda x: "" if pd.isna(x) else f"{int(x)} assets"),
                          title=f"Share of assets with positive net P&L · {view} view", vmax=0.5, fmt="{:.0%}"); plt.show()
""")

md(r"""
### 3.1 Which assets drive the result? (independent runs, development period)

Each panel is one strategy: assets × timeframes, colored by the run's net Sharpe (directional view, base costs). Blank
means no run (incompatible) or zero trades.
""")

code(r"""
names = U.config["strategies"]
fig, axes = plt.subplots(2, 5, figsize=(17, 11), sharey=True)
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
cmap = LinearSegmentedColormap.from_list("div", qt.plots.DIVERGING[::-1]); cmap.set_bad("#f0efec")
norm = TwoSlopeNorm(vcenter=0, vmin=-2, vmax=2)
for ax, n in zip(axes.ravel(), names):
    m_ = qt.asset_matrix(U, n, TIME, "directional", "sharpe").reindex(C.ASSETS)
    trades_ = qt.asset_matrix(U, n, TIME, "directional", "closed_trades").reindex(C.ASSETS)
    v = m_.where(trades_ > 0)
    im = ax.imshow(np.ma.masked_invalid(v.to_numpy(float)), cmap=cmap, norm=norm, aspect="auto")
    ax.set_title(LBL[n], fontsize=9, loc="left")
    ax.set_xticks(range(len(TIME)), [b.replace("time_", "") for b in TIME], fontsize=7)
    ax.set_yticks(range(len(C.ASSETS)), C.ASSETS, fontsize=6)
fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="net Sharpe (directional, dev)")
fig.suptitle("Per-asset net Sharpe by timeframe: is the result broad or carried by a few assets?", x=0.01, ha="left")
plt.show()
""")

md(r"""
### 3.2 Long versus short (directional view)

The same trades, split by side. Each side is a separate fixed-notional ledger. **The short leg is a hypothetical spot-price
diagnostic**: it would need perpetual-futures prices, fees and funding before it could be traded.
""")

code(r"""
side_tabs = {}
for sd_, lbl in ((1, "long"), (-1, "short")):
    side_tabs[lbl] = qt.cross_asset_table(U, "directional", "base", "eval", side=sd_, bars=TIME)
both = side_tabs["long"][["label", "bar", "trades", "port_sharpe", "profitable_share", "win_rate_pooled"]].merge(
    side_tabs["short"][["label", "bar", "trades", "port_sharpe", "profitable_share", "win_rate_pooled"]],
    on=["label", "bar"], suffixes=("_long", "_short"))
both = both[(both.trades_long.fillna(0) + both.trades_short.fillna(0)) > 0]
display(Markdown("Whole evaluation window (pre-roll → data end), base costs:"))
display(both[both.label.isin([LBL[n] for n in names if qt.strategy_info(n).has_shorts])])
""")

md(r"""
### 3.3 Common history vs full history

Assets list at different dates, so the full-history sleeve mixes regimes with different asset counts. The *common*
window starts when every compatible asset of the cell is live.
""")

code(r"""
CVF = {v: qt.common_vs_full(U, v, bars=TIME) for v in ("directional", "spot")}
for v, t_ in CVF.items():
    display(Markdown(f"**{v} view** (sleeve Sharpe, whole evaluation window)"))
    display(t_)
""")

md(r"""
### 3.4 Volume and dollar bars (separate evaluation, semantics-preserving strategies only)

TIS (daily-candle confirmation), the sweep (requested daily levels, session) and the candle breakout (13:00 UTC candle)
are not run on event bars. SuperTrend's volume filter and the OBV oscillator degenerate on volume bars (near-constant
bar volume); they are reported as *semantics not preserved* there and kept on dollar bars.
""")

code(r"""
CA_EV = {view: qt.cross_asset_table(U, view, "base", "dev", bars=EVENT) for view in ("directional", "spot")}
for view, t_ in CA_EV.items():
    fig = qt.plot_heatmap(qt.heatmap_frame(t_, "port_sharpe", EVENT),
                          annot=qt.heatmap_frame(t_, "trades", EVENT).map(lambda x: "" if pd.isna(x) else f"n={int(x)}"),
                          title=f"Event bars · sleeve Sharpe (development, base costs) · {view} view", vmax=2.0,
                          figsize=(14, 5.5)); plt.show()
ev_vs_time = []
for n in names:
    for f_ in C.FREQS:
        row = {"label": LBL[n], "freq/day": f_}
        for bt in ("time", "volume", "dollar"):
            key = qd.BarConfig(bt, f_).key
            src_t = CA[("directional", "base")] if bt == "time" else CA_EV["directional"]
            r_ = src_t[(src_t.strategy == n) & (src_t.bar == key)]
            row[bt] = r_.port_sharpe.iloc[0] if len(r_) and "port_sharpe" in r_ else np.nan
        ev_vs_time.append(row)
display(Markdown("Directional sleeve Sharpe by bar type at the same average frequency (development):"))
display(pd.DataFrame(ev_vs_time).pivot(index="label", columns="freq/day", values=["time", "volume", "dollar"]))
""")

# --------------------------------------------------------------------------------------------- consistency
md(r"""
## 4. Is performance consistent over time?

### 4.1 Yearly sleeve returns (whole evaluation window, base costs)

Directional returns are on the fixed notional. Spot returns compound. The final window starts on 2025-07-01, so 2025 is
split between the two periods.
""")

code(r"""
for view in ("directional", "spot"):
    for bar in TIME:
        y_ = qt.yearly_sleeve_returns(U, view, bar)
        if not len(y_):
            continue
        y_.columns = y_.columns.astype(str)
        fig = qt.plot_heatmap(y_, title=f"Yearly sleeve return · {view} · {bar}", fmt="{:+.0%}", vmax=0.6,
                              figsize=(11, 4.2)); plt.show()
""")

md(r"""
### 4.2 Rolling 12-month Sharpe of the sleeve portfolios, and monthly calendars of the strongest cells
""")

code(r"""
best_cells = (CA[("spot", "base")].dropna(subset=["port_sharpe"]).sort_values("port_sharpe", ascending=False)
              .groupby("strategy").head(1))
for fam, members in (("reference", REF), ("pine", NEW)):
    series = {}
    for r_ in best_cells[best_cells.strategy.isin(members)].itertuples():
        series[f"{r_.label} {r_.bar.replace('time_', '')}"] = qt.rolling_sleeve_sharpe(U, r_.strategy, r_.bar, "spot")
    if series:
        fig = qt.plot_lines(series, title=f"Rolling 365-day Sharpe · spot sleeves · best timeframe per {fam} strategy",
                            ylabel="Sharpe"); plt.axvline(C.DEV_END, color="#8a8980", ls=":"); plt.show()
for r_ in best_cells.sort_values("port_sharpe", ascending=False).head(4).itertuples():
    m = qt.calendar_sleeve(U, r_.strategy, r_.bar, "spot", "M")
    g = pd.DataFrame({"year": m.index.year, "month": m.index.month, "r": m.values}).pivot(index="year", columns="month", values="r")
    fig = qt.plot_heatmap(g, title=f"Monthly sleeve return · {r_.label} · {r_.bar} · spot", fmt="{:+.1%}", vmax=0.15,
                          figsize=(10, 4)); plt.show()
""")

md(r"""
### 4.3 Concentration and the higher-cost check

For each cell, the table shows how much of the development P&L comes from the best year and from the best asset, the
worst leave-one-asset-out sleeve Sharpe, the median share of a run's P&L from its 5 best trades, and the sleeve Sharpe
at the high cost level.
""")

code(r"""
conc = []
for view in ("directional", "spot"):
    base_, high_ = CA[(view, "base")], CA[(view, "high")]
    runs_ = qt.runs_table(U, view, "base", "dev")
    for r_ in base_.itertuples():
        rr = runs_[(runs_.strategy == r_.strategy) & (runs_.bar == r_.bar)]
        h = high_[(high_.strategy == r_.strategy) & (high_.bar == r_.bar)]
        conc.append({"view": view, "label": r_.label, "bar": r_.bar, "trades": r_.trades,
                     "sharpe_base": r_.port_sharpe, "sharpe_high_cost": h.port_sharpe.iloc[0] if len(h) else np.nan,
                     "best_year_share": r_.best_year_share, "top_asset": r_.top_asset,
                     "top_asset_share": r_.top_asset_share, "loo_min_sharpe": r_.loo_min_sharpe,
                     "median_top5_trade_share": rr.top5_share.median() if len(rr) else np.nan})
CONC = pd.DataFrame(conc)
display(CONC[CONC.trades.fillna(0) > 0])
for view in ("directional", "spot"):
    t_ = CONC[CONC.view == view]
    piv = t_.pivot_table(index="label", columns="bar", values="sharpe_high_cost", aggfunc="first").reindex(columns=TIME)
    fig = qt.plot_heatmap(piv.reindex([LBL[n] for n in names if LBL[n] in piv.index]),
                          title=f"Sleeve Sharpe at HIGH costs (20 + 10 bps per fill) · {view} · development", vmax=2.0)
    plt.show()
""")

md(r"""
### 4.4 EMA initialisation (VWAP MR and sweep, Pine v6): both seeds, same pre-roll and window

The default runs use the v6 reference example (first-value seed); the alternative uses the SMA seed. A warm-up difference
can change a position that remains open later, so trades are compared over the whole evaluation window, after the 90-day
pre-roll.
""")

code(r"""
SEEDS = qt.seed_sensitivity(U, bars=TIME + EVENT)
display(SEEDS)
changed = SEEDS[(SEEDS.only_default + SEEDS.only_alt) > 0]
print(f"cells with any post-pre-roll trade difference: {len(changed)} of {len(SEEDS)}; "
      f"total differing trades: {int(changed.only_default.sum() + changed.only_alt.sum())} of "
      f"{int(SEEDS.trades_default.sum())}")
""")

# --------------------------------------------------------------------------------------------- catalog value
md(r"""
## 5. What does each new strategy add beyond the existing catalog?

For each port the comparison is made against its conceptually closest reference strategy, and against the reference
strategy whose daily net returns are most correlated with it on the same asset and timeframe. Measures, on aligned days
of the development period, directional view:
* the mean per-asset daily-return correlation;
* position overlap (Jaccard of days in position) and same-direction share;
* the incremental contribution at the same budget: baseline sleeve alone vs a 50/50 baseline + candidate blend, with a
  paired month-block bootstrap interval of the Sharpe difference.
""")

code(r"""
vals = []
for cand in NEW:
    info = qt.strategy_info(cand)
    for bar in info.native_timeframes if info.native_timeframes else TIME:
        if bar not in TIME:
            continue
        cors = {b: qt.overlap_and_correlation(U, cand, b, bar) for b in REF}
        emp = max(cors, key=lambda b: (cors[b]["mean_daily_corr"] if np.isfinite(cors[b]["mean_daily_corr"]) else -9))
        for kind, base in (("conceptual", info.closest_reference), ("most correlated", emp)):
            o = cors[base]
            inc = qt.incremental_contribution(U, cand, base, bar)
            vals.append({"candidate": LBL[cand], "bar": bar, "baseline": LBL[base], "kind": kind,
                         "mean_daily_corr": o["mean_daily_corr"], "overlap_jaccard": o["position_overlap_jaccard"],
                         "same_direction": o["same_direction_when_both"], "sharpe_baseline": inc.get("sharpe_baseline"),
                         "sharpe_candidate": inc.get("sharpe_candidate"), "sharpe_blend": inc.get("sharpe_blend"),
                         "delta": inc.get("delta"), "delta_lo": inc.get("delta_lo"), "delta_hi": inc.get("delta_hi"),
                         "P(delta>0)": inc.get("p_delta_gt_0")})
VALUE = pd.DataFrame(vals)
same = VALUE.duplicated(subset=["candidate", "bar", "baseline"], keep=False)
VALUE.loc[same, "kind"] = "conceptual = most correlated"
VALUE = VALUE.drop_duplicates(subset=["candidate", "bar", "baseline"])
display(VALUE)
""")

# --------------------------------------------------------------------------------------------- recommendations
md(r"""
## 6. What should be done next with each strategy?

### 6.1 Criteria (fixed in `RecommendationCriteria` before the final window was examined)

The criteria are applied to the **development-period sleeve portfolio** of each time-bar cell (strategy × timeframe ×
view) at base costs:
* eligibility: ≥ 20 compatible assets and ≥ 300 closed trades;
* sleeve Sharpe ≥ 0.5;
* Holm-adjusted month-block bootstrap p ≤ 0.05 over **all** eligible time-bar cells of the view (multiplicity);
* ≥ 60 % of assets profitable;
* Sharpe > 0 at high costs;
* the best year contributes ≤ 50 % of positive yearly P&L;
* every leave-one-asset-out sleeve Sharpe > 0;
* spot only: max drawdown ≥ −50 %.

Then the final window is checked: its sleeve P&L must be positive. **Advance to paper-trading evaluation** requires a
**spot** cell, because paper trading here means spot. Directional-only evidence can at most lead to a targeted
experiment: on perpetual-futures prices with their fees and funding only when the **short leg itself** is positive,
otherwise on the spot long/flat version. Volume- and dollar-bar cells form a separate Holm family, evaluated with the
same criteria; they are reported beside each verdict (`event_bar_evidence`) as secondary evidence and do not change it.
""")

code(r"""
CRIT = qt.RecommendationCriteria()
display(CRIT.as_frame())
REC, CELLS_ALL = qt.recommend(U, CRIT, bars=TIME, event_bars=EVENT)
CELLS = CELLS_ALL[CELLS_ALL.family == "time bars"]
CELLS_EV = CELLS_ALL[CELLS_ALL.family == "event bars"]
K = CELLS.groupby("view").eligible.sum()
print("cells examined (time bars):", len(CELLS), "| eligible per view:", K.to_dict(),
      "| total strategy x asset x bar runs:", len(U.coverage))
cell_cols = ["view", "label", "bar", "role", "eligible", "trades", "port_sharpe", "p_boot", "p_holm",
             "profitable_share", "high_cost_sharpe", "best_year_share", "loo_min_sharpe", "port_max_dd",
             "passes_dev", "promising", "failed_checks", "final_trades", "final_sharpe", "final_return_ann"]
display(CELLS[cell_cols + ["long_sharpe", "short_sharpe"]].sort_values(["view", "port_sharpe"], ascending=[True, False]))
display(Markdown("**Event-bar cells with positive development Sharpe** (separate Holm family; secondary evidence, "
                 "reported but not used for the verdict):"))
ev_show = CELLS_EV[CELLS_EV.eligible][cell_cols].sort_values(["view", "port_sharpe"], ascending=[True, False])
display(ev_show[ev_show.port_sharpe > 0])
""")

md(r"""
### 6.2 Final chronological window (2025-07-01 → 2026-11-19)

The verdicts above use only development data. This table shows the same cells in the final window, as a chronological
check.
""")

code(r"""
FIN = {v: qt.cross_asset_table(U, v, "base", "final", bars=TIME) for v in ("spot", "directional")}
for v, t_ in FIN.items():
    fig = qt.plot_heatmap(qt.heatmap_frame(t_, "port_sharpe", TIME),
                          annot=qt.heatmap_frame(t_, "trades", TIME).map(lambda x: "" if pd.isna(x) else f"n={int(x)}"),
                          title=f"FINAL window sleeve Sharpe · {v} view · base costs", vmax=2.0); plt.show()
""")

md("### 6.3 Recommendation: one row per registered strategy")

code(r"""
rec_cols = ["label", "family", "verdict", "supporting_view", "best_cell", "positive_cells", "dev_trades_best",
            "dev_sleeve_sharpe_best", "dev_sharpe_ci", "p_holm_best", "profitable_share_best", "high_cost_sharpe_best",
            "max_dd_best", "final_sharpe_best", "event_bar_evidence", "main_weakness", "next_action"]
display(REC[rec_cols])
assert set(REC.index) == set(qs.list_strategies()), "one recommendation row per registered strategy"
kept = CELLS[~CELLS.eligible][["view", "label", "bar", "status", "compatible", "trades", "failed_checks"]]  # time bars
print(f"cells kept although not eligible (zero trades / incompatible / too few trades): {len(kept)}")
display(kept[kept.view == "spot"])
# source-native feasibility (never used for a recommendation)
nat = qt.runs_table(U, "native", period="eval")
feas = nat.groupby("label").agg(runs=("asset", "count"), capital_infeasible_runs=("capital_feasible", lambda s: int((~s.astype(bool)).sum())),
                                unaffordable_entries=("entries_unaffordable", "sum"),
                                unknown_affordability=("entries_affordability_unknown", "sum"),
                                margin_sensitive_trades=("margin_sensitive_trades", "sum"))
display(Markdown("**Source-native runs** (*Pine rules with QuantForge execution*): runs whose P&L TradingView could not "
                 "have produced. The exact emulator outcome there is unknown and is not estimated."))
display(feas)
""")

md("## 7. Conclusions and verification limits")

code(r"""
NARR = []
fmt = lambda x, f="{:.2f}": "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)
for name, r in REC.iterrows():
    NARR.append(f"* **{r['label']}**: {r['verdict']} (supporting view: {r['supporting_view']}; best cell "
                f"{r['best_cell']}, development sleeve Sharpe {fmt(r['dev_sleeve_sharpe_best'])}, "
                f"{fmt(r['dev_trades_best'], '{:,.0f}')} trades, final-window Sharpe {fmt(r['final_sharpe_best'])}). "
                f"Fails: {r['main_weakness'] or 'none'}. Next: {r['next_action']}.")
display(Markdown("\n".join(NARR)))
print(f"notebook runtime: {(time.time() - T0) / 60:.1f} min")
""")

md("__NARRATIVE__")


def build() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    narrative = (HERE / "narrative.md").read_text() if (HERE / "narrative.md").exists() else \
        "_Narrative written after the results are reviewed (narrative.md)._"
    for kind, src in CELLS:
        if src == "__NARRATIVE__":
            src = narrative
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "markdown" else nbf.v4.new_code_cell(src))
    out = HERE / "primary_strategy_evaluation.ipynb"
    nbf.write(nb, out)
    return out


if __name__ == "__main__":
    print("wrote", build())
