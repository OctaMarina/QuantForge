"""Extension of binance_okx_strategy_transfer.ipynb to all ten primary strategies (2026-11-27).

Per (strategy, asset) one worker (``asset_digest``) loads the Binance and OKX bars of the strategy's timeframe, runs

* A   the strategy on Binance X-USDT (its own run),
* C_q the strategy on OKX X-q, for q in USDT / EUR / USDC (its own run),
* B_q signals on Binance X-USDT, orders on OKX X-q        (quant_forge.strategy_testing.cross_venue_run),
* CU_q signals on OKX X-USDT, orders on OKX X-q          (cross_venue_run; = C for q = USDT),
* the currency chain on the EUR / USDC books: CUSD (OKX USDT run, in USDT) and TR (OKX-USDT signals, orders on the
  synthetic X-USDT x FX book),

and returns a compact digest: trades entered in the matched window, the entry-signal and executed-entry matches, and
the daily returns of every ledger at 0 and 10 bps per fill.  Under fixed notional with a fee-like cost the ledger is
linear in the cost per fill, so any cost scenario is ``r0 + (r10 - r0) * c / 10`` (exact), which lets the notebook
apply fill-hour-matched book costs after the trades are known without re-simulating.

Digests are cached on disk (``transfer_config.CACHE_DIR / "extended"``) under a key of the data fingerprints and the
code version, and computed in parallel (joblib, loky).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import quant_forge
import quant_forge.strategies as qs
import quant_forge.strategy_testing as qt
from quant_forge import data as qd
from quant_forge.utils import DiskCache, stable_hash

import transfer_config as C
import transfer_helpers as H

VERSION = "ext-v2"
RAW = {"fee_bps": 0.0, "slippage_ticks": 0}
BRACKET_EXITS = {"STOP", "LIMIT", "STOP_LOSS", "TAKE_PROFIT", "TRAILING_STOP"}
TRADE_COLS = ["trade_id", "side", "trade_status", "decision_time", "entry_time", "exit_decision_time", "exit_time",
              "entry_price", "exit_price", "exit_reason", "entry_bar_index", "exit_bar_index", "last_mark_time",
              "last_mark_price"]


def spot_kwargs(strategy: str) -> dict:
    return {**RAW, **qt.strategy_info(strategy).spot_overrides}


def bar_td(strategy: str) -> pd.Timedelta:
    return pd.Timedelta(hours=24 / C.EXTENDED_BARS[strategy][2])


def load_bars(strategy: str, asset: str, empty_bars: str = C.OKX_EMPTY_BARS) -> dict:
    iv, ob, _ = C.EXTENDED_BARS[strategy]
    out = {"bin": dict(qd.load_binance_bars([asset], end=C.DATA_END, interval=iv, warmup_days=C.WARMUP_DAYS,
                                            update=False)).get(asset)}
    for q in C.OKX_QUOTES:
        out[q] = dict(qd.load_okx_bars([asset], end=C.DATA_END, quote=q, bar=ob, warmup_days=C.WARMUP_DAYS,
                                       update=False, empty_bars=empty_bars)).get(asset)
    return out


def fx_bars(inst: str, ob: str) -> pd.DataFrame:
    c = qd.okx.load_okx_candles(inst, ob, end=C.DATA_END, update=False)
    return qd.okx.okx_candles_to_bars(c, bar=ob, end=C.DATA_END, warmup_days=0)


def _compact(trades: pd.DataFrame, window) -> pd.DataFrame:
    if trades is None or not len(trades):
        e = pd.DataFrame(columns=TRADE_COLS + ["ambiguous_intrabar"])
        for c in ("decision_time", "entry_time", "exit_decision_time", "exit_time", "last_mark_time"):
            e[c] = pd.to_datetime(e[c], utc=True)
        return e
    t = trades[(trades["entry_time"] >= window[0]) & (trades["entry_time"] < window[1])].copy()
    t["ambiguous_intrabar"] = t["ambiguous_intrabar"].fillna(False).astype(bool) if "ambiguous_intrabar" in t else False
    for c in TRADE_COLS:
        if c not in t:
            t[c] = np.nan
    return t[TRADE_COLS + ["ambiguous_intrabar"]].reset_index(drop=True)


def _daily(trades, bars, window) -> tuple:
    """Daily returns (float32) of the fixed-notional ledger at 0 and 10 bps per fill (fee-like, slippage 0)."""
    out = []
    for c in (0.0, 10.0):
        led = qt.build_ledger(trades, bars, "directional", window=window,
                              costs=qt.CostAssumptions(c, 0.0, "c"), sizing=C.SIZING)
        out.append(led.daily_returns.astype("float32"))
    return tuple(out)


def _match(times_a, times_b, bars_a, bars_b, td, tol, window) -> pd.DataFrame:
    """Entry-signal matches in the window; 'without data' split into 'no bar' and 'bar without trades'."""
    def in_w(t):
        t = pd.to_datetime(pd.Series(t), utc=True)
        return t[(t >= window[0]) & (t < window[1])]
    ta, tb = in_w(times_a), in_w(times_b)
    traded_a = bars_a.loc[bars_a["volume"] > 0, "bar_end"]
    traded_b = bars_b.loc[bars_b["volume"] > 0, "bar_end"]
    m = qt.match_signals(ta, tb, bar=td, tolerance=tol, valid_a=traded_a, valid_b=traded_b, labels=("Binance", "OKX"))
    ends_a = set(pd.DatetimeIndex(bars_a["bar_end"]).as_unit("ns").asi8)
    ends_b = set(pd.DatetimeIndex(bars_b["bar_end"]).as_unit("ns").asi8)
    def kind(r):
        if r.category == "OKX without data":
            return "OKX: no bar" if pd.Timestamp(r.time_Binance).value not in ends_b else "OKX: bar without trades"
        if r.category == "Binance without data":
            return "Binance: no bar" if pd.Timestamp(r.time_OKX).value not in ends_a else "Binance: bar without trades"
        return r.category
    if len(m):
        m["detail"] = [kind(r) for r in m.itertuples()]
    else:
        m["detail"] = pd.Series(dtype=object)
    return m


def asset_digest(strategy: str, asset: str, empty_bars: str = C.OKX_EMPTY_BARS) -> dict:
    iv, ob, _ = C.EXTENDED_BARS[strategy]
    td, tol = bar_td(strategy), C.EXTENDED_TOLERANCE_BARS[iv]
    kw = spot_kwargs(strategy)
    b = load_bars(strategy, asset, empty_bars)
    out = {"strategy": strategy, "asset": asset, "books": {}, "full": None}
    if b["bin"] is None:
        return out
    ra = qs.run_strategy(b["bin"], strategy, **kw)
    # A over the original evaluation window of primary_strategy_evaluation (first bar + pre-roll -> data end)
    wf = ((b["bin"]["bar_start"].iloc[0] + pd.Timedelta(days=C.PREROLL_DAYS)).ceil("D"), C.DATA_END)
    led_full = qt.build_ledger(ra.trades, b["bin"], "directional", window=wf,
                               costs=qt.CostAssumptions(C.FEES_BPS["binance_regular_taker"], C.BASE_SLIPPAGE_BPS),
                               sizing=C.SIZING)
    out["full"] = {"window": wf, "daily": led_full.daily_returns.astype("float32"), "trades": len(led_full.trades),
                   "net_pnl": float(led_full.daily_pnl.sum()), "days": len(led_full.daily_equity)}
    runs_c = {q: qs.run_strategy(b[q], strategy, **kw) for q in C.OKX_QUOTES if b[q] is not None and len(b[q])}
    for q in C.OKX_QUOTES:
        if q not in runs_c:
            continue
        w = H.matched_window(b["bin"], b[q])
        if w is None or (w[1] - w[0]).days < C.MIN_MATCHED_DAYS:
            out["books"][q] = {"window": w, "in_comparison": False}
            continue
        ex = b[q]
        tr = {"A": ra.trades, "C": runs_c[q].trades}
        bars_of = {"A": b["bin"], "C": ex}
        rb = qt.cross_venue_run(strategy, b["bin"], ex, **kw)
        tr["B"], bars_of["B"] = rb.trades, ex
        aligned = {"B": rb.aligned_share}
        if q != "USDT" and "USDT" in runs_c:
            ru = qt.cross_venue_run(strategy, b["USDT"], ex, **kw)
            tr["CU"], bars_of["CU"] = ru.trades, ex
            aligned["CU"] = ru.aligned_share
        d = {"window": w, "in_comparison": True, "aligned": aligned,
             "traded_share": H.traded_share(ex, w), "trades": {}, "daily": {}}
        for v, t in tr.items():
            d["trades"][v] = _compact(t, w)
            d["daily"][v] = _daily(t, bars_of[v], w)
        # entry signals (rule-level candidates) and executed entries, Binance vs OKX q
        ev_a = ra.events.loc[ra.events["side"] > 0, "decision_time"]
        ev_c = runs_c[q].events.loc[runs_c[q].events["side"] > 0, "decision_time"]
        d["match_signals"] = _match(ev_a, ev_c, b["bin"], ex, td, tol, w)
        d["match_trades"] = _match(ra.trades["decision_time"], runs_c[q].trades["decision_time"], b["bin"], ex, td,
                                   tol, w)
        d["signals"] = {"Binance": int(((ev_a >= w[0]) & (ev_a < w[1])).sum()),
                        "OKX": int(((ev_c >= w[0]) & (ev_c < w[1])).sum())}
        # currency chain on the EEA books
        if q in ("EUR", "USDC") and "USDT" in runs_c:
            fxinst, divide = ("USDT-EUR", False) if q == "EUR" else ("USDC-USDT", True)
            syn = H.synthetic_bars(b["USDT"], fx_bars(fxinst, ob), divide=divide)
            rt = qt.cross_venue_run(strategy, b["USDT"], syn, **kw)
            d["daily"]["CUSD"] = _daily(runs_c["USDT"].trades, b["USDT"], w)
            d["daily"]["TR"] = _daily(rt.trades, syn, w)
            d["trades"]["CUSD"] = _compact(runs_c["USDT"].trades, w)
            d["trades"]["TR"] = _compact(rt.trades, w)
        out["books"][q] = d
    return out


def _fingerprints(strategy: str, asset: str) -> dict:
    iv, ob, _ = C.EXTENDED_BARS[strategy]
    fp = {}
    p = qd.binance.default_klines_dir(iv) / f"{asset}USDT.parquet"
    fp["bin"] = (p.stat().st_size, int(p.stat().st_mtime)) if p.exists() else None
    for q in C.OKX_QUOTES:
        p = qd.okx.default_okx_dir(ob) / f"{asset}-{q}.parquet"
        fp[q] = (p.stat().st_size, int(p.stat().st_mtime)) if p.exists() else None
    return fp


def _task(strategy, asset, empty_bars, cache_dir):
    cache = DiskCache(cache_dir, key={"version": VERSION, "qf": quant_forge.__version__, "end": str(C.DATA_END),
                                      "preroll": C.PREROLL_DAYS, "min_days": C.MIN_MATCHED_DAYS,
                                      "warmup": C.WARMUP_DAYS})
    name = f"{strategy}__{asset}__{empty_bars}__{stable_hash(_fingerprints(strategy, asset))[:12]}"
    return cache.get_or_compute(name, lambda: asset_digest(strategy, asset, empty_bars))


def run_all(strategies, assets=C.ASSETS, empty_bars: str = C.OKX_EMPTY_BARS, n_jobs: int = C.EXTENDED_N_JOBS,
            verbose: bool = True) -> dict:
    """``{strategy: {asset: digest}}`` computed in parallel and cached."""
    import time

    from joblib import Parallel, delayed

    cache_dir = str(C.CACHE_DIR / "extended")
    out = {}
    for s in strategies:
        t = time.time()
        res = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_task)(s, a, empty_bars, cache_dir) for a in assets)
        out[s] = {a: r for a, r in zip(assets, res)}
        if verbose:
            print(f"{C.EXTENDED_LABELS[s]:<14} {len(assets)} assets in {time.time() - t:6.1f} s", flush=True)
    return out


# =========================================================================================== fill delays
def market_fill_times(trades: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Times of the market-order fills of a trade list: every entry, and exits that are not stop / target fills."""
    if not len(trades):
        return pd.Series(dtype="datetime64[ns, UTC]"), pd.Series(dtype="datetime64[ns, UTC]")
    ex = trades[(trades["trade_status"] == "closed") & ~trades["exit_reason"].isin(BRACKET_EXITS)]["exit_time"]
    return trades["entry_time"], ex


def delayed_trades(trades: pd.DataFrame, minute_close: pd.Series) -> pd.DataFrame:
    """Market fills re-priced at ``minute_close`` (indexed by fill time); stop / target fills keep their level."""
    t = trades.copy()
    if not len(t):
        return t
    pe = minute_close.reindex(pd.DatetimeIndex(t["entry_time"])).to_numpy(float)
    t["entry_price"] = np.where(np.isfinite(pe), pe, t["entry_price"])
    mk = (t["trade_status"] == "closed") & ~t["exit_reason"].isin(BRACKET_EXITS)
    px = minute_close.reindex(pd.DatetimeIndex(t["exit_time"])).to_numpy(float)
    t["exit_price"] = np.where(mk & np.isfinite(px), px, t["exit_price"])
    return t


def delay_daily(strategy: str, asset: str, q: str, trades_by_variant: dict, minute_by_variant: dict) -> dict:
    """Identical-cost daily returns of the given trade lists with delayed market fills (worker; reloads the bars)."""
    b = load_bars(strategy, asset)
    out = {}
    for v, t in trades_by_variant.items():
        bars = b["bin"] if v == "A" else b[q]
        w = (pd.Timestamp(t.attrs["window"][0]), pd.Timestamp(t.attrs["window"][1]))
        led = qt.build_ledger(delayed_trades(t, minute_by_variant[v]), bars, "directional", window=w,
                              costs=qt.CostAssumptions(C.FEES_BPS["binance_regular_taker"], C.BASE_SLIPPAGE_BPS),
                              sizing=C.SIZING)
        out[v] = led.daily_returns.astype("float32")
    return out


# =========================================================================================== aggregation helpers
def combine(daily_pair, cost_bps: float) -> pd.Series:
    """Daily returns at an all-in cost per fill (exact under fixed notional, fee-like cost)."""
    r0, r10 = daily_pair
    return (r0.astype(float) + (r10.astype(float) - r0.astype(float)) * cost_bps / 10.0)


def classify_difference(d: float, lo: float, hi: float, m: float = C.MATERIAL_SHARPE) -> str:
    """Verdict on a paired Sharpe difference d with interval [lo, hi] (fixed before the eight added strategies)."""
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "not estimable"
    if lo < -m and hi > m:
        return "insufficient evidence"
    if lo > 0:
        return "material improvement" if d > m else "improvement"
    if hi < 0:
        return "material deterioration" if d < -m else "deterioration"
    if lo >= -m and hi <= m:
        return "equivalent (within ±0.10)"
    return "no material deterioration" if lo >= -m else "no material improvement"


def book_digests(dig: dict, q: str, assets=None) -> dict:
    """``{asset: book digest}`` of the assets in the comparison on book q (optionally restricted to ``assets``)."""
    return {a: d["books"][q] for a, d in dig.items() if q in d["books"] and d["books"][q].get("in_comparison")
            and (assets is None or a in assets)}


def panel(dig: dict, q: str, v: str, cost=lambda v, a: 12.0, assets=None) -> pd.DataFrame:
    """Days x assets daily returns of variant v on book q at the cost per fill ``cost(v, asset)``."""
    cols = {a: combine(bd["daily"][v], cost(v, a)) for a, bd in book_digests(dig, q, assets).items() if v in bd["daily"]}
    return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()


def sleeve(dig, q, v, cost=lambda v, a: 12.0, assets=None) -> pd.Series:
    p = panel(dig, q, v, cost, assets)
    return p.mean(axis=1, skipna=True).dropna() if len(p.columns) else pd.Series(dtype=float)


def sleeve_row(dig, q, v, cost=lambda v, a: 12.0, ci: bool = True, assets=None) -> dict:
    s = sleeve(dig, q, v, cost, assets)
    bd = book_digests(dig, q, assets)
    tr = [bd[a]["trades"][v] for a in bd if v in bd[a]["trades"]]
    n_tr = int(sum(len(t) for t in tr))
    p = panel(dig, q, v, cost, assets)
    asset_years = float(p.notna().sum().sum() / 365.0) if len(p) else np.nan
    lo, hi = H.sharpe_ci(s) if (len(s) and ci) else (np.nan, np.nan)
    amb = int(sum(int(t["ambiguous_intrabar"].sum()) for t in tr)) if tr else 0
    return {"assets": int(p.shape[1]), "days": int(len(s)), "trades": n_tr,
            "trades_per_asset_year": n_tr / asset_years if asset_years else np.nan,
            "ann_return": float(s.mean() * 365) if len(s) else np.nan, "sharpe": qt.sharpe(s.to_numpy()) if len(s) else np.nan,
            "sharpe_lo": lo, "sharpe_hi": hi,
            "max_dd": H.max_dd_from_returns(s, additive=True) if len(s) else np.nan, "ambiguous_intrabar": amb}


def paired(dig, q, pairs, cost=lambda v, a: 12.0, assets=None) -> pd.DataFrame:
    vs = sorted({x for p in pairs for x in p})
    ser = {v: sleeve(dig, q, v, cost, assets) for v in vs}
    ser = {v: s for v, s in ser.items() if len(s)}
    pairs = [p for p in pairs if p[0] in ser and p[1] in ser]
    t = H.paired_table(ser, pairs) if pairs else pd.DataFrame()
    if len(t):
        t["verdict"] = [classify_difference(r["Δ Sharpe"], r["CI low"], r["CI high"]) for _, r in t.iterrows()]
    return t


def match_summary(dig, q, kind="match_signals") -> dict:
    """Pooled agreement over the assets of book q (shares of distinct signal events)."""
    m = pd.concat([bd[kind] for bd in book_digests(dig, q).values() if len(bd[kind])], ignore_index=True) \
        if book_digests(dig, q) else pd.DataFrame(columns=["category", "detail", "leader"])
    n = len(m)
    det = m["detail"].value_counts() if n else pd.Series(dtype=int)
    g = lambda k: int(det.get(k, 0))
    return {"events": n, "exact": g("same bar") / n if n else np.nan,
            "within tolerance": (g("same bar") + g("delayed")) / n if n else np.nan,
            "delayed": g("delayed") / n if n else np.nan,
            "Binance first": int((m["leader"] == "Binance first").sum()) if n else 0,
            "OKX first": int((m["leader"] == "OKX first").sum()) if n else 0,
            "Binance only": g("Binance only") / n if n else np.nan, "OKX only": g("OKX only") / n if n else np.nan,
            "OKX: no bar": g("OKX: no bar"), "OKX: bar without trades": g("OKX: bar without trades"),
            "Binance: no bar": g("Binance: no bar"), "Binance: bar without trades": g("Binance: bar without trades")}


def exit_agreement(dig, q) -> dict:
    """For A/C trade pairs entered on the same bar: share with the same exit time (or both still open)."""
    same, n = 0, 0
    for bd in book_digests(dig, q).values():
        a, c = bd["trades"]["A"], bd["trades"]["C"]
        if not len(a) or not len(c):
            continue
        a = a.assign(decision_time=pd.to_datetime(a["decision_time"], utc=True))
        c = c.assign(decision_time=pd.to_datetime(c["decision_time"], utc=True))
        j = a.merge(c, on="decision_time", suffixes=("_a", "_c"))
        n += len(j)
        same += int(((j["exit_time_a"] == j["exit_time_c"]) |
                     (j["exit_time_a"].isna() & j["exit_time_c"].isna())).sum())
    return {"same-bar entry pairs": n, "same exit": same / n if n else np.nan}


def influence(dig, q, x, y, cost=lambda v, a: 12.0) -> dict:
    """Is the sleeve difference x − y carried by one asset or one year?  Leave-one-asset-out Δ Sharpe range and the
    share of the summed daily difference coming from the largest asset and the largest calendar year."""
    px, py = panel(dig, q, x, cost), panel(dig, q, y, cost)
    assets = [a for a in px.columns if a in py.columns]
    if not assets:
        return {}
    px, py = px[assets], py[assets]
    full = qt.sharpe(px.mean(axis=1).dropna().to_numpy()) - qt.sharpe(py.mean(axis=1).dropna().to_numpy())
    loo = {}
    for a in assets:
        rest = [b for b in assets if b != a]
        if not rest:
            continue
        loo[a] = (qt.sharpe(px[rest].mean(axis=1).dropna().to_numpy())
                  - qt.sharpe(py[rest].mean(axis=1).dropna().to_numpy()))
    n_t = px.notna().sum(axis=1).replace(0, np.nan)
    contrib = ((px - py).div(n_t, axis=0)).sum()                    # each asset's part of the summed sleeve gap
    year = (px - py).div(n_t, axis=0).sum(axis=1)
    by_year = year.groupby(year.index.year).sum()
    tot_abs = contrib.abs().sum()
    a_max = contrib.abs().idxmax() if len(contrib) else None
    return {"Δ Sharpe": full, "LOO min": min(loo.values()) if loo else np.nan, "LOO max": max(loo.values()) if loo else np.nan,
            "most influential asset": max(loo, key=lambda a: abs(loo[a] - full)) if loo else None,
            "largest asset share of |gap|": float(contrib.abs().max() / tot_abs) if tot_abs > 0 else np.nan,
            "largest-gap asset": a_max,
            "largest year": int(by_year.abs().idxmax()) if len(by_year) else None,
            "largest year share of |gap|": float(by_year.abs().max() / by_year.abs().sum()) if by_year.abs().sum() > 0 else np.nan}


def okx_first_choice(pt: pd.DataFrame, q: str) -> tuple[str, str]:
    """(literal pre-registered rule, amended OKX-first rule) signal source from a paired table with 'x − y' rows."""
    def beats(x, y):
        if f"{x} − {y}" in pt.index:
            r = pt.loc[f"{x} − {y}"]; d, lo = r["Δ Sharpe"], r["CI low"]
        elif f"{y} − {x}" in pt.index:
            r = pt.loc[f"{y} − {x}"]; d, lo = -r["Δ Sharpe"], -r["CI high"]
        else:
            return False
        return bool(d > C.DECISION_MARGIN_SHARPE and lo > 0)
    literal = "Binance X-USDT" if beats("B", "C") else ("OKX X-USDT" if beats("CU", "C") else f"OKX X-{q}")
    order = [("C", f"OKX X-{q}"), ("CU", "OKX X-USDT"), ("B", "Binance X-USDT")]
    amended = next(name for i, (v, name) in enumerate(order) if not any(beats(w, v) for w, _ in order[i + 1:]))
    return literal, amended
