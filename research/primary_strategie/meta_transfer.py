"""Study helpers of binance_okx_meta_label_transfer.ipynb.

Library pieces used: quant_forge.data (Binance klines cache, OKX candles cache), quant_forge.strategies and
quant_forge.strategy_testing (registered strategies, cross_venue_run), quant_forge.features (elapsed-time families),
quant_forge.metalabeling (walk-forward fit of the frequency study's model), quant_forge.models (Platt calibrator),
quant_forge.sizing (rule sizes and their normalisation) and quant_forge.evaluation (daily mark-to-market, paired
month-block bootstrap).  Study code reused from the transfer study: transfer_helpers / transfer_extended (bars,
digests, matched windows, verdicts).  Nothing here downloads data: every loader runs with ``update=False``.
"""
from __future__ import annotations

import glob
import heapq
import json

import numpy as np
import pandas as pd

import quant_forge.strategies as qs
import quant_forge.strategy_testing as qt
from quant_forge import data as qd
from quant_forge import evaluation as qe
from quant_forge import features as qf
from quant_forge import metalabeling as ml
from quant_forge import sizing as qz
from quant_forge.evaluation.economics import exposure_path
from quant_forge.models import PlattCalibrator
from quant_forge.utils import DiskCache, frame_fingerprint
from quant_forge.validation.calendar_kfold import to_int64_ns

import meta_transfer_config as M
import transfer_config as TC
import transfer_extended as X

DAY = pd.Timedelta(days=1)
NS_MAX = np.iinfo(np.int64).max
LAST_DAY = M.DATA_END - DAY                        # 2026-11-18: last calendar day of every daily series
ID_COLS = ["venue", "config", "model", "strategy", "asset", "model_asset", "signal_instrument",
           "execution_instrument", "trade_id", "event_id", "side", "trade_status", "decision_time", "entry_time",
           "exit_decision_time", "exit_time", "label_time", "exit_eval_time", "entry_price", "exit_eval_price",
           "gross_return", "book_in_bps", "book_out_bps"]


def spot_kwargs(strategy: str) -> dict:
    """Raw fills (no fee, no slippage) and the strategy's spot long/flat overrides, as in the transfer study."""
    return X.spot_kwargs(strategy)


# ===================================================================================================== universe
def transfer_artifact() -> dict:
    return json.loads(M.TRANSFER_ARTIFACT.read_text())


def evaluation_universe(digests: dict) -> pd.DataFrame:
    """Eligible EUR instruments of the transfer artifact and their matched windows (from the transfer digests).

    One row per (configuration, eligible asset): eligible (artifact), in the matched comparison (digest
    ``in_comparison``: both venues live, 90-day OKX pre-roll, >= 180 days), the window, and whether the asset is
    in the Binance training universe (SEEN).
    """
    art = transfer_artifact()
    rows = []
    for c in M.CONFIGS:
        elig = art["transfer_study_all_strategies"]["strategies"][c.strategy]["eligible"]
        for a in elig:
            bd = digests[c.strategy][a]["books"].get("EUR", {})
            w = bd.get("window")
            rows.append({"config": c.key, "strategy": c.strategy, "asset": a, "eligible": True,
                         "in_matched_comparison": bool(bd.get("in_comparison", False)),
                         "window_start": w[0] if w else pd.NaT, "window_end": w[1] if w else pd.NaT,
                         "matched_days": (w[1] - w[0]).days if w else 0,
                         "seen_on_binance": a in M.TRAIN_ASSETS})
    return pd.DataFrame(rows)


# ===================================================================================================== bars
def binance_bars(interval: str, assets) -> dict:
    return dict(qd.load_binance_bars(list(assets), end=M.DATA_END, interval=interval, warmup_days=M.WARMUP_DAYS,
                                     update=False))


def okx_bars(quote: str, bar: str, assets) -> dict:
    return dict(qd.load_okx_bars(list(assets), end=M.DATA_END, quote=quote, bar=bar, warmup_days=M.WARMUP_DAYS,
                                 update=False, empty_bars=M.OKX_EMPTY_BARS))


# ===================================================================================================== features
def okx_features(usdt: dict, eur: dict, n_jobs: int = M.N_JOBS) -> dict:
    """Elapsed-time features of OKX signal instruments: ``{"USDT": {asset: frame}, "EUR": {asset: frame}}``.

    Own families (V, T, F, CAL) on the instrument's own bars (full history); panel families (M, R, X) from the
    OKX USDT panel as of each decision time, with the asset entering the cross-section through its signal
    instrument.  Rows from ``M.PANEL_FROM`` on (the evaluation needs 2024 onwards; the panel is as-of, <= 3 days).
    """
    from joblib import Parallel, delayed

    names = list(usdt)
    own_u = dict(zip(names, Parallel(n_jobs=n_jobs)(delayed(qf.elapsed_asset_features)(usdt[a]) for a in names)))
    own_e = {a: qf.elapsed_asset_features(b) for a, b in eur.items()}
    cut = lambda f: f.loc[f.index >= M.PANEL_FROM]          # noqa: E731
    base = {a: cut(f) for a, f in own_u.items()}
    pan_u = qf.asynchronous_panel_features(base)
    out = {"USDT": {a: pd.concat([base[a], pan_u[a]], axis=1) for a in names}, "EUR": {}}
    for a, f in own_e.items():
        d = dict(base)
        d[a] = cut(f)
        out["EUR"][a] = pd.concat([d[a], qf.asynchronous_panel_features(d)[a]], axis=1)
    return out


def candidate_columns(feature_frame: pd.DataFrame, strategy: str) -> tuple[list[str], list[str]]:
    """(transferable candidates, excluded) of the frequency study's set for one strategy: elapsed model columns
    without ``raw_close`` and the excluded columns, plus the strategy's LIB features (levels as ratios)."""
    cols = [c for c in qf.model_columns(feature_frame) if c != "raw_close"]
    lib = [c for c in lib_columns(strategy) if not c.endswith("_level")]
    keep = [c for c in cols if c not in M.EXCLUDED_COLUMNS] + lib
    return keep, [c for c in cols if c in M.EXCLUDED_COLUMNS]


def lib_columns(strategy: str) -> list[str]:
    names = qs.get_strategy(strategy).spec.feature_names
    probe = pd.DataFrame({n: [1.0] for n in names} | {"raw_close": [1.0]})
    return list(qf.relative_levels(probe, list(names), close_column="raw_close").columns)


# ===================================================================================================== costs
def okx_book_costs(assets) -> tuple[dict, dict, pd.DataFrame]:
    """Hour-matched 10k market-order cost of each EUR instrument (transfer notebook section 18).

    Returns ``(hourly {(asset, hour): bps}, instrument median {asset: bps}, snapshot frame)`` from the cached
    15-minute L2 snapshots of the transfer study's sample days (unfillable snapshots count as unaffordable, capped
    at 500 bps).
    """
    files = [f for a in assets for f in glob.glob(str(TC.CACHE_DIR / "books" / f"{a}-EUR_*_m15.parquet"))]
    bk = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    bk["asset"] = bk["inst"].str.split("-").str[0]
    bk["unfillable"] = bk[["buy_cost_bps", "sell_cost_bps"]].isna().any(axis=1)
    bk["cost_bps"] = bk[["buy_cost_bps", "sell_cost_bps"]].mean(axis=1).where(~bk["unfillable"], np.inf)
    bk["hour"] = bk["ts"].dt.hour
    hourly = bk.groupby(["asset", "hour"])["cost_bps"].median().clip(upper=M.COST_CAP_BPS).to_dict()
    inst = bk.groupby("asset")["cost_bps"].median().clip(upper=M.COST_CAP_BPS).to_dict()
    return hourly, inst, bk


def binance_book_costs() -> dict:
    """Cost of a 10k market order in the transfer study's current Binance snapshot, per asset (bps, capped)."""
    cur = pd.read_parquet(sorted(TC.CACHE_DIR.glob("current_books_*.parquet"))[-1])
    b = cur[cur["venue"] == "Binance"].assign(asset=lambda d: d["inst"].str.replace("USDT", "", regex=False))
    return b.set_index("asset")[["buy_cost_bps", "sell_cost_bps"]].mean(axis=1).clip(upper=M.COST_CAP_BPS).to_dict()


def hour_cost(hourly: dict, inst: dict, asset: str, times) -> np.ndarray:
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    base = inst[asset]
    return np.array([hourly.get((asset, h), base) if not pd.isna(h) else np.nan for h in t.hour], float)


# ===================================================================================================== events
def build_events(strategy: str, sig: pd.DataFrame, exe: pd.DataFrame, feats: pd.DataFrame, *, asset: str,
                 window=None, cross_venue: bool, book_cost) -> pd.DataFrame:
    """Every primary trade of one asset with decision-time features of the signal instrument.

    cross_venue  True: ``qt.cross_venue_run`` (signals and features on ``sig``, fills/exits/marks on ``exe``);
                 False: ``qs.run_strategy`` on ``exe`` (= ``sig``), the transfer study's own-venue run.
    window       keep trades entered in ``[w0, w1)`` (the transfer study's matched window); None = all.
    book_cost    ``f(times) -> bps per fill`` of the execution instrument (fees are added per scenario).
    Columns: identifiers and timestamps (decision, entry, exit decision, exit fill = label time), raw prices and
    the gross return to the exit or to the last close before the data end (open positions), the book cost of
    each fill, the elapsed-time features of the signal bar, the strategy's LIB features (levels as ratios).
    """
    kw = spot_kwargs(strategy)
    st = qs.get_strategy(strategy)
    if cross_venue:
        trades = qt.cross_venue_run(strategy, sig, exe, **kw).trades
        lib = qs.run_strategy(sig, strategy, evaluate=False, **kw).features
    else:
        r = qs.run_strategy(exe, strategy, **kw)
        trades, lib = r.trades, r.features
    t = trades.merge(lib, on="event_id", how="left", validate="1:1", indicator=True)
    assert (t.pop("_merge") == "both").all(), "an executed trade without its signal-bar features"
    if window is not None:
        t = t[(t["entry_time"] >= window[0]) & (t["entry_time"] < window[1])]
    t = t.reset_index(drop=True)
    F = feats.reindex(pd.DatetimeIndex(t["decision_time"]))
    assert F["raw_close"].notna().all(), "decision time without a signal bar in the feature frame"
    F.index = t.index
    libf = qf.relative_levels(t.assign(raw_close=F["raw_close"].to_numpy()), list(st.spec.feature_names),
                              close_column="raw_close")
    status = t["trade_status"].to_numpy()
    closed, opened = status == "closed", status == "open_at_end"
    last_close = float(exe["close"].iloc[-1])
    xp = np.where(closed, t["exit_price"].to_numpy(float),
                  np.where(opened, last_close, t["last_mark_price"].to_numpy(float)))
    x_eval = pd.Series(t["exit_time"]).where(closed, pd.Series(t["last_mark_time"]).where(~opened, LAST_DAY + DAY - pd.Timedelta(microseconds=1)))
    pe = t["entry_price"].to_numpy(float)
    side = t["side"].to_numpy(float)
    out = pd.DataFrame({"asset": asset, "trade_id": t["trade_id"].to_numpy(), "event_id": t["event_id"].to_numpy(),
                        "side": t["side"].astype(int).to_numpy(), "trade_status": status,
                        "decision_time": t["decision_time"], "entry_time": t["entry_time"],
                        "exit_decision_time": t["exit_decision_time"], "exit_time": t["exit_time"].where(closed),
                        "label_time": t["exit_time"].where(closed), "exit_eval_time": pd.to_datetime(x_eval, utc=True),
                        "entry_price": pe, "exit_eval_price": xp, "gross_return": side * (xp / pe - 1.0),
                        "exit_reason": t["exit_reason"].to_numpy()})
    out["book_in_bps"] = book_cost(out["entry_time"])
    out["book_out_bps"] = np.where(opened, 0.0, book_cost(out["exit_eval_time"].where(~opened)))
    return pd.concat([out, F, libf], axis=1)


def add_costs(ev: pd.DataFrame, fees: dict) -> pd.DataFrame:
    """Net returns and labels per fee scenario: ``net_<s>`` = side (x/e - 1) - c_in - c_out x/e with
    ``c = fee + book cost`` per fill (fee-like, linear, as the transfer study); open positions pay no exit cost and
    carry no label (``y_<s>`` NaN)."""
    ev = ev.copy()
    rel = 1.0 + ev["side"] * ev["gross_return"]
    is_open = ev["trade_status"].eq("open_at_end").to_numpy()
    closed = ev["trade_status"].eq("closed").to_numpy()
    for s, fee in fees.items():
        c_in = (fee + ev["book_in_bps"]) / 1e4
        c_out = np.where(is_open, 0.0, (fee + ev["book_out_bps"]) / 1e4)
        ev[f"c_in_{s}"], ev[f"c_out_{s}"] = c_in.to_numpy(), c_out
        ev[f"net_{s}"] = ev["gross_return"] - c_in - c_out * rel
        ev[f"y_{s}"] = np.where(closed, (ev[f"net_{s}"] > 0).astype(float), np.nan)
    return ev


# ===================================================================================================== walk-forward
def walk_forward(model: str, table: pd.DataFrame, windows, candidates: list[str], n_jobs: int = M.N_JOBS):
    """The frequency study's model fitted on SEEN Binance trades at every window start; predictions for every row
    decided inside a window (Binance and OKX rows; OKX rows carry ``model_asset`` labels outside SEEN, so they
    never train).  Cached per (model, window) under a key of the configuration, windows, candidates and data."""
    need = list(dict.fromkeys(M.MLCFG.required_columns() + ["strategy"] + list(candidates)))
    cache = DiskCache(M.CACHE_DIR / "walk_forward", key={
        "model": model, "config": M.MLCFG.cache_key(), "windows": [str(w) for w in windows],
        "candidates": list(candidates), "data": frame_fingerprint(table[need])})
    res = ml.run_walk_forward(table, [model], windows, {model: list(candidates)}, M.MLCFG, cache=cache,
                              n_jobs=min(n_jobs, len(windows)), inner_n_jobs=1, verbose=False)
    return res


def fit_diagnostics(res: dict) -> pd.DataFrame:
    rows = []
    for (m, w0), r in sorted(res.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        d = r.diagnostics
        k = d["constants"]
        t = d["tuning"]["LR-FULL"]
        rows.append({"model": m, "window": w0.date(), "training trades": d["n_train"],
                     "usable features": d["n_usable"], "C": t["params"]["C"], "inner log loss": t["inner_ll"],
                     "prior inner log loss": d["prior_inner_ll"], "beats prior (inner)": t["inner_ll"] < d["prior_inner_ll"],
                     "training win rate": k.prior, "p_be": k.p_be, "avg win": k.avg_win, "avg loss": k.avg_loss,
                     "vol median": k.vol_med, "Platt slope": d["platt"][0], "Platt intercept": d["platt"][1],
                     "test rows": d["n_test"]})
    return pd.DataFrame(rows)


# ===================================================================================================== local calibration
def local_calibration(pred: pd.DataFrame, windows, label: str = "y_primary") -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Alternative C for one configuration: per window, a Platt map fitted on the settled earlier OKX events'
    out-of-sample B probabilities (``label_time < w0``) when eligible (M.CAL_MIN_EVENTS, M.CAL_MIN_PER_CLASS).

    Returns ``(p_C, eligible, per-window table)``; where not eligible p_C = p_B and eligible = False.
    """
    pc = pred["p"].astype(float).copy()
    elig = pd.Series(False, index=pred.index)
    rows = []
    for w0, w1 in windows:
        cal = pred[(pred["label_time"] < w0) & pred[label].notna()]
        n, k = len(cal), int(cal[label].sum())
        ok = n >= M.CAL_MIN_EVENTS and min(k, n - k) >= M.CAL_MIN_PER_CLASS
        m = (pred["window"] == w0).to_numpy()
        row = {"window": w0.date(), "settled events": n, "wins": k, "losses": n - k, "eligible": ok,
               "events in window": int(m.sum()), "slope a": np.nan, "intercept b": np.nan,
               "mean p_B (cal. set)": cal["p"].mean() if n else np.nan, "win rate (cal. set)": k / n if n else np.nan}
        if ok:
            cm = PlattCalibrator().fit(cal["p"].to_numpy(float), cal[label].astype(int).to_numpy())
            if m.any():
                pc[m] = cm.predict(pred.loc[m, "p"].to_numpy(float))
                elig[m] = True
            row["slope a"], row["intercept b"] = cm.coefficients
        rows.append(row)
    return pc, elig, pd.DataFrame(rows)


# ===================================================================================================== sizing
def rule_sizes(pred: pd.DataFrame, consts: dict, p_col: str = "p") -> pd.DataFrame:
    """Requested sizes (units) of U, D, DxF, DxP (quant_forge.sizing, normalised by the training mean of each rule,
    capped at M.SIZE_CAP) and the diagnostic DxS (D with the strategy off in a window whose training win rate is
    below its break-even win rate)."""
    q = pred.assign(p=pred[p_col].to_numpy(float))
    used = {k: v for k, v in consts.items() if (q["window"] == k[1]).any()}
    S = qz.normalized_sizes(q, used, cap=M.SIZE_CAP, rules=tuple(M.RULES.values()))
    S = S.rename(columns={v: k for k, v in M.RULES.items()})
    on = np.array([used[(s, w)].prior >= used[(s, w)].p_be for s, w in zip(q["strategy"], q["window"])], bool)
    S["DxS"] = S["D"].to_numpy() * on
    return S


# ===================================================================================================== replay
def allocate(entry, exit_, req, budget_units: float) -> np.ndarray:
    """Sizes after the capital budget: entry notional of open positions <= ``budget_units``; positions release
    capital at their exit fill (an entry at the same instant can reuse it); all entries at the same instant are
    scaled by one common factor (pro rata).  Open positions (exit NaT) hold their capital to the end."""
    e = to_int64_ns(pd.to_datetime(entry, utc=True))
    xs = pd.to_datetime(exit_, utc=True)
    x = np.where(pd.isna(xs), NS_MAX, to_int64_ns(xs.fillna(pd.Timestamp(0, tz="UTC"))))
    w = np.asarray(req, dtype=float)
    order = np.lexsort((np.arange(len(e)), e))
    out = np.zeros(len(w))
    heap: list = []
    open_u = 0.0
    i = 0
    while i < len(order):
        t = e[order[i]]
        j = i
        while j < len(order) and e[order[j]] == t:
            j += 1
        while heap and heap[0][0] <= t:
            open_u -= heapq.heappop(heap)[1]
        grp = order[i:j]
        tot = w[grp].sum()
        room = max(budget_units - open_u, 0.0)
        sc = 1.0 if tot <= room + 1e-12 else (room / tot if tot > 0 else 1.0)
        for q in grp:
            s = w[q] * sc
            out[q] = s
            if s > 0:
                heapq.heappush(heap, (x[q], s))
                open_u += s
        i = j
    return out


class Book:
    """Daily mark-to-market of one event list on one venue's daily closes, per fee scenario.

    ``unit[s]`` = PnL of each (trade, day) per unit of entry notional: price move from the previous day close
    (entry price on the entry day, exit price on the exit day), minus the entry cost on the entry day and the exit
    cost (x / e) on the exit day; it sums exactly to the trade's ``net_<s>``.
    """

    def __init__(self, ev: pd.DataFrame, closes: pd.DataFrame, calendar: pd.DatetimeIndex, scenarios):
        self.ev = ev
        self.cal = calendar
        df = pd.DataFrame({"asset": ev["asset"].to_numpy(), "side": ev["side"].to_numpy(),
                           "entry_time": ev["entry_time"].to_numpy(), "exit_time": ev["exit_eval_time"].to_numpy(),
                           "entry_price": ev["entry_price"].to_numpy(), "trade_return_gross": ev["gross_return"].to_numpy()})
        td = qe.expand_trade_days(df, closes, fee_bps=0.0, calendar=calendar)
        self.td = td
        tr = td.trade
        first = np.r_[True, tr[1:] != tr[:-1]] if len(tr) else np.zeros(0, bool)
        last = np.r_[tr[1:] != tr[:-1], True] if len(tr) else np.zeros(0, bool)
        rel = 1.0 + ev["side"].to_numpy(float) * ev["gross_return"].to_numpy(float)
        self.unit = {}
        for s in scenarios:
            u = td.unit.copy()
            u[first] -= ev[f"c_in_{s}"].to_numpy(float)[tr[first]]
            u[last] -= (ev[f"c_out_{s}"].to_numpy(float) * rel)[tr[last]]
            chk = np.bincount(tr, weights=u, minlength=len(ev))
            assert np.allclose(chk, ev[f"net_{s}"].to_numpy(float), atol=1e-10), "mark-to-market != net returns"
            self.unit[s] = u

    def daily(self, sizes, scenario: str) -> np.ndarray:
        w = np.asarray(sizes, dtype=float)
        return np.bincount(self.td.day, weights=M.NOTIONAL * w[self.td.trade] * self.unit[scenario],
                           minlength=len(self.cal))


def sharpe(x) -> float:
    """Annualised Sharpe of daily PnL (x sqrt(365)); a series that never trades counts as 0."""
    x = np.asarray(x, dtype=float)
    if not np.any(x):
        return 0.0
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(365)) if sd > 0 else np.nan


def portfolio_row(daily, alloc, req, ev: pd.DataFrame, budget_units: float) -> dict:
    """Net PnL and return on K, daily Sharpe, max drawdown / K, exposure, turnover, accepted / rejected trades."""
    K = budget_units * M.NOTIONAL
    years = len(daily) / 365.0
    taken = alloc > 0
    exits = ev["exit_eval_time"]
    ex = exposure_path(ev["entry_time"][taken], exits[taken], alloc[taken], M.NOTIONAL) if taken.any() else {"mean": 0.0, "max_pos": 0}
    return {"net PnL": float(np.sum(daily)), "net return on K": float(np.sum(daily) / K),
            "ann. return on K": float(np.sum(daily) / K / years), "Sharpe": sharpe(daily),
            "max DD / K": qe.max_drawdown_daily(daily) / K, "exposure / K": ex["mean"] / K,
            "turnover (x K / yr)": 2 * M.NOTIONAL * float(np.sum(alloc)) / K / years,
            "signals": int(len(req)), "accepted": int((np.asarray(req) > 0).sum()),
            "rejected": int((np.asarray(req) <= 0).sum()),
            "cut by budget": int(((alloc < np.asarray(req) - 1e-12) & (np.asarray(req) > 0)).sum()),
            "mean size (taken)": float(alloc[taken].mean()) if taken.any() else np.nan}


# ===================================================================================================== inference
def bootstrap(series: dict, months: np.ndarray, seed: int = M.SEED) -> dict:
    """Bootstrap Sharpe draws of every series under the same month draws (paired); flat series -> 0."""
    names = list(series)
    B = qe.bootstrap_sharpe(np.vstack([np.asarray(series[n], float) for n in names]), months, n_boot=M.N_BOOT, seed=seed)
    # a series that never trades has Sharpe 0 in every draw; otherwise a draw whose resampled months are all flat
    # has no Sharpe and is dropped pairwise in `delta` (the frequency study's convention)
    return {n: (np.zeros_like(b) if not np.any(series[n]) else b) for n, b in zip(names, B)}


def delta(series: dict, boot: dict, a: str, b: str) -> dict:
    est = sharpe(series[a]) - sharpe(series[b])
    d = boot[a] - boot[b]
    d = d[np.isfinite(d)]
    lo, hi = (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))) if len(d) else (np.nan, np.nan)
    return {"comparison": f"{a} − {b}", "Δ Sharpe": est, "CI low": lo, "CI high": hi,
            "P(Δ > 0)": float((d > 0).mean()) if len(d) else np.nan,
            "verdict": X.classify_difference(est, lo, hi)}


def fmt_delta(r: dict) -> str:
    return f"{r['Δ Sharpe']:+.2f} [{r['CI low']:+.2f}, {r['CI high']:+.2f}]"


def block_mean_ci(d: np.ndarray, blocks: np.ndarray, seed: int = M.SEED, n_boot: int = M.N_BOOT) -> tuple:
    """Mean of per-event values ``d`` with a block bootstrap over ``blocks`` (e.g. label months)."""
    d = np.asarray(d, float)
    if not len(d):
        return np.nan, np.nan, np.nan
    bi = pd.factorize(pd.Series(blocks))[0]
    nb = bi.max() + 1
    s, c = np.bincount(bi, weights=d, minlength=nb), np.bincount(bi, minlength=nb)
    ix = np.random.default_rng(seed).integers(0, nb, size=(n_boot, nb))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = s[ix].sum(1) / c[ix].sum(1)
    boot = boot[np.isfinite(boot)]
    return float(d.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def log_loss(p, y) -> np.ndarray:
    return qe.log_loss_vector(np.asarray(p, float), np.asarray(y, float))


def brier(p, y) -> np.ndarray:
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def years_for_halfwidth(lo: float, hi: float, years: float, target: float = M.MARGIN) -> float:
    """Years of data for a ±target half-width, from the current interval (half-width ~ 1/sqrt(years))."""
    hw = (hi - lo) / 2
    return float(years * (hw / target) ** 2) if np.isfinite(hw) else np.nan


# ===================================================================================================== reconciliation
def digest_variant(cfg) -> str:
    return "C" if cfg.signal_quote == cfg.exec_quote else "CU"


def xcost(trades: pd.DataFrame, asset: str, hourly: dict, inst: dict) -> float:
    """The transfer study's per-(strategy, variant, asset) book cost: mean hour-matched cost over all fills."""
    fills = pd.concat([trades["entry_time"], trades["exit_time"].dropna()])
    if not len(fills):
        return float(inst[asset])
    hc = pd.Series(pd.DatetimeIndex(fills).hour).value_counts()
    c = np.array([hourly.get((asset, h), inst[asset]) for h in hc.index], float)
    return float(np.nansum(np.minimum(c, M.COST_CAP_BPS) * hc.to_numpy()) / hc.sum())


# ===================================================================================================== replays
def replay(ev: pd.DataFrame, req: pd.DataFrame, closes: pd.DataFrame, calendar, budget_units: float, scenarios):
    """Capital-constrained sizes of every policy (column of ``req``) and their daily PnL per scenario.

    The allocation depends only on the requested sizes and the timestamps, so a cost stress re-prices the same
    positions (same decisions)."""
    book = Book(ev, closes, calendar, scenarios)
    alloc = {p: allocate(ev["entry_time"], ev["exit_eval_time"], req[p].to_numpy(float), budget_units) for p in req}
    daily = {(s, p): book.daily(alloc[p], s) for s in scenarios for p in req}
    return book, alloc, daily


def permutation_null(pred: pd.DataFrame, consts: dict, book: Book, budget_units: float, scenario: str,
                     n_perm: int = M.N_PERM, seed: int = M.SEED, p_col: str = "p") -> tuple[float, np.ndarray]:
    """Random-filter null of D×P − D: the probabilities are shuffled among the events of each window (same
    windows, same sizes distribution, same inverse-volatility multipliers), D×P is rebuilt and replayed.
    Returns (observed Δ Sharpe, null draws)."""
    rng = np.random.default_rng(seed)
    base = rule_sizes(pred, consts, p_col)
    e, x = pred["entry_time"], pred["exit_eval_time"]
    s_d = sharpe(book.daily(allocate(e, x, base["D"].to_numpy(), budget_units), scenario))
    obs = sharpe(book.daily(allocate(e, x, base["DxP"].to_numpy(), budget_units), scenario)) - s_d
    groups = [np.asarray(ix) for ix in pred.groupby("window").indices.values()]
    p0 = pred[p_col].to_numpy(float)
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = p0.copy()
        for ix in groups:
            p[ix] = p0[rng.permutation(ix)]
        req = rule_sizes(pred.assign(_pp=p), consts, "_pp")["DxP"].to_numpy()
        null[i] = sharpe(book.daily(allocate(e, x, req, budget_units), scenario)) - s_d
    return obs, null


def leave_one_out(ev: pd.DataFrame, req: pd.DataFrame, closes, calendar, budget_units: float, scenario: str,
                  a: str = "DxP_B", b: str = "D", by: str = "asset") -> pd.DataFrame:
    """Δ Sharpe a − b with each value of ``by`` (asset, window, ...) removed in turn (no interval)."""
    rows = []
    for v in sorted(ev[by].unique()):
        m = (ev[by] != v).to_numpy()
        sub = ev.loc[m].reset_index(drop=True)
        r = req.loc[m].reset_index(drop=True)
        _, _, d = replay(sub, r[[a, b]], closes, calendar, budget_units, [scenario])
        rows.append({by: v, "events left": int(m.sum()),
                     "Δ Sharpe": sharpe(d[(scenario, a)]) - sharpe(d[(scenario, b)])})
    return pd.DataFrame(rows)
