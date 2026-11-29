"""Study-specific helpers of binance_okx_strategy_transfer.ipynb (data assembly, variant runs, sleeves, books, fills).

Library pieces used: quant_forge.data (Binance klines cache, OKX candles), quant_forge.strategies (frozen rules),
quant_forge.strategy_testing (ledgers, rebase_trades, match_signals) and quant_forge.evaluation.portfolio (paired
month-block bootstrap).  Everything downloaded is cached under transfer_config.CACHE_DIR.
"""
from __future__ import annotations

import io
import json
import tarfile
import time
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import quant_forge.strategies as qs
import quant_forge.strategy_testing as qt
from quant_forge import data as qd
from quant_forge.data import okx
from quant_forge.evaluation.portfolio import bootstrap_sharpe, month_labels, paired_differences
from quant_forge.strategy_testing.analysis import max_dd_from_returns, sleeve_returns

import transfer_config as C

DAY = pd.Timedelta(days=1)
RAW = {"fee_bps": 0.0, "slippage_ticks": 0}


# ===================================================================================================== data
def binance_bars(interval: str) -> dict:
    """Binance spot USDT bars of the whole universe from the existing kline cache (never updated here)."""
    return dict(qd.load_binance_bars(C.ASSETS, end=C.DATA_END, interval=interval, quote=C.BINANCE_QUOTE,
                                     warmup_days=C.WARMUP_DAYS, update=False))


def okx_bars(quote: str, bar: str, empty_bars: str = C.OKX_EMPTY_BARS) -> dict:
    """OKX spot bars ``{asset: bars}`` of ``<asset>-<quote>`` (assets without candles omitted)."""
    return dict(qd.load_okx_bars(C.ASSETS, end=C.DATA_END, quote=quote, bar=bar, warmup_days=C.WARMUP_DAYS,
                                 empty_bars=empty_bars))


def okx_series(inst: str, bar: str) -> pd.DataFrame:
    """Bars of one OKX instrument (FX crosses), no warm-up dropped."""
    c = okx.load_okx_candles(inst, bar, end=C.DATA_END)
    return okx.okx_candles_to_bars(c, bar=bar, end=C.DATA_END, warmup_days=0)


def first_valid(b: pd.DataFrame) -> pd.Timestamp | None:
    ok = b["complete"].astype(bool)
    return b.loc[ok, "bar_start"].iloc[0] if ok.any() else None


def coverage_row(b: pd.DataFrame, bar_td: pd.Timedelta) -> dict:
    """First / last bar, bars, missing bars on the regular grid, gap episodes (> 1 bar), bars without trades
    (volume 0) and the traded share = bars with trades / bars expected on the grid."""
    if b is None or not len(b):
        return {"first_bar": pd.NaT, "last_bar": pd.NaT, "bars": 0, "missing_bars": np.nan, "zero_volume_bars": np.nan,
                "gap_episodes": np.nan, "longest_gap_bars": np.nan, "traded_share": np.nan}
    seq = b["bar_seq"].to_numpy()
    jumps = np.diff(seq) - 1
    expected = seq[-1] - seq[0] + 1
    traded = b["volume"].to_numpy(float) > 0
    return {"first_bar": b["bar_start"].iloc[0], "last_bar": b["bar_end"].iloc[-1], "bars": len(b),
            "missing_bars": int(jumps.sum()), "zero_volume_bars": int((~traded).sum()),
            "gap_episodes": int((jumps > 0).sum()), "longest_gap_bars": int(jumps.max()) if len(jumps) else 0,
            "traded_share": float(traded.sum() / expected)}


def gap_list(b: pd.DataFrame, bar_td: pd.Timedelta) -> pd.DataFrame:
    """Missing-bar episodes (start of the hole, length in bars) and zero-volume bars of one bar frame."""
    seq = b["bar_seq"].to_numpy()
    j = np.flatnonzero(np.diff(seq) > 1)
    rows = [{"gap_start": b["bar_end"].iloc[k], "missing_bars": int(seq[k + 1] - seq[k] - 1), "kind": "missing"}
            for k in j]
    rows += [{"gap_start": t, "missing_bars": 1, "kind": "zero volume"} for t in b.loc[b["volume"] <= 0, "bar_start"]]
    return pd.DataFrame(rows, columns=["gap_start", "missing_bars", "kind"])


def traded_share(b: pd.DataFrame, window) -> float:
    """Share of bars with trades (volume > 0) in ``[window)``, by bar start."""
    m = (b["bar_start"] >= window[0]) & (b["bar_start"] < window[1])
    return float((b.loc[m, "volume"] > 0).mean()) if m.any() else np.nan


def matched_window(bin_b, okx_b, preroll_days: float = C.PREROLL_DAYS):
    """[start, end) of trades counted on one asset: both venues live, OKX pre-roll elapsed, until DATA_END."""
    f = [first_valid(bin_b) if bin_b is not None else None, first_valid(okx_b) if okx_b is not None else None]
    if any(x is None for x in f):
        return None
    start = (max(f) + pd.Timedelta(days=preroll_days)).ceil("D")
    return (start, C.DATA_END) if start < C.DATA_END else None


def instrument_snapshots():
    """Latest cached instrument lists of www.okx.com and eea.okx.com (downloaded and stored once if absent)."""
    files = sorted(C.CACHE_DIR.glob("instruments_global_*.json"))
    if not files:
        C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H%M%SZ")
        for name, url in (("global", okx.OKX_REST_URL), ("eea", okx.OKX_EEA_REST_URL)):
            data = okx.okx_get("/api/v5/public/instruments", {"instType": "SPOT"}, base_url=url)
            (C.CACHE_DIR / f"instruments_{name}_{stamp}.json").write_text(
                json.dumps({"retrieved_utc": stamp, "base_url": url, "data": data}))
        files = sorted(C.CACHE_DIR.glob("instruments_global_*.json"))
    g = json.loads(files[-1].read_text())
    stamp = files[-1].stem.split("_")[-1]
    e = json.loads((C.CACHE_DIR / f"instruments_eea_{stamp}.json").read_text())

    def frame(d):
        df = pd.DataFrame(d["data"])
        df["listTime"] = pd.to_datetime(pd.to_numeric(df["listTime"].replace("", np.nan)), unit="ms", utc=True)
        for c in ("tickSz", "lotSz", "minSz"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["tradeQuoteCcyList"] = df["tradeQuoteCcyList"].apply(lambda x: ",".join(x) if isinstance(x, list) else x)
        return df
    return frame(g), frame(e), stamp


def synthetic_bars(base: pd.DataFrame, fx: pd.DataFrame, *, divide: bool = False) -> pd.DataFrame:
    """``base`` prices converted with a same-bar FX series (open with the FX open, close with the FX close).

    Used to translate a USDT-quoted price path into EUR (``X-USDT x USDT-EUR``) or USDC (``X-USDT / USDC-USDT``) with
    unchanged timing; bars without an FX bar are dropped.  High/low are only kept consistent (they are not used by
    the ledgers, which mark at closes and fill at opens).
    """
    f = fx.set_index("bar_start")[["open", "close", "complete"]]
    b = base.join(f, on="bar_start", rsuffix="_fx", how="inner")
    fo, fc = b["open_fx"].to_numpy(float), b["close_fx"].to_numpy(float)
    if divide:
        fo, fc = 1.0 / fo, 1.0 / fc
    out = base.loc[b.index].copy()
    out["open"] = b["open"].to_numpy(float) * fo
    out["close"] = b["close"].to_numpy(float) * fc
    out["high"] = np.maximum.reduce([b["high"].to_numpy(float) * fc, out["open"], out["close"]])
    out["low"] = np.minimum.reduce([b["low"].to_numpy(float) * fc, out["open"], out["close"]])
    out["complete"] = (b["complete"].astype(bool) & b["complete_fx"].astype(bool)).astype(int).to_numpy()
    return out


def indicator_series(bars: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """The strategy's own decision-time indicators on every bar (frozen default parameters, raw costs)."""
    st = qs.get_strategy(strategy)
    cfg = st.make_config(None, **RAW)
    pb = qs.prepare_bars(bars, volume_column=st.volume_column(cfg))
    feats = st.compute_features(pb, cfg)
    df = pd.DataFrame({k: v for k, v in feats.items()})
    df.index = pd.to_datetime(pb.end_us.astype(np.int64), unit="us", utc=True)
    df["close"] = pb.c
    return df


# ===================================================================================================== runs
def raw_run(bars: pd.DataFrame, strategy: str):
    return qs.run_strategy(bars, strategy, **RAW)


def ledger(trades, bars, window, fee_bps: float, slip_bps: float, label: str = ""):
    return qt.build_ledger(trades, bars, "directional", window=window,
                           costs=qt.CostAssumptions(fee_bps, slip_bps, label or "c"), sizing=C.SIZING)


@dataclass
class AssetRuns:
    """The raw trade lists of one asset and strategy needed for every variant."""
    asset: str
    window: tuple
    bin_bars: pd.DataFrame
    okx_bars: dict                                     # quote -> bars
    trades: dict = field(default_factory=dict)          # variant -> trades frame on its execution bars
    exec_bars: dict = field(default_factory=dict)       # variant -> execution bar frame
    signals: dict = field(default_factory=dict)         # venue key -> entry-signal decision times


def build_asset_runs(asset, strategy, bin_b, okx_by_quote: dict, exec_quote: str, window,
                     raw_cache: dict | None = None) -> AssetRuns:
    """A, B, C (and C_USDT->q when exec_quote != USDT) trade lists for one asset on one execution book.

    A    Binance signals, Binance fills          B    Binance signals, OKX <exec_quote> fills
    C    OKX <exec_quote> signals and fills      CU   OKX USDT signals, OKX <exec_quote> fills
    """
    raw_cache = {} if raw_cache is None else raw_cache

    def raw(key, b):
        if key not in raw_cache:
            raw_cache[key] = raw_run(b, strategy)
        return raw_cache[key]

    ex = okx_by_quote[exec_quote]
    r = AssetRuns(asset, window, bin_b, okx_by_quote)
    ra = raw(("binance", asset), bin_b)
    rc = raw(("okx", exec_quote, asset), ex)
    r.trades["A"], r.exec_bars["A"] = ra.trades, bin_b
    r.trades["B"], r.exec_bars["B"] = qt.rebase_trades(ra.trades, ex), ex
    r.trades["C"], r.exec_bars["C"] = rc.trades, ex
    r.signals["binance"] = ra.events.loc[ra.events["side"] > 0, "decision_time"]
    r.signals[f"okx_{exec_quote}"] = rc.events.loc[rc.events["side"] > 0, "decision_time"]
    if exec_quote != "USDT" and "USDT" in okx_by_quote:
        ru = raw(("okx", "USDT", asset), okx_by_quote["USDT"])
        r.trades["CU"], r.exec_bars["CU"] = qt.rebase_trades(ru.trades, ex), ex
        r.signals["okx_USDT"] = ru.events.loc[ru.events["side"] > 0, "decision_time"]
    return r


def variant_ledgers(runs: list[AssetRuns], costs: dict, variants=("A", "B", "C", "CU"), fill_prices=None) -> dict:
    """``{variant: {asset: Ledger}}``; ``costs[variant] = (fee_bps, slip_bps)`` or ``costs[(variant, asset)]``."""
    out = {v: {} for v in variants}
    for r in runs:
        for v in variants:
            if v not in r.trades:
                continue
            fee, slip = costs.get((v, r.asset), costs.get(v))
            tr = r.trades[v]
            if fill_prices is not None:
                fp = fill_prices.get((v, r.asset))
                tr = qt.rebase_trades(tr, r.exec_bars[v], fill_prices=fp) if fp is not None else tr
            out[v][r.asset] = ledger(tr, r.exec_bars[v], r.window, fee, slip, v)
    return out


def daily_panel(ledgers: dict) -> pd.DataFrame:
    cols = {a: l.daily_returns for a, l in ledgers.items()}
    return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()


def sleeve_stats(ledgers: dict, name: str = "") -> dict:
    """Equal-weight sleeve of fixed-notional assets: annual return, Sharpe, max drawdown, trades, turnover."""
    p = daily_panel(ledgers)
    s = sleeve_returns(p)
    trades = pd.concat([l.trades.assign(asset=a) for a, l in ledgers.items() if len(l.trades)], ignore_index=True) \
        if any(len(l.trades) for l in ledgers.values()) else pd.DataFrame()
    closed = trades[trades["status"] == "closed"] if len(trades) else trades
    asset_years = float(p.notna().sum().sum() / 365.0) if len(p) else np.nan
    years = len(s) / 365.0 if len(s) else np.nan
    return {"variant": name, "assets": int(p.shape[1]), "days": int(len(s)), "asset_years": asset_years,
            "trades": int(len(trades)), "trades_per_asset_year": len(trades) / asset_years if asset_years else np.nan,
            "turnover_x_notional_per_asset_year": 2 * len(trades) / asset_years if asset_years else np.nan,
            "win_rate": float((closed["net_pnl"] > 0).mean()) if len(closed) else np.nan,
            "mean_trade_bps": float(1e4 * closed["net_return"].mean()) if len(closed) else np.nan,
            "net_pnl": float(sum(l.daily_pnl.sum() for l in ledgers.values())),
            "ann_return": float(s.mean() * 365) if len(s) else np.nan,
            "sharpe": qt.sharpe(s.to_numpy()) if len(s) else np.nan,
            "max_dd": max_dd_from_returns(s, additive=True) if len(s) else np.nan,
            "exposure": float(np.nanmean([l.position.ne(0).mean() for l in ledgers.values()])) if ledgers else np.nan}


def paired_table(series: dict, pairs, n_boot=C.BOOTSTRAP_N, seed=C.SEED) -> pd.DataFrame:
    """Sharpe differences of sleeve series on their common calendar with a paired month-block bootstrap."""
    df = pd.DataFrame(series).dropna()
    if len(df) < 60:
        return pd.DataFrame(columns=["Δ Sharpe", "CI low", "CI high", "P(Δ > 0)", "days"])
    months = month_labels(df.index)
    boot = dict(zip(df.columns, bootstrap_sharpe(df.to_numpy().T, months, n_boot=n_boot, seed=seed)))
    out = paired_differences({k: df[k].to_numpy() for k in df.columns}, boot, pairs)
    out["days"] = len(df)
    return out


def sharpe_ci(s: pd.Series, n_boot=C.BOOTSTRAP_N, seed=C.SEED):
    s = s.dropna()
    if len(s) < 60:
        return np.nan, np.nan
    b = bootstrap_sharpe(s.to_numpy()[None, :], month_labels(s.index), n_boot=n_boot, seed=seed)[0]
    b = b[np.isfinite(b)]
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


# ===================================================================================================== order books
BOOK_CACHE = C.CACHE_DIR / "books"


def _book_file_urls(inst: str, day: str) -> list:
    ms = int(pd.Timestamp(day, tz="UTC").value // 10 ** 6)
    data = okx.okx_get("/api/v5/public/market-data-history",
                       {"module": 4, "instType": "SPOT", "instIdList": inst, "dateAggrType": "daily",
                        "begin": ms, "end": ms})
    urls = []
    for d in data:
        for det in d.get("details", []):
            for g in det.get("groupDetails", []):
                urls.append((g["filename"], float(g.get("sizeMB") or 0), g["url"]))
    return urls


def _impact(levels: list, notional: float, side: int) -> float:
    """Average fill price of a market order of `notional` quote currency walking `levels` [[px, sz, n], ...]."""
    spent, qty = 0.0, 0.0
    for px, sz, *_ in levels:
        px, sz = float(px), float(sz)
        if px <= 0 or sz <= 0:                        # placeholder levels of thin early books
            continue
        take = min(sz, (notional - spent) / px)
        spent += take * px
        qty += take
        if spent >= notional * (1 - 1e-12):
            return spent / qty
    return np.nan                                     # book too thin for the order


def book_snapshots(inst: str, day: str, *, hours=range(0, 24, 4), notional=C.ORDER_BOOK_NOTIONAL,
                   step_minutes: int | None = None) -> pd.DataFrame:
    """Quoted spread and market-order impact of `notional` at the 4-hourly snapshots of one day (cached).

    OKX L2 400-level files hold a full snapshot every 15 minutes; the snapshot at each 4h boundary (the fill time of
    both strategies' next-open orders) is used as is, without replaying the updates in between.  With
    ``step_minutes=15`` every snapshot of the day is kept (separate cache file), which covers the fill times of 30m and
    1h strategies.
    """
    BOOK_CACHE.mkdir(parents=True, exist_ok=True)
    path = BOOK_CACHE / (f"{inst}_{day}.parquet" if step_minutes is None else f"{inst}_{day}_m{step_minutes}.parquet")
    if path.exists():
        return pd.read_parquet(path)
    rows = []
    if step_minutes is not None:
        hours = [m / 60 for m in range(0, 24 * 60, step_minutes)]
    want = {int((pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=h)).value // 10 ** 6) for h in hours}
    for fname, size, url in _book_file_urls(inst, day):
        req = urllib.request.Request(url, headers={"User-Agent": "quantforge-research"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    blob = resp.read()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
            for member in tf.getmembers():
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                for line in fh:
                    if b'"snapshot"' not in line[:80]:
                        continue
                    d = json.loads(line)
                    ts = int(d["ts"])
                    key = ts - ts % 60_000                        # snapshots are stamped a few ms after the minute
                    if key not in want:
                        continue
                    asks = [x for x in d["asks"] if float(x[0]) > 0 and float(x[1]) > 0]
                    bids = [x for x in d["bids"] if float(x[0]) > 0 and float(x[1]) > 0]
                    if not asks or not bids:
                        continue
                    d["asks"], d["bids"] = asks, bids
                    ask, bid = float(asks[0][0]), float(bids[0][0])
                    mid = (ask + bid) / 2
                    buy = _impact(d["asks"], notional, 1)
                    sell = _impact(d["bids"], notional, -1)
                    rows.append({"inst": inst, "ts": pd.Timestamp(key, unit="ms", tz="UTC"), "mid": mid,
                                 "half_spread_bps": 1e4 * (ask - bid) / 2 / mid,
                                 "buy_cost_bps": 1e4 * (buy / mid - 1) if np.isfinite(buy) else np.nan,
                                 "sell_cost_bps": 1e4 * (1 - sell / mid) if np.isfinite(sell) else np.nan,
                                 "depth_ask_quote": sum(float(p) * float(s) for p, s, *_ in d["asks"]),
                                 "depth_bid_quote": sum(float(p) * float(s) for p, s, *_ in d["bids"])})
        del blob
    out = pd.DataFrame(rows, columns=["inst", "ts", "mid", "half_spread_bps", "buy_cost_bps", "sell_cost_bps",
                                      "depth_ask_quote", "depth_bid_quote"]).drop_duplicates("ts")
    out.to_parquet(path, index=False)
    return out


def current_books(insts_okx: list, symbols_binance: list, notional=C.ORDER_BOOK_NOTIONAL) -> pd.DataFrame:
    """One current snapshot per instrument on both venues (dated; a single point, not a history)."""
    rows = []
    for inst in insts_okx:
        try:
            d = okx.okx_get("/api/v5/market/books", {"instId": inst, "sz": 400})
        except okx.OKXError:
            continue
        if not d or not d[0]["asks"] or not d[0]["bids"]:
            continue
        asks, bids = d[0]["asks"], d[0]["bids"]
        rows.append(_book_row("OKX", inst, asks, bids, notional))
        time.sleep(0.06)
    for sym in symbols_binance:
        req = urllib.request.Request(f"https://api.binance.com/api/v3/depth?symbol={sym}&limit=1000",
                                     headers={"User-Agent": "quantforge-research"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                d = json.load(resp)
        except Exception:
            continue
        rows.append(_book_row("Binance", sym, d["asks"], d["bids"], notional))
        time.sleep(0.1)
    out = pd.DataFrame(rows)
    out["retrieved_utc"] = pd.Timestamp.now(tz="UTC").floor("s")
    return out


def _book_row(venue, inst, asks, bids, notional):
    ask, bid = float(asks[0][0]), float(bids[0][0])
    mid = (ask + bid) / 2
    buy, sell = _impact(asks, notional, 1), _impact(bids, notional, -1)
    return {"venue": venue, "inst": inst, "half_spread_bps": 1e4 * (ask - bid) / 2 / mid,
            "buy_cost_bps": 1e4 * (buy / mid - 1) if np.isfinite(buy) else np.nan,
            "sell_cost_bps": 1e4 * (1 - sell / mid) if np.isfinite(sell) else np.nan}


# ===================================================================================================== minute fills
MINUTE_CACHE = C.CACHE_DIR / "minutes"


def minute_fills(venue: str, inst: str, times, delays=C.FILL_DELAYS_MIN) -> pd.DataFrame:
    """Close of minute ``d`` after each fill time (1-minute candles of the execution venue, cached per instrument).

    Returns a frame indexed by fill time with columns ``open_1m`` (first minute open) and ``close_{d}m``.
    """
    MINUTE_CACHE.mkdir(parents=True, exist_ok=True)
    path = MINUTE_CACHE / f"{venue}_{inst}.parquet"
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["t", "open_1m"] +
                                                                     [f"close_{d}m" for d in delays])
    times = pd.DatetimeIndex(pd.to_datetime(list(times), utc=True)).unique()
    todo = times.difference(pd.DatetimeIndex(pd.to_datetime(have["t"], utc=True))).sort_values()
    n = max(delays)
    span = 300 if venue == "OKX" else 1000              # minutes returned by one request
    new = []
    k0 = 0
    todo_ms = (todo.asi8 // 10 ** 6) if len(todo) else np.zeros(0, np.int64)
    while k0 < len(todo):
        start = int(todo_ms[k0])                         # one request covers every fill time within the span
        k1 = int(np.searchsorted(todo_ms, start + (span - n) * 60_000, side="right"))
        if venue == "OKX":
            try:
                rows = okx.okx_get("/api/v5/market/history-candles",
                                   {"instId": inst, "bar": "1m", "after": start + span * 60_000, "limit": span})
            except okx.OKXError as exc:            # only an unknown instrument means "no data"; rate limits raise
                if exc.code != okx.UNKNOWN_INSTRUMENT:
                    raise
                rows = []
            k = [(int(r[0]), float(r[1]), float(r[4])) for r in rows]
            time.sleep(0.1)
        else:
            req = urllib.request.Request(f"https://api.binance.com/api/v3/klines?symbol={inst}&interval=1m"
                                         f"&startTime={start}&limit={span}", headers={"User-Agent": "quantforge-research"})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        rows = json.load(resp)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2 * (attempt + 1))
            k = [(int(r[0]), float(r[1]), float(r[4])) for r in rows]
            time.sleep(0.05)
        by = {ts: (o, c) for ts, o, c in k}
        for ms in todo_ms[k0:k1]:
            ms = int(ms)
            row = {"t": pd.Timestamp(ms, unit="ms", tz="UTC"), "open_1m": by.get(ms, (np.nan, np.nan))[0]}
            for d in delays:
                row[f"close_{d}m"] = by.get(ms + (d - 1) * 60_000, (np.nan, np.nan))[1]
            new.append(row)
        k0 = k1
        if len(new) >= 500:
            have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
            have.to_parquet(path, index=False)
            new = []
    if new:
        have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
        have.to_parquet(path, index=False)
    have["t"] = pd.to_datetime(have["t"], utc=True)
    return have.drop_duplicates("t").set_index("t").reindex(times)
