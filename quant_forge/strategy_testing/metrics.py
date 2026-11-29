"""Performance, position, distribution and calendar metrics of a :class:`~.ledger.Ledger`.

Definitions (denominators and edge cases):

* closed-trade statistics use closed (and data-break censored, valued at their last mark) trades only; positions open
  at the end contribute to mark-to-market equity, never to win rate / expectancy / profit factor;
* zero closed trades: counts are 0, win rates / expectancy / profit factor / quantiles are NaN (undefined);
* win = net P&L > 0; profit factor = sum of winning net P&L / |sum of losing net P&L| (inf if no losers);
* expectancy = mean net P&L per closed trade (quote currency) and mean net return per closed trade;
* returns are measured on calendar (UTC) days from the bar-level mark-to-market equity, so volume / dollar bars and time
  bars are annualised by elapsed time (365 days per year); Sharpe = mean / std of daily returns x sqrt(365);
* drawdown = bar-level equity / running peak - 1 (depth) and the longest time below a previous peak (duration, days);
* exposure = share of window bars (time-weighted by bar duration) with an open position;
* turnover = traded notional (entries + exits) per year / average equity;
* top-trade concentration = share of the total net P&L contributed by the k best trades (NaN unless total > 0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .ledger import Ledger

YEAR_DAYS = 365.0
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def sharpe(daily_returns) -> float:
    x = np.asarray(daily_returns, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(YEAR_DAYS)) if sd > 0 else np.nan


def drawdown_stats(equity: pd.Series, capital: float | None = None) -> tuple[float, float]:
    """(max drawdown depth as a negative fraction, longest underwater duration in days).

    ``capital`` given (directional view, fixed notional): depth = (equity - running peak) / capital, because a
    non-compounding P&L curve is measured against the fixed capital; otherwise equity / running peak - 1."""
    if len(equity) == 0:
        return np.nan, np.nan
    v = equity.to_numpy(float)
    peak = np.maximum.accumulate(v)
    dd = (v - peak) / capital if capital else np.where(peak > 0, v / peak - 1.0, 0.0)
    under = dd < -1e-12
    if not under.any():
        return float(dd.min()), 0.0
    t = equity.index.asi8.astype(np.float64)
    edges = np.diff(np.r_[0, under.astype(np.int8), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)     # run [s, e)
    t_start = t[np.maximum(starts - 1, 0)]
    t_end = t[np.minimum(ends, len(t) - 1)]
    longest = float((t_end - t_start).max() / 86_400e9)
    return float(dd.min()), longest


def drawdown_series(equity: pd.Series, capital: float | None = None) -> pd.Series:
    peak = equity.cummax()
    if capital:
        return (equity - peak) / capital
    return (equity / peak - 1.0).where(peak > 0, 0.0)


def _closed(tr: pd.DataFrame) -> pd.DataFrame:
    return tr[tr["status"].isin(["closed", "censored_data_break"]) & tr["net_pnl"].notna()] if len(tr) else tr


def trade_stats(tr: pd.DataFrame, prefix: str = "") -> dict:
    c = _closed(tr)
    n = len(c)
    pnl = c["net_pnl"].to_numpy(float) if n else np.zeros(0)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    out = {
        "closed_trades": n,
        "win_rate": float((pnl > 0).mean()) if n else np.nan,
        "avg_win": float(wins.mean()) if len(wins) else np.nan,
        "avg_loss": float(losses.mean()) if len(losses) else np.nan,
        "expectancy": float(pnl.mean()) if n else np.nan,
        "mean_trade_return": float(c["net_return"].mean()) if n else np.nan,
        "median_trade_return": float(c["net_return"].median()) if n else np.nan,
        "profit_factor": (float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (np.inf if len(wins) else np.nan))
        if n else np.nan,
    }
    return {prefix + k: v for k, v in out.items()}


def summarize(ledger: Ledger, *, n_signals: int | None = None, window: tuple | None = None,
              bh_daily: pd.Series | None = None) -> dict:
    """One row of metrics for ``ledger`` restricted to ``window`` (default: the ledger's window)."""
    w0, w1 = window or ledger.window
    w0, w1 = pd.Timestamp(w0), pd.Timestamp(w1)
    tr = ledger.trades
    tr = tr[(tr["entry_time"] >= w0) & (tr["entry_time"] < w1)] if len(tr) else tr
    de = ledger.daily_equity
    de = de[(de.index >= w0.normalize()) & (de.index < w1)]
    eq = ledger.equity[(ledger.equity.index >= w0) & (ledger.equity.index <= w1)]
    start_eq = float(ledger.daily_equity[ledger.daily_equity.index < w0.normalize()].iloc[-1]) \
        if (ledger.daily_equity.index < w0.normalize()).any() else ledger.capital
    if ledger.view == "directional":
        rets = (de.diff().fillna(de.iloc[0] - start_eq) / ledger.capital) if len(de) else pd.Series(dtype=float)
    else:
        rets = (de / de.shift(1).fillna(start_eq) - 1.0) if len(de) else pd.Series(dtype=float)
    years = max(len(de), 1) / YEAR_DAYS
    end_eq = float(de.iloc[-1]) if len(de) else start_eq
    net = end_eq - start_eq
    c = _closed(tr)
    dd, dd_days = drawdown_stats(eq, ledger.capital if ledger.view == "directional" else None)
    pos = ledger.position[(ledger.position.index >= w0) & (ledger.position.index <= w1)]
    if len(pos) > 1:
        dur = np.diff(pos.index.asi8, prepend=pos.index.asi8[0] - np.median(np.diff(pos.index.asi8)))
        exposure = float((dur * (pos.to_numpy() != 0)).sum() / dur.sum())
    else:
        exposure = np.nan
    traded = float(tr["notional"].sum() + (c["qty"] * c["exit_price"]).sum()) if len(tr) else 0.0
    avg_eq = float(eq.mean()) if len(eq) else ledger.capital
    total_ret = (end_eq / start_eq - 1.0) if ledger.view != "directional" else net / ledger.capital
    row = {
        "view": ledger.view, "costs": ledger.costs.label if ledger.costs else "native",
        "window_start": w0, "window_end": w1, "days": len(de),
        "signals": n_signals, "entries": int(len(tr)),
        "open_at_end": int((tr["status"] == "open_at_end").sum()) if len(tr) else 0,
        "censored": int((tr["status"] == "censored_data_break").sum()) if len(tr) else 0,
        "long_entries": int((tr["side"] > 0).sum()) if len(tr) else 0,
        "short_entries": int((tr["side"] < 0).sum()) if len(tr) else 0,
        "start_equity": start_eq, "end_equity": end_eq, "net_pnl": net,
        "gross_pnl": float(c["gross_pnl"].sum()) if len(c) else 0.0,
        "fees": float(tr["fees"].sum(skipna=True)) if len(tr) else 0.0,
        "slippage": float(tr["slippage"].sum(skipna=True)) if len(tr) else 0.0,
        "funding": "not modelled (spot data)",
        "total_return": total_ret,
        "cagr": ((end_eq / start_eq) ** (1 / years) - 1.0) if (ledger.view != "directional" and end_eq > 0
                                                                and start_eq > 0) else total_ret / years,
        "ann_vol": float(rets.std(ddof=1) * np.sqrt(YEAR_DAYS)) if len(rets) > 1 else np.nan,
        "sharpe": sharpe(rets),
        "max_drawdown": dd, "max_dd_days": dd_days,
        "exposure": exposure,
        "turnover": traded / avg_eq / years if avg_eq > 0 else np.nan,
    }
    row["pct_long"] = row["long_entries"] / row["entries"] if row["entries"] else np.nan
    row.update(trade_stats(tr))
    if len(tr):
        row.update(trade_stats(tr[tr["side"] > 0], "long_"))
        row.update(trade_stats(tr[tr["side"] < 0], "short_"))
    else:
        row.update(trade_stats(tr, "long_"))
        row.update(trade_stats(tr, "short_"))
    hb, hh = (c["holding_bars"], c["holding_hours"]) if len(c) else (pd.Series(dtype=float),) * 2
    row.update({"median_hold_bars": float(hb.median()) if len(hb) else np.nan,
                "mean_hold_bars": float(hb.mean()) if len(hb) else np.nan,
                "median_hold_hours": float(hh.median()) if len(hh) else np.nan,
                "mean_hold_hours": float(hh.mean()) if len(hh) else np.nan})
    for q in QUANTILES:
        row[f"ret_q{int(q * 100):02d}"] = float(c["net_return"].quantile(q)) if len(c) else np.nan
        row[f"pnl_q{int(q * 100):02d}"] = float(c["net_pnl"].quantile(q)) if len(c) else np.nan
        row[f"hold_h_q{int(q * 100):02d}"] = float(hh.quantile(q)) if len(hh) else np.nan
    tot = float(c["net_pnl"].sum()) if len(c) else 0.0
    srt = np.sort(c["net_pnl"].to_numpy(float))[::-1] if len(c) else np.zeros(0)
    row["top5_share"] = float(srt[:5].sum() / tot) if tot > 0 else np.nan
    row["top10pct_share"] = float(srt[:max(1, int(np.ceil(0.1 * len(srt))))].sum() / tot) if tot > 0 else np.nan
    # calendar concentration and consistency (mark-to-market attribution)
    cal = calendar_table(ledger, "M", window=(w0, w1))
    yr = calendar_table(ledger, "Y", window=(w0, w1))
    row["months"] = len(cal)
    row["profitable_months"] = float((cal["pnl"] > 0).mean()) if len(cal) else np.nan
    row["worst_month_return"] = float(cal["return"].min()) if len(cal) else np.nan
    row["best_month_share"] = float(cal["pnl"].max() / net) if (len(cal) and net > 0) else np.nan
    row["profitable_years"] = float((yr["pnl"] > 0).mean()) if len(yr) else np.nan
    row["best_year_share"] = float(yr["pnl"].max() / net) if (len(yr) and net > 0) else np.nan
    row["worst_year_return"] = float(yr["return"].min()) if len(yr) else np.nan
    flags = tr["affordability"].astype(str) if len(tr) else pd.Series(dtype=str)
    row["entries_unaffordable"] = int((flags == "unaffordable").sum())
    row["entries_commission_boundary"] = int((flags == "commission_boundary").sum())
    row["entries_affordability_unknown"] = int((flags == "unknown").sum())
    row["margin_sensitive_trades"] = int(tr["margin_sensitive"].astype(bool).sum()) if len(tr) else 0
    row["capital_feasible"] = not (row["entries_unaffordable"] or row["entries_affordability_unknown"]
                                   or row["margin_sensitive_trades"] or row["entries_commission_boundary"])
    if bh_daily is not None and len(bh_daily):
        b = bh_daily[(bh_daily.index >= w0.normalize()) & (bh_daily.index < w1)]
        if len(b):
            b0 = bh_daily[bh_daily.index < w0.normalize()]
            start_b = float(b0.iloc[-1]) if len(b0) else float(b.iloc[0])
            row["bh_return"] = float(b.iloc[-1] / start_b - 1.0)
            row["bh_sharpe"] = sharpe(b / b.shift(1).fillna(start_b) - 1.0)
            row["bh_max_drawdown"] = float(drawdown_series(b).min())
    return row


def calendar_table(ledger: Ledger, freq: str = "M", *, window: tuple | None = None) -> pd.DataFrame:
    """P&L and return per calendar month / quarter / year from the daily mark-to-market equity (positions crossing a
    boundary are attributed by mark-to-market).  Directional view: return = P&L / fixed capital."""
    de = ledger.daily_equity
    if window is not None:
        w0, w1 = pd.Timestamp(window[0]), pd.Timestamp(window[1])
        prior = de[de.index < w0.normalize()]
        start = float(prior.iloc[-1]) if len(prior) else ledger.capital
        de = de[(de.index >= w0.normalize()) & (de.index < w1)]
    else:
        start = ledger.capital
    if not len(de):
        return pd.DataFrame(columns=["pnl", "return", "start_equity"])
    key = de.index.tz_convert(None).to_period(freq)
    last = de.groupby(key).last()
    first_prev = last.shift(1).fillna(start)
    pnl = last - first_prev
    ret = pnl / ledger.capital if ledger.view == "directional" else last / first_prev - 1.0
    return pd.DataFrame({"pnl": pnl, "return": ret, "start_equity": first_prev})


def rolling_performance(ledger: Ledger, days: int = 365) -> pd.DataFrame:
    """Rolling return and Sharpe over ``days`` calendar days."""
    r = ledger.daily_returns
    roll_ret = (r.rolling(days).sum() if ledger.view == "directional"
                else (1 + r).rolling(days).apply(np.prod, raw=True) - 1)
    roll_sh = r.rolling(days).mean() / r.rolling(days).std(ddof=1) * np.sqrt(YEAR_DAYS)
    return pd.DataFrame({"return": roll_ret, "sharpe": roll_sh})


def trade_distribution(ledger: Ledger) -> pd.DataFrame:
    """Quantiles (and mean) of net trade return, net P&L and holding hours of closed trades, per side and overall."""
    c = _closed(ledger.trades)
    rows = []
    for name, sub in (("all", c), ("long", c[c["side"] > 0] if len(c) else c), ("short", c[c["side"] < 0] if len(c) else c)):
        for col in ("net_return", "net_pnl", "holding_hours"):
            v = sub[col].astype(float) if len(sub) else pd.Series(dtype=float)
            row = {"side": name, "metric": col, "n": int(v.notna().sum()), "mean": float(v.mean()) if len(v) else np.nan}
            for q in QUANTILES:
                row[f"q{int(q * 100):02d}"] = float(v.quantile(q)) if len(v) else np.nan
            rows.append(row)
    return pd.DataFrame(rows).set_index(["side", "metric"])


def reconcile(ledger: Ledger, *, tol: float = 1e-6) -> dict:
    """Accounting identities: closed-trade P&L + open marks = equity change; calendar P&L sums to the total;
    gross - fees - slippage = net for closed trades."""
    tr = ledger.trades
    c = _closed(tr)
    end_eq = float(ledger.equity.iloc[-1]) if len(ledger.equity) else ledger.capital
    total = end_eq - ledger.capital
    closed_pnl = float(c["net_pnl"].sum()) if len(c) else 0.0
    open_mark = total - closed_pnl
    cal = calendar_table(ledger, "M")
    ok_cal = abs(cal["pnl"].sum() - (float(ledger.daily_equity.iloc[-1]) - ledger.capital)) < tol * max(1.0, ledger.capital) \
        if len(cal) else True
    n_open = int((tr["status"] == "open_at_end").sum()) if len(tr) else 0
    ok_open = (abs(open_mark) < tol * max(1.0, ledger.capital)) if n_open == 0 else True
    ok_net = (np.allclose(c["gross_pnl"] - c["fees"] - c["slippage"], c["net_pnl"], rtol=1e-9, atol=1e-6)
              if (len(c) and ledger.view != "native") else True)
    return {"equity_change": total, "closed_trade_pnl": closed_pnl, "open_position_mark": open_mark,
            "open_positions": n_open, "calendar_pnl": float(cal["pnl"].sum()) if len(cal) else 0.0,
            "fees": float(tr["fees"].sum(skipna=True)) if len(tr) else 0.0,
            "slippage": float(tr["slippage"].sum(skipna=True)) if len(tr) else 0.0,
            "calendar_matches": bool(ok_cal), "no_open_means_equity_equals_closed": bool(ok_open),
            "gross_minus_costs_equals_net": bool(ok_net)}
