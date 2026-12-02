"""Reports of a paper or replay run, computed from its journal.

* :func:`performance_table` - per portfolio: net equity and PnL, return, Sharpe, volatility, drawdown, cash, exposure,
  turnover and realised execution costs (fees, modelled book cost, slippage already inside book-fill prices);
* :func:`opportunity_table` - every primary opportunity by portfolio and reason code (accepted, cut by the budget,
  cash-limited, rejected by the model, data or model unavailable, ...), orders filled / expired / rejected;
* :func:`model_coverage` - per sleeve: opportunities with a probability, vintages used, stale vintages;
* :func:`attribution` - realised PnL of closed trades by strategy, asset or month, plus what is still open;
* :func:`comparison_table` - paired differences between portfolios of the **same** run on their common days
  (``A-M - A-D``, ``A-D - A-U``, ``B-M - B-D``): difference of daily Sharpe with a paired monthly block bootstrap, and
  an explicit statement when the sample is too small to conclude anything.

Two drawdowns are reported under their own names: ``max drawdown % of peak equity`` and, for fixed-unit portfolios,
``max drawdown / budget`` (the research convention: currency drawdown over ``K x unit``).

Portfolios of different families trade different opportunity sets (other strategies, timeframes, signal venues) and
are never differenced here: a side-by-side of families is not a controlled experiment and the report says so.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EngineConfig, load_config
from .engine import REASONS, Journal
from .reconcile import engine_tables

__all__ = ["performance_table", "opportunity_table", "model_coverage", "attribution", "comparison_table",
           "default_pairs", "build_report", "write_report", "MIN_DAYS", "MIN_EVENTS"]

DAYS_PER_YEAR = 365.0
#: below these a comparison is reported as "inadequate sample" whatever its point estimate
MIN_DAYS, MIN_EVENTS = 365, 100
ACCEPTED = ("ACCEPTED", "BUDGET_CUT", "CASH_LIMITED", "RISK_ASSET_LIMIT")


def _sharpe(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return float(x.mean() / sd * np.sqrt(DAYS_PER_YEAR)) if sd > 0 else float("nan")


def _series(daily: pd.DataFrame, cfg: EngineConfig, key: str) -> pd.Series:
    """The daily series a portfolio's Sharpe uses: PnL for fixed units (research convention of family A), returns
    for compounding units."""
    if not len(daily):                                   # before the first daily snapshot
        return pd.Series(dtype=float)
    g = daily[daily["policy"] == key].set_index("day")
    return g["daily_return"] if cfg.portfolio(key).unit == "compounding" else g["daily_pnl"]


def performance_table(tables: dict, cfg: EngineConfig) -> pd.DataFrame:
    d, fills = tables["daily"], tables["fills"]
    rows = []
    for p in cfg.portfolios:
        g = d[d["policy"] == p.key] if len(d) else d
        if not len(g):                                   # no daily snapshot yet (a run younger than one UTC day)
            rows.append({"portfolio": p.key, "rule": p.rule, "group": p.group, "days": 0, "currency": p.currency,
                         "starting balance": p.capital})
            continue
        eq = g["equity"].to_numpy(float)
        years = len(g) / DAYS_PER_YEAR
        x = _series(d, cfg, p.key).to_numpy(float)
        f = fills[fills["portfolio"] == p.key] if len(fills) else fills
        traded = float(g["turnover"].iloc[-1]) if "turnover" in g else float("nan")
        fees, book = float(g["fees"].iloc[-1]), float(g["book_costs"].iloc[-1])
        slip = float(g["slippage"].iloc[-1]) if "slippage" in g else 0.0
        row = {"portfolio": p.key, "rule": p.rule, "group": p.group, "first day": g["day"].iloc[0].date(),
               "last day": g["day"].iloc[-1].date(), "days": int(len(g)), "currency": p.currency,
               "starting balance": p.capital, "final equity": float(eq[-1]), "net PnL": float(eq[-1] - p.capital),
               "return %": float((eq[-1] / p.capital - 1) * 100),
               "ann. return %": float(((eq[-1] / p.capital) ** (1 / years) - 1) * 100) if eq[-1] > 0 and years > 0 else np.nan,
               "Sharpe (daily)": _sharpe(x), "Sharpe series": "daily returns" if p.unit == "compounding" else "daily PnL",
               "ann. vol % of start": float(np.nanstd(g["daily_pnl"], ddof=1) * np.sqrt(DAYS_PER_YEAR) / p.capital * 100),
               "max drawdown % of peak equity": float(g["drawdown_pct"].min()),
               "max drawdown / budget": float(g["drawdown_on_budget"].min()) if p.unit == "fixed" else np.nan,
               "min cash": float(g["cash"].min()), "days cash < 0": int((g["cash"] < -1e-9).sum()),
               "mean exposure (gross / equity)": float(g["exposure"].mean()),
               "max exposure": float(g["exposure"].max()),
               "turnover (x mean equity / yr)": traded / eq.mean() / years if years > 0 else np.nan,
               "fees": fees, "modelled book cost": book, "slippage in fill prices": slip,
               "execution cost total": fees + book + slip,
               "execution cost bps of traded value": (fees + book + slip) / traded * 1e4 if traded > 0 else np.nan,
               "fills": int(len(f)), "partial fills": int(f["partial"].sum()) if len(f) and "partial" in f else 0,
               "open positions (last day)": int(g["open_positions"].iloc[-1])}
        rows.append(row)
    return pd.DataFrame(rows).set_index("portfolio")


def opportunity_table(tables: dict, cfg: EngineConfig) -> pd.DataFrame:
    pos, warn = tables["positions"], tables["warnings"]
    rows = []
    for p in cfg.portfolios:
        g = pos[pos["policy"] == p.key] if len(pos) else pos
        g = g[g["reason"] != "NOT_IN_PORTFOLIO"] if len(g) else g
        row = {"portfolio": p.key, "opportunities": int(len(g))}
        for r in REASONS:
            if r in ("NOT_IN_PORTFOLIO", "SHADOW_BEFORE_START"):
                continue
            row[r] = int((g["reason"] == r).sum()) if len(g) else 0
        acc = g[g["reason"].isin(ACCEPTED)] if len(g) else g
        row["entry orders"] = int(len(acc))
        row["entries filled"] = int(acc["entry_time"].notna().sum()) if len(acc) else 0
        for kind in ("expired", "rejected", "cancelled"):
            w = warn[(warn["type"] == f"order_{kind}")] if len(warn) else warn
            row[f"orders {kind}"] = int(((w["portfolio"] == p.key) & (w["action"] == "entry")).sum()) if len(w) else 0
        row["mean requested units"] = float(g["requested"].mean()) if len(g) else np.nan
        row["mean allocated units (orders)"] = float(acc["allocated"].mean()) if len(acc) else np.nan
        row["accepted %"] = 100.0 * len(acc) / len(g) if len(g) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows).set_index("portfolio")
    return out.loc[:, (out != 0).any(axis=0) | out.columns.isin(["opportunities", "entry orders", "entries filled"])]


def model_coverage(tables: dict, cfg: EngineConfig) -> pd.DataFrame:
    ev = tables["events"]
    rows = []
    for s in cfg.sleeves:
        g = ev[ev["sleeve"] == s.key] if len(ev) else ev
        if not len(g):
            rows.append({"sleeve": s.key, "opportunities": 0})
            continue
        has = g["p"].notna()
        rows.append({"sleeve": s.key, "model": f"{s.model_set}/{s.model}" if s.model else "-",
                     "opportunities": int(len(g)), "with a probability": int(has.sum()),
                     "coverage %": float(100 * has.mean()), "blocked (data / late)": int(g["block"].notna().sum()),
                     "vintages used": ", ".join(sorted(g.loc[has, "model_vintage"].dropna().unique())),
                     "mean p": float(g.loc[has, "p"].mean()) if has.any() else np.nan,
                     "mean p_be": float(g.loc[has, "p_be"].mean()) if has.any() else np.nan,
                     "share p > p_be %": float(100 * (g.loc[has, "p"] > g.loc[has, "p_be"]).mean()) if has.any() else np.nan,
                     "sd p": float(g.loc[has, "p"].std()) if has.sum() > 1 else np.nan})
    return pd.DataFrame(rows).set_index("sleeve")


def attribution(tables: dict, cfg: EngineConfig, by: str = "sleeve") -> pd.DataFrame:
    """Realised PnL of closed trades per portfolio by ``sleeve``, ``asset`` or ``month`` (exit month); the row
    ``(open / unrealised)`` is the rest of the portfolio's net PnL (positions still open, dust)."""
    pos, ev, d = tables["positions"], tables["events"], tables["daily"]
    if not len(pos):
        return pd.DataFrame()
    j = pos.merge(ev[["event_id", "sleeve", "asset"]], on="event_id")
    j = j[j["exit_trade_pnl"].notna()]
    j["month"] = pd.to_datetime(j["exit_time"], utc=True).dt.strftime("%Y-%m")
    out = j.pivot_table(index=by, columns="policy", values="exit_trade_pnl", aggfunc="sum").reindex(
        columns=[p.key for p in cfg.portfolios])
    n = j.pivot_table(index=by, columns="policy", values="exit_trade_pnl", aggfunc="count").reindex(columns=out.columns)
    out.loc["(closed trades total)"] = out.sum()
    net = {p.key: float(d[d["policy"] == p.key]["equity"].iloc[-1] - p.capital)
           if len(d) and (d["policy"] == p.key).any() else np.nan for p in cfg.portfolios}
    out.loc["(open / unrealised)"] = pd.Series(net) - out.loc["(closed trades total)"]
    out.loc["(net PnL)"] = pd.Series(net)
    out.attrs["trades"] = n
    return out


def default_pairs(cfg: EngineConfig) -> list[tuple[str, str]]:
    """Within each comparison group: ``D x P - D`` and ``D - U`` (``A-M - A-D``, ``A-D - A-U``, ``B-M - B-D``, ...)."""
    pairs = []
    groups: dict = {}
    for p in cfg.portfolios:
        groups.setdefault(p.group or p.key, {})[p.rule] = p.key
    for g in groups.values():
        if "DxP" in g and "D" in g:
            pairs.append((g["DxP"], g["D"]))
        if "D" in g and "U" in g:
            pairs.append((g["D"], g["U"]))
    return pairs


def comparison_table(tables: dict, cfg: EngineConfig, pairs=None, *, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Paired differences on the days both portfolios have (same run, same opportunities)."""
    from ..evaluation import bootstrap_sharpe, month_labels

    d, pos = tables["daily"], tables["positions"]
    rows = []
    for a, b in (pairs if pairs is not None else default_pairs(cfg)):
        sa, sb = _series(d, cfg, a), _series(d, cfg, b)
        j = pd.concat([sa.rename("a"), sb.rename("b")], axis=1, join="inner").dropna()
        n = len(j)
        na = int((pos["policy"] == a).sum() - (pos.loc[pos["policy"] == a, "reason"] == "NOT_IN_PORTFOLIO").sum()) if len(pos) else 0
        row = {"comparison": f"{a} − {b}", "common days": n, "first day": j.index.min().date() if n else None,
               "last day": j.index.max().date() if n else None, "opportunities": na,
               "Sharpe a": _sharpe(j["a"]) if n else np.nan, "Sharpe b": _sharpe(j["b"]) if n else np.nan}
        row["Δ Sharpe"] = row["Sharpe a"] - row["Sharpe b"] if n else np.nan
        row["Δ net PnL"] = float(j["a"].sum() - j["b"].sum()) if (n and cfg.portfolio(a).unit == "fixed") else np.nan
        lo = hi = pgt = np.nan
        months = int(len(set(j.index.strftime("%Y-%m")))) if n else 0
        if n >= 60 and months >= 3:
            B = bootstrap_sharpe(np.vstack([j["a"].to_numpy(float), j["b"].to_numpy(float)]),
                                 month_labels(pd.DatetimeIndex(j.index)), n_boot=n_boot, seed=seed)
            diff = B[0] - B[1]
            diff = diff[np.isfinite(diff)]
            if len(diff):
                lo, hi, pgt = float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975)), float((diff > 0).mean())
        row.update({"CI low": lo, "CI high": hi, "P(Δ > 0)": pgt, "months": months})
        if n < MIN_DAYS or na < MIN_EVENTS:
            row["reading"] = (f"inadequate sample ({n} days, {na} opportunities; needs >= {MIN_DAYS} days and >= "
                              f"{MIN_EVENTS} opportunities): no conclusion")
        elif np.isfinite(lo) and lo > 0:
            row["reading"] = "interval above zero"
        elif np.isfinite(hi) and hi < 0:
            row["reading"] = "interval below zero"
        else:
            row["reading"] = "not distinguishable from zero (interval contains 0)"
        rows.append(row)
    return pd.DataFrame(rows).set_index("comparison") if rows else pd.DataFrame()


def build_report(records, cfg: EngineConfig, *, n_boot: int = 2000) -> dict:
    """All report tables of one run (``records`` = journal records)."""
    t = engine_tables(records)
    start = next((r for r in records if r["type"] == "engine_start"), {})
    return {"tables": t, "performance": performance_table(t, cfg), "opportunities": opportunity_table(t, cfg),
            "model_coverage": model_coverage(t, cfg), "by_sleeve": attribution(t, cfg, "sleeve"),
            "by_asset": attribution(t, cfg, "asset"), "by_month": attribution(t, cfg, "month"),
            "comparisons": comparison_table(t, cfg, n_boot=n_boot),
            "warnings": (t["warnings"]["type"].value_counts().to_dict() if len(t["warnings"]) else {}),
            "engine_start": {k: start.get(k) for k in ("config", "version", "mode", "fingerprint", "config_sha256",
                                                        "inception", "virtual_positions_at_start")}}


def _cell(v, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if v == int(v) and abs(v) < 1e15:
            return f"{int(v):,}"
        return f"{v:,.2f}" if abs(v) >= 100 else f"{v:.{digits}g}"
    return str(v)


def _md(df: pd.DataFrame, digits: int = 4) -> str:
    if df is None or not len(df):
        return "_none_\n"
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for idx, r in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [_cell(v, digits) for v in r.tolist()]) + " |")
    return "\n".join(lines) + "\n"


def write_report(state_dir, out_dir=None, *, n_boot: int = 2000) -> Path:
    """Write ``report.md``, ``summary.json`` and CSV tables of the run in ``state_dir`` (its ``config.json`` and
    ``journal.jsonl``) to ``out_dir`` (default ``<state_dir>/report``)."""
    state = Path(state_dir)
    cfg = load_config(state / "config.json")
    records = Journal.read(state / "journal.jsonl")
    rep = build_report(records, cfg, n_boot=n_boot)
    out = Path(out_dir) if out_dir else state / "report"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("performance", "opportunities", "model_coverage", "by_sleeve", "by_asset", "by_month", "comparisons"):
        if len(rep[name]):
            rep[name].to_csv(out / f"{name}.csv")
    rep["tables"]["daily"].to_csv(out / "daily.csv", index=False)
    perf = rep["performance"]
    md = [f"# Paper-trading report: {cfg.name} v{cfg.version} ({cfg.mode})", "",
          f"Configuration fingerprint `{cfg.fingerprint()}` (sha256 `{cfg.sha256()}`), family {cfg.family or '-'}, "
          f"inception {cfg.inception}, journal records {len(records):,}.", ""]
    md += [f"> {x}" for x in cfg.labels] + [""]
    if not len(rep["tables"]["daily"]):
        md += ["**No daily snapshot yet** (the first one is booked at the first 00:00 UTC barrier after the start): "
               "balances and open orders are in `status`; the tables below fill as days close.", ""]
    md += ["## Performance", "", _md(perf.T), "",
           "`Sharpe (daily)` uses the series named in `Sharpe series`. `max drawdown % of peak equity` and "
           "`max drawdown / budget` are different quantities (the second divides the currency drawdown by the fixed "
           "budget K x unit and exists only for fixed-unit portfolios).", "",
           "## Opportunities by portfolio and reason", "", _md(rep["opportunities"].T), "",
           "## Model coverage", "", _md(rep["model_coverage"]), "",
           "## Comparisons on common days (same run, same opportunities)", "", _md(rep["comparisons"]), "",
           "Intervals: paired monthly block bootstrap of the daily series (2,000 draws). A comparison with fewer than "
           f"{MIN_DAYS} common days or {MIN_EVENTS} opportunities is reported as an inadequate sample. Portfolios of "
           "different families trade different opportunity sets and are not differenced.", "",
           "## Realised PnL by strategy", "", _md(rep["by_sleeve"]), "", "## Realised PnL by asset", "",
           _md(rep["by_asset"]), "", "## Realised PnL by exit month", "", _md(rep["by_month"]), "",
           "## Warnings in the journal", "", "```", json.dumps(rep["warnings"], indent=1), "```", ""]
    (out / "report.md").write_text("\n".join(md))
    summary = {"config": cfg.name, "version": cfg.version, "mode": cfg.mode, "fingerprint": cfg.fingerprint(),
               "labels": list(cfg.labels), "performance": json.loads(perf.to_json(orient="index", date_format="iso")),
               "comparisons": json.loads(rep["comparisons"].to_json(orient="index", date_format="iso")) if len(rep["comparisons"]) else {},
               "warnings": rep["warnings"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return out
