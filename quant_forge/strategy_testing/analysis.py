"""Cross-asset / cross-timeframe analysis of a :class:`~.runner.UniverseTest` and evidence-based recommendations.

The unit of evidence is a *cell* = (strategy, bar configuration, view).  Per cell, every compatible asset is an
independent run (its own capital); the cell's **sleeve portfolio** is the equal-weight average of the daily returns
of the assets active on each day (each asset counted from the end of its pre-roll).  Independent runs and the sleeve
portfolio are reported separately; neither shares capital across strategies.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

import quant_forge.strategies as qs
from quant_forge.evaluation.portfolio import bootstrap_sharpe, month_labels

from .catalog import COMPATIBLE, strategy_info
from .metrics import sharpe

PERIOD_ORDER = ("eval", "dev", "final")


# ------------------------------------------------------------------------------------------------ helpers
def period_mask(index: pd.DatetimeIndex, period: str, dev_end: pd.Timestamp) -> np.ndarray:
    if period == "dev":
        return np.asarray(index < dev_end)
    if period == "final":
        return np.asarray(index >= dev_end)
    return np.ones(len(index), bool)


def sleeve_returns(panel: pd.DataFrame) -> pd.Series:
    """Equal-weight daily return of the assets present (non-NaN) each day."""
    return panel.mean(axis=1, skipna=True).dropna() if len(panel.columns) else pd.Series(dtype=float)


def max_dd_from_returns(r: pd.Series, additive: bool) -> float:
    if not len(r):
        return np.nan
    if additive:
        eq = 1.0 + r.cumsum()
        return float((eq - eq.cummax()).min())
    eq = (1.0 + r).cumprod()
    return float((eq / eq.cummax() - 1.0).min())


def boot_p_value(r: pd.Series, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(Sharpe CI low, CI high, one-sided p = share of month-block bootstrap Sharpe <= 0)."""
    r = r.dropna()
    if len(r) < 60:
        return np.nan, np.nan, np.nan
    months = month_labels(r.index)
    b = bootstrap_sharpe(r.to_numpy()[None, :], months, n_boot=n_boot, seed=seed)[0]
    b = b[np.isfinite(b)]
    if not len(b):
        return np.nan, np.nan, np.nan
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), float((b <= 0).mean())


def holm(p: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values (NaN kept)."""
    ok = p.dropna().sort_values()
    m = len(ok)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * ok.to_numpy()))
    out = pd.Series(np.nan, index=p.index)
    out[ok.index] = adj
    return out


# ------------------------------------------------------------------------------------------------ tables
def runs_table(u, view: str, costs: str = "base", period: str = "eval", side: str = "all",
               variant: str = "default") -> pd.DataFrame:
    """Independent runs (one row per strategy x asset x bar) of one view / cost level / period."""
    s = u.summary
    c = "native" if view == "native" else costs
    return s[(s.view == view) & (s.costs == c) & (s.period == period) & (s.side == side) & (s.variant == variant)]


def cross_asset_table(u, view: str, costs: str = "base", period: str = "dev", side=None, variant: str = "",
                      bars=None, n_boot: int = 1000) -> pd.DataFrame:
    """Per (strategy, bar): coverage, trades, dispersion across assets and the sleeve portfolio (with bootstrap)."""
    dev_end = u.config["windows"].dev_end
    side_lbl = "all" if side is None else ("long" if side > 0 else "short")
    runs = runs_table(u, view, costs, period if (side is None and not variant) else "eval", side_lbl,
                      variant or "default")
    cov = u.coverage
    rows = []
    for name in u.config["strategies"]:
        for bar in (bars or u.config["bars"]):
            cv = cov[(cov.strategy == name) & (cov.bar == bar)]
            r = runs[(runs.strategy == name) & (runs.bar == bar)]
            panel = u.daily_panel(name, bar, view, costs, side, variant)
            row = {"strategy": name, "label": strategy_info(name).label, "bar": bar,
                   "role": cv.role.iloc[0] if len(cv) else None,
                   "assets": len(cv), "compatible": int(cv.status.isin(["completed", "zero trades"]).sum()),
                   "status": (cv.status.mode().iloc[0] if len(cv) else "not run"),
                   "reason": (cv.reason.mode().iloc[0] if len(cv) and cv.reason.astype(bool).any() else "")}
            if len(r):
                closed = r["closed_trades"].fillna(0)
                row.update({
                    "assets_with_trades": int((closed > 0).sum()), "trades": int(closed.sum()),
                    "trades_median": float(closed.median()),
                    "long_share": float(r["long_entries"].sum() / max(1, r["entries"].sum())),
                    "win_rate_pooled": float((r["win_rate"] * closed).sum() / closed.sum()) if closed.sum() else np.nan,
                    "median_sharpe": float(r.loc[closed > 0, "sharpe"].median()) if (closed > 0).any() else np.nan,
                    "iqr_sharpe": float(r.loc[closed > 0, "sharpe"].quantile(0.75) - r.loc[closed > 0, "sharpe"].quantile(0.25))
                    if (closed > 0).sum() > 1 else np.nan,
                    "median_return": float(r.loc[closed > 0, "total_return"].median()) if (closed > 0).any() else np.nan,
                    "profitable_share": float((r.loc[closed > 0, "net_pnl"] > 0).mean()) if (closed > 0).any() else np.nan,
                    "median_max_dd": float(r.loc[closed > 0, "max_drawdown"].median()) if (closed > 0).any() else np.nan,
                    "median_exposure": float(r.loc[closed > 0, "exposure"].median()) if (closed > 0).any() else np.nan,
                    "capital_feasible_share": float(r["capital_feasible"].astype(float).mean()),
                })
            if len(panel):
                p = panel[period_mask(panel.index, period, dev_end)] if not (side or variant) or period != "eval" else panel
                # keep each asset only inside its evaluation window (daily series start there already)
                sr = sleeve_returns(p)
                active = sr.ne(0).any()
                if active:
                    lo, hi, pv = boot_p_value(sr, n_boot=n_boot)
                    yr = sr.groupby(sr.index.year).sum() if view == "directional" else \
                        (1 + sr).groupby(sr.index.year).prod() - 1
                    contrib = p.sum()
                    pos_total = contrib[contrib > 0].sum()
                    loo = [sharpe(sleeve_returns(p.drop(columns=a))) for a in p.columns] if p.shape[1] > 2 else []
                    row.update({
                        "port_sharpe": sharpe(sr), "port_sharpe_lo": lo, "port_sharpe_hi": hi, "p_boot": pv,
                        "port_return_ann": float(sr.mean() * 365) if view == "directional"
                        else float((1 + sr).prod() ** (365 / len(sr)) - 1),
                        "port_max_dd": max_dd_from_returns(sr, view == "directional"),
                        "port_days": len(sr),
                        "best_year_share": float(yr.max() / yr[yr > 0].sum()) if (yr > 0).any() else np.nan,
                        "worst_year": float(yr.min()),
                        "profitable_years": float((yr > 0).mean()),
                        "top_asset_share": float(contrib.max() / pos_total) if pos_total > 0 else np.nan,
                        "top_asset": contrib.idxmax() if len(contrib) else None,
                        "loo_min_sharpe": float(np.nanmin(loo)) if len(loo) else np.nan,
                    })
                else:
                    row.update({"port_sharpe": np.nan, "port_days": len(sr)})
            rows.append(row)
    return pd.DataFrame(rows)


def heatmap_frame(table: pd.DataFrame, value: str, bars=None) -> pd.DataFrame:
    piv = table.pivot_table(index="label", columns="bar", values=value, aggfunc="first")
    order = [strategy_info(n).label for n in table.strategy.unique()]
    cols = [b for b in (bars or table.bar.unique()) if b in piv.columns]
    return piv.reindex(index=[o for o in order if o in piv.index], columns=cols)


def asset_matrix(u, strategy, bar_list, view: str, metric: str = "sharpe", costs: str = "base",
                 period: str = "dev") -> pd.DataFrame:
    """assets x bars matrix of one metric for one strategy (independent runs)."""
    r = runs_table(u, view, costs, period)
    r = r[(r.strategy == qs.get_strategy(strategy).name) & r.bar.isin(bar_list)]
    return r.pivot_table(index="asset", columns="bar", values=metric, aggfunc="first").reindex(columns=bar_list)


def yearly_sleeve_returns(u, view: str, bar: str, costs: str = "base", strategies=None) -> pd.DataFrame:
    out = {}
    for name in (strategies or u.config["strategies"]):
        sr = sleeve_returns(u.daily_panel(name, bar, view, costs))
        if len(sr):
            out[strategy_info(name).label] = (sr.groupby(sr.index.year).sum() if view == "directional"
                                              else (1 + sr).groupby(sr.index.year).prod() - 1)
    return pd.DataFrame(out).T


def calendar_sleeve(u, strategy, bar: str, view: str, freq: str = "M", costs: str = "base") -> pd.Series:
    sr = sleeve_returns(u.daily_panel(strategy, bar, view, costs))
    key = sr.index.tz_convert(None).to_period(freq)
    return sr.groupby(key).sum() if view == "directional" else (1 + sr).groupby(key).prod() - 1


def rolling_sleeve_sharpe(u, strategy, bar: str, view: str, days: int = 365, costs: str = "base") -> pd.Series:
    sr = sleeve_returns(u.daily_panel(strategy, bar, view, costs))
    return sr.rolling(days).mean() / sr.rolling(days).std(ddof=1) * np.sqrt(365)


def common_vs_full(u, view: str, costs: str = "base", bars=None) -> pd.DataFrame:
    """Sleeve Sharpe on each asset's full history vs on the dates where every compatible asset is live."""
    rows = []
    for name in u.config["strategies"]:
        for bar in (bars or u.config["bars"]):
            p = u.daily_panel(name, bar, view, costs)
            if not len(p) or not p.ne(0).any().any():
                continue
            start = p.apply(lambda s: s.first_valid_index()).max()
            pc = p[p.index >= start]
            rows.append({"label": strategy_info(name).label, "bar": bar, "assets": p.shape[1],
                         "full_start": p.index[0].date(), "common_start": start.date(),
                         "sharpe_full": sharpe(sleeve_returns(p)), "sharpe_common": sharpe(sleeve_returns(pc)),
                         "median_asset_sharpe_common": float(np.nanmedian([sharpe(pc[a]) for a in pc.columns]))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ catalog value
def overlap_and_correlation(u, candidate, baseline, bar: str, view: str = "directional",
                            period: str = "dev") -> dict:
    """Per-asset daily net-return correlation and position overlap of a candidate and a reference strategy on the
    same asset / bar (aligned days only), averaged across assets."""
    dev_end = u.config["windows"].dev_end
    a, b = u.daily_panel(candidate, bar, view), u.daily_panel(baseline, bar, view)
    pa, pb = u.position_panel(candidate, bar, view), u.position_panel(baseline, bar, view)
    corrs, jac, same = [], [], []
    for asset in sorted(set(a.columns) & set(b.columns)):
        x = pd.concat([a[asset], b[asset]], axis=1, join="inner").dropna()
        x = x[period_mask(x.index, period, dev_end)]
        if len(x) > 30 and x.std().min() > 0:
            corrs.append(x.corr().iloc[0, 1])
        if asset in pa and asset in pb:
            y = pd.concat([pa[asset], pb[asset]], axis=1, join="inner").dropna()
            y = y[period_mask(y.index, period, dev_end)]
            ia, ib = y.iloc[:, 0] != 0, y.iloc[:, 1] != 0
            if (ia | ib).any():
                jac.append(float((ia & ib).sum() / (ia | ib).sum()))
            both = ia & ib
            if both.any():
                same.append(float((np.sign(y.iloc[:, 0][both]) == np.sign(y.iloc[:, 1][both])).mean()))
    return {"candidate": strategy_info(candidate).label, "baseline": strategy_info(baseline).label, "bar": bar,
            "assets": len(corrs), "mean_daily_corr": float(np.mean(corrs)) if corrs else np.nan,
            "median_daily_corr": float(np.median(corrs)) if corrs else np.nan,
            "position_overlap_jaccard": float(np.mean(jac)) if jac else np.nan,
            "same_direction_when_both": float(np.mean(same)) if same else np.nan}


def incremental_contribution(u, candidate, baseline, bar: str, view: str = "directional", period: str = "dev",
                             n_boot: int = 1000, seed: int = 0) -> dict:
    """Same budget: baseline sleeve alone vs 50/50 baseline + candidate sleeves (aligned days); Sharpe difference
    with a paired month-block bootstrap interval."""
    dev_end = u.config["windows"].dev_end
    rb = sleeve_returns(u.daily_panel(baseline, bar, view))
    rc = sleeve_returns(u.daily_panel(candidate, bar, view))
    x = pd.concat([rb.rename("b"), rc.rename("c")], axis=1, join="inner").dropna()
    x = x[period_mask(x.index, period, dev_end)]
    out = {"candidate": strategy_info(candidate).label, "baseline": strategy_info(baseline).label, "bar": bar,
           "days": len(x)}
    if len(x) < 60:
        return {**out, "sharpe_baseline": np.nan, "sharpe_blend": np.nan, "delta": np.nan}
    blend = 0.5 * x["b"] + 0.5 * x["c"]
    months = month_labels(x.index)
    bs = bootstrap_sharpe(np.vstack([x["b"].to_numpy(), blend.to_numpy(), x["c"].to_numpy()]), months,
                          n_boot=n_boot, seed=seed)
    d = bs[1] - bs[0]
    d = d[np.isfinite(d)]
    return {**out, "sharpe_baseline": sharpe(x["b"]), "sharpe_candidate": sharpe(x["c"]), "sharpe_blend": sharpe(blend),
            "delta": sharpe(blend) - sharpe(x["b"]), "delta_lo": float(np.quantile(d, 0.025)) if len(d) else np.nan,
            "delta_hi": float(np.quantile(d, 0.975)) if len(d) else np.nan,
            "p_delta_gt_0": float((d > 0).mean()) if len(d) else np.nan, "corr": float(x.corr().iloc[0, 1])}


def seed_sensitivity(u, bars=None, view_list=("directional", "spot")) -> pd.DataFrame:
    """Default vs alternative EMA seed (same pre-roll and window): trade differences after the pre-roll, P&L and
    Sharpe differences per strategy x bar x view (pooled over assets)."""
    rows = []
    t = u.trades
    for name in u.config["strategies"]:
        info = strategy_info(name)
        if not info.seed_variants:
            continue
        default = qs.get_strategy(name).default_config().ema_seed
        alt = next(s for s in info.seed_variants if s != default)
        v = f"ema_seed={alt}"
        for bar in (bars or u.config["bars"]):
            for view in view_list:
                a = t[(t.strategy == name) & (t.bar == bar) & (t.view == view) & (t.variant == "default")]
                b = t[(t.strategy == name) & (t.bar == bar) & (t.view == view) & (t.variant == v)]
                if not len(a) and not len(b):
                    continue
                ka = set(zip(a.asset, a.entry_time, a.side))
                kb = set(zip(b.asset, b.entry_time, b.side))
                pa, pb = u.daily_panel(name, bar, view), u.daily_panel(name, bar, view, variant=v)
                rows.append({"label": info.label, "bar": bar, "view": view, "default_seed": default, "alt_seed": alt,
                             "trades_default": len(a), "trades_alt": len(b), "only_default": len(ka - kb),
                             "only_alt": len(kb - ka), "pnl_default": float(a.net_pnl.sum()),
                             "pnl_alt": float(b.net_pnl.sum()),
                             "sleeve_sharpe_default": sharpe(sleeve_returns(pa)) if len(pa) else np.nan,
                             "sleeve_sharpe_alt": sharpe(sleeve_returns(pb)) if len(pb) else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ recommendations
@dataclass(frozen=True)
class RecommendationCriteria:
    """Fixed before the final window is examined.  Applied to development-period sleeve portfolios of time-bar cells
    at base costs; the final window is a chronological check only."""

    min_compatible_assets: int = 20          # eligibility of a cell
    min_trades: int = 300                    # closed trades over all assets in the development period
    min_port_sharpe: float = 0.5             # development sleeve Sharpe (base costs)
    max_adjusted_p: float = 0.05             # Holm-adjusted bootstrap p over all time-bar cells of the view
    min_profitable_share: float = 0.6        # assets with positive development net P&L
    min_high_cost_sharpe: float = 0.0        # sleeve Sharpe at the high cost level
    max_best_year_share: float = 0.5         # share of positive yearly P&L from the best year
    min_loo_sharpe: float = 0.0              # leave-one-asset-out minimum sleeve Sharpe
    min_spot_max_dd: float = -0.5            # spot sleeve max drawdown floor
    promising_raw_p: float = 0.05            # "retain" if raw p below this with positive Sharpe ...
    promising_sharpe: float = 0.3            # ... or Sharpe above this with breadth
    deprioritize_sharpe: float = 0.0         # all eligible cells at or below this in both views -> deprioritize

    def as_frame(self) -> pd.DataFrame:
        return pd.Series(asdict(self), name="value").to_frame()


def evaluate_cells(u, view: str, criteria: RecommendationCriteria, bars) -> pd.DataFrame:
    """Development checks of every (strategy, bar) cell of ``view`` (one Holm family per call), the final-window
    figures and, for the directional view, the development sleeve Sharpe of the long and short legs."""
    dev = cross_asset_table(u, view, "base", "dev", bars=bars)
    hi = cross_asset_table(u, view, "high", "dev", bars=bars)[["strategy", "bar", "port_sharpe"]]
    fin = cross_asset_table(u, view, "base", "final", bars=bars)[["strategy", "bar", "port_sharpe", "port_return_ann",
                                                                   "trades", "profitable_share"]]
    df = dev.merge(hi.rename(columns={"port_sharpe": "high_cost_sharpe"}), on=["strategy", "bar"], how="left")
    df = df.merge(fin.rename(columns={"port_sharpe": "final_sharpe", "port_return_ann": "final_return_ann",
                                      "trades": "final_trades", "profitable_share": "final_profitable_share"}),
                  on=["strategy", "bar"], how="left")
    if view == "directional":
        for sd, lbl in ((1, "long"), (-1, "short")):
            leg = cross_asset_table(u, view, "base", "dev", side=sd, bars=bars, n_boot=200)
            leg = leg[["strategy", "bar"] + [c for c in ("port_sharpe", "trades") if c in leg]]
            df = df.merge(leg.rename(columns={"port_sharpe": f"{lbl}_sharpe", "trades": f"{lbl}_trades"}),
                          on=["strategy", "bar"], how="left")
    df["view"] = view
    c = criteria
    df["eligible"] = (df["compatible"] >= c.min_compatible_assets) & (df["trades"].fillna(0) >= c.min_trades)
    df["p_holm"] = holm(df["p_boot"].where(df["eligible"]))
    checks = {
        "sharpe": df["port_sharpe"] >= c.min_port_sharpe,
        "significant": df["p_holm"] <= c.max_adjusted_p,
        "breadth": df["profitable_share"] >= c.min_profitable_share,
        "high_cost": df["high_cost_sharpe"] > c.min_high_cost_sharpe,
        "not_year_concentrated": df["best_year_share"] <= c.max_best_year_share,
        "not_asset_driven": df["loo_min_sharpe"] > c.min_loo_sharpe,
    }
    if view == "spot":
        checks["drawdown"] = df["port_max_dd"] >= c.min_spot_max_dd
    for k, v in checks.items():
        df[f"ok_{k}"] = v.fillna(False) & df["eligible"]
    df["passes_dev"] = df[[f"ok_{k}" for k in checks]].all(axis=1)
    df["promising"] = df["eligible"] & (df["port_sharpe"] > 0) & (
        (df["p_boot"] <= c.promising_raw_p) | ((df["port_sharpe"] >= c.promising_sharpe)
                                               & (df["profitable_share"] >= c.min_profitable_share)))
    df["failed_checks"] = df.apply(lambda r: ", ".join(k for k in checks if not r[f"ok_{k}"]) if r["eligible"]
                                   else "not eligible", axis=1)
    return df


def _cell_name(bar: str, view: str) -> str:
    return f"{bar.replace('time_', '')} {'spot' if view == 'spot' else 'dir'}"


def recommend(u, criteria: RecommendationCriteria = RecommendationCriteria(), bars=None,
              event_bars=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One recommendation row per registered strategy, plus the cell table it is derived from.

    Verdicts use time-bar cells only (one Holm family per view).  Event-bar cells (``event_bars``) form a separate,
    secondary family evaluated with the same criteria and are reported in ``event_bar_evidence``; they never change a
    verdict (that rule was not part of the pre-registered criteria).

    advance to paper-trading evaluation  a SPOT time-bar cell passes every development check and its final-window
                                         sleeve P&L is positive (chronological check, not independent validation);
    retain for a targeted experiment     a spot cell passes in development but not the final window; or the
                                         directional view passes / a cell is promising.  Perpetual-futures validation
                                         is recommended only when the SHORT leg itself carries positive evidence;
    deprioritize                         no eligible cell is promising (all at or below the threshold, or weak);
    insufficient evidence                no eligible cell (too few compatible assets or trades).
    """
    bars = bars or [b for b in u.config["bars"] if b.startswith("time_")]
    cells = pd.concat([evaluate_cells(u, v, criteria, bars) for v in ("spot", "directional")], ignore_index=True)
    cells["family"] = "time bars"
    ev_cells = None
    if event_bars:
        ev_cells = pd.concat([evaluate_cells(u, v, criteria, event_bars) for v in ("spot", "directional")],
                             ignore_index=True)
        ev_cells["family"] = "event bars"
    rows = []
    for name in u.config["strategies"]:
        c = cells[cells.strategy == name]
        info = strategy_info(name)
        spot, dirn = c[c.view == "spot"], c[c.view == "directional"]
        el = c[c.eligible]
        sp_pass = spot[spot.passes_dev]
        final_ok = sp_pass[(sp_pass.final_return_ann > 0)]
        best, short_note = None, ""

        def short_leg_promising(cell) -> bool:
            return bool(info.has_shorts and pd.notna(cell.get("short_sharpe")) and cell.get("short_sharpe") > 0.3)

        if len(final_ok):
            best = final_ok.sort_values("port_sharpe", ascending=False).iloc[0]
            verdict, view_used = "advance to paper-trading evaluation", "spot"
            action = (f"paper-trade the spot long/flat version on {best['bar']} (pre-registered rules and stop "
                      f"criteria); evidence is exploratory (data reused by earlier research)")
        elif len(sp_pass):
            best = sp_pass.sort_values("port_sharpe", ascending=False).iloc[0]
            verdict, view_used = "retain for a targeted experiment", "spot"
            action = "passed development checks but not the final window: forward-observe before paper trading"
        elif dirn.passes_dev.any():
            best = dirn[dirn.passes_dev].sort_values("port_sharpe", ascending=False).iloc[0]
            verdict, view_used = "retain for a targeted experiment", "directional"
            sp = spot[spot["bar"] == best["bar"]]
            sp_fail = sp["failed_checks"].iloc[0] if len(sp) else "not run"
            sp_sh = sp["port_sharpe"].iloc[0] if len(sp) else np.nan
            if short_leg_promising(best):
                action = (f"long/short passes on {best['bar']} (directional) and the short leg is positive "
                          f"(Sharpe {best['short_sharpe']:.2f}): validate on perpetual-futures prices with their fees "
                          f"and funding before any paper trading; spot long/flat fails ({sp_fail})")
            else:
                leg = (f"carried by the long leg (long {best.get('long_sharpe', np.nan):.2f} vs short "
                       f"{best.get('short_sharpe', np.nan):.2f}); " if info.has_shorts else "")
                action = (f"directional checks pass on {best['bar']}, {leg}targeted spot long/flat experiment on "
                          f"{best['bar']} (spot Sharpe {sp_sh:.2f}, fails: {sp_fail})")
        elif c.promising.any():
            sp_prom = c[c.promising & (c.view == "spot")]
            pool = sp_prom if len(sp_prom) else c[c.promising]
            best = pool.sort_values("port_sharpe", ascending=False).iloc[0]
            verdict, view_used = "retain for a targeted experiment", best["view"]
            if best["view"] == "directional" and short_leg_promising(best):
                action = (f"short-leg evidence on {best['bar']} (directional): validate on perpetual-futures prices "
                          f"with their fees and funding before any paper trading")
            else:
                action = f"targeted {best['view']} experiment on {best['bar']} (fails: {best['failed_checks']})"
        elif not len(el):
            verdict, view_used = "insufficient evidence", "none"
            best = c.sort_values("trades", ascending=False).iloc[0] if len(c) else None
            action = "no eligible cell: needs more history, assets or a compatible feed"
        else:
            best = el.sort_values("port_sharpe", ascending=False).iloc[0]
            verdict, view_used = "deprioritize", "spot + directional"
            action = ("drop from the paper-trading pipeline" if (el.port_sharpe <= criteria.deprioritize_sharpe).all()
                      else "weak positive pockets only (not promising under the criteria); no further work planned")
        ev_note = ""
        if ev_cells is not None:
            e = ev_cells[(ev_cells.strategy == name) & (ev_cells.passes_dev | ev_cells.promising)]
            if len(e):
                eb = e.sort_values("port_sharpe", ascending=False).iloc[0]
                ev_note = (f"{_cell_name(eb['bar'], eb['view'])}: Sharpe {eb['port_sharpe']:.2f} "
                           f"({'passes' if eb['passes_dev'] else 'promising'}; high-cost "
                           f"{eb['high_cost_sharpe']:.2f}; final {eb['final_sharpe']:.2f})")
        supported = c[c.eligible & (c.port_sharpe > 0)]
        rows.append({
            "strategy": name, "label": info.label, "family": info.family, "verdict": verdict,
            "supporting_view": view_used,
            "best_cell": None if best is None else _cell_name(best["bar"], best["view"]),
            "positive_cells": ", ".join(_cell_name(b, v) for b, v in zip(supported["bar"], supported["view"]))
            or "none",
            "dev_trades_best": None if best is None else best.get("trades"),
            "dev_sleeve_sharpe_best": None if best is None else best.get("port_sharpe"),
            "dev_sharpe_ci": None if best is None or pd.isna(best.get("port_sharpe_lo"))
            else f"[{best['port_sharpe_lo']:.2f}, {best['port_sharpe_hi']:.2f}]",
            "p_holm_best": None if best is None else best.get("p_holm"),
            "profitable_share_best": None if best is None else best.get("profitable_share"),
            "high_cost_sharpe_best": None if best is None else best.get("high_cost_sharpe"),
            "max_dd_best": None if best is None else best.get("port_max_dd"),
            "final_sharpe_best": None if best is None else best.get("final_sharpe"),
            "event_bar_evidence": ev_note or "none",
            "main_weakness": None if best is None else (best.get("failed_checks") or "none"),
            "next_action": action,
        })
    all_cells = cells if ev_cells is None else pd.concat([cells, ev_cells], ignore_index=True)
    return pd.DataFrame(rows).set_index("strategy"), all_cells
