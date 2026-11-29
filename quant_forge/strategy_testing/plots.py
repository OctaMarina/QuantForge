"""Matplotlib figures of the testing package (static notebook output, light theme).

Colour roles follow one fixed categorical order (never cycled; families have <= 6 series, more strategies are shown as
small multiples), a single-hue sequential ramp for magnitudes and a blue <-> red diverging ramp with a grey midpoint
for signed values.  Text stays in neutral ink; every multi-series figure has a legend.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .catalog import strategy_info
from .metrics import drawdown_series

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED = "#0b0b0b", "#52514a", "#8a8980"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
LONG_C, SHORT_C, EXIT_C, BH_C = "#2a78d6", "#eb6834", "#52514a", "#8a8980"
DIVERGING = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f4b4b3", "#e34948", "#a52a2a"]
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _plt():
    import matplotlib.pyplot as plt
    return plt


def style_axis(ax, ylabel: str | None = None):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def family_colors(names) -> dict:
    """Fixed colour per strategy inside its family (reference: slots 1-4, pine ports: slots 1-6)."""
    out, counters = {}, {}
    for n in names:
        fam = strategy_info(n).family
        k = counters.get(fam, 0)
        out[n] = CATEGORICAL[k % len(CATEGORICAL)]
        counters[fam] = k + 1
    return out


def plot_strategy(dt, strategy, *, view: str = "spot", costs: str = "base", start=None, end=None,
                  max_markers: int = 1500, figsize=(12, 8)):
    """Price with actual entry / exit fills, strategy equity vs buy & hold, and drawdown (shared time axis)."""
    plt = _plt()
    run = dt.run(strategy)
    led = run.ledger(view, costs)
    bars = dt.bars
    t = pd.to_datetime(bars["bar_end_us"].to_numpy(np.int64), unit="us", utc=True)
    close = pd.Series(bars["close"].to_numpy(float), index=t)
    w0 = pd.Timestamp(start) if start is not None else led.window[0]
    w1 = pd.Timestamp(end) if end is not None else led.window[1]
    close = close[(close.index >= w0) & (close.index <= w1)]
    eq = led.equity[(led.equity.index >= w0) & (led.equity.index <= w1)]
    bh = dt.buy_and_hold(view if view != "native" else "spot", costs if view != "native" else None)
    if view == "native":
        bh = bh / bh.iloc[0] * led.capital
    bh = bh[(bh.index >= w0.normalize()) & (bh.index <= w1)]
    tr = led.trades
    tr = tr[(tr["entry_time"] >= w0) & (tr["entry_time"] <= w1)] if len(tr) else tr

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.6, 1.0]})
    fig.patch.set_facecolor("white")
    ax = axes[0]
    ax.plot(close.index, close.values, color=INK2, linewidth=0.9, label=f"{dt.asset} close")
    show = tr.tail(max_markers) if len(tr) > max_markers else tr
    if len(show):
        lg, sh = show[show["side"] > 0], show[show["side"] < 0]
        ax.scatter(lg["entry_time"], lg["entry_price"], marker="^", s=36, color=LONG_C, edgecolor="white",
                   linewidth=0.6, zorder=3, label="long entry")
        if len(sh):
            ax.scatter(sh["entry_time"], sh["entry_price"], marker="v", s=36, color=SHORT_C, edgecolor="white",
                       linewidth=0.6, zorder=3, label="short entry")
        ex = show[show["exit_price"].notna() & show["exit_time"].notna()]     # censored trades have no exit fill
        ax.scatter(ex["exit_time"], ex["exit_price"], marker="x", s=22, color=EXIT_C, linewidth=1.0, zorder=3,
                   label="exit")
    style_axis(ax, "price")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=4)
    note = f" (last {max_markers} trades marked)" if len(tr) > max_markers else ""
    ax.set_title(f"{run.label} · {dt.asset} {dt.bar_key} · {led.label}{note}", fontsize=10, color=INK, loc="left")

    ax = axes[1]
    ax.plot(eq.index, eq.values, color=LONG_C, linewidth=1.6, label="strategy (mark-to-market)")
    ax.plot(bh.index, bh.values, color=BH_C, linewidth=1.2, linestyle="--", label="buy & hold")
    ax.axhline(led.capital, color=AXIS, linewidth=0.8)
    style_axis(ax, "equity (USDT)")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)

    ax = axes[2]
    cap = led.capital if view == "directional" else None
    dd = drawdown_series(eq, cap)
    ax.fill_between(dd.index, dd.values * 100, 0, color="#9ec5f4", linewidth=0, step="post", label="strategy")
    ax.plot(dd.index, dd.values * 100, color=LONG_C, linewidth=0.8)
    ax.plot(bh.index, drawdown_series(bh).values * 100, color=BH_C, linewidth=1.0, linestyle="--",
            label="buy & hold")
    style_axis(ax, "drawdown (%)" if cap is None else "drawdown (% of capital)")
    ax.legend(loc="lower left", fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    return fig


def plot_overview(dt, *, view: str = "spot", costs: str = "base", normalize: bool = True, figsize=(12, 7)):
    """Equity of every compatible strategy, one panel per family (<= 6 series each), buy & hold for reference."""
    plt = _plt()
    names = [n for n, r in dt.runs.items() if (view, "native" if view == "native" else costs, None, "") in r.ledgers]
    fams = [f for f in ("reference", "pine", "other") if any(strategy_info(n).family == f for n in names)]
    colors = family_colors(names)
    fig, axes = plt.subplots(len(fams), 1, figsize=figsize, sharex=True, squeeze=False)
    bh = dt.buy_and_hold(view if view != "native" else "spot", costs if view != "native" else None)
    for ax, fam in zip(axes[:, 0], fams):
        for n in [x for x in names if strategy_info(x).family == fam]:
            led = dt.runs[n].ledger(view, costs)
            de = led.daily_equity
            y = de / led.capital if normalize else de
            ax.plot(y.index, y.values, color=colors[n], linewidth=1.5, label=dt.runs[n].label)
            ax.annotate(dt.runs[n].label, (y.index[-1], y.values[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color=INK2, va="center")
        b = bh / bh.iloc[0] if normalize else bh
        ax.plot(b.index, b.values, color=BH_C, linewidth=1.0, linestyle="--", label="buy & hold")
        ax.axhline(1.0 if normalize else 0, color=AXIS, linewidth=0.8)
        style_axis(ax, "equity / capital" if normalize else "equity")
        ax.set_yscale("log" if view != "directional" else "linear")
        ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=4)
        ax.set_title(f"{fam} strategies · {dt.asset} {dt.bar_key} · {view} view ({costs} costs)",
                     fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    return fig


def plot_small_multiples(dt, *, view: str = "spot", costs: str = "base", ncols: int = 4, figsize=None):
    """One panel per strategy: equity (and buy & hold) so individual curves stay inspectable."""
    plt = _plt()
    names = list(dt.runs)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (3.2 * ncols, 2.4 * nrows), sharex=True, squeeze=False)
    bh = dt.buy_and_hold(view if view != "native" else "spot", costs if view != "native" else None)
    for ax, n in zip(axes.ravel(), names):
        r = dt.runs[n]
        key = (view, "native" if view == "native" else costs, None, "")
        style_axis(ax)
        if key not in r.ledgers:
            ax.text(0.5, 0.5, r.status, ha="center", va="center", fontsize=8, color=MUTED, transform=ax.transAxes,
                    wrap=True)
            ax.set_title(r.label, fontsize=9, color=INK, loc="left")
            continue
        led = r.ledgers[key]
        de = led.daily_equity / led.capital
        ax.plot(de.index, de.values, color=LONG_C, linewidth=1.2)
        ax.plot(bh.index, (bh / bh.iloc[0]).values, color=BH_C, linewidth=0.8, linestyle="--")
        ax.axhline(1.0, color=AXIS, linewidth=0.7)
        ax.set_title(f"{r.label} · {len(led.trades)} trades", fontsize=9, color=INK, loc="left")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.suptitle(f"{dt.asset} {dt.bar_key} · {view} view: strategy (solid) vs buy & hold (dashed), equity / capital",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_heatmap(frame: pd.DataFrame, *, annot: pd.DataFrame | None = None, title: str = "", center: float = 0.0,
                 vmax: float | None = None, fmt: str = "{:.2f}", diverging: bool = True, figsize=None, cbar_label=""):
    """Annotated heatmap; ``annot`` (same shape) adds a second line (e.g. trade counts) to each cell."""
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize

    vals = frame.to_numpy(float)
    fig, ax = plt.subplots(figsize=figsize or (1.1 * frame.shape[1] + 2.5, 0.42 * frame.shape[0] + 1.6))
    if diverging:
        cmap = LinearSegmentedColormap.from_list("div", DIVERGING[::-1])
        lim = vmax or (np.nanmax(np.abs(vals - center)) if np.isfinite(vals).any() else 1.0) or 1.0
        norm = TwoSlopeNorm(vcenter=center, vmin=center - lim, vmax=center + lim)
    else:
        cmap = LinearSegmentedColormap.from_list("seq", SEQUENTIAL)
        norm = Normalize(vmin=np.nanmin(vals) if np.isfinite(vals).any() else 0, vmax=vmax or np.nanmax(vals))
    cmap.set_bad("#f0efec")
    im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(frame.shape[1]), frame.columns, fontsize=8, color=INK2, rotation=0)
    ax.set_yticks(range(frame.shape[0]), frame.index, fontsize=8, color=INK2)
    for i in range(frame.shape[0]):
        for j in range(frame.shape[1]):
            v = vals[i, j]
            txt = "—" if not np.isfinite(v) else fmt.format(v)
            if annot is not None:
                a = annot.iloc[i, j]
                txt += f"\n{a}" if (a is not None and not (isinstance(a, float) and np.isnan(a))) else ""
            rgba = cmap(norm(v)) if np.isfinite(v) else (0.94, 0.94, 0.93, 1)
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if lum < 0.5 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=8, color=INK2)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    return fig


def plot_lines(series: dict, *, title: str = "", ylabel: str = "", hline: float | None = 0.0, figsize=(12, 3.6),
               log: bool = False):
    """Up to 8 named series (fixed categorical order), legend + end labels."""
    plt = _plt()
    if len(series) > len(CATEGORICAL):
        raise ValueError("more than 8 series: use small multiples")
    fig, ax = plt.subplots(figsize=figsize)
    for (name, s), c in zip(series.items(), CATEGORICAL):
        s = s.dropna()
        if not len(s):
            continue
        ax.plot(s.index, s.values, color=c, linewidth=1.5, label=name)
        ax.annotate(name, (s.index[-1], s.values[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7,
                    color=INK2, va="center")
    if hline is not None:
        ax.axhline(hline, color=AXIS, linewidth=0.8)
    if log:
        ax.set_yscale("log")
    style_axis(ax, ylabel)
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=4)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    return fig
