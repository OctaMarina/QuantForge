"""Trade ledgers and mark-to-market equity under the three execution views.

* ``native``       - the strategy's own sizing, fees and capital (for the TradingView ports: "Pine rules with
                     QuantForge execution"); P&L as produced by :mod:`quant_forge.strategies`.
* ``directional``  - Directional research: each trade (long or short, as the strategy generates them) gets the same
                     fixed notional; costs per fill = fee + adverse slippage; P&L additive, non-compounding.  Shorts are
                     hypothetical spot-price diagnostics: financing (borrow / funding) is not modelled.
* ``spot``         - Spot execution: long/flat adaptation of the strategy (short signals close a long, never open a
                     short), one account of ``capital`` invested fully at each entry (fee-inclusive affordability
                     check, minimum notional), compounding.

Standardised views re-cost the RAW fills of a strategy run made without fees and slippage, so the trade timing is
exactly the strategy's and costs are applied uniformly.  Equity is marked at every bar close; open positions
contribute to equity and never to closed-trade statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

VIEWS = ("native", "directional", "spot")
VIEW_LABELS = {
    "native": "source-native rules with QuantForge execution",
    "directional": "Directional research: fixed notional, long and short (shorts = hypothetical spot-price "
                   "diagnostics, financing unmodelled)",
    "spot": "Spot execution: long/flat adaptation, common capital, affordability checks, spot costs",
}
DAY_NS = 86_400 * 10 ** 9


@dataclass(frozen=True)
class CostAssumptions:
    """Per-fill costs of the standardised views (Binance spot taker fee 0.10 % at the base tier)."""

    fee_bps: float = 10.0
    slippage_bps: float = 2.0
    label: str = "base"

    def describe(self) -> str:
        return (f"{self.label}: {self.fee_bps:g} bps fee + {self.slippage_bps:g} bps adverse slippage per fill "
                f"({2 * (self.fee_bps + self.slippage_bps):g} bps round trip)")


BASE_COSTS = CostAssumptions()
HIGH_COSTS = CostAssumptions(20.0, 10.0, "high")


@dataclass(frozen=True)
class Sizing:
    """Capital of the standardised views."""

    directional_notional: float = 10_000.0       # per trade, both sides
    spot_capital: float = 10_000.0               # one account, fully invested at each entry
    spot_min_notional: float = 10.0              # Binance spot minimum order value (USDT)

    def describe(self) -> str:
        return (f"directional: {self.directional_notional:,.0f} USDT notional per trade (non-compounding); spot: "
                f"{self.spot_capital:,.0f} USDT account, 100 % of cash per entry after fees, minimum order "
                f"{self.spot_min_notional:g} USDT")


@dataclass
class Ledger:
    view: str
    label: str
    capital: float
    trades: pd.DataFrame              # one row per included trade (standardised columns)
    equity: pd.Series                 # bar-level mark-to-market equity in the window (index = bar end, UTC)
    position: pd.Series               # side held during each window bar (+1 / -1 / 0)
    daily_equity: pd.Series           # calendar days (UTC) of the window, last equity of each day
    window: tuple[pd.Timestamp, pd.Timestamp]
    costs: CostAssumptions | None = None
    meta: dict = field(default_factory=dict)

    @property
    def daily_pnl(self) -> pd.Series:
        return self.daily_equity.diff().fillna(self.daily_equity.iloc[0] - self.capital)

    @property
    def daily_returns(self) -> pd.Series:
        """Directional view: P&L / fixed capital; other views: equity change / previous equity."""
        if self.view == "directional":
            return self.daily_pnl / self.capital
        prev = self.daily_equity.shift(1).fillna(self.capital)
        return (self.daily_equity / prev - 1.0).fillna(0.0)


TRADE_COLUMNS = ["trade_id", "side", "status", "entry_time", "exit_time", "entry_idx", "exit_idx", "entry_price",
                 "exit_price", "qty", "notional", "gross_pnl", "fees", "slippage", "net_pnl", "net_return",
                 "holding_bars", "holding_hours", "exit_reason", "affordability", "margin_sensitive"]


def _bar_arrays(bars: pd.DataFrame):
    end = pd.to_datetime(bars["bar_end_us"].to_numpy(np.int64), unit="us", utc=True)
    return bars["close"].to_numpy(float), end


def _exit_index(trades: pd.DataFrame, end: pd.DatetimeIndex, n: int) -> np.ndarray:
    """Exit bar of closed trades; last mark bar of censored trades; n for positions open at the end."""
    x = np.full(len(trades), n, dtype=np.int64)
    st = trades["trade_status"].to_numpy()
    closed = st == "closed"
    x[closed] = trades["exit_bar_index"].to_numpy()[closed].astype(np.int64)
    cens = st == "censored_data_break"
    if cens.any():
        mt = pd.to_datetime(trades["last_mark_time"][cens], utc=True)
        x[cens] = np.searchsorted(end, mt.to_numpy(), side="left")
    return x


def build_ledger(trades: pd.DataFrame, bars: pd.DataFrame, view: str, *, window: tuple, capital: float | None = None,
                 costs: CostAssumptions | None = None, sizing: Sizing = Sizing(), native_fee_rate: float = 0.0,
                 side: int | None = None, label: str = "") -> Ledger:
    """Ledger of ``trades`` (a strategy run's trade table) on ``bars`` (the frame the strategy ran on, sorted).

    view            ``native`` | ``directional`` | ``spot`` (see module docstring); for standardised views the
                    trade prices must be raw (run made with ``fee_bps=0, slippage_ticks=0``).
    window          ``(start, end)``: trades entered in ``[start, end)``; equity and daily series cover the window.
    side            restrict to long (+1) or short (-1) trades (directional diagnostics per side).
    """
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}")
    close, end = _bar_arrays(bars)
    n = len(close)
    w0, w1 = (pd.Timestamp(t).tz_convert("UTC") if pd.Timestamp(t).tzinfo else pd.Timestamp(t, tz="UTC")
              for t in window)
    t = trades.copy() if trades is not None else pd.DataFrame()
    if len(t):
        t = t[(t["entry_time"] >= w0) & (t["entry_time"] < w1)]
        if side is not None:
            t = t[t["side"] == side]
        t = t.sort_values("entry_time", kind="stable")
    if view == "spot" and len(t) and (t["side"] < 0).any():
        raise ValueError("the spot view needs a long/flat run (no short trades)")
    if capital is None:
        capital = sizing.directional_notional if view == "directional" else sizing.spot_capital
    s = (costs.slippage_bps / 1e4) if (costs and view != "native") else 0.0
    f = (costs.fee_bps / 1e4) if (costs and view != "native") else native_fee_rate

    m = len(t)
    e = t["entry_bar_index"].to_numpy(np.int64) if m else np.zeros(0, np.int64)
    x = _exit_index(t, end, n) if m else np.zeros(0, np.int64)
    sd = t["side"].to_numpy(np.int64) if m else np.zeros(0, np.int64)
    status = t["trade_status"].to_numpy() if m else np.zeros(0, object)
    p_in = t["entry_price"].to_numpy(float) if m else np.zeros(0)
    p_out = np.where(status == "closed", t["exit_price"].to_numpy(float) if m else 0.0,
                     t["last_mark_price"].to_numpy(float) if m else 0.0) if m else np.zeros(0)
    is_open = status == "open_at_end"
    p_out = np.where(is_open, np.nan, p_out)

    real = np.zeros(n + 1)                      # realized P&L booked at bar index (n = after the end)
    unreal = np.zeros(n)
    pos = np.zeros(n, dtype=np.int8)
    rows = dict(qty=np.zeros(m), notional=np.zeros(m), gross=np.full(m, np.nan), fees=np.full(m, np.nan),
                slip=np.full(m, np.nan), net=np.full(m, np.nan), ret=np.full(m, np.nan), entry_fill=np.zeros(m),
                exit_fill=np.full(m, np.nan), keep=np.ones(m, bool))
    equity = None
    if view in ("directional", "native"):
        ef = p_in * (1 + sd * s)
        xf = p_out * (1 - sd * s)
        if view == "directional":
            qty = capital / ef
        else:
            qty = t["position_qty"].to_numpy(float) if m else np.zeros(0)
        fee_in = f * qty * ef
        fee_out = f * qty * xf
        gross = sd * qty * (p_out - p_in)
        net = sd * qty * (xf - ef) - fee_in - fee_out
        if view == "native" and m:
            net = np.where(status == "closed", t["pnl_usd"].to_numpy(float), net)
        for k in range(m):
            a, b = e[k], min(x[k], n)
            if b > a:
                unreal[a:b] += sd[k] * qty[k] * (close[a:b] - ef[k]) - fee_in[k]
            pos[a:min(x[k] + 1, n)] = sd[k]
            if not is_open[k]:
                real[x[k]] += net[k]
        rows.update(qty=qty, notional=qty * ef, gross=gross, fees=fee_in + fee_out,
                    slip=gross - sd * qty * (xf - ef), net=np.where(is_open, np.nan, net),
                    ret=np.where(is_open, np.nan, net / (qty * ef)), entry_fill=ef, exit_fill=xf)
        equity = capital + np.cumsum(real[:n]) + unreal
    else:  # spot: sequential compounding, long only
        eq = np.full(n, np.nan)
        cash = capital
        first_bar = int(np.searchsorted(end, w0, side="left"))
        if first_bar < n:
            eq[first_bar] = capital
        for k in range(m):
            ef = p_in[k] * (1 + s)
            qty = cash / (ef * (1 + f))
            if qty * ef < sizing.spot_min_notional:
                rows["keep"][k] = False
                continue
            fee_in = f * qty * ef
            left = cash - qty * ef - fee_in
            a, b = e[k], min(x[k], n)
            if b > a:
                eq[a:b] = left + qty * close[a:b]
            pos[a:min(x[k] + 1, n)] = 1
            rows["qty"][k], rows["notional"][k], rows["entry_fill"][k] = qty, qty * ef, ef
            if is_open[k]:
                rows["fees"][k] = fee_in
                cash = np.nan
                break
            xf = p_out[k] * (1 - s)
            fee_out = f * qty * xf
            after = left + qty * xf - fee_out
            if x[k] < n:
                eq[x[k]] = after
            rows["gross"][k] = qty * (p_out[k] - p_in[k])
            rows["fees"][k] = fee_in + fee_out
            rows["slip"][k] = qty * (ef - p_in[k]) + qty * (p_out[k] - xf)
            rows["net"][k] = after - cash
            rows["ret"][k] = after / cash - 1.0
            rows["exit_fill"][k] = xf
            cash = after
        equity = pd.Series(eq).ffill().fillna(capital).to_numpy()

    in_w = end >= w0
    eq_s = pd.Series(equity[in_w], index=end[in_w], name="equity")
    pos_s = pd.Series(pos[in_w], index=end[in_w], name="position")
    days = pd.date_range(w0.normalize(), (w1 - pd.Timedelta(1, "ns")).normalize(), freq="D", tz="UTC")
    if len(eq_s):
        day_key = ((eq_s.index - pd.Timedelta(1, "ns")).normalize())
        de = eq_s.groupby(day_key).last().reindex(days).ffill().fillna(capital)
    else:
        de = pd.Series(capital, index=days)
    de.name = "equity"

    keep = rows["keep"]
    if m:
        hold_h = ((t["exit_time"] - t["entry_time"]).dt.total_seconds() / 3600.0).to_numpy()
        out = pd.DataFrame({
            "trade_id": t["trade_id"].to_numpy(), "side": sd, "status": status,
            "entry_time": t["entry_time"].to_numpy(), "exit_time": t["exit_time"].to_numpy(),
            "entry_idx": e, "exit_idx": np.where(is_open, -1, x), "entry_price": rows["entry_fill"],
            "exit_price": rows["exit_fill"], "qty": rows["qty"], "notional": rows["notional"],
            "gross_pnl": rows["gross"], "fees": rows["fees"], "slippage": rows["slip"], "net_pnl": rows["net"],
            "net_return": rows["ret"], "holding_bars": np.where(is_open, np.nan, x - e).astype(float),
            "holding_hours": np.where(status == "closed", hold_h, np.nan),
            "exit_reason": t["exit_reason"].to_numpy() if "exit_reason" in t else None,
            # account flags belong to the native account only; standardised views have their own sizing
            "affordability": (t["affordability"].to_numpy() if ("affordability" in t and view == "native")
                              else "ok"),
            "margin_sensitive": (t["margin_sensitive"].fillna(False).to_numpy(bool)
                                 if ("margin_sensitive" in t and view == "native") else False),
        })[keep]
        out["entry_time"] = pd.to_datetime(out["entry_time"], utc=True)
        out["exit_time"] = pd.to_datetime(out["exit_time"], utc=True)
    else:
        out = pd.DataFrame(columns=TRADE_COLUMNS)
    meta = {"skipped_min_notional": int((~keep).sum()), "slippage_rate": s, "fee_rate": f}
    return Ledger(view, label or VIEW_LABELS[view], float(capital), out.reset_index(drop=True), eq_s, pos_s, de,
                  (w0, w1), costs if view != "native" else None, meta)


def buy_and_hold(bars: pd.DataFrame, window: tuple, capital: float, costs: CostAssumptions | None = None) -> pd.Series:
    """Daily equity of buying ``capital`` worth at the first window bar's close and holding (one fee + slippage)."""
    close, end = _bar_arrays(bars)
    w0, w1 = (pd.Timestamp(t) for t in window)
    in_w = (end >= w0)
    if not in_w.any():
        return pd.Series(dtype=float)
    c = pd.Series(close[in_w], index=end[in_w])
    cost = 0.0 if costs is None else (costs.fee_bps + costs.slippage_bps) / 1e4
    eq = capital * (1 - cost) * c / c.iloc[0]
    days = pd.date_range(w0.normalize(), (w1 - pd.Timedelta(1, "ns")).normalize(), freq="D", tz="UTC")
    return eq.groupby((eq.index - pd.Timedelta(1, "ns")).normalize()).last().reindex(days).ffill().fillna(capital)
