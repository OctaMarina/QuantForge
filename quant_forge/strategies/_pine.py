"""Order handling shared by the TradingView (Pine Script) ports: "Pine rules with QuantForge execution".

What is reproduced from the TradingView broker emulator (Pine user manual, "Strategies" page, and the v6 language
reference), because the ports' trades depend on it:

* market orders created at a bar's close fill at the next bar's open (default) or, with
  ``process_orders_on_close = true``, at the same close;
* ``strategy.entry`` in the opposite direction reverses the position on one fill; with the default pyramiding a
  same-direction call creates no order while a position is open;
* ``strategy.exit`` brackets (stop + limit) are active from the entry fill (including the fill bar); calling it again
  with the same id modifies the levels; a call before the entry fills waits for the fill;
* intrabar path: open first; if the open is closer to the high the path is open -> high -> low -> close, if closer to
  the low open -> low -> high -> close; a level crossed in the gap before the open fills at the open; stops fill at the
  level or worse, limits at the level or better;
* on-close processing: price orders placed at the close fill at that close only if the close satisfies them.

What is NOT reproduced (QuantForge execution, like the other ports in this package, is not a broker emulator):
margin calls and the rejection of entries that need more money than the account has.  Instead every trade carries
an ``affordability`` flag and short trades a ``margin_sensitive`` flag, so that runs where TradingView's margin rules
would have intervened are identified; the outcome TradingView would have produced there is unknown.

Tie of the intrabar rule (open exactly half-way between high and low) is not documented: the adverse level is
assumed first and the trade is flagged ``ambiguous_intrabar`` when both levels lie inside such a bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bars import PreparedBars
from .execution import (EXECUTED, ORDER_DISCARDED_DATA_BREAK, ORDER_UNFILLED_END_OF_DATA, REJECTED_ORDER,
                        SKIPPED_ZERO_QUANTITY, CostModel, Ledger, TradeRecord, settle)
from .results import ROLE_EXECUTION, ROLE_OUTCOME

# Values of the per-trade ``affordability`` flag.
AFFORDABLE = "ok"
UNAFFORDABLE = "unaffordable"                 # notional * margin > available funds: TradingView would not open it
COMMISSION_BOUNDARY = "commission_boundary"   # affordable only if the entry commission is not counted (undocumented)
AFFORDABILITY_UNKNOWN = "unknown"             # the account defaults of the script's Pine version are undocumented

PINE_TRADE_EXTRA_ROLES = {
    "stop_price": ROLE_EXECUTION, "limit_price": ROLE_EXECUTION, "affordability": ROLE_EXECUTION,
    "margin_sensitive": ROLE_OUTCOME, "ambiguous_intrabar": ROLE_OUTCOME, "exit_time_is_bar_end_proxy": ROLE_OUTCOME,
    "holding_bars": ROLE_OUTCOME,
}


@dataclass(frozen=True)
class PineAccount:
    """Account properties of a Pine strategy (``strategy()`` declaration or the language defaults of its version).

    sizing                  ``"fixed"`` (``qty_value`` units) or ``"percent_of_equity"`` (``qty_value`` % of the
                            realised equity, sized with the fill price).
    margin_long/short       percent; 0 = no funds check (Pine v5 default), 100 = Pine v6 default.
    unknown_above_notional  if set, entries whose notional exceeds it are flagged ``unknown`` (used when the Pine
                            version documents neither the initial capital nor the margin).
    """

    initial_capital: float
    sizing: str = "fixed"
    qty_value: float = 1.0
    margin_long: float = 0.0
    margin_short: float = 0.0
    unknown_above_notional: float | None = None


class PineBroker:
    """Position, pending market order and bracket of one Pine strategy run (one position at a time)."""

    def __init__(self, bars: PreparedBars, cost: CostModel, account: PineAccount):
        self.b = bars
        self.cost = cost
        self.fee = cost.fee_rate
        self.acct = account
        self.ledger = Ledger(account.initial_capital)
        self.position: TradeRecord | None = None
        self.stop = np.nan
        self.limit = np.nan
        self.pending: dict | None = None          # next-open market order
        self.pending_bracket: dict | None = None  # bracket waiting for the entry fill: {side: (stop, limit)}

    # ------------------------------------------------------------------ sizing / flags
    def _quantity(self, price: float) -> float:
        if self.acct.sizing == "fixed":
            return float(self.acct.qty_value)
        equity = self.ledger.equity
        return float(equity * self.acct.qty_value / 100.0 / price) if equity > 0 and price > 0 else 0.0

    def _affordability(self, side: int, qty: float, price: float, entry_fee: float) -> str:
        notional = qty * price
        if self.acct.unknown_above_notional is not None and notional > self.acct.unknown_above_notional:
            return AFFORDABILITY_UNKNOWN
        margin = self.acct.margin_long if side > 0 else self.acct.margin_short
        if margin <= 0:
            return AFFORDABLE
        required, funds = notional * margin / 100.0, self.ledger.equity
        if required > funds:
            return UNAFFORDABLE
        if required + entry_fee > funds:
            return COMMISSION_BOUNDARY
        return AFFORDABLE

    # ------------------------------------------------------------------ fills
    def open(self, signal_idx: int, fill_idx: int, ts: float, raw: float, side: int,
             bracket: tuple[float, float] | None = None) -> bool:
        px = self.cost.entry_fill(raw, side)
        if px <= 0:
            self.ledger.mark(signal_idx, REJECTED_ORDER)
            return False
        qty = self._quantity(px)
        if not qty > 0:
            self.ledger.mark(signal_idx, SKIPPED_ZERO_QUANTITY)
            return False
        entry_fee = qty * px * self.fee
        flag = self._affordability(side, qty, px, entry_fee)
        lg = self.ledger
        lg.opened += 1
        rec = TradeRecord(trade_id=lg.opened, signal_idx=signal_idx, side=side, entry_idx=fill_idx,
                          entry_us=float(ts), entry_price=px, qty=qty, entry_fee=entry_fee, entry_equity=lg.equity)
        rec.extras.update(stop_price=np.nan, limit_price=np.nan, affordability=flag, margin_sensitive=False,
                          ambiguous_intrabar=False, exit_time_is_bar_end_proxy=False, holding_bars=None)
        lg.equity -= entry_fee
        lg.trades.append(rec)
        lg.mark(signal_idx, EXECUTED)
        lg.trade_of_signal[signal_idx] = rec.trade_id
        if flag != AFFORDABLE:
            lg.bump(f"entries_{flag}")
        self.position = rec
        self.stop = self.limit = np.nan
        if bracket is not None:
            self.set_bracket(*bracket)
        return True

    def close(self, fill_idx: int, ts: float, raw: float, reason: str, exit_signal_idx: int | None,
              intrabar: bool = False) -> None:
        p = self.position
        if p is None:
            return
        px = self.cost.exit_fill(raw, p.side)
        if px <= 0:
            raise ValueError("Non-positive exit price after slippage")
        s = settle(p.side, p.qty, p.entry_price, px, p.entry_fee, self.fee)
        self.ledger.equity += p.side * p.qty * (px - p.entry_price) - s.exit_fee
        p.exit_signal_idx, p.exit_idx = exit_signal_idx, fill_idx
        p.exit_us = float(ts)
        p.exit_decision_us = float(self.b.ready_us[exit_signal_idx]) if exit_signal_idx is not None else None
        p.exit_price, p.exit_reason = px, reason
        p.gross_return, p.net_return, p.pnl, p.fees = s.gross_return, s.net_return, s.pnl, s.fees
        p.exit_equity = self.ledger.equity
        p.extras["exit_time_is_bar_end_proxy"] = bool(intrabar)
        p.extras["holding_bars"] = int(fill_idx - p.entry_idx)
        if p.extras["ambiguous_intrabar"]:
            self.ledger.bump("ambiguous_intrabar_exits")
        self.position = None
        self.stop = self.limit = np.nan

    def set_bracket(self, stop: float, limit: float) -> None:
        """``strategy.exit`` levels for the open position (NaN = no order of that type)."""
        self.stop, self.limit = float(stop), float(limit)
        if self.position is not None:
            self.position.extras.update(stop_price=self.stop, limit_price=self.limit)

    # ------------------------------------------------------------------ brackets
    def check_bracket(self, i: int) -> bool:
        """Pine intrabar path on bar ``i``; returns True if the position was closed."""
        p = self.position
        if p is None or not (np.isfinite(self.stop) or np.isfinite(self.limit)):
            return False
        o, h, l = self.b.o[i], self.b.h[i], self.b.l[i]
        side, stop, limit = p.side, self.stop, self.limit
        has_s, has_l = np.isfinite(stop), np.isfinite(limit)
        # gaps: a level already crossed at the open fills at the open
        if side > 0:
            if has_s and o <= stop:
                self.close(i, self.b.first_us[i], o, "STOP", None)
                return True
            if has_l and o >= limit:
                self.close(i, self.b.first_us[i], o, "LIMIT", None)
                return True
            stop_hit, limit_hit = has_s and l <= stop, has_l and h >= limit
        else:
            if has_s and o >= stop:
                self.close(i, self.b.first_us[i], o, "STOP", None)
                return True
            if has_l and o <= limit:
                self.close(i, self.b.first_us[i], o, "LIMIT", None)
                return True
            stop_hit, limit_hit = has_s and h >= stop, has_l and l <= limit
        if not (stop_hit or limit_hit):
            return False
        if stop_hit and limit_hit:
            dh, dl = h - o, o - l
            if dh == dl:
                p.extras["ambiguous_intrabar"] = True
                first_stop = True                       # undocumented tie: adverse level first
            else:
                high_first = dh < dl
                # long: stop is the low side; short: stop is the high side
                first_stop = (not high_first) if side > 0 else high_first
            if first_stop:
                self.close(i, self.b.end_us[i], stop, "STOP", None, intrabar=True)
            else:
                self.close(i, self.b.end_us[i], limit, "LIMIT", None, intrabar=True)
            return True
        if stop_hit:
            self.close(i, self.b.end_us[i], stop, "STOP", None, intrabar=True)
        else:
            self.close(i, self.b.end_us[i], limit, "LIMIT", None, intrabar=True)
        return True

    def check_bracket_at_close(self, i: int) -> bool:
        """``process_orders_on_close``: price orders placed at the close fill there only if the close satisfies them."""
        p = self.position
        if p is None:
            return False
        c = self.b.c[i]
        if p.side > 0:
            if np.isfinite(self.stop) and c <= self.stop:
                self.close(i, self.b.end_us[i], c, "STOP", i)
                return True
            if np.isfinite(self.limit) and c >= self.limit:
                self.close(i, self.b.end_us[i], c, "LIMIT", i)
                return True
        else:
            if np.isfinite(self.stop) and c >= self.stop:
                self.close(i, self.b.end_us[i], c, "STOP", i)
                return True
            if np.isfinite(self.limit) and c <= self.limit:
                self.close(i, self.b.end_us[i], c, "LIMIT", i)
                return True
        return False

    def track_margin(self, i: int) -> None:
        """Flag a short whose available funds at the bar's high would be negative (TradingView margin-call rule).
        Long positions at 100 % margin cannot be margin called once affordable; margin 0 disables the check."""
        p = self.position
        if p is None or p.side > 0 or self.acct.margin_short <= 0 or p.extras["margin_sensitive"]:
            return
        h = self.b.h[i]
        available = self.ledger.equity + p.qty * (p.entry_price - h) - p.qty * h * self.acct.margin_short / 100.0
        if available < 0:
            p.extras["margin_sensitive"] = True
            self.ledger.bump("margin_sensitive_trades")

    # ------------------------------------------------------------------ breaks / end
    def data_break(self, i: int) -> None:
        """A data break censors the open position and discards a pending order (QuantForge convention)."""
        b, lg = self.b, self.ledger
        if self.position is not None:
            had = i > 0 and b.valid[i - 1]
            lg.censor(self.position, i - 1 if had else None, b.c[i - 1] if had else None)
            self.position = None
        if self.pending is not None:
            lg.discarded_pending_data_break += 1
            if self.pending["action"] in ("entry", "reverse"):
                lg.mark(self.pending["signal_idx"], ORDER_DISCARDED_DATA_BREAK)
            self.pending = None
        self.stop = self.limit = np.nan

    def finish(self) -> Ledger:
        b, lg = self.b, self.ledger
        n = b.n
        if self.position is not None:
            ok = n > 0 and b.valid[n - 1]
            lg.end_open(self.position, n - 1 if ok else None, b.c[n - 1] if ok else None)
        if self.pending is not None:
            lg.pending_unfilled_at_end += 1
            if self.pending["action"] in ("entry", "reverse"):
                lg.mark(self.pending["signal_idx"], ORDER_UNFILLED_END_OF_DATA)
        lg.counters.setdefault("margin_sensitive_trades", 0)
        for k in (UNAFFORDABLE, COMMISSION_BOUNDARY, AFFORDABILITY_UNKNOWN):
            lg.counters.setdefault(f"entries_{k}", 0)
        return lg

    # ------------------------------------------------------------------ next-open market orders
    def fill_pending(self, i: int) -> None:
        """Fill the pending market order at the open of bar ``i`` (if its signal is known before the first trade)."""
        o = self.pending
        if o is None or i <= o["signal_idx"] or self.b.first_us[i] < o["ready_us"]:
            return
        self.pending = None
        ts, raw = self.b.first_us[i], self.b.o[i]
        if o["action"] == "close":
            if self.position is not None and self.position.side == o["side"]:
                self.close(i, ts, raw, o["reason"], o["signal_idx"])
            return
        if self.position is not None:
            if self.position.side == o["side"]:          # cannot happen with pyramiding 1; kept for safety
                return
            self.close(i, ts, raw, o["reason"], o["signal_idx"])
        self.open(o["signal_idx"], i, ts, raw, o["side"], o.get("bracket"))

    def submit(self, signal_idx: int, action: str, side: int, reason: str, bracket=None) -> None:
        self.pending = {"signal_idx": signal_idx, "ready_us": self.b.ready_us[signal_idx], "action": action,
                        "side": side, "reason": reason, "bracket": bracket}


def pine_spec_account_rows(account: PineAccount, version: str, documented: str) -> tuple[str, ...]:
    """Human-readable execution assumptions for a spec."""
    size = (f"{account.qty_value:g} unit(s) per order" if account.sizing == "fixed"
            else f"{account.qty_value:g} % of realised equity per order (sized at the fill price)")
    return (f"Pine {version} account: initial capital {account.initial_capital:,.0f}, {size}, margin long "
            f"{account.margin_long:g} % / short {account.margin_short:g} % ({documented})",
            "QuantForge execution: no margin calls and no rejection of unaffordable entries; trades are flagged "
            "(`affordability`, `margin_sensitive`) where TradingView's margin rules would intervene - outcome unknown")
