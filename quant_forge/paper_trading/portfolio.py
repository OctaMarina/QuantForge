"""One paper portfolio: cash, reservations, positions, the budget and the equity series.

Every portfolio of an experiment is an independent account in the execution quote currency: its own cash, its own
reservations and orders, its own positions.  The capital rules are explicit fields of
:class:`~.config.PortfolioConfig` and are never interchanged silently:

* **unit** - ``fixed``: one unit is a constant notional (``C0 / K`` unless given);  ``compounding``: one unit is the
  portfolio value divided by ``K`` when the entries are sized (positions keep the notional they were opened with).
* **constraint** - ``committed_units``: the entry units of the open positions whose exit is not decided, plus the
  units of entry orders still waiting, may not exceed ``K`` (the research replay of family A);  ``gross_mtm``: the
  gross market value of the open positions plus the new orders may not exceed ``gross_limit x`` portfolio value
  (the shared-capital simulator of the portfolio-validation study).
* **cash** - ``unconstrained``: only the constraint above limits entries, so after losses an entry can need more
  cash than the account holds and cash goes negative (reproduced in research mode, reported);  ``available``: an
  entry must be covered by cash that is not reserved for other orders, and is cut pro rata with the other entries of
  its barrier when it is not.

Entries decided at the same barrier are one allocation group: they are scaled by **one common factor** (pro rata),
so the result cannot depend on the order in which strategies or assets are visited.

Accounting.  ``cash`` changes only at fills.  ``equity = cash + sum(side x qty x mark) + dust``; reserved cash stays
part of cash (and of equity) but cannot fund another order.  Realised PnL of a (partial) exit = cash received for the
part sold + the share of the entry's cash flow it closes; fees are booked in the currency they are charged in
(``received_currency``: a buy pays its fee in base - it holds ``qty x (1 - fee)``; a sell pays it in quote).
``drawdown_pct`` is the fall of equity from its own peak in per cent; ``drawdown_on_budget`` divides the same fall
in currency by the fixed budget ``K x unit`` - two different numbers that are never mixed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import PortfolioConfig

__all__ = ["Position", "Portfolio", "allocate_group", "Allocation"]


def allocate_group(requested, committed: float, budget: float) -> tuple[float, float, float, list]:
    """Pro-rata allocation of simultaneous entries under a unit budget (the research ``allocate``):
    ``(scale, room, total, sizes)``."""
    w = np.asarray(list(requested), dtype=float)
    tot = float(w.sum())
    room = max(budget - committed, 0.0)
    sc = 1.0 if tot <= room + 1e-12 else (room / tot if tot > 0 else 1.0)
    return sc, room, tot, list(w * sc)


@dataclass
class Allocation:
    """Result of sizing one allocation group in one portfolio."""

    units: list                 # allocated units per request (same order)
    unit: float                 # value of one unit (quote currency)
    scale: float                # common factor applied to every request
    binding: str                # "" | "BUDGET" | "CASH" - the constraint that set the scale
    room: float                 # free budget before the group (units, or quote for gross_mtm)
    requested_total: float      # units
    committed_before: float     # committed units (committed_units) / gross market value (gross_mtm)
    value: float                # portfolio value used (compounding / gross_mtm), else equity at marks
    cash_available: float
    scale_budget: float = 1.0
    scale_cash: float = 1.0


@dataclass
class Position:
    event_id: str
    sleeve: str
    asset: str
    instrument: str
    units: float
    notional: float             # quote amount of the entry (the part still open)
    qty: float                  # base quantity held (net of a fee charged in base)
    entry_price: float          # volume-weighted entry price
    entry_time: pd.Timestamp
    entry_fee: float            # fee of the entry in quote terms (informational when charged in base)
    entry_book: float           # modelled book cost of the entry (research), quote
    decision_time: pd.Timestamp
    exit_order: str | None = None
    side: int = 1
    entry_cash: float = 0.0     # cash paid at entry for the part still open (long > 0; short < 0 = received)
    realized: float = 0.0       # realised PnL of partial exits
    qty_gross: float = 0.0      # base bought before the fee in base
    entry_cash_total: float = 0.0   # cash paid for the whole position (also the parts already sold)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["entry_time"], d["decision_time"] = self.entry_time.isoformat(), self.decision_time.isoformat()
        return d

    @classmethod
    def from_dict(cls, d) -> "Position":
        d = dict(d)
        d["entry_time"], d["decision_time"] = pd.Timestamp(d["entry_time"]), pd.Timestamp(d["decision_time"])
        return cls(**d)


class Portfolio:
    def __init__(self, cfg: PortfolioConfig):
        self.cfg = cfg
        self.key = cfg.key
        self.capital, self.budget = float(cfg.capital), float(cfg.budget_units)
        self.cash = float(cfg.capital)
        self.positions: dict[str, Position] = {}
        self.pending_entry_units: dict[str, float] = {}     # order id -> units of entry orders not filled yet
        self.reservations: dict[str, float] = {}            # order id -> cash reserved
        self.dust: dict[str, float] = {}                    # instrument -> base quantity too small to sell
        self.fees = 0.0             # fees in quote terms (a fee in base valued at its fill price)
        self.book_costs = 0.0       # modelled book cost charged (research)
        self.slippage = 0.0         # cost of book fills against the observed mid (already in the fill prices)
        self.turnover = 0.0         # traded value, entries + exits (quote)
        self.realized = 0.0
        self.peak = float(cfg.capital)
        self.snapshots: list[dict] = []
        self.cash_time: pd.Timestamp | None = None      # when a fill last changed cash (receive time of its book)

    # ---------------------------------------------------------------- compat (first engine version)
    @property
    def policy(self) -> str:
        return self.key

    @property
    def unit(self) -> float:
        return self.cfg.fixed_unit

    # ---------------------------------------------------------------- budget and cash
    def committed_units(self) -> float:
        """Units of positions whose exit is not decided yet + units of entry orders waiting for their fill."""
        return float(sum(p.units for p in self.positions.values() if p.exit_order is None)
                     + sum(self.pending_entry_units.values()))

    def asset_units(self, asset: str, order_assets: dict | None = None) -> float:
        u = sum(p.units for p in self.positions.values() if p.asset == asset and p.exit_order is None)
        for oid, v in self.pending_entry_units.items():
            if (order_assets or {}).get(oid) == asset:
                u += v
        return float(u)

    def reserved(self) -> float:
        return float(sum(self.reservations.values()))

    def cash_changed(self, when) -> None:
        """A fill changed cash and this process knew it at ``when`` (an entry sized later was funded no earlier)."""
        if when is not None and (self.cash_time is None or when > self.cash_time):
            self.cash_time = when

    def available_cash(self) -> float:
        """Cash not reserved for a waiting order."""
        return self.cash - self.reserved()

    def reserve(self, order_id: str, amount: float) -> None:
        self.reservations[order_id] = float(amount)

    def release(self, order_id: str, amount: float | None = None) -> float:
        """Release ``amount`` (default: everything) of an order's reservation; returns what was released."""
        have = self.reservations.get(order_id, 0.0)
        rel = have if amount is None else min(float(amount), have)
        left = have - rel
        if left <= 1e-12:
            self.reservations.pop(order_id, None)
        else:
            self.reservations[order_id] = left
        return rel

    # ---------------------------------------------------------------- valuation
    def equity(self, marks: dict) -> tuple[float, float]:
        """``(equity, signed market value of positions and dust)`` at ``marks`` (instrument -> price); a position
        without a mark is valued at its entry price."""
        mv = 0.0
        for p in self.positions.values():
            m = marks.get(p.instrument)
            mv += p.side * p.qty * (m if m is not None else p.entry_price)
        for inst, q in self.dust.items():
            m = marks.get(inst)
            if m is not None:
                mv += q * m
        return self.cash + mv, mv

    def gross(self, marks: dict) -> float:
        g = 0.0
        for p in self.positions.values():
            m = marks.get(p.instrument)
            g += p.qty * (m if m is not None else p.entry_price)
        return g

    def allocate(self, requested, marks: dict, *, reserve_pct: float = 0.0, fee_rate_on_top: float = 0.0) -> Allocation:
        """Size the entries of one barrier together: ``requested`` units in the canonical order of the group.

        One common scale = min(1, budget scale, cash scale); see the module docstring for the two budget
        constraints and the cash rule.  ``reserve_pct`` and ``fee_rate_on_top`` enlarge the cash an entry needs
        (exchange reservation on market buys; costs charged in quote on top of the notional - one rate for the
        group or one per entry).
        """
        c = self.cfg
        w = np.asarray(list(requested), dtype=float)
        eq, _ = self.equity(marks)
        gross = self.gross(marks)
        unit = c.fixed_unit if c.unit == "fixed" else eq / c.budget_units
        if c.constraint == "committed_units":
            committed = self.committed_units()
            sc_b, room, tot, _ = allocate_group(w, committed, self.budget)
        else:
            committed = gross
            base = eq if c.unit == "compounding" else self.capital
            room = max(c.gross_limit * base - gross, 0.0)
            req = 0.0
            for x in w:                               # sequential, as the reference simulator accumulates it
                req += x * unit
            tot = float(w.sum())
            sc_b = 1.0 if req <= room else (room / req if req > 0 else 1.0)
        sc_c, avail = 1.0, self.available_cash()
        if c.cash == "available":
            rate = np.asarray(fee_rate_on_top, dtype=float)
            if rate.ndim == 0:
                need = float(w.sum()) * unit * (1.0 + reserve_pct / 100.0 + float(rate))
            else:                                     # per-entry cost rates (modelled book cost by asset and hour)
                need = float((w * unit * (1.0 + reserve_pct / 100.0 + rate)).sum())
            free = max(avail, 0.0)
            sc_c = 1.0 if need <= free + 1e-9 else (free / need if need > 0 else 1.0)
        scale = min(sc_b, sc_c)
        binding = "" if scale >= 1.0 else ("CASH" if sc_c < sc_b else "BUDGET")
        if c.constraint == "committed_units" and scale == sc_b:
            units = list(w * sc_b)                    # the research expression (bit-identical allocations)
        else:
            units = [float(x * scale) for x in w]
        return Allocation(units, float(unit), float(scale), binding, float(room), float(tot), float(committed),
                          float(eq), float(avail), float(sc_b), float(sc_c))

    # ---------------------------------------------------------------- reference-price fills (research convention)
    def apply_entry(self, order, price: float, ts, fee_bps: float, book_bps: float) -> dict:
        n = order.notional
        qty = n / price
        fee, book = fee_bps / 1e4 * n, book_bps / 1e4 * n
        side = 1 if order.side >= 0 else -1
        if side > 0:
            self.cash -= n + fee + book
            cash_out = n + fee + book
        else:                                   # hypothetical short at the spot price (research simulation only)
            self.cash += n - fee - book
            cash_out = -(n - fee - book)
        self.fees += fee
        self.book_costs += book
        self.turnover += n
        self.pending_entry_units.pop(order.order_id, None)
        self.release(order.order_id)
        self.positions[order.event_id] = Position(order.event_id, order.sleeve, order.asset, order.instrument,
                                                  order.units, n, qty, price, ts, fee, book, order.decision_time,
                                                  side=side, entry_cash=cash_out, qty_gross=qty,
                                                  entry_cash_total=cash_out)
        return {"qty": qty, "notional": n, "fee": fee, "book": book}

    def apply_exit(self, order, price: float, ts, fee_bps: float, book_bps: float) -> dict:
        p = self.positions.pop(order.event_id)
        value = p.qty * price
        fee, book = fee_bps / 1e4 * value, book_bps / 1e4 * value
        if p.side > 0:
            self.cash += value - fee - book
            pnl = value - p.notional - fee - book - p.entry_fee - p.entry_book
        else:
            self.cash -= value + fee + book
            pnl = p.notional - value - fee - book - p.entry_fee - p.entry_book
        self.fees += fee
        self.book_costs += book
        self.turnover += value
        self.realized += pnl
        return {"qty": p.qty, "value": value, "fee": fee, "book": book, "trade_pnl": pnl,
                "net_return": pnl / p.notional, "entry_price": p.entry_price, "units": p.units, "side": p.side}

    # ---------------------------------------------------------------- book fills (paper)
    def apply_book_entry(self, order, qty: float, value: float, ts, *, fee_rate: float, fee_mode: str,
                         mid: float | None) -> dict:
        """A (partial) market buy that walked the asks: ``qty`` base for ``value`` quote."""
        vwap = value / qty
        if fee_mode == "received_currency":
            fee_base, fee_quote_cash = qty * fee_rate, 0.0
        else:
            fee_base, fee_quote_cash = 0.0, value * fee_rate
        fee_value = fee_base * vwap + fee_quote_cash
        cash_out = value + fee_quote_cash
        self.cash -= cash_out
        self.fees += fee_value
        self.turnover += value
        slip = (vwap / mid - 1.0) * value if mid else 0.0
        self.slippage += slip
        share = value / order.notional if order.notional > 0 else 1.0
        units = order.units * share
        left = self.pending_entry_units.get(order.order_id, 0.0) - units
        if left <= 1e-12:
            self.pending_entry_units.pop(order.order_id, None)
        else:
            self.pending_entry_units[order.order_id] = left
        p = self.positions.get(order.event_id)
        if p is None:
            p = Position(order.event_id, order.sleeve, order.asset, order.instrument, 0.0, 0.0, 0.0, vwap, ts, 0.0,
                         0.0, order.decision_time, side=1)
            self.positions[order.event_id] = p
        p.units += units
        p.notional += value
        p.qty += qty - fee_base
        p.qty_gross += qty
        p.entry_fee += fee_value
        p.entry_cash += cash_out
        p.entry_cash_total += cash_out
        p.entry_price = p.notional / p.qty_gross
        return {"qty": qty, "qty_net": qty - fee_base, "notional": value, "price": vwap, "fee": fee_value,
                "fee_ccy": "base" if fee_base else "quote", "fee_base": fee_base, "book": 0.0, "slippage": slip,
                "units": units}

    def apply_book_exit(self, order, qty: float, value: float, ts, *, fee_rate: float, mid: float | None,
                        final: bool, lot_dust: float = 0.0) -> dict:
        """A (partial) market sell that walked the bids: ``qty`` base for ``value`` quote (fee in quote).

        ``final``: nothing more of the position will be sold (the rest, below one lot or the minimum size, becomes
        ``dust`` and its cost is realised now)."""
        p = self.positions[order.event_id]
        fee = value * fee_rate
        vwap = value / qty if qty > 0 else float("nan")
        self.cash += value - fee
        self.fees += fee
        self.turnover += value
        slip = (1.0 - vwap / mid) * value if (mid and qty > 0) else 0.0
        self.slippage += slip
        frac = 1.0 if final else (min(qty / p.qty, 1.0) if p.qty > 0 else 1.0)
        closed_cash, closed_notional, closed_units = p.entry_cash * frac, p.notional * frac, p.units * frac
        pnl = value - fee - closed_cash
        self.realized += pnl
        p.realized += pnl
        p.qty -= qty
        p.notional -= closed_notional
        p.entry_cash -= closed_cash
        p.units -= closed_units
        out = {"qty": qty, "value": value, "price": vwap, "fee": fee, "fee_ccy": "quote", "book": 0.0,
               "slippage": slip, "pnl": pnl, "units": closed_units, "entry_price": p.entry_price, "side": 1}
        if final:
            if p.qty > 1e-15:
                self.dust[p.instrument] = self.dust.get(p.instrument, 0.0) + p.qty
                out["dust"] = p.qty
            out["trade_pnl"] = p.realized
            out["net_return"] = p.realized / p.entry_cash_total if p.entry_cash_total else float("nan")
            self.positions.pop(order.event_id)
        return out

    # ---------------------------------------------------------------- snapshots
    def snapshot(self, day: pd.Timestamp, marks: dict) -> dict:
        eq, mv = self.equity(marks)
        self.peak = max(self.peak, eq)
        prev = self.snapshots[-1]["equity"] if self.snapshots else self.capital
        gross = self.gross(marks)
        s = {"policy": self.key, "day": day.isoformat(), "equity": eq, "cash": self.cash, "positions_value": mv,
             "daily_pnl": eq - prev, "open_positions": len(self.positions),
             "committed_units": self.committed_units(), "drawdown": eq - self.peak,
             "drawdown_on_budget": (eq - self.peak) / (self.budget * self.cfg.fixed_unit),
             "drawdown_pct": (eq / self.peak - 1.0) * 100.0 if self.peak > 0 else float("nan"),
             "fees": self.fees, "book_costs": self.book_costs, "slippage": self.slippage, "gross": gross,
             "exposure": gross / eq if eq > 0 else float("nan"), "reserved": self.reserved(),
             "turnover": self.turnover, "realized": self.realized,
             "daily_return": eq / prev - 1.0 if prev > 0 else float("nan")}
        self.snapshots.append(s)
        return s

    def check(self, marks: dict | None = None) -> list[str]:
        """Accounting invariants that must hold after every fill (returned as problems, empty = consistent)."""
        out = []
        if self.cfg.cash == "available":
            if self.cash < -1e-6:
                out.append(f"{self.key}: cash {self.cash:.6f} < 0 in a cash-constrained portfolio")
            if self.reserved() > self.cash + 1e-6:
                out.append(f"{self.key}: reservations {self.reserved():.6f} exceed cash {self.cash:.6f}")
        for p in self.positions.values():
            if p.qty < -1e-12 or p.notional < -1e-9:
                out.append(f"{self.key}: position {p.event_id} has negative quantity or notional")
            if not self.cfg.allow_short and p.side < 0:
                out.append(f"{self.key}: short position {p.event_id} in a long-only portfolio")
        ident = self.capital + self.realized - sum(p.entry_cash for p in self.positions.values())
        if abs(self.cash - ident) > 1e-6 * max(1.0, abs(self.capital)):
            out.append(f"{self.key}: cash {self.cash:.6f} != capital + realised PnL - cash in open positions "
                       f"{ident:.6f}")
        return out

    # ---------------------------------------------------------------- persistence
    def to_state(self) -> dict:
        return {"key": self.key, "cash": self.cash, "positions": [p.to_dict() for p in self.positions.values()],
                "pending_entry_units": dict(self.pending_entry_units), "reservations": dict(self.reservations),
                "dust": dict(self.dust), "fees": self.fees, "book_costs": self.book_costs, "slippage": self.slippage,
                "turnover": self.turnover, "realized": self.realized, "peak": self.peak, "snapshots": self.snapshots,
                "cash_time": self.cash_time.isoformat() if self.cash_time is not None else None}

    @classmethod
    def from_state(cls, cfg: PortfolioConfig, d) -> "Portfolio":
        p = cls(cfg)
        p.cash, p.fees, p.book_costs, p.realized, p.peak = d["cash"], d["fees"], d["book_costs"], d["realized"], d["peak"]
        p.slippage, p.turnover = d.get("slippage", 0.0), d.get("turnover", 0.0)
        p.positions = {x["event_id"]: Position.from_dict(x) for x in d["positions"]}
        p.pending_entry_units = {k: float(v) for k, v in d["pending_entry_units"].items()}
        p.reservations = {k: float(v) for k, v in d.get("reservations", {}).items()}
        p.dust = {k: float(v) for k, v in d.get("dust", {}).items()}
        p.snapshots = list(d["snapshots"])
        p.cash_time = pd.Timestamp(d["cash_time"]) if d.get("cash_time") else None
        return p
