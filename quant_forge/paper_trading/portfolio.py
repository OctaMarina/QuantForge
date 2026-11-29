"""One paper portfolio (U, D or D x P): cash, positions, committed budget, daily equity.

Capital model of the research replay: a fixed budget of ``budget_units`` units of ``unit_notional`` EUR shared by every
sleeve; a position commits its entry units until its exit is decided (the exit fills at the same instant as entries
decided at that bar, so its capital is reusable there); entries decided at the same instant are scaled by one common
factor when they exceed the free budget (pro rata).  Cash and equity are tracked in EUR at fill and mark prices.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

__all__ = ["Position", "Portfolio", "allocate_group"]


def allocate_group(requested, committed: float, budget: float) -> tuple[float, float, float, list]:
    """Pro-rata allocation of simultaneous entries (the research ``allocate``): ``(scale, room, total, sizes)``."""
    w = np.asarray(list(requested), dtype=float)
    tot = float(w.sum())
    room = max(budget - committed, 0.0)
    sc = 1.0 if tot <= room + 1e-12 else (room / tot if tot > 0 else 1.0)
    return sc, room, tot, list(w * sc)


@dataclass
class Position:
    event_id: str
    sleeve: str
    asset: str
    instrument: str
    units: float
    notional: float
    qty: float
    entry_price: float
    entry_time: pd.Timestamp
    entry_fee: float
    entry_book: float
    decision_time: pd.Timestamp
    exit_order: str | None = None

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
    def __init__(self, policy: str, capital: float, unit_notional: float, budget_units: float):
        self.policy = policy
        self.capital, self.unit, self.budget = float(capital), float(unit_notional), float(budget_units)
        self.cash = float(capital)
        self.positions: dict[str, Position] = {}
        self.pending_entry_units: dict[str, float] = {}     # order id -> units (entry orders not filled yet)
        self.fees = 0.0
        self.book_costs = 0.0
        self.realized = 0.0
        self.peak = float(capital)
        self.snapshots: list[dict] = []

    # ---------------------------------------------------------------- budget
    def committed_units(self) -> float:
        """Units of positions whose exit is not decided yet + units of entry orders waiting for their fill."""
        return float(sum(p.units for p in self.positions.values() if p.exit_order is None)
                     + sum(self.pending_entry_units.values()))

    # ---------------------------------------------------------------- fills
    def apply_entry(self, order, price: float, ts, fee_bps: float, book_bps: float) -> dict:
        n = order.notional
        qty = n / price
        fee, book = fee_bps / 1e4 * n, book_bps / 1e4 * n
        self.cash -= n + fee + book
        self.fees += fee
        self.book_costs += book
        self.pending_entry_units.pop(order.order_id, None)
        self.positions[order.event_id] = Position(order.event_id, order.sleeve, order.asset, order.instrument,
                                                  order.units, n, qty, price, ts, fee, book, order.decision_time)
        return {"qty": qty, "notional": n, "fee": fee, "book": book}

    def apply_exit(self, order, price: float, ts, fee_bps: float, book_bps: float) -> dict:
        p = self.positions.pop(order.event_id)
        value = p.qty * price
        fee, book = fee_bps / 1e4 * value, book_bps / 1e4 * value
        self.cash += value - fee - book
        self.fees += fee
        self.book_costs += book
        pnl = value - p.notional - fee - book - p.entry_fee - p.entry_book
        self.realized += pnl
        return {"qty": p.qty, "value": value, "fee": fee, "book": book, "trade_pnl": pnl,
                "net_return": pnl / p.notional, "entry_price": p.entry_price, "units": p.units}

    # ---------------------------------------------------------------- valuation
    def equity(self, marks: dict) -> tuple[float, float]:
        mv = 0.0
        for p in self.positions.values():
            m = marks.get(p.instrument)
            mv += p.qty * (m if m is not None else p.entry_price)
        return self.cash + mv, mv

    def snapshot(self, day: pd.Timestamp, marks: dict) -> dict:
        eq, mv = self.equity(marks)
        self.peak = max(self.peak, eq)
        prev = self.snapshots[-1]["equity"] if self.snapshots else self.capital
        s = {"policy": self.policy, "day": day.isoformat(), "equity": eq, "cash": self.cash, "positions_value": mv,
             "daily_pnl": eq - prev, "open_positions": len(self.positions),
             "committed_units": self.committed_units(), "drawdown": eq - self.peak,
             "drawdown_on_budget": (eq - self.peak) / (self.budget * self.unit), "fees": self.fees,
             "book_costs": self.book_costs}
        self.snapshots.append(s)
        return s

    # ---------------------------------------------------------------- persistence
    def to_state(self) -> dict:
        return {"policy": self.policy, "capital": self.capital, "unit": self.unit, "budget": self.budget,
                "cash": self.cash, "positions": [p.to_dict() for p in self.positions.values()],
                "pending_entry_units": dict(self.pending_entry_units), "fees": self.fees,
                "book_costs": self.book_costs, "realized": self.realized, "peak": self.peak,
                "snapshots": self.snapshots}

    @classmethod
    def from_state(cls, d) -> "Portfolio":
        p = cls(d["policy"], d["capital"], d["unit"], d["budget"])
        p.cash, p.fees, p.book_costs, p.realized, p.peak = d["cash"], d["fees"], d["book_costs"], d["realized"], d["peak"]
        p.positions = {x["event_id"]: Position.from_dict(x) for x in d["positions"]}
        p.pending_entry_units = {k: float(v) for k, v in d["pending_entry_units"].items()}
        p.snapshots = list(d["snapshots"])
        return p
