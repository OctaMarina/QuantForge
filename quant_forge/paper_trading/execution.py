"""Orders, fills and the execution simulator's cost model.

An order is created at a decision barrier and fills at the first eligible quote of its execution instrument at or
after the decision (:meth:`PaperTradingEngine.on_quote`).  Entry orders are notional orders (``units x unit notional``
EUR, the research's fixed notional at entry); exit orders sell the position's whole quantity.  Costs are charged as
in the research, fee-like on the traded value at the reference price::

    entry:  qty = notional / price,  fee = fee_bps * notional,      book = book_bps(hour, ...) * notional
    exit:   value = qty * price,     fee = fee_bps * value,         book = book_bps(hour, ...) * value
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .config import CostConfig

__all__ = ["Order", "CostModel", "book_walk_bps"]


@dataclass
class Order:
    order_id: str
    portfolio: str
    event_id: str
    sleeve: str
    asset: str
    instrument: str
    action: str                 # "entry" | "exit"
    side: int                   # +1 buy, -1 sell
    decision_time: pd.Timestamp
    source: str                 # quote source that may fill it ("candle_open:4H", "candle_open:1Dutc", "quote")
    units: float = 0.0          # entry: allocated units
    notional: float = 0.0       # entry: EUR
    qty: float = 0.0            # exit: base quantity
    reason: str = ""
    status: str = "pending"     # pending | filled | cancelled
    fill: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["decision_time"] = self.decision_time.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Order":
        d = dict(d)
        d["decision_time"] = pd.Timestamp(d["decision_time"])
        return cls(**d)


def book_walk_bps(levels, notional: float, mid: float) -> float:
    """Cost vs mid (bps) of a market order of ``notional`` (quote currency) walking ``levels`` [(price, size)],
    best first; ``inf`` if the book is too thin."""
    rem, qty, spent = float(notional), 0.0, 0.0
    for px, sz in levels:
        px, sz = float(px), float(sz)
        take = min(rem, px * sz)
        spent += take
        qty += take / px
        rem -= take
        if rem <= 1e-9:
            break
    if rem > 1e-9 or qty <= 0:
        return np.inf
    vwap = spent / qty
    return abs(vwap / mid - 1.0) * 1e4


class CostModel:
    def __init__(self, cost: CostConfig):
        self.cost = cost
        self.hourly = {(a, int(h)): float(v) for a, d in cost.hourly_bps.items() for h, v in d.items()}
        self.inst = {a: float(v) for a, v in cost.instrument_bps.items()}

    def table_bps(self, asset: str, ts: pd.Timestamp) -> float:
        return self.hourly.get((asset, int(pd.Timestamp(ts).hour)), self.inst[asset])

    def book_bps(self, asset: str, ts, quote=None, notional: float = 0.0, side: int = 1) -> tuple[float, str]:
        c = self.cost
        if c.book_cost == "none":
            return 0.0, "none"
        if c.book_cost == "order_book" and quote is not None and (quote.asks if side > 0 else quote.bids):
            mid = quote.price
            b = book_walk_bps(quote.asks if side > 0 else quote.bids, notional, mid)
            return float(min(b, c.cap_bps)), "order_book"
        return float(min(self.table_bps(asset, ts), c.cap_bps)), "hourly_table"
