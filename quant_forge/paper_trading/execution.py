"""Orders, the execution cost model and order-book fills.

An order is created by a decision and fills from market observations that are **eligible** for it: the observation's
event time and receive time are at or after the order's ``available_at``, its source matches the order's
(``candle_open:<bar>`` in a replay of the research convention, ``book`` otherwise), it is not stale, it is not older
than the last observation of its instrument, and the order has not expired.

The times of an order are kept apart (all UTC):

``decision_time``   signal time: the close of the bar that produced the decision (a trigger's observation time);
``inputs_at``       input availability: when the last candle (or the trigger observation) of the decision was received;
``funded_at``       entry orders: when the cash the order was sized on last changed (the receive time of the fill
                    that changed it; the inception when nothing was traded before);
``allocated_at``    entry orders: when the sizing of the barrier's entries completed - after its exits, on the cash
                    that existed then;
``available_at``    eligibility: ``max(inputs_at, allocated_at) + min_latency``; no observation before it may fill;
``expires_at``      entry orders: ``inputs_at + max_entry_delay``;
fill ``time`` / ``quote_received``   event time and receive time of the observation that filled it.

Two ways a fill is priced, chosen by the configuration and never mixed:

* **reference price + modelled cost** (research): the fill is at the observation's reference price (the candle open);
  the taker fee and the modelled book cost (hour-matched table) are charged like fees on the traded value::

      entry:  qty = notional / price,  fee = fee_bps * notional,      book = book_bps(hour) * notional
      exit:   value = qty * price,     fee = fee_bps * value,         book = book_bps(hour) * value

* **book walk** (paper): a buy consumes the observed asks, a sell the observed bids, level by level; the fill price is
  the volume-weighted price actually walked, so spread and impact are in the price and nothing is subtracted again.
  Quantities respect the instrument's lot and minimum size; a market buy is a quote-amount order (OKX
  ``tgtCcy = quote_ccy``), a market sell a base-amount order.  Orders of one portfolio on one instrument consume the
  same copy of the observed book one after the other (:class:`DepthBook`); every portfolio has its own copy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .config import CostConfig
from .market import InstrumentRules

__all__ = ["Order", "CostModel", "book_walk_bps", "DepthBook", "BookFill", "fill_buy", "fill_sell", "sliced"]

_TIMES = ("decision_time", "available_at", "expires_at", "inputs_at", "funded_at", "allocated_at")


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
    source: str                 # observation source that may fill it ("candle_open:4H", "book", "replay_level")
    units: float = 0.0          # entry: allocated units
    notional: float = 0.0       # entry: quote amount to trade
    qty: float = 0.0            # exit: base quantity to trade
    reason: str = ""
    status: str = "pending"     # pending | partial | filled | cancelled | expired | rejected
    fill: dict = field(default_factory=dict)       # the last fill
    venue: str = "okx"
    available_at: pd.Timestamp | None = None       # earliest event time of an observation that may fill it
    expires_at: pd.Timestamp | None = None
    reserved: float = 0.0       # cash reserved for it (quote)
    filled_notional: float = 0.0
    filled_qty: float = 0.0
    n_fills: int = 0
    fixed_fill: dict | None = None                 # replay convention fill: {"price", "time", "source"}
    trigger: dict | None = None                    # stop / target that caused an exit: {"kind", "time", "price"}
    inputs_at: pd.Timestamp | None = None          # when the decision's inputs were available
    funded_at: pd.Timestamp | None = None          # entry: when the cash it was sized on last changed
    allocated_at: pd.Timestamp | None = None       # entry: when its sizing completed

    @property
    def open(self) -> bool:
        return self.status in ("pending", "partial")

    @property
    def remaining_notional(self) -> float:
        return max(self.notional - self.filled_notional, 0.0)

    @property
    def remaining_qty(self) -> float:
        return max(self.qty - self.filled_qty, 0.0)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in _TIMES:
            d[k] = getattr(self, k).isoformat() if getattr(self, k) is not None else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Order":
        d = dict(d)
        for k in _TIMES:
            d[k] = pd.Timestamp(d[k]) if d.get(k) else None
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

    def book_bps(self, asset: str, ts) -> tuple[float, str]:
        """Modelled book cost of a reference-price fill: ``(bps, method)``."""
        c = self.cost
        if c.book_cost != "hourly_table":
            return 0.0, c.book_cost
        return float(min(self.table_bps(asset, ts), c.cap_bps)), "hourly_table"


# ====================================================================================================== book fills
class DepthBook:
    """One portfolio's copy of one observed order book: what its orders have already consumed.

    Levels are ``[(price, size), ...]`` best first.  ``remaining(side)`` yields ``(price, size left)``; ``take``
    records consumption, so a second order of the same portfolio on the same observation sees what is left."""

    def __init__(self, bids, asks):
        self.levels = {"bids": [(float(p), float(s)) for p, s, *_ in bids],
                       "asks": [(float(p), float(s)) for p, s, *_ in asks]}
        self.used = {"bids": [0.0] * len(self.levels["bids"]), "asks": [0.0] * len(self.levels["asks"])}

    def remaining(self, side: str):
        for (px, sz), u in zip(self.levels[side], self.used[side]):
            if sz - u > 1e-15:
                yield px, sz - u

    def mark(self, side: str) -> list:
        """What ``side`` has given so far (pass it to :meth:`rollback` to undo everything taken after this point -
        one order attempt with all its child orders - and nothing taken before it)."""
        return list(self.used[side])

    def rollback(self, side: str, mark: list) -> None:
        self.used[side] = list(mark)

    def consumed(self) -> dict | None:
        """The consumption to persist (``None`` when nothing was taken)."""
        if not any(self.used["bids"]) and not any(self.used["asks"]):
            return None
        return {"bids": list(self.used["bids"]), "asks": list(self.used["asks"])}

    def restore(self, used: dict) -> None:
        for side in ("bids", "asks"):
            u = [float(x) for x in used.get(side, [])]
            if len(u) == len(self.used[side]):
                self.used[side] = u

    def depth_qty(self, side: str) -> float:
        return float(sum(s for _, s in self.remaining(side)))

    def depth_quote(self, side: str) -> float:
        return float(sum(p * s for p, s in self.remaining(side)))

    def take(self, side: str, qty: float) -> tuple[float, float, int]:
        """Consume ``qty`` base from ``side``: ``(quantity taken, quote value, levels touched)``."""
        rem, value, n = float(qty), 0.0, 0
        for i, (px, sz) in enumerate(self.levels[side]):
            left = sz - self.used[side][i]
            if left <= 1e-15:
                continue
            t = min(rem, left)
            self.used[side][i] += t
            value += t * px
            rem -= t
            n += 1
            if rem <= 1e-15:
                break
        return float(qty - rem), value, n

    def qty_for_quote(self, side: str, quote: float) -> float:
        """Base quantity ``quote`` buys when walking ``side`` (nothing is consumed)."""
        rem, qty = float(quote), 0.0
        for px, left in self.remaining(side):
            t = min(rem, px * left)
            qty += t / px
            rem -= t
            if rem <= 1e-12:
                break
        return qty


@dataclass
class BookFill:
    qty: float = 0.0            # base traded (gross)
    value: float = 0.0          # quote paid (buy) / received before fee (sell)
    levels: int = 0
    complete: bool = False      # the whole remaining order was filled by this observation
    reason: str = ""            # why nothing / not everything traded: DEPTH, MIN_SIZE, MAX_MARKET_AMOUNT, NO_CASH
    slices: int = 0             # child orders used (more than one when the maximum market amount binds)

    @property
    def vwap(self) -> float:
        return self.value / self.qty if self.qty > 0 else float("nan")


def fill_buy(book: DepthBook, quote_budget: float, rules: InstrumentRules, *, enforce: bool = True) -> BookFill:
    """Market buy of ``quote_budget`` against the asks: quantity floored to the lot, nothing below the minimum size,
    at most ``max_market_quote`` per order."""
    budget, reason = float(quote_budget), ""
    if enforce and budget > rules.max_market_quote:
        budget, reason = rules.max_market_quote, "MAX_MARKET_AMOUNT"
    if budget <= 0:
        return BookFill(reason="NO_CASH")
    q0 = book.qty_for_quote("asks", budget)
    depth_short = book.depth_quote("asks") < budget * (1 - 1e-12)
    q = rules.round_qty(q0) if enforce else q0
    if q <= 0 or (enforce and not rules.tradable(q)):
        return BookFill(reason="DEPTH" if depth_short else "MIN_SIZE")
    taken, value, n = book.take("asks", q)
    complete = not depth_short and not reason
    return BookFill(taken, value, n, complete, reason or ("DEPTH" if depth_short else ""))


def fill_sell(book: DepthBook, qty: float, rules: InstrumentRules, *, enforce: bool = True) -> BookFill:
    """Market sell of ``qty`` base against the bids: quantity floored to the lot, nothing below the minimum size, at
    most ``max_market_quote`` (at the best bid) per order."""
    want = rules.round_qty(qty) if enforce else float(qty)
    if want <= 0 or (enforce and not rules.tradable(want)):
        return BookFill(reason="MIN_SIZE")
    avail = book.depth_qty("bids")
    q = min(want, rules.round_qty(avail) if enforce else avail)
    if q <= 0 or (enforce and not rules.tradable(q)):
        return BookFill(reason="DEPTH")
    capped = False
    if enforce and np.isfinite(rules.max_market_quote):
        best = next(iter(book.remaining("bids")), (0.0, 0.0))[0]
        if best > 0 and q * best > rules.max_market_quote:
            q = rules.round_qty(rules.max_market_quote / best)
            capped = True
    taken, value, n = book.take("bids", q)
    complete = taken >= want - 1e-12
    return BookFill(taken, value, n, complete, "" if complete else ("MAX_MARKET_AMOUNT" if capped else "DEPTH"))


def sliced(fill_one, *, max_slices: int = 64) -> BookFill:
    """Repeat ``fill_one(done: BookFill) -> BookFill`` while the exchange's maximum market-order amount is what stopped
    the previous child order: one parent order becomes consecutive child orders on the same observed book (each within
    the limit, each consuming the depth the previous one left)."""
    total = BookFill()
    for _ in range(max_slices):
        bf = fill_one(total)
        if bf.qty <= 0:
            total.reason = total.reason if total.qty > 0 and bf.reason == "MIN_SIZE" else (bf.reason or total.reason)
            if total.qty > 0 and bf.reason in ("MIN_SIZE", "NO_CASH"):
                total.complete = True              # what is left is below one tradable order
            break
        total.qty += bf.qty
        total.value += bf.value
        total.levels += bf.levels
        total.complete, total.reason = bf.complete, bf.reason
        total.slices += 1
        if bf.reason != "MAX_MARKET_AMOUNT":
            break
    return total
