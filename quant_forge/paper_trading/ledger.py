"""The virtual trade ledger: every primary opportunity of every sleeve and asset, with the strategy's own outcome.

A strategy's position is virtual: it exists whether or not any portfolio took the trade (an entry rejected by a
meta-model, the budget or cash, an asset that is not traded at all).  The ledger records each of these trades from
the strategy's point of view - decision, entry fill, exit decision, exit fill, the gross return and the return under
the sleeve's declared label convention (its ``fee_bps`` / ``slippage_ticks``) - so that

* the track-record features (family ``S``) of a later decision are computed from exactly what was known then:
  labels only of trades whose exit has filled, open positions = entries that have not ended
  (:func:`quant_forge.features.track_record_features` with ``closed=``, the function of the research panel);
* selection can be analysed afterwards (what did the rejected opportunities do?) without any outcome ever feeding a
  decision before it existed;
* a refit can take its labels from here: a trade is an eligible training row only once ``status == "closed"`` and
  its exit time is before the cut-off (never an open paper position, never an end-of-data mark).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["VirtualLedger", "LEDGER_COLUMNS"]

LEDGER_COLUMNS = ("event_id", "sleeve", "label", "asset", "side", "decision_time", "entry_time", "entry_price",
                  "exit_time", "exit_price", "exit_reason", "status", "gross_return", "trade_return", "y", "tradable",
                  "historical")
_TIMES = ("decision_time", "entry_time", "exit_time")


class VirtualLedger:
    """``status``: ``pending`` (entry decided, fill bar not seen), ``open``, ``exit_decided`` (the exit order of the
    strategy is pending: the position has ended for counting purposes, its label is not known yet), ``closed``,
    ``censored`` (a data break ended the observation: no label)."""

    def __init__(self):
        self.rows: dict[str, dict] = {}
        self._table: pd.DataFrame | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def _touch(self) -> None:
        self._table = None

    # ---------------------------------------------------------------- transitions
    def decided(self, event_id: str, sleeve: str, label: str, asset: str, side: int, decision_time, *,
                tradable: bool, historical: bool = False) -> None:
        if event_id in self.rows:
            return
        t = pd.Timestamp(decision_time)
        self.rows[event_id] = {"event_id": event_id, "sleeve": sleeve, "label": label, "asset": asset, "side": int(side),
                               "decision_time": t, "entry_time": t, "entry_price": np.nan, "exit_time": pd.NaT,
                               "exit_price": np.nan, "exit_reason": None, "status": "pending",
                               "gross_return": np.nan, "trade_return": np.nan, "y": np.nan,
                               "tradable": bool(tradable), "historical": bool(historical)}
        self._touch()

    def filled(self, event_id: str, entry_time, entry_price: float) -> None:
        r = self.rows.get(event_id)
        if r is None or r["status"] not in ("pending",):
            return
        r.update(entry_time=pd.Timestamp(entry_time), entry_price=float(entry_price), status="open")
        self._touch()

    def exit_decided(self, event_id: str, when) -> None:
        r = self.rows.get(event_id)
        if r is None or r["status"] in ("closed", "censored"):
            return
        r.update(exit_time=pd.Timestamp(when), status="exit_decided")
        self._touch()

    def closed(self, event_id: str, exit_time, exit_price: float, gross_return: float, net_return: float,
               reason: str) -> None:
        r = self.rows.get(event_id)
        if r is None:
            return
        r.update(exit_time=pd.Timestamp(exit_time), exit_price=float(exit_price), exit_reason=reason,
                 gross_return=float(gross_return), trade_return=float(net_return),
                 y=float(net_return > 0), status="closed")
        self._touch()

    def censored(self, event_id: str, when) -> None:
        r = self.rows.get(event_id)
        if r is None or r["status"] == "closed":
            return
        r.update(exit_time=pd.Timestamp(when), status="censored", exit_reason="DATA_BREAK_CENSORED")
        self._touch()

    def dropped(self, event_id: str) -> None:
        """A decided entry that never became a trade (the data broke before its fill bar)."""
        if self.rows.pop(event_id, None) is not None:
            self._touch()

    # ---------------------------------------------------------------- views
    def frame(self) -> pd.DataFrame:
        if self._table is None:
            df = pd.DataFrame(list(self.rows.values()), columns=list(LEDGER_COLUMNS))
            for c in _TIMES:
                df[c] = pd.to_datetime(df[c], utc=True)
            self._table = df
        return self._table

    def track_record(self, label: str, asset: str, t, *, n_assets: float) -> dict:
        """Family ``S`` of the entry of ``label`` on ``asset`` decided at ``t`` (it must already be in the ledger,
        like every other entry decided at ``t``)."""
        from .features import virtual_track_record

        f = self.frame()
        tab = pd.DataFrame({"strategy": f["label"], "asset": f["asset"], "decision_time": f["decision_time"],
                            "entry_time": f["entry_time"], "exit_time": f["exit_time"],
                            "trade_return": f["trade_return"], "y": f["y"].fillna(0.0),
                            "closed": f["status"].eq("closed")})
        # the row order of the research panel (ties between simultaneous exits are broken by it)
        tab = tab.sort_values(["decision_time", "strategy", "asset"], kind="stable").reset_index(drop=True)
        return virtual_track_record(tab, label, asset, t, n_assets)

    def eligible_labels(self, cutoff) -> pd.DataFrame:
        """Closed trades whose exit filled before ``cutoff``: the only rows a refit at ``cutoff`` may train on."""
        f = self.frame()
        return f.loc[f["status"].eq("closed") & (f["exit_time"] < pd.Timestamp(cutoff))]

    def open_positions(self) -> pd.DataFrame:
        f = self.frame()
        return f.loc[f["status"].isin(["pending", "open", "exit_decided"])]

    # ---------------------------------------------------------------- persistence
    def to_frame(self) -> pd.DataFrame:
        return self.frame().copy()

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "VirtualLedger":
        led = cls()
        for r in df.to_dict("records"):
            for c in _TIMES:
                r[c] = pd.Timestamp(r[c]) if pd.notna(r[c]) else pd.NaT
            led.rows[r["event_id"]] = r
        return led
