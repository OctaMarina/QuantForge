"""Frozen copy of ``quant_forge.features.trades.track_record_features`` as of commit 91f3821 (before the
``closed`` argument was added).  Behavioural oracle of tests/features/test_trade_features.py: the library function
must return exactly this for a panel of closed trades.  Do not edit."""

from typing import Sequence

import numpy as np
import pandas as pd


def _ns(x: pd.Series) -> np.ndarray:
    return x.dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[ns]").astype("int64")


def track_record_features(trades: pd.DataFrame, *, clip: float = 0.2, n_assets_column: str = "m_n_assets",
                          windows_strategy: Sequence[int] = (30, 100), window_all: int = 100,
                          windows_asset: Sequence[int] = (10, 30)) -> pd.DataFrame:
    """Family ``S``, point-in-time: only trades whose ``exit_time`` is strictly before the decision enter.

    A rate over the last ``n`` closed trades is NaN until ``n // 2`` trades have closed.  Returns are clipped at
    ``+-clip`` for the mean-return features.  Index = ``trades.index``.
    """
    tr = trades
    out = pd.DataFrame(index=tr.index)
    clipped = tr["trade_return"].clip(-clip, clip)
    for scope, groups in [("s", tr.groupby("strategy")), ("a", [("ALL", tr)])]:
        for _, g in groups:
            ex = g.sort_values("exit_time")
            et = _ns(ex["exit_time"])
            yc = np.r_[0, ex["y"].cumsum().to_numpy()]
            rc = np.r_[0, clipped.loc[ex.index].cumsum().to_numpy()]
            k = np.searchsorted(et, _ns(g["decision_time"]), side="left")
            for n in (windows_strategy if scope == "s" else [window_all]):
                lo = np.maximum(k - n, 0)
                cnt = k - lo
                ok = cnt >= n // 2
                out.loc[g.index, f"s_{scope}wr_{n}"] = np.where(ok, (yc[k] - yc[lo]) / np.maximum(cnt, 1), np.nan)
                if scope == "s":
                    out.loc[g.index, f"s_mr_{n}"] = np.where(ok, (rc[k] - rc[lo]) / np.maximum(cnt, 1), np.nan)
    for _, g in tr.groupby(["strategy", "asset"]):
        ex = g.sort_values("exit_time")
        et = _ns(ex["exit_time"])
        yc = np.r_[0, ex["y"].cumsum().to_numpy()]
        k = np.searchsorted(et, _ns(g["decision_time"]), side="left")
        for n in windows_asset:
            lo = np.maximum(k - n, 0)
            out.loc[g.index, f"s_wr_asset_{n}"] = np.where(k - lo >= n // 2, (yc[k] - yc[lo]) / np.maximum(k - lo, 1), np.nan)
    day = 24 * 3600 * 10 ** 9
    for _, g in tr.groupby("strategy"):
        dt = _ns(g["decision_time"])
        en, ex = np.sort(_ns(g["entry_time"])), np.sort(_ns(g["exit_time"]))
        n_assets = g[n_assets_column]
        out.loc[g.index, "s_open_positions"] = (np.searchsorted(en, dt, side="right") - np.searchsorted(ex, dt, side="right")) / n_assets
        ds = np.sort(dt)
        out.loc[g.index, "s_signals_24h"] = (np.searchsorted(ds, dt, side="right") - np.searchsorted(ds, dt - day, side="right") - 1) / n_assets
        out.loc[g.index, "s_closed_30d"] = (np.searchsorted(ex, dt, side="left") - np.searchsorted(ex, dt - 30 * day, side="left")) / n_assets
    return out
