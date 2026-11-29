"""Liquidity Sweep + VWAP Reversal (ReneHerkert, Pine v6) - Pine rules with QuantForge execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._pine import PINE_TRADE_EXTRA_ROLES, PineAccount, PineBroker, pine_spec_account_rows
from ..base import (SignalSet, Strategy, StrategyConfig, check_choice, check_execution_settings, check_int,
                   check_positive)
from ..execution import SKIPPED_DAILY_LIMIT, SKIPPED_LONG_FLAT, SKIPPED_POSITION_OPEN, CostModel
from ..indicators import PINE_EMA_SEEDS, anchored_vwap, pine_atr, pine_ema, utc_day_change
from ..inputs import BAR_INPUTS
from ..spec import ColumnRequirement, FeatureSpec, IndicatorSpec, StrategySpec, param, parameters_from_config

DAY_US = 86_400_000_000.0
DIRECTIONS = ("pine", "long_flat")


def previous_day_levels(start_us, end_us, high, low):
    """``request.security(tickerid, "D", high[1] / low[1], gaps_off, lookahead_off)`` on one segment.

    With ``lookahead_off`` a daily value is confirmed when the daily bar closes ("a new historical value at the end
    of each HTF period"), and ``gaps_off`` repeats the last confirmed value.  A chart bar ending at ``end`` therefore
    sees the latest daily bar X with close time <= end, i.e. X = floor(end / day) - 1, and ``high[1]`` evaluated on X
    is the high of the daily bar before X.  On intraday bars this is the high of two days back, except on the last
    bar of the day (its close is the daily close), where it is yesterday's high.  Daily bars are aggregated from the
    chart bars by UTC day of the bar open (BINANCE exchange time zone Etc/UTC); an incomplete first day is unknown.
    """
    start_us, end_us = np.asarray(start_us, float), np.asarray(end_us, float)
    day = np.floor(start_us / DAY_US).astype(np.int64)
    days, first = np.unique(day, return_index=True)
    last = np.r_[first[1:], len(day)]
    dh = np.array([high[a:b].max() for a, b in zip(first, last)])
    dl = np.array([low[a:b].min() for a, b in zip(first, last)])
    if len(days) and start_us[0] > days[0] * DAY_US:          # the segment starts inside a day: partial aggregate
        dh[0] = dl[0] = np.nan
    x = np.floor(end_us / DAY_US).astype(np.int64) - 1       # latest confirmed daily bar
    k = np.searchsorted(days, x, side="right") - 1           # its position in the existing daily series
    prev = k - 1                                             # high[1] / low[1] on that series
    ok = prev >= 0
    pdh, pdl = np.full(len(day), np.nan), np.full(len(day), np.nan)
    pdh[ok], pdl[ok] = dh[prev[ok]], dl[prev[ok]]
    return pdh, pdl


@dataclass(frozen=True)
class LiquiditySweepConfig(StrategyConfig):
    htf: str = param("D", "Pine input tfHTF; only the daily timeframe 'D' is supported.")
    ema_length: int = param(200, "Pine input `EMA Trendfilter` (200).")
    atr_length: int = param(14, "Pine input `ATR Länge` (14).")
    sl_atr: float = param(1.5, "Stop distance in ATRs from the average position price.")
    tp_atr: float = param(3.0, "Take-profit distance in ATRs from the average position price.")
    use_session: bool = param(True, "Pine input `Session-Filter nutzen`.")
    session_start_minute: int = param(570, "Session '0930-1600' start, minutes after 00:00 exchange time (UTC).")
    session_end_minute: int = param(960, "Session end (exclusive), minutes after 00:00 exchange time (UTC).")
    one_trade_per_day: bool = param(True, "Pine input `Max. 1 Trade pro Tag`.")
    ema_seed: str = param("first", "EMA initialisation: 'first' (v6 reference example) or 'sma' (v4 example).")
    direction: str = param("pine", "'pine' (long and short) or 'long_flat' (spot adaptation).")
    volume_column: str = param("volume", "Input column holding base-asset volume (VWAP weights).")
    initial_capital: float = param(10_000.0, "Declared in strategy(): initial_capital = 10000.")
    qty_units: float = param(1.0, "Pine v6 default order size (not declared): strategy.fixed, 1 unit.")
    margin_pct: float = param(100.0, "Pine v6 default margin (flags only, not emulated).")
    fee_bps: float = param(1.0, "Declared commission 0.01 % per order = 1 bp per fill.")
    slippage_ticks: int = param(0, "Slippage per fill in ticks (Pine default 0).")
    tick_size: float = param(0.01, "Price value of one tick.")
    execution: str = param("signal_close", "Declared process_orders_on_close = true; only 'signal_close' supported.")

    def __post_init__(self):
        check_choice("htf", self.htf, ("D",))
        check_int("ema_length", self.ema_length, 1)
        check_int("atr_length", self.atr_length, 1)
        for k in ("sl_atr", "tp_atr", "qty_units"):
            check_positive(k, getattr(self, k))
        check_int("session_start_minute", self.session_start_minute, 0)
        check_int("session_end_minute", self.session_end_minute, 1)
        check_choice("ema_seed", self.ema_seed, PINE_EMA_SEEDS)
        check_choice("direction", self.direction, DIRECTIONS)
        check_choice("execution", self.execution, ("signal_close",))
        check_execution_settings(execution=self.execution, initial_capital=self.initial_capital,
                                 fee_bps=self.fee_bps, slippage_ticks=self.slippage_ticks, tick_size=self.tick_size)

    @property
    def account(self) -> PineAccount:
        return PineAccount(self.initial_capital, "fixed", self.qty_units, self.margin_pct, self.margin_pct)


_FEATURES = ("ema_value", "vwap", "atr_value", "prev_day_high", "prev_day_low", "in_session")

SPEC = StrategySpec(
    name="liquidity_sweep_vwap_reversal",
    title="Liquidity Sweep + VWAP Reversal (ReneHerkert, Pine v6)",
    description="In the 09:30-16:00 exchange-time session and at most once per day: long when the bar sweeps below the "
                "requested previous-day low and closes back above it and above the daily VWAP of hlc3, in an uptrend "
                "(close > EMA200); short mirror image. Orders fill at the bar close; the stop / target are "
                "recomputed every bar from the average position price and the current ATR.",
    source="TradingView script raeV41qI (ReneHerkert), Pine v6, sha256 60018997...a27eb; see pine_sources.py",
    aliases=(),
    inputs=BAR_INPUTS + (ColumnRequirement("volume", True, "volume", "base-asset volume (name: `volume_column`)"),),
    timestamp_rules=(
        "previous-day levels follow request.security(..., 'D', high[1], gaps_off, lookahead_off): two days back on "
        "intraday bars, yesterday on the day's last bar (see previous_day_levels)",
        "session membership: bar OPEN time in [09:30, 16:00) exchange time (Etc/UTC); daily bars never qualify",
        "new day (daily limit reset, VWAP anchor) on the first bar whose UTC open day differs from the previous bar",
        "process_orders_on_close: entries fill at the signal bar's close (bar_end_us)",
    ),
    indicators=(
        IndicatorSpec("ema", "Pine ta.ema(close, 200)", "seed per `ema_seed`", "restarted per segment",
                      ("ema_length", "ema_seed"), ("ema_value",)),
        IndicatorSpec("vwap", "Pine ta.vwap(hlc3), daily anchor", "NaN until the first UTC-day start",
                      "restarted per segment", (), ("vwap",)),
        IndicatorSpec("atr", "Pine ta.atr(14)", "NaN for 13 bars", "restarted per segment", ("atr_length",),
                      ("atr_value",)),
        IndicatorSpec("prev_day", "requested daily high[1] / low[1], lookahead_off", "needs two complete days",
                      "per segment", ("htf",), ("prev_day_high", "prev_day_low")),
    ),
    features=tuple(FeatureSpec(f, True, f.replace("_", " ")) for f in _FEATURES),
    parameters=parameters_from_config(LiquiditySweepConfig),
    warmup="EMA(200) (sma seed: 200 bars), ATR(14), the first VWAP anchor and two complete daily bars.",
    invalid_data=("invalid bars never signal; a break restarts indicators and censors an open position "
                  "(QuantForge convention)",),
    entry_rules=(
        "long: canTrade and close > EMA and low < pdLow and close > pdLow and close > VWAP and position flat",
        "short: canTrade and close < EMA and high > pdHigh and close < pdHigh and close < VWAP and position flat",
        "canTrade = in session and (not one_trade_per_day or no entry call yet today); the entry CALL sets tradedToday",
    ),
    exit_rules=(
        "every bar: strategy.exit with stop/limit = avg price -/+ sl_atr/tp_atr * ATR(current bar); on the entry bar "
        "the average price is still na, so the first levels exist from the next bar's close (checked there at the "
        "close) and act intrabar from the bar after",
        "on-close processing: levels placed at the close fill at that close only if the close satisfies them",
    ),
    stateful_behavior=("one position at a time (entries require a flat position)",
                       "direction='long_flat' (spot adaptation): short calls still consume the daily trade but open "
                       "nothing"),
    execution=pine_spec_account_rows(LiquiditySweepConfig().account, "v6", "declared capital 10,000 and commission "
                                     "0.01 %; v6 default order size 1 unit and margin 100") +
    ("1 unit of an asset priced above the available funds would be rejected by TradingView: such entries are "
     "flagged `unaffordable` and their P&L is capital-infeasible",),
    limitations=("EMA warm-up seed ambiguous for v6 (`ema_seed`)", "alerts and plots are not ported",
                 "only the daily HTF is supported"),
)


class LiquiditySweepVwapReversal(Strategy):
    name = "liquidity_sweep_vwap_reversal"
    config_class = LiquiditySweepConfig
    spec = SPEC
    trade_extra_roles = dict(PINE_TRADE_EXTRA_ROLES)

    def volume_column(self, config):
        return config.volume_column

    def cost_model(self, config):
        return CostModel(config.fee_bps, config.slippage_ticks, config.tick_size)

    def min_segment_bars(self, config):
        return max(config.ema_length, config.atr_length, 2)

    def compute_features(self, bars, config):
        n = bars.n
        f = {k: np.full(n, np.nan) for k in _FEATURES}
        minute = np.floor((bars.start_us % DAY_US) / 60_000_000.0)
        f["in_session"] = ((minute >= config.session_start_minute) & (minute < config.session_end_minute)).astype(float)
        anchor = utc_day_change(bars.start_us)
        for idx in bars.segments():
            if not bars.valid[idx].all():
                continue
            h, l, c, v = bars.h[idx], bars.l[idx], bars.c[idx], bars.v[idx]
            a = anchor[idx].copy()
            a[0] = False
            f["ema_value"][idx] = pine_ema(c, config.ema_length, config.ema_seed)
            f["vwap"][idx] = anchored_vwap((h + l + c) / 3.0, v, a)
            f["atr_value"][idx] = pine_atr(h, l, c, config.atr_length)
            f["prev_day_high"][idx], f["prev_day_low"][idx] = previous_day_levels(
                bars.start_us[idx], bars.end_us[idx], h, l)
        return f

    def generate_signals(self, bars, feats, config):
        c, h, l = bars.c, bars.h, bars.l
        pdh, pdl, vw, ema = feats["prev_day_high"], feats["prev_day_low"], feats["vwap"], feats["ema_value"]
        session = feats["in_session"] > 0 if config.use_session else np.ones(bars.n, bool)
        with np.errstate(invalid="ignore"):
            longs = session & (c > ema) & (l < pdl) & (c > pdl) & (c > vw)
            shorts = session & (c < ema) & (h > pdh) & (c < pdh) & (c < vw)
        side = np.where(longs, 1, np.where(shorts, -1, 0)).astype(np.int8)
        return SignalSet(side, {"new_day": utc_day_change(bars.start_us)})

    def simulate(self, bars, feats, signals, config):
        br = PineBroker(bars, self.cost_model(config), config.account)
        side_at, new_day, atr = signals.entry_side, signals.extras["new_day"], feats["atr_value"]
        long_flat = config.direction == "long_flat"
        traded = False
        for i in range(bars.n):
            if not bars.valid[i] or (i > 0 and not bars.adjacent[i]):
                br.data_break(i)
            if not bars.valid[i]:
                continue
            # 1) intrabar: exit orders placed at the previous close
            br.track_margin(i)
            br.check_bracket(i)
            # 2) script at the close
            if new_day[i]:
                traded = False
            s = int(side_at[i])
            enter = 0
            if s != 0:
                if br.position is not None:
                    br.ledger.mark(i, SKIPPED_POSITION_OPEN)
                elif config.one_trade_per_day and traded:
                    br.ledger.mark(i, SKIPPED_DAILY_LIMIT)
                else:
                    traded = True                            # the entry CALL sets tradedToday
                    if s < 0 and long_flat:
                        br.ledger.mark(i, SKIPPED_LONG_FLAT)
                    else:
                        enter = s
            p = br.position
            if p is not None:                                # avg price exists only for a position opened before
                a = atr[i]
                if np.isfinite(a):
                    br.set_bracket(p.entry_price - p.side * config.sl_atr * a,
                                   p.entry_price + p.side * config.tp_atr * a)
                else:
                    br.set_bracket(np.nan, np.nan)
                # 3) on-close attempt for the exit orders
                br.check_bracket_at_close(i)
            if enter:
                # 3) on-close attempt for the market entry; its exit has na levels until the next close
                br.open(i, i, bars.end_us[i], bars.c[i], enter, None)
        return br.finish()
