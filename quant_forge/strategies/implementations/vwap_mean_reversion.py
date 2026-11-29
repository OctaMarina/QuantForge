"""VWAP Mean Reversion (2 Candle Rejection) (Spencer1976, Pine v6) - Pine rules with QuantForge execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._pine import PINE_TRADE_EXTRA_ROLES, PineAccount, PineBroker, pine_spec_account_rows
from ..base import (SignalSet, Strategy, StrategyConfig, check_choice, check_execution_settings, check_int,
                   check_positive)
from ..execution import SKIPPED_LONG_FLAT, SKIPPED_SAME_SIDE_POSITION, CostModel
from ..indicators import PINE_EMA_SEEDS, anchored_vwap, pine_atr, pine_ema, utc_day_change
from ..inputs import BAR_INPUTS
from ..spec import ColumnRequirement, FeatureSpec, IndicatorSpec, StrategySpec, param, parameters_from_config

DIRECTIONS = ("pine", "long_flat")


@dataclass(frozen=True)
class VwapMeanReversionConfig(StrategyConfig):
    atr_length: int = param(14, "Pine ta.atr(14).")
    ema_length: int = param(20, "Pine ta.ema(close, 20) of the flat-slope filter.")
    ema_slope_lag: int = param(10, "Slope = |ema - ema[10]|.")
    flat_atr_mult: float = param(0.4, "Flat filter: slope < atr * 0.4.")
    band_atr_mult: float = param(2.5, "Rejection bands: vwap -/+ atr * 2.5.")
    stop_atr_mult: float = param(4.0, "Stops: vwap -/+ atr * 4.")
    min_reward_risk: float = param(1.5, "Entry needs reward >= risk * 1.5 (target = vwap).")
    session_tz: str = param("America/New_York", "Time zone of the hour filter (Pine hour(time, 'America/New_York')).")
    session_from_hour: int = param(18, "Session: hour >= 18 ...")
    session_to_hour: int = param(2, "... or hour <= 2 (hour of the bar OPEN time).")
    ema_seed: str = param("first", "EMA initialisation: 'first' (v6 reference example) or 'sma' (v4 example).")
    direction: str = param("pine", "'pine' (long and short, reversals) or 'long_flat' (spot adaptation).")
    volume_column: str = param("volume", "Input column holding base-asset volume (VWAP weights).")
    initial_capital: float = param(1_000_000.0, "Pine v6 language default (the script sets none).")
    qty_units: float = param(1.0, "Pine v6 default order size: strategy.fixed, 1 unit.")
    margin_pct: float = param(100.0, "Pine v6 default margin_long / margin_short (flags only, not emulated).")
    fee_bps: float = param(0.0, "Commission per fill in bps (Pine default 0).")
    slippage_ticks: int = param(0, "Slippage per fill in ticks (Pine default 0).")
    tick_size: float = param(0.01, "Price value of one tick.")
    execution: str = param("next_open", "Pine default order processing; only 'next_open' is supported.")

    def __post_init__(self):
        for k in ("atr_length", "ema_length", "ema_slope_lag"):
            check_int(k, getattr(self, k), 1)
        for k in ("flat_atr_mult", "band_atr_mult", "stop_atr_mult", "min_reward_risk", "qty_units"):
            check_positive(k, getattr(self, k))
        check_int("session_from_hour", self.session_from_hour, 0)
        check_int("session_to_hour", self.session_to_hour, 0)
        check_choice("ema_seed", self.ema_seed, PINE_EMA_SEEDS)
        check_choice("direction", self.direction, DIRECTIONS)
        check_choice("execution", self.execution, ("next_open",))
        if self.margin_pct < 0:
            raise ValueError("margin_pct must be >= 0")
        check_execution_settings(execution=self.execution, initial_capital=self.initial_capital,
                                 fee_bps=self.fee_bps, slippage_ticks=self.slippage_ticks, tick_size=self.tick_size)

    @property
    def account(self) -> PineAccount:
        return PineAccount(self.initial_capital, "fixed", self.qty_units, self.margin_pct, self.margin_pct)


_FEATURES = ("vwap", "atr_value", "ema_value", "ema_slope", "lower_band", "upper_band", "lower_stop", "upper_stop",
             "hour_ny", "reward_risk_long", "reward_risk_short")

SPEC = StrategySpec(
    name="vwap_mean_reversion_2candle",
    title="VWAP Mean Reversion, 2 Candle Rejection (Spencer1976, Pine v6)",
    description="Fade a rejection of the ATR band around the daily VWAP of close (current or previous bar pierced the "
                "band, close back inside), in the New York evening/night session, when EMA(20) is flat and the "
                "reward to VWAP is at least 1.5x the risk to a 4-ATR stop; bracket exit at VWAP / stop.",
    source="TradingView script 3Q98707C (Spencer1976), Pine v6, sha256 5efa5373...6c1a10; see pine_sources.py",
    aliases=(),
    inputs=BAR_INPUTS + (ColumnRequirement("volume", True, "volume", "base-asset volume (name: `volume_column`)"),),
    timestamp_rules=(
        "VWAP resets on the first bar of each UTC day (ta.vwap default anchor timeframe.change('1D'); BINANCE "
        "exchange time zone Etc/UTC) and is NaN before the first reset",
        "the session filter uses the hour of the bar OPEN time in America/New_York (DST-aware)",
        "next_open orders fill at the first trade of the next bar at/after the decision time",
    ),
    indicators=(
        IndicatorSpec("vwap", "Pine ta.vwap(close), daily anchor", "NaN until the first UTC-day start",
                      "restarted per segment", (), ("vwap",)),
        IndicatorSpec("atr", "Pine ta.atr(14): RMA (SMA seed) of true range", "NaN for 13 bars",
                      "restarted per segment", ("atr_length",), ("atr_value",)),
        IndicatorSpec("ema", "Pine ta.ema(close, 20)", "seed per `ema_seed` (v6 ambiguity, see limitations)",
                      "restarted per segment", ("ema_length", "ema_seed"), ("ema_value", "ema_slope")),
    ),
    features=tuple(FeatureSpec(f, True, f.replace("_", " ")) for f in _FEATURES),
    parameters=parameters_from_config(VwapMeanReversionConfig),
    warmup="ATR needs atr_length bars, the EMA slope ema_length + ema_slope_lag bars (sma seed) and VWAP the first "
           "UTC-day start in the segment.",
    invalid_data=("invalid bars never signal; a break restarts indicators, censors an open position and discards a "
                  "pending order (QuantForge convention)",),
    entry_rules=(
        "long: (low[1] < lowerBand[1] or low < lowerBand) and close > lowerBand and (vwap - close) >= 1.5 * "
        "(close - lowerStop) and session and flat EMA -> strategy.entry('Long') + strategy.exit(stop=lowerStop, "
        "limit=vwap)",
        "short: mirror image with the upper band / upper stop",
    ),
    exit_rules=("bracket: stop and limit fixed at the signal bar, active from the fill (fill bar included)",
                "a new same-side signal while in position re-issues strategy.exit with the same id: levels updated",
                "an opposite signal reverses the position at the next open"),
    stateful_behavior=("pyramiding 1: a same-side signal creates no entry order (only the bracket update)",
                       "direction='long_flat' (spot adaptation): a short signal closes an open long at the next open "
                       "and never opens a short"),
    execution=pine_spec_account_rows(VwapMeanReversionConfig().account, "v6", "language defaults of the v6 "
                                     "'Declaration statements' manual: strategy.fixed 1, 1,000,000, margin 100") +
    ("intrabar path and gap rules of the TradingView broker emulator (see quant_forge.strategies._pine)",),
    limitations=(
        "EMA warm-up: the v6 reference example seeds ta.ema with the first value, its remark and the v4 example imply "
        "an SMA seed; both are available (`ema_seed`) and compared in research",
        "drawings (plots) are not ported",
    ),
)


class VwapMeanReversion2Candle(Strategy):
    name = "vwap_mean_reversion_2candle"
    config_class = VwapMeanReversionConfig
    spec = SPEC
    trade_extra_roles = dict(PINE_TRADE_EXTRA_ROLES)

    def volume_column(self, config):
        return config.volume_column

    def cost_model(self, config):
        return CostModel(config.fee_bps, config.slippage_ticks, config.tick_size)

    def min_segment_bars(self, config):
        return max(config.atr_length, config.ema_length + config.ema_slope_lag, 2)

    def compute_features(self, bars, config):
        n = bars.n
        f = {k: np.full(n, np.nan) for k in _FEATURES}
        hours = pd.to_datetime(bars.start_us.astype(np.int64), unit="us", utc=True).tz_convert(config.session_tz).hour
        f["hour_ny"] = np.asarray(hours, dtype=float)
        anchor = utc_day_change(bars.start_us)
        for idx in bars.segments():
            if not bars.valid[idx].all():
                continue
            h, l, c, v = bars.h[idx], bars.l[idx], bars.c[idx], bars.v[idx]
            a = anchor[idx].copy()
            a[0] = False                                  # a segment restart is not a day change
            vwap = anchored_vwap(c, v, a)
            atr = pine_atr(h, l, c, config.atr_length)
            ema = pine_ema(c, config.ema_length, config.ema_seed)
            lagged = np.full(len(ema), np.nan)
            if len(ema) > config.ema_slope_lag:
                lagged[config.ema_slope_lag:] = ema[:-config.ema_slope_lag]
            slope = np.abs(ema - lagged)
            f["vwap"][idx], f["atr_value"][idx], f["ema_value"][idx], f["ema_slope"][idx] = vwap, atr, ema, slope
        f["lower_band"] = f["vwap"] - f["atr_value"] * config.band_atr_mult
        f["upper_band"] = f["vwap"] + f["atr_value"] * config.band_atr_mult
        f["lower_stop"] = f["vwap"] - f["atr_value"] * config.stop_atr_mult
        f["upper_stop"] = f["vwap"] + f["atr_value"] * config.stop_atr_mult
        c = bars.c
        with np.errstate(invalid="ignore", divide="ignore"):
            f["reward_risk_long"] = (f["vwap"] - c) / (c - f["lower_stop"])
            f["reward_risk_short"] = (c - f["vwap"]) / (f["upper_stop"] - c)
        return f

    def generate_signals(self, bars, feats, config):
        c, l, h = bars.c, bars.l, bars.h
        lo, up = feats["lower_band"], feats["upper_band"]
        with np.errstate(invalid="ignore"):
            long_reject = (bars.lag(l) < bars.lag(lo)) | (l < lo)
            short_reject = (bars.lag(h) > bars.lag(up)) | (h > up)
            long_sig = long_reject & (c > lo)
            short_sig = short_reject & (c < up)
            valid_long_rr = (feats["vwap"] - c) >= (c - feats["lower_stop"]) * config.min_reward_risk
            valid_short_rr = (c - feats["vwap"]) >= (feats["upper_stop"] - c) * config.min_reward_risk
            hr = feats["hour_ny"]
            session = (hr >= config.session_from_hour) | (hr <= config.session_to_hour)
            flat = feats["ema_slope"] < feats["atr_value"] * config.flat_atr_mult
            longs = long_sig & valid_long_rr & session & flat
            shorts = short_sig & valid_short_rr & session & flat
        side = np.where(longs, 1, np.where(shorts, -1, 0)).astype(np.int8)
        return SignalSet(side)

    def simulate(self, bars, feats, signals, config):
        br = PineBroker(bars, self.cost_model(config), config.account)
        side_at = signals.entry_side
        stop_l, stop_s, target = feats["lower_stop"], feats["upper_stop"], feats["vwap"]
        long_flat = config.direction == "long_flat"
        for i in range(bars.n):
            if not bars.valid[i] or (i > 0 and not bars.adjacent[i]):
                br.data_break(i)
            if not bars.valid[i]:
                continue
            br.fill_pending(i)
            br.track_margin(i)
            br.check_bracket(i)
            s = int(side_at[i])
            if s == 0:
                continue
            pos = br.position
            if s < 0 and long_flat:
                br.ledger.mark(i, SKIPPED_LONG_FLAT)
                if pos is not None and pos.side > 0:
                    br.submit(i, "close", 1, "SHORT_SIGNAL_FLAT")
                continue
            bracket = (stop_l[i], target[i]) if s > 0 else (stop_s[i], target[i])
            if pos is not None and pos.side == s:
                br.ledger.mark(i, SKIPPED_SAME_SIDE_POSITION)
                br.set_bracket(*bracket)                     # strategy.exit with the same id modifies the levels
                continue
            br.submit(i, "reverse" if pos is not None else "entry", s, "OPPOSITE_SIGNAL", bracket=bracket)
        return br.finish()
