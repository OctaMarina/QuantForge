"""On Balance Volume Oscillator Strategy (QuantNomad, Pine v4) - Pine rules with QuantForge execution.

The oscillator is the script's own definition (not QuantForge's OBV/flow features):
``obv_osc = sum(volume * sign(change(close)), 20) / sum(volume, 20)``, smoothed by EMA(12) and EMA(26).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._pine import PINE_TRADE_EXTRA_ROLES, PineAccount, PineBroker, pine_spec_account_rows
from ..base import (SignalSet, Strategy, StrategyConfig, check_choice, check_execution_settings, check_int,
                   check_positive)
from ..execution import SKIPPED_LONG_FLAT, SKIPPED_SAME_SIDE_POSITION, CostModel
from ..indicators import PINE_EMA_SEEDS, pine_ema, pine_sum
from ..inputs import BAR_INPUTS
from ..spec import ColumnRequirement, FeatureSpec, IndicatorSpec, StrategySpec, param, parameters_from_config

DIRECTIONS = ("pine", "long_flat")


@dataclass(frozen=True)
class ObvOscillatorConfig(StrategyConfig):
    obv_length: int = param(20, "Pine input `OBV Length` (20).")
    ema1_length: int = param(12, "Pine input `EMA1 Length` (12).")
    ema2_length: int = param(26, "Pine input `EMA2 Length` (26).")
    ema_seed: str = param("sma", "EMA initialisation; Pine v4 reference example: SMA seed.")
    direction: str = param("pine", "'pine' (always-in-market reversals) or 'long_flat' (spot adaptation).")
    volume_column: str = param("volume", "Input column holding base-asset volume.")
    initial_capital: float = param(100_000.0, "Pine v4 reference default initial capital.")
    qty_units: float = param(1.0, "Pine v4 default order size: strategy.fixed, 1 unit.")
    margin_pct: float = param(100.0, "Pine v4 reference default margin_long / margin_short (flags only).")
    fee_bps: float = param(0.0, "Commission per fill in bps (Pine default 0).")
    slippage_ticks: int = param(0, "Slippage per fill in ticks (Pine default 0).")
    tick_size: float = param(0.01, "Price value of one tick.")
    execution: str = param("next_open", "Pine default order processing; only 'next_open' is supported.")

    def __post_init__(self):
        for k in ("obv_length", "ema1_length", "ema2_length"):
            check_int(k, getattr(self, k), 1)
        check_positive("qty_units", self.qty_units)
        check_choice("ema_seed", self.ema_seed, PINE_EMA_SEEDS)
        check_choice("direction", self.direction, DIRECTIONS)
        check_choice("execution", self.execution, ("next_open",))
        check_execution_settings(execution=self.execution, initial_capital=self.initial_capital,
                                 fee_bps=self.fee_bps, slippage_ticks=self.slippage_ticks, tick_size=self.tick_size)

    @property
    def account(self) -> PineAccount:
        return PineAccount(self.initial_capital, "fixed", self.qty_units, self.margin_pct, self.margin_pct)


SPEC = StrategySpec(
    name="obv_oscillator",
    title="On Balance Volume Oscillator (QuantNomad, Pine v4)",
    description="Always in the market after the first signal: long when EMA(12) of the OBV oscillator crosses over "
                "EMA(26), short when it crosses under; opposite signals reverse the position.",
    source="TradingView script VQjItUaK (QuantNomad), Pine v4, sha256 95e3b463...614b6ae; see pine_sources.py",
    aliases=(),
    inputs=BAR_INPUTS + (ColumnRequirement("volume", True, "volume", "base-asset volume (name: `volume_column`)"),),
    timestamp_rules=("next_open orders fill at the first trade of the next bar at/after the decision time",),
    indicators=(
        IndicatorSpec("obv_osc", "sum(volume * sign(change(close)), 20) / sum(volume, 20) (Pine sum ignores na)",
                      "first value at segment offset obv_length", "restarted per segment", ("obv_length",),
                      ("obv_osc",)),
        IndicatorSpec("ema", "Pine ema() of obv_osc, lengths 12 and 26", "SMA seed (v4 reference)",
                      "restarted per segment", ("ema1_length", "ema2_length", "ema_seed"), ("obv_ema1", "obv_ema2")),
    ),
    features=(FeatureSpec("obv_osc", True, "OBV oscillator"), FeatureSpec("obv_ema1", True, "EMA(12) of obv_osc"),
              FeatureSpec("obv_ema2", True, "EMA(26) of obv_osc"),
              FeatureSpec("ema_gap", False, "obv_ema1 - obv_ema2", formula="obv_ema1 - obv_ema2")),
    parameters=parameters_from_config(ObvOscillatorConfig),
    warmup="obv_osc from offset obv_length; EMA(26) (sma seed) from offset obv_length + ema2_length - 1; the first "
           "cross needs one more bar.",
    invalid_data=("a break restarts indicators, censors the open position and discards a pending order",),
    entry_rules=("crossover(ema1, ema2): ema1 > ema2 and ema1[1] <= ema2[1] -> strategy.entry('long', long)",
                 "crossunder(ema1, ema2) -> strategy.entry('short', short)"),
    exit_rules=("no exit orders: the opposite entry reverses the position (QuantForge exit reason OPPOSITE_SIGNAL)",),
    stateful_behavior=("pyramiding 1", "direction='long_flat' (spot adaptation): a crossunder closes the long at the "
                                       "next open and the account stays flat until the next crossover"),
    execution=pine_spec_account_rows(ObvOscillatorConfig().account, "v4", "v4 reference: 100,000, fixed, margin 100")
    + ("market orders fill at the next bar's open",),
    limitations=("plots are not ported",),
)


class ObvOscillator(Strategy):
    name = "obv_oscillator"
    config_class = ObvOscillatorConfig
    spec = SPEC
    trade_extra_roles = dict(PINE_TRADE_EXTRA_ROLES)

    def volume_column(self, config):
        return config.volume_column

    def cost_model(self, config):
        return CostModel(config.fee_bps, config.slippage_ticks, config.tick_size)

    def min_segment_bars(self, config):
        return config.obv_length + max(config.ema1_length, config.ema2_length) + 1

    def compute_features(self, bars, config):
        f = {k: np.full(bars.n, np.nan) for k in ("obv_osc", "obv_ema1", "obv_ema2")}
        for idx in bars.segments():
            if not bars.valid[idx].all():
                continue
            c, v = bars.c[idx], bars.v[idx]
            signed = v * np.sign(np.r_[np.nan, np.diff(c)])
            num, den = pine_sum(signed, config.obv_length), pine_sum(v, config.obv_length)
            with np.errstate(invalid="ignore", divide="ignore"):
                osc = np.where(den > 0, num / den, np.nan)
            f["obv_osc"][idx] = osc
            f["obv_ema1"][idx] = pine_ema(osc, config.ema1_length, config.ema_seed)
            f["obv_ema2"][idx] = pine_ema(osc, config.ema2_length, config.ema_seed)
        return f

    def optional_features(self, bars, feats, config):
        return {"ema_gap": feats["obv_ema1"] - feats["obv_ema2"]}

    def generate_signals(self, bars, feats, config):
        e1, e2 = feats["obv_ema1"], feats["obv_ema2"]
        p1, p2 = bars.lag(e1), bars.lag(e2)
        with np.errstate(invalid="ignore"):
            up = (e1 > e2) & (p1 <= p2)
            down = (e1 < e2) & (p1 >= p2)
        return SignalSet(np.where(up, 1, np.where(down, -1, 0)).astype(np.int8))

    def simulate(self, bars, feats, signals, config):
        br = PineBroker(bars, self.cost_model(config), config.account)
        side_at = signals.entry_side
        long_flat = config.direction == "long_flat"
        for i in range(bars.n):
            if not bars.valid[i] or (i > 0 and not bars.adjacent[i]):
                br.data_break(i)
            if not bars.valid[i]:
                continue
            br.fill_pending(i)
            br.track_margin(i)
            s = int(side_at[i])
            if s == 0:
                continue
            pos = br.position
            if s < 0 and long_flat:
                br.ledger.mark(i, SKIPPED_LONG_FLAT)
                if pos is not None and pos.side > 0:
                    br.submit(i, "close", 1, "SHORT_SIGNAL_FLAT")
                continue
            if pos is not None and pos.side == s:
                br.ledger.mark(i, SKIPPED_SAME_SIDE_POSITION)
                continue
            br.submit(i, "reverse" if pos is not None else "entry", s, "OPPOSITE_SIGNAL")
        return br.finish()
