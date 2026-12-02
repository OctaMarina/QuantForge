"""Strategy state machine and stop / target handling.

* the bar-by-bar runner (anchored re-simulation) against the strategies' own batch runs, for every supported
  strategy, with data gaps, with SuperTrend's cooldown, brackets and reversals;
* replay conventions for a stop / target found in a closed bar when signals and execution are different instruments;
* the live trigger monitor: only observations after activation count, an exit is never back-dated, the trigger price
  is the signal instrument's and the fill price the execution instrument's.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

import quant_forge.strategies as qs
from quant_forge import paper_trading as pt
from quant_forge.paper_trading import validation as V

from .helpers import H4, binance_random, book, make_engine, okx_frame

ST_FAST = (("fee_bps", 0.0), ("slippage_ticks", 0), ("min_signal_score", 0), ("use_trend_filter", False),
           ("skip_ranging", False), ("use_volume_filter", False), ("sl_atr_mult", 1.5), ("tp_rr", 1.0))
RAW = (("fee_bps", 0.0), ("slippage_ticks", 0))
STRATS = {
    "RSI": ("rsi_cross_above", RAW + (("rsi_level", 55.0),)),
    "DONCHIAN": ("donchian_breakout_continuation", RAW),
    "TIS": ("tis_btc_momentum_confluence", RAW + (("ma_length", 20),)),
    "ST_LF": ("supertrend_regime_confluence", ST_FAST + (("spot_long_flat", True),)),       # tight brackets
    "ST_DIR": ("supertrend_regime_confluence", ST_FAST),
    "ST_LF_WIDE": ("supertrend_regime_confluence", ST_FAST[:6] + (("spot_long_flat", True),)),  # exits by signals
    "ST_REV": ("supertrend_regime_confluence", ST_FAST[:6]),                                 # long <-> short reversals
}


def eur_from(frame: pd.DataFrame, scale: float = 0.9, seed: int = 7) -> pd.DataFrame:
    """An OKX X-EUR 4H frame on the same grid: the same path in another currency with its own small noise."""
    rng = np.random.default_rng(seed)
    n = len(frame)
    k = scale * (1 + rng.normal(0, 0.0015, n))
    o, c = frame["open"].to_numpy() * k * (1 + rng.normal(0, 0.0005, n)), frame["close"].to_numpy() * k
    h = np.maximum(np.maximum(o, c), frame["high"].to_numpy() * k)
    lo = np.minimum(np.minimum(o, c), frame["low"].to_numpy() * k)
    return okx_frame(o, c, frame["volume"].to_numpy(), start=frame["bar_start"].iloc[0], highs=h, lows=lo)


def config(sleeves, assets, *, exec_venue="binance", mode="research_reproduction", inception=None, data_end=None,
           allow_short=True, intrabar="level_scaled", capital=100_000.0):
    paper = mode == "paper_spot"
    sl = tuple(pt.SleeveConfig(k, STRATS[k][0], "", "4H" if exec_venue == "okx" else "4h", "USDT",
                               "EUR" if exec_venue == "okx" else "USDT", STRATS[k][1], signal_venue="binance",
                               signal_bar="4h", exec_venue=exec_venue, contract="signal_bars", feature_set="none")
               for k in sleeves)
    quote = "EUR" if exec_venue == "okx" else "USDT"
    inst = {(f"{a}-EUR" if exec_venue == "okx" else f"{a}USDT"): {"lot": 1e-6, "min_size": 1e-4} for a in assets}
    return pt.EngineConfig(
        name="triggers", mode=mode, family="T", assets=tuple(assets), sleeves=sl, inception=inception, data_end=data_end,
        portfolios=(pt.PortfolioConfig("P", "U", capital, budget_units=float(4 * len(sleeves) * len(assets)),
                                       cash="available" if paper else "unconstrained",
                                       allow_short=allow_short and not paper, currency=quote),),
        cost=pt.CostConfig(fee_bps=0.0, book_cost="in_price" if paper else "none",
                           fee_mode="received_currency" if paper else "quote_on_notional"),
        execution=pt.ExecutionConfig(fill_source="book" if paper else "candle_open",
                                     allocation="after_exits" if paper else "at_decision",
                                     intrabar_exit_fill=intrabar, enforce_instrument_rules=paper,
                                     instruments=inst if paper else {}),
        data=pt.DataConfig(warmup_days=0.0),
        valuation=pt.ValuationConfig(exec_venue, quote, "4H" if exec_venue == "okx" else "4h", "at_barrier"))


@pytest.fixture(scope="module")
def panel():
    """Three synthetic Binance assets; one with two missing bars (a data break)."""
    out = {a: binance_random(1500, 10 + i, vol=0.02) for i, a in enumerate(("AAA", "BBB", "CCC"))}
    b = out["BBB"]
    out["BBB"] = b[~b["bar_start"].isin([b["bar_start"].iloc[700], b["bar_start"].iloc[701]])]
    return out


def hist(panel, exec_venue="binance"):
    h = {("binance", f"{a}USDT", "4h"): f for a, f in panel.items()}
    if exec_venue == "okx":
        h.update({("okx", f"{a}-EUR", "4H"): eur_from(f, seed=3 + i) for i, (a, f) in enumerate(panel.items())})
    return h


# ------------------------------------------------------------------------------------------------ runner parity
@pytest.mark.parametrize("key", list(STRATS))
def test_bar_by_bar_runner_equals_the_batch_strategy(panel, key):
    """Every virtual trade the engine builds one bar at a time (from anchors, never from the full history) is the
    trade of ``run_strategy`` on the whole series: same decision, fills, prices, exit reason and status."""
    cfg = config([key], tuple(panel), inception=panel["AAA"].index[300])
    history = hist(panel)
    eng = make_engine(cfg, history)
    pt.run_events(eng, pt.historical_events(history, cfg, start=cfg.inception))
    par = V.strategy_parity(eng, history)
    assert par["trades compared"].iloc[0] >= 20
    assert par[["mismatching trades", "missing in engine", "extra in engine"]].to_numpy().sum() == 0, par.to_string()
    led = eng.ledger.frame()
    why = set(led["exit_reason"].dropna())
    if key in ("ST_LF", "ST_DIR"):
        assert {"STOP_LOSS", "TAKE_PROFIT"} <= why
    if key in ("ST_DIR", "ST_REV"):
        assert {-1, 1} <= set(led["side"])
    if key == "ST_REV":
        assert "OPPOSITE_SIGNAL" in why
    if key in ("ST_LF", "ST_LF_WIDE"):
        assert set(led["side"]) == {1}
    if key == "ST_LF_WIDE":
        assert "SHORT_SIGNAL_FLAT" in why and "OPPOSITE_SIGNAL" not in why


def test_data_break_censors_the_strategy_position_and_the_portfolio_sells_at_the_next_open(panel):
    """A hole in the bars while a position is open: the strategy's trade is censored (no label, as in the batch run)
    and a portfolio that holds it is taken out at the first open after the break."""
    f = panel["AAA"]
    tr = qs.run_strategy(f, STRATS["TIS"][0], **dict(STRATS["TIS"][1])).trades
    tr = tr[(tr["exit_bar_index"] - tr["entry_bar_index"] > 6) & (tr["entry_bar_index"] > 320)]
    i = int(tr["entry_bar_index"].iloc[0]) + 3
    cut = f.drop(f.index[[i]])
    history = {("binance", "AAAUSDT", "4h"): cut}
    cfg = config(["TIS"], ("AAA",), inception=f.index[300])
    eng = make_engine(cfg, history)
    pt.run_events(eng, pt.historical_events(history, cfg, start=cfg.inception))
    par = V.strategy_parity(eng, history)
    assert par[["mismatching trades", "missing in engine", "extra in engine"]].to_numpy().sum() == 0, par.to_string()
    led = eng.ledger.frame()
    cen = led[led["status"] == "censored"]
    assert len(cen) == 1 and pd.isna(cen["trade_return"].iloc[0]) and pd.isna(cen["y"].iloc[0])
    after = cut.index[i]                                         # end of the first bar after the hole
    assert cen["exit_time"].iloc[0] == after
    x = [r for r in eng.journal.records if r["type"] == "fill" and r["action"] == "exit"
         and r["event_id"] == cen["event_id"].iloc[0]]
    assert len(x) == 1 and pd.Timestamp(x[0]["time"]) == after and x[0]["price"] == cut["open"].iloc[i + 1]
    assert eng.ledger.eligible_labels(cut.index[-1])["event_id"].isin(cen["event_id"]).sum() == 0


def test_long_flat_supertrend_is_not_the_directional_one_without_its_shorts(panel):
    """Deleting the short rows of the long/short ledger does not give the long/flat strategy: without the shorts
    the cooldown and the exits of the longs change, so the path is regenerated, never filtered."""
    differ = 0
    for a, f in panel.items():
        d = qs.run_strategy(f, STRATS["ST_REV"][0], **dict(STRATS["ST_REV"][1])).trades
        lf = qs.run_strategy(f, STRATS["ST_LF_WIDE"][0], **dict(STRATS["ST_LF_WIDE"][1])).trades
        longs = d[d["side"] == 1]
        only_lf = set(lf["decision_time"]) - set(longs["decision_time"])
        # a long the directional strategy never took: its short entry started a cooldown the long/flat one never had
        shorts = d.loc[d["side"] == -1, "decision_time"]
        for t in only_lf:
            assert ((t - shorts) > pd.Timedelta(0)).any() and ((t - shorts)[(t - shorts) > pd.Timedelta(0)].min()
                                                               <= 5 * H4)
        differ += len(only_lf) + len(set(longs["decision_time"]) - set(lf["decision_time"]))
        assert "SHORT_SIGNAL_FLAT" in set(lf["exit_reason"]) and "OPPOSITE_SIGNAL" not in set(lf["exit_reason"])
    assert differ > 0


def test_reversal_is_one_exit_and_one_entry_at_the_same_barrier(panel):
    cfg = config(["ST_REV"], ("AAA",), inception=panel["AAA"].index[300])
    history = {k: v for k, v in hist(panel).items() if k[1] == "AAAUSDT"}
    eng = make_engine(cfg, history)
    pt.run_events(eng, pt.historical_events(history, cfg, start=cfg.inception))
    recs = eng.journal.records
    rev = [r for r in recs if r["type"] == "decision_exit" and r["reason"] == "OPPOSITE_SIGNAL"]
    assert len(rev) >= 3
    both = 0
    for r0 in rev:
        same = [r for r in recs if r["clock"] == r0["clock"] and r["type"] == "decision_entry"]
        assert len(same) == 1 and same[0]["event_id"] != r0["event_id"] and same[0]["side"] in (-1, 1)
        f = [r for r in recs if r["type"] == "fill" and pd.Timestamp(r["time"]) == pd.Timestamp(r0["clock"])]
        if len(f) == 2:                     # the portfolio held the position that is reversed
            both += 1
            assert [x["action"] for x in f] == ["exit", "entry"] and f[0]["price"] == f[1]["price"]   # the same open
            assert f[0]["event_id"] == r0["event_id"] and f[1]["event_id"] == same[0]["event_id"]
    assert both >= 3
    p = eng.portfolios["P"]
    assert p.check() == [] and {-1, 1} >= {x.side for x in p.positions.values()}


# ------------------------------------------------------------------------------------------------ replay conventions
def _bracket_exits(eng):
    out = []
    for r in eng.journal.records:
        if r["type"] == "decision_exit" and r.get("trigger"):
            out.append(r)
    return out


@pytest.mark.parametrize("rule", ["level_scaled", "next_open"])
def test_replay_convention_for_a_stop_found_in_a_closed_bar(panel, rule):
    """Signals on Binance X-USDT, orders on OKX X-EUR.  ``level_scaled``: the exit fills at the trigger level
    translated with the previous bar's EUR / USDT close ratio, at the bar-end proxy time; ``next_open``: at the first
    EUR open after the bar.  Either way the trigger is a signal-price event and the fill an execution-price one."""
    one = {"AAA": panel["AAA"]}
    cfg = config(["ST_LF"], ("AAA",), exec_venue="okx", inception=one["AAA"].index[300], intrabar=rule,
                 allow_short=False)
    history = hist(one, "okx")
    eng = make_engine(cfg, history)
    pt.run_events(eng, pt.historical_events(history, cfg, start=cfg.inception))
    usdt, eur = history[("binance", "AAAUSDT", "4h")], history[("okx", "AAA-EUR", "4H")]
    fills = {r["order_id"]: r for r in eng.journal.records if r["type"] == "fill"}
    orders = [r for r in eng.journal.records if r["type"] == "order" and r["action"] == "exit" and r.get("trigger")]
    intrabar = [o for o in orders if o["trigger"]["kind"] == "intrabar"]
    assert len(intrabar) >= 5
    for o in intrabar:
        f = fills[o["order_id"]]
        t_end = pd.Timestamp(o["trigger"]["time"])                      # bar-end proxy
        level = o["trigger"]["price"]                                   # the stop / target in USDT
        prev = t_end - H4
        if rule == "level_scaled":
            ratio = eur.loc[prev, "close"] / usdt.loc[prev, "close"]
            assert f["source"] == "replay_level" and pd.Timestamp(f["time"]) == t_end
            assert f["price"] == pytest.approx(level * ratio, rel=1e-12)
            assert 0.8 < f["price"] / level < 1.0                       # an EUR price, not the USDT level
        else:
            assert f["source"] == "candle_open:4H" and pd.Timestamp(f["time"]) == t_end
            assert f["price"] == eur.loc[t_end + H4, "open"]
    # the strategy's own (USDT) record of the same exits is unchanged by the execution convention
    assert V.strategy_parity(eng, history)["mismatching trades"].sum() == 0


def _force_gap_stop(frame: pd.DataFrame, params: dict):
    """Rewrite the bar after a long entry so that it opens below the stop: returns (frame, entry row, bar index)."""
    tr = qs.run_strategy(frame, "supertrend_regime_confluence", **params).trades
    tr = tr[(tr["side"] == 1) & (tr["exit_bar_index"] > tr["entry_bar_index"] + 2) & (tr["entry_bar_index"] > 320)]
    t = tr.iloc[0]
    i = int(t["entry_bar_index"]) + 1
    f = frame.copy()
    stop = float(t["sl_price"])
    op = stop * 0.98
    f.iloc[i, f.columns.get_loc("open")] = op
    f.iloc[i, f.columns.get_loc("low")] = min(op, f["low"].iloc[i])
    f.iloc[i, f.columns.get_loc("high")] = max(op, f["close"].iloc[i])
    return f, t, i, stop, op


def test_gap_through_the_stop_at_an_open_exits_at_that_open(panel):
    params = dict(STRATS["ST_LF"][1])
    f, t, i, stop, op = _force_gap_stop(panel["AAA"], params)
    cfg = config(["ST_LF"], ("AAA",), exec_venue="okx", inception=f.index[300], allow_short=False)
    history = {("binance", "AAAUSDT", "4h"): f, ("okx", "AAA-EUR", "4H"): eur_from(f, seed=3)}
    eng = make_engine(cfg, history)
    pt.run_events(eng, pt.historical_events(history, cfg, start=cfg.inception))
    t_open = f["bar_start"].iloc[i]
    trig = [r for r in eng.journal.records if r["type"] == "trigger" and pd.Timestamp(r["time"]) == t_open]
    assert len(trig) == 1 and trig[0]["reason"] == "STOP_LOSS" and trig[0]["trigger_kind"] == "gap_open"
    assert trig[0]["observed_price"] == op and trig[0]["level"] == pytest.approx(stop)
    fx = [r for r in eng.journal.records if r["type"] == "fill" and r["action"] == "exit"
          and r["event_id"] == trig[0]["event_id"]]
    eur = history[("okx", "AAA-EUR", "4H")]
    assert len(fx) == 1 and pd.Timestamp(fx[0]["time"]) == t_open and fx[0]["price"] == eur.loc[t_open + H4, "open"]
    # one exit only: the closed bar that later confirms the stop does not create a second one
    assert sum(r["type"] == "decision_exit" and r["event_id"] == trig[0]["event_id"] for r in eng.journal.records) == 1
    assert V.strategy_parity(eng, history)["mismatching trades"].sum() == 0


# ------------------------------------------------------------------------------------------------ live triggers
def _live_engine(panel, upto_bar):
    """A paper_spot engine (book fills, live semantics: no data end) fed with synthetic books until ``upto_bar``."""
    f = panel["AAA"]
    cfg = config(["ST_LF"], ("AAA",), exec_venue="okx", mode="paper_spot", inception=f.index[300], allow_short=False)
    history = {("binance", "AAAUSDT", "4h"): f, ("okx", "AAA-EUR", "4H"): eur_from(f, seed=3)}
    eng = make_engine(cfg, history)
    end = f.index[upto_bar]
    pt.run_events(eng, pt.historical_events(history, cfg, start=cfg.inception, end=end, quotes="synthetic_book",
                                            ticks=False))
    return eng, history, cfg


def _open_long(panel):
    params = dict(STRATS["ST_LF"][1])
    tr = qs.run_strategy(panel["AAA"], "supertrend_regime_confluence", **params).trades
    tr = tr[(tr["exit_reason"] == "STOP_LOSS") & tr["exit_time_is_bar_end_proxy"] & (tr["entry_bar_index"] > 330)
            & (tr["exit_bar_index"] > tr["entry_bar_index"] + 1)]
    return tr.iloc[0]


def test_live_trigger_uses_only_observations_after_activation(panel):
    t = _open_long(panel)
    eng, history, cfg = _live_engine(panel, int(t["entry_bar_index"]))          # the entry bar has just closed
    r = eng.runners[("ST_LF", "AAA")]
    b = r.bracket
    assert b is not None and b["stop"] == pytest.approx(float(t["sl_price"])) and not b["pending"]
    p = eng.portfolios["P"]
    assert len(p.positions) == 1 and b["event_id"] in p.positions
    now = eng.clock + pd.Timedelta(minutes=30)
    below, above = b["stop"] * 0.995, b["stop"] * 1.01
    # an observation from before the position existed does not count, whatever its price
    assert eng.on_tick(pt.Tick("AAAUSDT", b["active_from"] - pd.Timedelta(seconds=1), below, venue="binance")) == []
    # a price above the stop does nothing
    assert eng.on_tick(pt.Tick("AAAUSDT", now, above, venue="binance")) == []
    assert not [o for o in eng.pending_orders() if o.action == "exit"]
    # the first observed price at or below the stop triggers the exit - now, not at the bar's close
    (o,) = eng.on_tick(pt.Tick("AAAUSDT", now, below, received=now + pd.Timedelta(seconds=1), venue="binance"))
    assert o.action == "exit" and o.reason == "STOP_LOSS" and o.source == "book"
    assert o.available_at == now + pd.Timedelta(seconds=1) and o.trigger["level"] == pytest.approx(b["stop"])
    # the fill is an EUR book observed after the trigger: sell at the bid, never at the USDT level, never back-dated
    eng.on_quote(book("AAA-EUR", now - pd.Timedelta(seconds=30), 1.0, 2.0))                   # earlier book: unusable
    assert o.status == "pending"
    eur_bid = below * 0.9
    eng.on_quote(book("AAA-EUR", now + pd.Timedelta(seconds=2), eur_bid, eur_bid * 1.002))
    assert o.status == "filled" and o.fill["price"] == pytest.approx(eur_bid)
    assert pd.Timestamp(o.fill["time"]) > now and o.fill["price"] != pytest.approx(b["stop"])
    # further ticks and the closed bar that confirms the stop create no second exit
    assert eng.on_tick(pt.Tick("AAAUSDT", now + pd.Timedelta(minutes=1), below * 0.99, venue="binance")) == []
    f = history[("binance", "AAAUSDT", "4h")]
    nxt = pt.bars_from_frame(f.iloc[[int(t["entry_bar_index"]) + 1]], "AAAUSDT", "4h", "binance")[0]
    low_bar = dataclasses.replace(nxt, low=min(nxt.low, below * 0.99), close=min(nxt.close, b["stop"] * 0.999),
                                  open=nxt.open)
    eng.process(("bar", low_bar))
    eng.process(("barrier", low_bar.end))
    n_exit = sum(r["type"] == "decision_exit" and r["event_id"] == b["event_id"] for r in eng.journal.records)
    assert n_exit == 1 and not p.positions and p.check() == []


def test_without_an_observed_trigger_the_exit_waits_for_the_closed_bar_and_is_not_backdated(panel):
    """No tick is ever used from an unfinished bar: if the monitor saw nothing, the stop becomes known when the bar
    that crossed it has closed, and the paper order is filled by a book observed after that barrier."""
    t = _open_long(panel)
    eng, history, cfg = _live_engine(panel, int(t["exit_bar_index"]) - 1)        # just before the bar that stops out
    p = eng.portfolios["P"]
    eid = eng.runners[("ST_LF", "AAA")].bracket["event_id"]
    assert eid in p.positions
    f, e = history[("binance", "AAAUSDT", "4h")], history[("okx", "AAA-EUR", "4H")]
    i = int(t["exit_bar_index"])
    for frame, inst, bar_code, venue in ((f, "AAAUSDT", "4h", "binance"), (e, "AAA-EUR", "4H", "okx")):
        assert not [o for o in eng.pending_orders() if o.action == "exit"]       # nothing before the bar is closed
        eng.process(("bar", pt.bars_from_frame(frame.iloc[[i]], inst, bar_code, venue)[0]))
    T = f.index[i]
    eng.process(("barrier", T, T + pd.Timedelta(seconds=20)))
    (o,) = [o for o in eng.pending_orders() if o.action == "exit"]
    assert o.reason == "STOP_LOSS" and o.trigger["kind"] == "intrabar" and o.fixed_fill is None and o.source == "book"
    eng.on_quote(book("AAA-EUR", T + pd.Timedelta(seconds=5), 50.0, 50.1))       # before the decision was available
    assert o.status == "pending"
    eng.on_quote(book("AAA-EUR", T + pd.Timedelta(seconds=25), 50.0, 50.1))
    assert o.status == "filled" and pd.Timestamp(o.fill["time"]) == T + pd.Timedelta(seconds=25)
    assert o.fill["price"] == 50.0


def test_take_profit_trigger_and_a_pending_entry_whose_stop_is_already_crossed(panel):
    t = _open_long(panel)
    eng, history, cfg = _live_engine(panel, int(t["entry_bar_index"]))
    b = eng.runners[("ST_LF", "AAA")].bracket
    now = eng.clock + pd.Timedelta(minutes=5)
    (o,) = eng.on_tick(pt.Tick("AAAUSDT", now, b["target"] * 1.001, venue="binance"))
    assert o.reason == "TAKE_PROFIT" and o.trigger["level"] == pytest.approx(b["target"])
    # an entry that is still pending when its own stop is crossed is not bought
    eng2, _, _ = _live_engine(panel, int(t["entry_bar_index"]) - 1)             # the signal bar has just closed
    b2 = eng2.runners[("ST_LF", "AAA")].bracket
    assert b2["pending"] and [x.action for x in eng2.pending_orders()] == ["entry"]
    cash, n_pos = eng2.portfolios["P"].cash, len(eng2.portfolios["P"].positions)
    assert eng2.on_tick(pt.Tick("AAAUSDT", eng2.clock + pd.Timedelta(seconds=1), b2["stop"] * 0.99, venue="binance")) == []
    q = eng2.portfolios["P"]
    assert not eng2.pending_orders() and q.cash == cash and len(q.positions) == n_pos and q.reserved() == 0.0
    assert [r["type"] for r in eng2.journal.records if r["type"].startswith("order_")][-1] == "order_cancelled"


# ------------------------------------------------------------------------------------------------ range observations
def test_a_wick_through_the_stop_between_two_polls_triggers_from_the_range_and_not_from_the_last_price(panel):
    """The price dips below the stop for a few seconds and is back above it when the monitor looks.  The last
    traded price says nothing happened; the range of what was traded since the previous look says the stop was hit."""
    t = _open_long(panel)
    eng, history, cfg = _live_engine(panel, int(t["entry_bar_index"]))
    b = eng.runners[("ST_LF", "AAA")].bracket
    now = eng.clock + pd.Timedelta(seconds=90)
    above, wick = b["stop"] * 1.01, b["stop"] * 0.995
    assert eng.on_tick(pt.Tick("AAAUSDT", now, above, venue="binance")) == []            # the last price: nothing
    rng = pt.Tick("AAAUSDT", now, above, "range", now + pd.Timedelta(seconds=0.4), "binance", low=wick,
                  high=above * 1.001, since=eng.clock + pd.Timedelta(seconds=60))
    (o,) = eng.on_tick(rng)
    assert o.action == "exit" and o.reason == "STOP_LOSS" and o.decision_time == now
    assert o.available_at == now + pd.Timedelta(seconds=0.4)                             # known when it was received
    rec = [r for r in eng.journal.records if r["type"] == "trigger"][-1]
    assert rec["observation"] == "range" and rec["observed_price"] == pytest.approx(wick)
    assert rec["last_price"] == pytest.approx(above) and rec["ambiguous"] is False
    # the fill: an EUR book observed after the trigger - not the wick, not the level, not an earlier book
    eng.on_quote(book("AAA-EUR", now - pd.Timedelta(seconds=5), 1.0, 2.0))
    assert o.status == "pending"
    bid = above * 0.9
    eng.on_quote(book("AAA-EUR", now + pd.Timedelta(seconds=3), bid, bid * 1.002))
    assert o.status == "filled" and o.fill["price"] == pytest.approx(bid) and pd.Timestamp(o.fill["time"]) > now


def test_range_extremes_from_before_the_activation_do_not_count(panel):
    t = _open_long(panel)
    eng, history, cfg = _live_engine(panel, int(t["entry_bar_index"]))
    b = eng.runners[("ST_LF", "AAA")].bracket
    now = b["active_from"] + pd.Timedelta(seconds=20)
    # a window that began before the position existed: its low is not evidence, its last price is
    early = pt.Tick("AAAUSDT", now, b["stop"] * 1.01, "range", now, "binance", low=b["stop"] * 0.9,
                    high=b["stop"] * 1.02, since=b["active_from"] - pd.Timedelta(seconds=40))
    assert eng.on_tick(early) == [] and not [o for o in eng.pending_orders() if o.action == "exit"]
    late = pt.Tick("AAAUSDT", now, b["stop"] * 0.999, "range", now, "binance", low=b["stop"] * 0.9,
                   high=b["stop"] * 1.02, since=b["active_from"] - pd.Timedelta(seconds=40))
    (o,) = eng.on_tick(late)
    assert o.reason == "STOP_LOSS" and o.trigger["price"] == pytest.approx(b["stop"] * 0.999)   # the last price


def test_stop_and_target_inside_one_range_are_resolved_like_the_strategy_does(panel):
    t = _open_long(panel)
    eng, history, cfg = _live_engine(panel, int(t["entry_bar_index"]))
    b = eng.runners[("ST_LF", "AAA")].bracket
    now = eng.clock + pd.Timedelta(minutes=3)
    both = pt.Tick("AAAUSDT", now, (b["stop"] + b["target"]) / 2, "range", now, "binance", low=b["stop"] * 0.999,
                   high=b["target"] * 1.001, since=eng.clock + pd.Timedelta(minutes=2))
    (o,) = eng.on_tick(both)
    assert o.reason == "STOP_LOSS"                                         # the stop first, as inside a 4-hour bar
    assert [r for r in eng.journal.records if r["type"] == "trigger"][-1]["ambiguous"] is True
    # a target alone
    eng2, _, _ = _live_engine(panel, int(t["entry_bar_index"]))
    up = pt.Tick("AAAUSDT", now, b["target"] * 0.99, "range", now, "binance", low=b["target"] * 0.98,
                 high=b["target"] * 1.002, since=eng2.clock + pd.Timedelta(minutes=2))
    (o2,) = eng2.on_tick(up)
    assert o2.reason == "TAKE_PROFIT" and o2.trigger["price"] == pytest.approx(b["target"] * 1.002)


class _Wall:
    def __init__(self, t):
        self.t = pd.Timestamp(t)

    def now(self):
        return self.t


class _TriggerFeed:
    """A trigger venue whose price is ``base`` except during ``wick = (from second, to second, price)`` after
    ``t0``: 1-minute ranges (the forming minute included) and the last price, as the public adapters serve them."""

    venue = "binance"

    def __init__(self, wall, t0, base, wick):
        self.wall, self.t0, self.base, self.wick, self.asked = wall, t0, base, wick, []

    def price(self, t):
        s = (t - self.t0).total_seconds()
        return self.wick[2] if self.wick[0] <= s < self.wick[1] else self.base

    def tick(self, inst):
        self.asked.append(("last", inst))
        now = self.wall.now()
        return pt.Tick(inst, now, self.price(now), "trade", now, "binance")

    def trigger_ticks(self, inst, since=None):
        self.asked.append(("range", inst, since))
        now, out = self.wall.now(), []
        m = (since if since is not None else now).floor("1min")
        while m <= now:
            end = min(m + pd.Timedelta(minutes=1), now)
            px = [self.price(m + pd.Timedelta(seconds=k)) for k in range(int((end - m).total_seconds()) + 1)]
            out.append(pt.Tick(inst, end, px[-1], "range", now, "binance", low=min(px), high=max(px), since=m))
            m += pd.Timedelta(minutes=1)
        return out


class _EurBooks:
    venue = "okx"

    def __init__(self, wall, bid):
        self.wall, self.bid = wall, bid

    def book(self, inst, depth=50):
        now = self.wall.now()
        return pt.Quote(inst, now - pd.Timedelta(seconds=0.2), self.bid * 1.001, source="book", bid=self.bid,
                        ask=self.bid * 1.002, bids=[(self.bid, 1e9)], asks=[(self.bid * 1.002, 1e9)], received=now)


@pytest.mark.parametrize("trigger_feed, caught", [("range", True), ("last", False)])
def test_the_service_monitor_sees_a_ten_second_wick_within_one_poll(panel, tmp_path, trigger_feed, caught):
    """Service level: the stop is crossed for ten seconds between two 30-second polls.  With range observations the
    exit is decided at the next poll and filled by the next EUR book; with the last price alone (the first service
    version) the position is still open - it would stay so until the 4-hour candle closes."""
    from quant_forge.paper_trading.service import PaperService

    t = _open_long(panel)
    eng, history, cfg = _live_engine(panel, int(t["entry_bar_index"]))
    b = eng.runners[("ST_LF", "AAA")].bracket
    T = eng.clock
    assert eng.watched_triggers() == {("binance", "AAAUSDT"): b["active_from"]}
    wall = _Wall(T + pd.Timedelta(seconds=5))
    feed = _TriggerFeed(wall, T, b["stop"] * 1.01, (70, 80, b["stop"] * 0.995))
    svc = PaperService(eng, tmp_path / "run", {"binance": feed, "okx": _EurBooks(wall, b["stop"] * 0.9)},
                       now=wall.now, sleep=lambda s: None, poll_s=5.0, tick_poll_s=30.0, trigger_feed=trigger_feed,
                       log=lambda *_: None)
    for s in (5, 35, 65, 95, 100, 105, 125):
        wall.t = T + pd.Timedelta(seconds=s)
        svc.monitor(wall.now())
    p = eng.portfolios["P"]
    trig = [r for r in eng.journal.records if r["type"] == "trigger" and r["event_id"] == b["event_id"]]
    if not caught:
        assert not trig and b["event_id"] in p.positions and {a[0] for a in feed.asked} == {"last"}
        return
    assert len(trig) == 1 and trig[0]["reason"] == "STOP_LOSS" and pd.Timestamp(trig[0]["time"]) == T + pd.Timedelta(seconds=95)
    assert trig[0]["observed_price"] == pytest.approx(b["stop"] * 0.995)                 # the wick (seconds 70 - 80)
    assert trig[0]["last_price"] == pytest.approx(b["stop"] * 1.01)                      # where the price was again
    (f,) = [r for r in eng.journal.records if r["type"] == "fill" and r["action"] == "exit"
            and r["event_id"] == b["event_id"]]
    assert pd.Timestamp(f["time"]) > T + pd.Timedelta(seconds=95) and f["price"] == pytest.approx(b["stop"] * 0.9)
    assert not p.positions and p.check() == [] and eng.watched_triggers() == {}
    # every minute was asked for once it had closed, and never the time before the last barrier
    since = [a[2] for a in feed.asked if a[0] == "range"]
    assert since[0] == T and since == sorted(since) and since[-1] == T + pd.Timedelta(minutes=1)
    ticks = [e[1] for e in pt.service.InputLog.read(tmp_path / "run" / "inputs.jsonl") if e[0] == "tick"]
    closed = [x.since for x in ticks if x.ts - x.since >= pd.Timedelta(minutes=1)]
    assert closed == [T] and all(x.kind == "range" and x.since >= T for x in ticks)


def test_a_stop_that_no_portfolio_holds_is_not_polled(panel):
    """The strategy's own position exists whether or not a portfolio could afford it; its stop then needs no live
    observation (the closed bar tells the virtual ledger the same) and no request is made for it."""
    t = _open_long(panel)
    f = panel["AAA"]
    cfg = config(["ST_LF"], ("AAA",), exec_venue="okx", mode="paper_spot", inception=f.index[300], allow_short=False,
                 capital=1e-6)                                             # every entry is below the minimum size
    history = {("binance", "AAAUSDT", "4h"): f, ("okx", "AAA-EUR", "4H"): eur_from(f, seed=3)}
    eng = make_engine(cfg, history)
    pt.run_events(eng, pt.historical_events(history, cfg, start=cfg.inception, end=f.index[int(t["entry_bar_index"])],
                                            quotes="synthetic_book", ticks=False))
    assert eng.runners[("ST_LF", "AAA")].bracket is not None and not eng.portfolios["P"].positions
    assert eng.watched_triggers() == {}
