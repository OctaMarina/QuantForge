"""Building a runnable engine from a configuration: model files, signal and feature sources, history, replay.

Everything here is assembly - which library object serves which declared choice of the configuration - so that a new
portfolio, sleeve, asset set, timeframe or source is a change of the JSON file and not of the event loop:

* :func:`load_models` - the model sets of the configuration, sha256-checked, with their sleeve compatibility;
* :func:`build_sources` - the signal source (point-in-time rows for the traded assets, one batch evaluation for the
  virtual-only panel in a replay; live evaluation otherwise) and one feature source per feature set;
* :func:`build_engine` / :func:`run_replay` - history from the local caches, warm start, the chronological feed;
* :func:`init_paper` / :func:`resume` - a flat paper run persisted on disk and its restoration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


from ..utils import DEFAULT_CACHE_ROOT, DiskCache, frame_fingerprint
from . import features as F
from .config import ARTIFACT_ROOT, ConfigError, EngineConfig, utc, validate
from .engine import PaperTradingEngine
from .models import ModelRegistry
from .reconcile import engine_tables
from .replay import historical_events, load_market_history, run_events
from .signals import BatchSignalSource, LiveSignalSource, MixedSignalSource, ReplaySignalSource, precompute_signal_rows
from .storage import CheckpointStore, RunLock, write_atomic

__all__ = ["load_models", "build_sources", "build_engine", "run_replay", "ReplayRun", "init_paper", "resume",
           "require_valid", "CACHE", "write_run_files"]

CACHE = DEFAULT_CACHE_ROOT / "paper_trading"
OHLCV = ["open", "high", "low", "close", "volume", "quote_volume"]


def require_valid(cfg: EngineConfig, *, check_artifacts: bool = True, artifact_root=ARTIFACT_ROOT) -> None:
    problems = validate(cfg, check_artifacts=check_artifacts, artifact_root=artifact_root)
    if problems:
        raise ConfigError(f"configuration {cfg.name!r} cannot run:\n  - " + "\n  - ".join(problems))


def load_models(cfg: EngineConfig, artifact_root=ARTIFACT_ROOT) -> dict:
    """``{model set: ModelRegistry}``; refuses a file whose sha256 differs from the configuration's."""
    return {k: ModelRegistry.load(m.path(artifact_root), m.sha256 or None) for k, m in cfg.models.items()}


# ====================================================================================================== sources
def _okx_elapsed_batch(cfg: EngineConfig, history: Mapping, n_jobs: int) -> F.OkxElapsedBatch:
    from .. import data as qd

    frames = {}
    bars = sorted({s.signal_bar_code for s in cfg.sleeves if s.feature_set == "okx_elapsed_v1"})
    end = cfg.data_end or max(f.index.max() for f in history.values())
    for b in bars:
        panel = dict(qd.load_okx_bars(list(cfg.data.panels["okx_usdt"]), end=end, quote="USDT", bar=b,
                                      warmup_days=cfg.data.warmup_days, update=False, empty_bars=cfg.data.empty_bars))
        eur = {a: history[("okx", f"{a}-EUR", b)] for a in cfg.assets if ("okx", f"{a}-EUR", b) in history}
        cache = DiskCache(CACHE / "okx_elapsed", key={"v": "okx-elapsed-v1", "bar": b, "venue": "okx",
                                                      "panel_from": cfg.data.panel_from})
        name = f"{frame_fingerprint(panel, columns=OHLCV)}_{frame_fingerprint(eur, columns=OHLCV)}"
        frames[b] = cache.get_or_compute(name, F.okx_meta_features, panel, eur, panel_from=cfg.data.panel_from_ts,
                                         n_jobs=n_jobs)
    return F.OkxElapsedBatch(frames)


def _binance_panel_batch(cfg: EngineConfig, models: Mapping, history: Mapping, n_jobs: int) -> F.BinancePanelBatch:
    from . import prepare as P
    from . import recipes as R

    sets = sorted({s.model_set for s in cfg.sleeves if s.feature_set == "binance_panel_v1" and s.model_set})
    if len(sets) != 1:
        raise ConfigError("binance_panel_v1 batch features need exactly one model set (its manifest names the panel)")
    man = models[sets[0]].manifest
    recipe = R.meta_recipe(man["variant"], data_end=man["training"]["data_end"])
    panel = P.load_meta_panel(recipe, n_jobs=n_jobs, verbose=False)
    if panel.data_fingerprint() != man["training"]["data_fingerprint"]:
        raise ConfigError("the local Binance klines differ from the data the model set was trained on "
                          f"({panel.data_fingerprint()} vs {man['training']['data_fingerprint']})")
    end = cfg.data_end
    if cfg.data.replay_universe == "research_closed_trades":
        # the audit of a study's trade list: only its closed trades, with the very rows its models were evaluated on
        if end is not None and end > recipe.end:
            raise ConfigError(f"{cfg.name}: the research trade list ends with the model set's data ({recipe.end}); a "
                              "replay beyond it needs data.replay_universe 'all' (the causal configuration)")
        research = panel.closed if recipe.track_record == "closed_panel" else \
            panel.events.loc[panel.events["trade_status"].eq("closed")]
        return F.BinancePanelBatch(panel.events, research_rows=research, research_only=True)
    # every other replay is causal: the point-in-time event panel, continued on newer klines when the replay ends
    # after the model set's training data (frozen vintages, frozen constants, past rows verified unchanged)
    events = panel.events
    if end is not None and end > recipe.end:
        from .. import data as qd

        bars = qd.load_binance_bars(qd.ALL_ASSETS, end=end, interval=recipe.interval,
                                    warmup_days=recipe.warmup_days, update=False)
        events = P.extended_events(panel, bars, n_jobs=n_jobs)
    return F.BinancePanelBatch(events)


def build_sources(cfg: EngineConfig, models: Mapping, history: Mapping, *, mode: str = "replay", pit: str = "traded",
                  n_jobs: int = 8, signal_cache=CACHE / "signal_rows") -> tuple:
    """``(signal source, {feature set: source})``.

    mode  ``"replay"``: precomputed point-in-time signal rows and batch feature rows (never read after the engine
          clock); ``"live"``: everything is evaluated at the decision from the engine's buffers.
    pit   replay only - which ``(sleeve, asset)`` pairs get point-in-time rows (each bar on its own truncated
          history): ``"traded"`` (default: the traded assets; the virtual-only panel uses one batch evaluation),
          ``"all"`` or ``"none"``.
    """
    sets = sorted({s.feature_set for s in cfg.sleeves})
    feats: dict = {}
    if mode == "live":
        sig = LiveSignalSource(cfg)
        for fs in sets:
            if fs == "okx_elapsed_v1":
                feats[fs] = F.OkxElapsedLive(cfg)
            elif fs == "binance_panel_v1":
                ms = sorted({s.model_set for s in cfg.sleeves if s.feature_set == fs and s.model_set})
                d_star = models[ms[0]].manifest["training"]["pooled_ffd_order"] if ms else 0.3
                feats[fs] = F.BinancePanelLive(cfg, d_star=d_star)
            else:
                feats[fs] = F.NoFeatures()
        return sig, feats
    frames = {(s.key, a): history[s.signal_stream(a)] for s in cfg.sleeves for a in cfg.all_assets
              if s.signal_stream(a) in history}
    batch = BatchSignalSource(cfg, frames)
    pairs = {"traded": [(s.key, a) for s in cfg.sleeves for a in cfg.assets], "all": list(frames), "none": []}[pit]
    pairs = [k for k in pairs if k in frames]
    if pairs:
        rows = precompute_signal_rows(cfg, {k: frames[k] for k in pairs}, cfg.inception, n_jobs=n_jobs,
                                      cache_dir=signal_cache)
        sig = MixedSignalSource(ReplaySignalSource(cfg, rows), batch)
    else:
        sig = batch
    for fs in sets:
        if fs == "okx_elapsed_v1":
            feats[fs] = _okx_elapsed_batch(cfg, history, n_jobs)
        elif fs == "binance_panel_v1":
            feats[fs] = _binance_panel_batch(cfg, models, history, n_jobs)
        else:
            feats[fs] = F.NoFeatures()
    return sig, feats


# ====================================================================================================== engines
@dataclass
class ReplayRun:
    config: EngineConfig
    engine: PaperTradingEngine
    history: dict
    tables: dict
    timing: dict = field(default_factory=dict)

    def sharpe(self, days_per_year: float = 365.0) -> dict:
        """Daily Sharpe per portfolio: of daily PnL for fixed-unit portfolios (the research convention of family A),
        of daily returns for compounding ones."""
        import numpy as np

        out = {}
        d = self.tables["daily"]
        for p in self.config.portfolios:
            g = d[d["policy"] == p.key]
            x = (g["daily_return"] if p.unit == "compounding" else g["daily_pnl"]).to_numpy(float)
            sd = x.std(ddof=1) if len(x) > 1 else 0.0
            out[p.key] = float(x.mean() / sd * np.sqrt(days_per_year)) if sd > 0 else float("nan")
        return out


def build_engine(cfg: EngineConfig, *, mode: str = "replay", journal_path=None, history: Mapping | None = None,
                 end=None, pit: str = "traded", n_jobs: int = 8, update: bool = False, durable: bool = False,
                 artifact_root=ARTIFACT_ROOT, check_artifacts: bool = True) -> tuple:
    """``(engine, history)``: models loaded and checked, sources built, warm start done (bars before the inception)."""
    require_valid(cfg, check_artifacts=check_artifacts, artifact_root=artifact_root)
    models = load_models(cfg, artifact_root)
    if history is None:
        history = load_market_history(cfg, end=end, include_panel=(mode == "live"), update=update)
    sig, feats = build_sources(cfg, models, history, mode=mode, pit=pit, n_jobs=n_jobs)
    eng = PaperTradingEngine(cfg, models, sig, feats, journal_path=journal_path, durable=durable)
    eng.warm_start(history)
    return eng, history


def write_run_files(eng: PaperTradingEngine, state_dir) -> Path:
    """The fully resolved configuration and its hash (written once: they never change during a run, and rewriting
    them at every checkpoint would expose the file a restart needs to a crash in the middle of a write), then one
    checkpoint generation."""
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    sha = eng.config.sha256()
    recorded = state / "config.sha256"
    if not ((state / "config.json").exists() and recorded.exists() and recorded.read_text().strip() == sha):
        write_atomic(state / "config.json", eng.config.to_json())
        write_atomic(recorded, sha + "\n")
    eng.save_state(state)
    return state


def run_replay(cfg: EngineConfig, state_dir=None, *, quotes: str | None = None, pit: str = "traded", n_jobs: int = 8,
               end=None, stop=None, verbose: bool = False, artifact_root=ARTIFACT_ROOT) -> ReplayRun:
    """Replay ``cfg`` from its inception to its data end on the local caches."""
    if cfg.data_end is None and end is None:
        raise ConfigError("a replay needs a data end (config.data_end or end=)")
    if end is not None:                                  # another data end is another run: it is in the recorded config
        cfg = cfg.replace(data_end=utc(end))
        end = None
    t0 = time.time()
    state = Path(state_dir) if state_dir else None
    lock = RunLock(state, purpose="replay").acquire() if state else None      # a replay rewrites the directory
    try:
        if state:
            if (state / "inputs.jsonl").exists():
                raise ConfigError(f"{state} holds a live paper run (inputs.jsonl): a replay would overwrite its "
                                  "journal - give the replay a directory of its own")
            jp = state / "journal.jsonl"
            if jp.exists():
                jp.unlink()
        eng, history = build_engine(cfg, mode="replay", journal_path=(state / "journal.jsonl") if state else None,
                                    end=end or cfg.data_end, pit=pit, n_jobs=n_jobs, artifact_root=artifact_root)
        t1 = time.time()
        res = run_events(eng, historical_events(history, cfg, start=cfg.inception, end=end or cfg.data_end,
                                                quotes=quotes), stop=stop)
        t2 = time.time()
        if state:
            write_run_files(eng, state)
            eng.journal.flush()
    finally:
        if lock is not None:
            lock.release()
    run = ReplayRun(cfg, eng, history, engine_tables(eng.journal.records),
                    {"prepare_s": t1 - t0, "replay_s": t2 - t1, "events": res["processed"], **eng.timing})
    if verbose:
        sh = run.sharpe()
        print(f"{cfg.name} v{cfg.version} ({cfg.fingerprint()}): {len(eng.events)} opportunities, {len(eng.orders)} "
              f"orders, {res['processed']:,} input events, prepare {t1 - t0:.0f} s, replay {t2 - t1:.0f} s")
        d = run.tables["daily"]
        for p in cfg.portfolios:
            g = d[d["policy"] == p.key]
            if len(g):
                print(f"  {p.key:10s} final equity {g['equity'].iloc[-1]:>14,.2f}  Sharpe {sh[p.key]:.6f}  "
                      f"min cash {g['cash'].min():>12,.2f}  max DD {g['drawdown_pct'].min():.2f} % of peak equity")
    return run


def init_paper(cfg: EngineConfig, state_dir, *, update: bool = True, n_jobs: int = 4, history: Mapping | None = None,
               artifact_root=ARTIFACT_ROOT) -> PaperTradingEngine:
    """Warm a live engine up to the inception and persist it flat (durable journal, checkpoint, resolved config).
    Refuses a directory that already holds a run."""
    state = Path(state_dir)
    with RunLock(state, purpose="init"):
        if CheckpointStore(state).committed() is not None:
            raise ConfigError(f"{state} already holds a paper run: resume it, or initialise a new experiment "
                              "elsewhere")
        if (state / "journal.jsonl").exists() or (state / "inputs.jsonl").exists():
            raise ConfigError(f"{state} holds a journal but no committed checkpoint (an initialisation that did not "
                              "finish, or a damaged run): it is not overwritten - use an empty directory")
        eng, _ = build_engine(cfg, mode="live", journal_path=state / "journal.jsonl", history=history,
                              end=cfg.inception, n_jobs=n_jobs, update=update, durable=True,
                              artifact_root=artifact_root)
        write_run_files(eng, state)
    return eng


def resume(state_dir, *, artifact_root=ARTIFACT_ROOT) -> PaperTradingEngine:
    """Restore the paper run of ``state_dir`` with the configuration recorded there."""
    from .config import load_config

    state = Path(state_dir)
    with RunLock(state, purpose="resume"):                # restoring cuts the journal back to the checkpoint
        cfg = load_config(state / "config.json")
        models = load_models(cfg, artifact_root)
        sig, feats = build_sources(cfg, models, {}, mode="live")
        return PaperTradingEngine.load_state(state, cfg, models, sig, feats, durable=True)
