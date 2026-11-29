"""Provenance of the TradingView (Pine Script) strategies ported in this package.

The Pine code is authoritative for the ports.  It is not stored in the repository; :func:`verify_pine_sources`
downloads the TradingView JSON payload of each script, hashes the ``source`` field exactly as published
(``sha256(payload["source"].encode("utf-8"))``, CRLF and final-newline status untouched) and compares the digest
with the one recorded here.  Downloaded payloads are cached byte-for-byte under ``~/.cache/quantforge/pine_sources``.

    from quant_forge.strategies.pine_sources import PINE_SOURCES, verify_pine_sources
    verify_pine_sources()          # DataFrame: strategy, author, Pine version, sha256 match, ...
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

__all__ = ["PineSource", "PINE_SOURCES", "verify_pine_sources", "load_pine_source"]

DEFAULT_DIR = Path("~/.cache/quantforge/pine_sources").expanduser()


@dataclass(frozen=True)
class PineSource:
    strategy: str          # canonical QuantForge strategy name
    title: str
    author: str
    pine_version: str
    presentation_url: str
    source_url: str
    sha256: str


PINE_SOURCES: dict[str, PineSource] = {s.strategy: s for s in (
    PineSource("connors_3day_high_low", "Larry Connors 3 Day High/Low Strategy", "EdgeTools", "v5",
               "https://www.tradingview.com/script/2DMs2jT9/",
               "https://pine-facade.tradingview.com/pine-facade/get/PUB%3Bc64fc8744379490b8df346cf09d9be5c/1",
               "c1ac15ff82180d6f72a53c78fbcd62dbe5bb2198621912d9356a1e1026163268"),
    PineSource("nr7_inside_day_long", "NR7ID: Narrow Range + Inside Day, Long Only Strategy", "ChartArt", "v2",
               "https://www.tradingview.com/script/Dln4aFaM-Narrow-Range-Inside-Day-Long-Only-Strategy-by-ChartArt/",
               "https://pine-facade.tradingview.com/pine-facade/get/PUB%3B0Jt8bLkikOWYAkLCilngJftUn4988wqj/1",
               "5290d5231e02c74a4cbbf936f569e562b20efd311d5d31acd6124ef49b5c730e"),
    PineSource("vwap_mean_reversion_2candle", "VWAP Mean Reversion (2 Candle Rejection)", "Spencer1976", "v6",
               "https://www.tradingview.com/script/3Q98707C-VWAP-Mean-Reversion-2-Candle-Rejection/",
               "https://pine-facade.tradingview.com/pine-facade/get/PUB%3B2abd014b57cb4fb7afeb44e497c8b840/1",
               "5efa53737e8b3187c1e03fbc48191c079c2d2754924006b65c7a0b0dac1c6a10"),
    PineSource("liquidity_sweep_vwap_reversal", "Liquidity Sweep + VWAP Reversal (v6 clean)", "ReneHerkert", "v6",
               "https://www.tradingview.com/script/raeV41qI/",
               "https://pine-facade.tradingview.com/pine-facade/get/PUB%3B531a0d04cf144253a1c2d0d443c761e7/1",
               "600189979f0b6338d49d2ae0cedc0b7eea9bac7c8d2e40f1671dd1e26a4a27eb"),
    PineSource("obv_oscillator", "On Balance Volume Oscillator Strategy [QuantNomad]", "QuantNomad", "v4",
               "https://www.tradingview.com/script/VQjItUaK-On-Balance-Volume-Oscillator-Strategy-QuantNomad/",
               "https://pine-facade.tradingview.com/pine-facade/get/PUB%3BirNSIS5HAbse3SNwtNbQmY3a3adNkikf/1",
               "95e3b463409a3f32a70be0980f06e5b5c7cd87bc6ed8c8aba01476d15614b6ae"),
    PineSource("candle_breakout", "Candle Breakout Strategy", "hashem-trader", "v5",
               "https://www.tradingview.com/script/YJjFy8kD-Candle-Breakout-Strategy/",
               "https://pine-facade.tradingview.com/pine-facade/get/PUB%3Bd49d3b0697ac40a99310e28170a285f2/1",
               "dbce80ec126e1794aff5b6933d236be7f8605a90a33757786438a1d47e3f5120"),
)}


def _payload(src: PineSource, directory: Path, download: bool, timeout: float) -> bytes | None:
    path = directory / f"{src.strategy}.json"
    if path.exists():
        return path.read_bytes()
    if not download:
        return None
    req = urllib.request.Request(src.source_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    directory.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return raw


def load_pine_source(strategy: str, directory: str | Path = DEFAULT_DIR, download: bool = True,
                     timeout: float = 30.0) -> str:
    """The published Pine code of ``strategy`` (exact string of the payload's ``source`` field)."""
    raw = _payload(PINE_SOURCES[strategy], Path(directory).expanduser(), download, timeout)
    if raw is None:
        raise FileNotFoundError(f"no cached payload for {strategy}")
    return json.loads(raw.decode("utf-8"))["source"]


def verify_pine_sources(directory: str | Path = DEFAULT_DIR, download: bool = True,
                        timeout: float = 30.0) -> pd.DataFrame:
    """One row per ported script: recorded vs computed SHA-256 of the published ``source`` field."""
    directory = Path(directory).expanduser()
    rows = []
    for src in PINE_SOURCES.values():
        row = {"strategy": src.strategy, "title": src.title, "author": src.author, "pine": src.pine_version,
               "expected_sha256": src.sha256}
        try:
            raw = _payload(src, directory, download, timeout)
            if raw is None:
                row.update(status="not cached", computed_sha256=None, match=False)
            else:
                payload = json.loads(raw.decode("utf-8"))
                s = payload["source"]
                digest = hashlib.sha256(s.encode("utf-8")).hexdigest()
                row.update(status="verified" if digest == src.sha256 else "MISMATCH", computed_sha256=digest,
                           match=digest == src.sha256, line_endings="CRLF" if "\r\n" in s else "LF",
                           final_newline=s.endswith("\n"), published=payload.get("created"),
                           script_version=payload.get("version"))
        except Exception as exc:          # network or parsing failure: reported, never silently passed
            row.update(status=f"error: {exc}", computed_sha256=None, match=False)
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")
