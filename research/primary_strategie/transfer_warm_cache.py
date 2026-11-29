"""Download (once) the OKX data of binance_okx_strategy_transfer.ipynb into the local caches.

    python transfer_warm_cache.py candles      # 4H and 1Dutc candles: every asset x {USDT, EUR, USDC} + FX crosses
    python transfer_warm_cache.py instruments  # instrument lists of www.okx.com and eea.okx.com (dated snapshot)
    python transfer_warm_cache.py books        # OKX L2 order-book sample (4-hourly snapshots of the sample days)

The notebook downloads anything missing itself (same functions, same caches); this script only front-loads the
network work.  The Binance kline caches are read-only here (update=False everywhere).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from transfer_config import ASSETS, CACHE_DIR, DATA_END, OKX_FX, OKX_QUOTES, STRATEGY_BARS  # noqa: E402

from quant_forge.data import okx  # noqa: E402


def candles(bars=None, threads: int = 1):
    """OKX candles of every asset x quote (+ FX crosses) for the bars of the strategies (default: original two)."""
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.time()
    bars = bars or sorted({b for _, b, _ in STRATEGY_BARS.values()})
    insts = [f"{a}-{q}" for q in OKX_QUOTES for a in ASSETS] + list(OKX_FX)

    def one(job):
        bar, inst = job
        c = okx.load_okx_candles(inst, bar, end=DATA_END)
        first = pd.to_datetime(int(c["ts"].min()), unit="ms", utc=True).date() if len(c) else None
        print(f"{bar:>6} {inst:<12} candles {len(c):>7} first {first}  ({time.time() - t0:6.0f} s)", flush=True)

    jobs = [(bar, inst) for bar in bars for inst in insts]
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, jobs))


def candles_extended():
    """30m and 1H candles for the intraday strategies of the extension (3 threads, under the 20 req / 2 s limit)."""
    from transfer_config import EXTENDED_BARS
    bars = sorted({b for _, b, _ in EXTENDED_BARS.values()} - {b for _, b, _ in STRATEGY_BARS.values()})
    candles(bars, threads=3)


def book_tasks():
    """(instrument, day) pairs of the historical order-book sample: instruments live on that day only."""
    from transfer_config import BOOK_SAMPLE_DAYS, BOOK_SAMPLE_QUOTES, BOOK_USDT_ASSETS
    usdc_days = [d for d in BOOK_SAMPLE_DAYS if pd.Timestamp(d) >= pd.Timestamp("2025-08-21")]
    tasks = []
    for q in BOOK_SAMPLE_QUOTES:
        days = BOOK_SAMPLE_DAYS if q == "EUR" else usdc_days
        assets = BOOK_USDT_ASSETS if q == "USDT" else ASSETS
        for a in assets:
            c = okx.load_okx_candles(f"{a}-{q}", "1Dutc", end=DATA_END)
            if not len(c):
                continue
            first = pd.to_datetime(int(c["ts"].min()), unit="ms", utc=True)
            tasks += [(f"{a}-{q}", d) for d in days if pd.Timestamp(d, tz="UTC") >= first + pd.Timedelta(days=7)]
    return tasks


def books(step_minutes=None, threads=4):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import transfer_helpers as H
    tasks = book_tasks()
    print(len(tasks), "instrument-days", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        futs = {ex.submit(H.book_snapshots, inst, day, step_minutes=step_minutes): (inst, day) for inst, day in tasks}
        for k, f in enumerate(as_completed(futs)):
            inst, day = futs[f]
            try:
                n = len(f.result())
            except Exception as exc:                     # reported, retried on the next run
                n = f"ERROR {exc}"
            print(f"{k + 1:>4}/{len(tasks)} {inst:<12} {day} snapshots {n}  ({time.time() - t0:5.0f} s)", flush=True)


def extended_digests():
    """All ten strategies' digests, both zero-volume conventions (cached; the notebook then only loads them)."""
    import transfer_extended as X
    from transfer_config import EMPTY_BARS_SENSITIVITY, EXTENDED_BARS
    X.run_all(list(EXTENDED_BARS), verbose=True)
    X.run_all(list(EXTENDED_BARS), empty_bars=EMPTY_BARS_SENSITIVITY, verbose=True)


def minutes():
    """1-minute candles at every EUR-window market fill of the ten strategies (section 18.1), one request at a time."""
    import transfer_extended as X
    import transfer_helpers as H
    from transfer_config import EXTENDED_BARS
    XD = X.run_all(list(EXTENDED_BARS), verbose=False)
    need = {}
    for s, dig in XD.items():
        for a, bd in X.book_digests(dig, "EUR").items():
            for v in ("A", "B", "C", "CU"):
                if v not in bd["trades"]:
                    continue
                e, x_ = X.market_fill_times(bd["trades"][v])
                k = ("Binance", f"{a}USDT") if v == "A" else ("OKX", f"{a}-EUR")
                need.setdefault(k, set()).update(pd.concat([e, x_]))
    print("fill times:", sum(len(v) for v in need.values()), "on", len(need), "instruments", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()

    def one(item):
        key, t = item
        m = H.minute_fills(key[0], key[1], sorted(t))
        print(f"{key[0]:<8} {key[1]:<10} times {len(t):>6} missing {int(m['close_1m'].isna().sum()):>5}"
              f"  ({time.time() - t0:6.0f} s)", flush=True)

    with ThreadPoolExecutor(3) as ex:                 # 3 x ~3 requests/s stays under OKX's 20 requests / 2 s
        list(ex.map(one, sorted(need.items())))


def instruments():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H%M%SZ")
    for name, url in (("global", okx.OKX_REST_URL), ("eea", okx.OKX_EEA_REST_URL)):
        data = okx.okx_get("/api/v5/public/instruments", {"instType": "SPOT"}, base_url=url)
        out = CACHE_DIR / f"instruments_{name}_{stamp}.json"
        out.write_text(json.dumps({"retrieved_utc": stamp, "base_url": url, "data": data}))
        print(name, len(data), "->", out)


if __name__ == "__main__":
    what = sys.argv[1:] or ["instruments", "candles", "books"]
    for w in what:
        {"candles": candles, "instruments": instruments, "books": books, "candles_extended": candles_extended,
         "books15": lambda: books(step_minutes=15, threads=2), "extended_digests": extended_digests,
         "minutes": minutes}[w]()
