"""Pre-compute the universe cache of primary_strategy_evaluation.ipynb (same parameters as its configuration cell).

    python warm_cache.py            # then execute the notebook (run_notebook.py); it reads the cache
"""
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from study_config import ASSETS, BAR_CONFIGS, CACHE_DIR, COSTS, DATA_END, N_JOBS, SIZING, WINDOWS  # noqa: E402

import quant_forge.strategy_testing as qt  # noqa: E402

if __name__ == "__main__":
    qt.run_universe(ASSETS, BAR_CONFIGS, "all", end=DATA_END, windows=WINDOWS, costs=COSTS, sizing=SIZING,
                    n_jobs=N_JOBS, cache_dir=CACHE_DIR, keep_trades="none")      # cache only
