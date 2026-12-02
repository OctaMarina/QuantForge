"""SUPERSEDED - record of the first engine version (commit 91f3821).

This module targets the API of the first paper-trading engine (family A only).  The engine was generalised afterwards
(configuration schema 2, several experiments, paper_spot policies); the notebook this file belongs to,
paper_trading_replay_validation.ipynb, is kept with its outputs as the record of that version and is not re-run.  Its
checks live on in quant_forge.paper_trading.validation, tests/paper_trading and
paper_trading_system_validation.ipynb (build_paper_trading_system_notebook.py).
"""
"""Execute paper_trading_replay_validation.ipynb from a clean kernel with nbclient (from this folder).

    python build_paper_trading_notebook.py && python run_paper_trading_notebook.py [output.ipynb]

Cells run one at a time and their durations are printed (progress log).
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
src = HERE / "paper_trading_replay_validation.ipynb"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else src
nb = nbformat.read(src, as_version=4)
t0 = time.time()
client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(HERE)}},
                        allow_errors=False)
try:
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            t = time.time()
            client.execute_cell(cell, i)
            if cell.cell_type == "code":
                head = cell.source.strip().splitlines()[0][:70] if cell.source.strip() else ""
                print(f"cell {i:3d} {time.time() - t:7.1f} s  (total {(time.time() - t0) / 60:5.1f} min)  {head}",
                      flush=True)
finally:
    nbformat.write(nb, out)
    print(f"executed in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)
