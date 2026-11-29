"""Execute binance_okx_meta_label_transfer.ipynb from a clean kernel with nbclient (from this folder).

    python run_meta_transfer_notebook.py [output.ipynb] [--stop-before "markdown prefix"]

Cells run one at a time and their durations are printed (progress log).  ``--stop-before`` truncates the notebook at
the first markdown cell starting with the given text (development checks only, never for the deliverable).
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
args = sys.argv[1:]
stop = None
if "--stop-before" in args:
    k = args.index("--stop-before")
    stop = args[k + 1]
    args = args[:k] + args[k + 2:]
src = HERE / "binance_okx_meta_label_transfer.ipynb"
out = Path(args[0]) if args else src
nb = nbformat.read(src, as_version=4)
if stop:
    nb.cells = nb.cells[:next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith(stop))]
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
