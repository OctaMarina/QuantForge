"""Execute paper_trading_system_validation.ipynb in place (nbclient), from this folder.

    python run_paper_trading_system_notebook.py
"""
from __future__ import annotations

import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
NB = HERE / "paper_trading_system_validation.ipynb"


def main():
    nb = nbformat.read(NB, as_version=4)
    t0 = time.time()
    NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbformat.write(nb, NB)
    print(f"executed {NB.name} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
