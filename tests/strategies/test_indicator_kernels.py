"""The numba-compiled Wilder RMA must be bit-identical to the reference Python loop."""

import numpy as np
import pytest

from quant_forge.strategies import indicators as ind


@pytest.mark.parametrize("length", [1, 2, 3, 14, 30])
def test_wilder_rma_numba_bit_identical(length):
    rng = np.random.default_rng(length)
    x = rng.lognormal(0, 1, 5000) * rng.choice([1.0, 1e-8, 1e6], 5000)
    x[rng.random(5000) < 0.03] = np.nan
    x[rng.random(5000) < 0.01] = np.inf
    x[:3] = np.nan
    ref = ind._wilder_rma_python(np.asarray(x, float), length)
    got = ind.wilder_rma(x, length)
    assert np.array_equal(ref, got, equal_nan=True)
    assert ref.tobytes() == got.tobytes()


def test_wilder_rma_empty_and_short():
    assert len(ind.wilder_rma(np.array([]), 14)) == 0
    assert np.isnan(ind.wilder_rma(np.array([1.0, 2.0]), 14)).all()
