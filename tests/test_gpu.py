"""Check the CuPy path against an independent dense CPU calculation."""

import numpy as np
import pytest

from kisdf_rccd.direct import closed, energies
from kisdf_rccd.isdf import Factors


@pytest.mark.gpu
def test_cupy_complex_sosex():
    cp = pytest.importorskip("cupy", exc_type=ImportError)
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA unavailable ({exc})")
    if not available:
        pytest.skip("No CUDA device")

    rng = np.random.default_rng(103)

    def orbitals():
        return (rng.normal(size=(3, 2, 1)) + 1j * rng.normal(size=(3, 2, 1))) / 3

    mesh = (3, 1, 1)
    kernel = np.tile(np.eye(2, dtype=complex), (3, 1, 1))
    arrays = (np.zeros((3, 1)), np.ones((3, 1)), orbitals(), orbitals(), kernel)
    cpu = Factors(mesh, *arrays)
    gpu = Factors(mesh, *map(cp.asarray, arrays), xp=cp)
    q = 1
    gap, u = cpu.transitions(q)
    b = u @ u.conj().T
    t = closed(gap, b)
    direct, exchange = energies(t, b, cpu.dense_exchange(q))

    # Equal gaps make the range of U sufficient for the exact amplitude.
    logdet, trace, f = gpu.compressed(q, separate=False)
    np.testing.assert_allclose(cp.asnumpy(-f @ f.conj().T), t, atol=1e-12, rtol=0)
    assert abs(float(logdet) - direct) < 1e-12
    assert abs(float(trace) - direct) < 1e-12
    assert abs(float(gpu.sosex(q, f)) - exchange) < 1e-12
