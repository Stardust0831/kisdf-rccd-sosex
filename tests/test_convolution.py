"""Cross-check all-q FFT moments and projected amplitudes in transition space."""

import numpy as np
import pytest

from kisdf_rccd import convolution
from kisdf_rccd.direct import closed
from kisdf_rccd.isdf import Factors


def system(mesh=(3, 2, 1), no=2, nv=3, p=3):
    # Independent complex orbitals at k and -k expose phase and shift errors.
    rng = np.random.default_rng(12)
    nk = np.prod(mesh)

    def rand(n):
        shape = (nk, p, n)
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / 3

    eo = rng.uniform(-1.9, -0.4, (nk, no))
    ev = rng.uniform(0.2, 2.0, (nk, nv))
    z = rand(p)
    return Factors(mesh, eo, ev, rand(no), rand(nv), z @ z.conj().swapaxes(1, 2))


def density(x, q):
    # Cancel the spin and mesh weight to recover the unweighted point basis.
    return x.transitions(q, np.eye(x.o.shape[1]) * np.sqrt(len(x.o) / 2))


@pytest.mark.parametrize("s,offset", [(0.0, 0.0), (0.73, 1000.0)])
def test_fft_moments(s, offset):
    x = system()
    x.eo += offset
    x.ev += offset
    with np.errstate(over="raise", invalid="raise"):
        tables = convolution.moments(x, s, order=2)
    for q in range(len(x.o)):
        gap, rho = density(x, q)
        for j in range(3):
            w = gap**j * np.exp(-s * gap)
            expected = rho.conj().T @ (w[:, None] * rho)
            np.testing.assert_allclose(tables[j, q], expected, atol=1e-12, rtol=1e-12)


def test_projected_core_and_residual(tmp_path):
    x = system()
    # Omit zero so the bare interaction has components outside the basis.
    taus = [0.08, 0.7]
    path = tmp_path / "cores.npy"
    np.save(path, convolution.solve_cores(x, taus))
    cores = np.load(path, mmap_mode="r")
    assert cores.shape == (6, 2, 3, 2, 3)
    for q, block in enumerate(convolution.iter_solve(x, taus, diagnostics=True)):
        gap, rho = density(x, q)
        w = np.hstack([np.exp(-s * gap[:, None]) * rho for s in taus])
        basis = np.linalg.qr(w)[0]
        assert block.q == q and block.rank == w.shape[1] < len(gap)
        t = w @ cores[q].reshape(6, 6) @ w.conj().T
        assert np.linalg.norm(t - block.dense(x)) < 1e-11
        assert np.linalg.norm(t @ rho - block.apply(x, rho)) < 1e-11
        left, right = (5, 0, 2), (1, 1, 0)
        element = t.reshape(6, 2, 3, 6, 2, 3)[left + right]
        assert abs(block.element(x, left, right) - element) < 1e-11
        saved = convolution.core_element(x, cores, taus, q, left, right)
        assert abs(saved - element) < 1e-11

        _, u = x.transitions(q)
        b = u @ u.conj().T
        a = b + np.diag(gap)
        residual = b + a @ t + t @ a + t @ b @ t
        assert np.linalg.norm(basis.conj().T @ residual @ basis) < 1e-11
        assert np.linalg.norm(residual) > 1e-6
        assert block.residual_norm == pytest.approx(np.linalg.norm(residual), rel=1e-8)
        assert block.interaction_norm == pytest.approx(np.linalg.norm(b), rel=1e-12)
        assert abs(block.energy - np.vdot(b, t).real / 2) < 1e-11


def test_overcomplete_basis_recovers_dense_amplitudes():
    x = system((1, 1, 3), no=1, nv=1, p=2)
    taus = convolution.shared_taus(x, 2)
    for block in convolution.iter_solve(x, taus):
        gap, u = x.transitions(block.q)
        assert block.rank == len(gap)
        assert np.linalg.norm(block.dense(x) - closed(gap, u @ u.conj().T)) < 1e-10


def test_zero_kernel_and_indirect_gap():
    x = system()
    x.kernel.fill(0)
    for block in convolution.iter_solve(x, [0.0], diagnostics=True):
        assert block.rank == 0 and not np.any(block.core)
        assert block.energy == block.residual_norm == block.interaction_norm == 0
    x.ev[0, 0] = x.eo.max()
    with pytest.raises(ValueError, match="gap"):
        convolution.shared_taus(x, 2)


def test_transfers_with_disjoint_support():
    # The k+q virtual and k occupied orbitals have disjoint support at even q.
    o = np.tile([1, 0, 0, 1], 3).reshape(6, 2, 1).astype(complex)
    e = np.ones((6, 1))
    x = Factors((6, 1, 1), -0.4 * e, 0.5 * e, o, 1 - o, np.tile(np.eye(2), (6, 1, 1)))
    blocks = list(convolution.iter_solve(x, [0, 1]))
    assert [b.rank for b in blocks] == [0, 2] * 3
    assert all(b.energy == 0 for b in blocks[::2])
