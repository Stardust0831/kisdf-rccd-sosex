"""Check core contractions against transition-space and explicit DFT sums."""

import numpy as np
import pytest

from kisdf_rccd import convolution, sosex, sosex_local
from kisdf_rccd.isdf import Factors


def problem(mesh):
    """Independent complex orbitals and Coulomb roots at every momentum."""
    rng = np.random.default_rng(456)
    n, p = np.prod(mesh), 3

    def rand(*shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / 3

    eo, ev = rng.uniform(-1.7, -0.2, (n, 2)), rng.uniform(0.1, 2.0, (n, 3))
    b = rand(n, p, p)
    x = Factors(mesh, eo, ev, rand(n, p, 2), rand(n, p, 3), b @ b.conj().swapaxes(1, 2))
    taus = np.array([0.0, 0.65])
    return x, convolution.solve_cores(x, taus), taus


def filtered(x, cores, taus, radius, *, three=False):
    """Project one or three propagators by explicit DFT, then sum over q,k,l."""
    grid = np.array(list(np.ndindex(x.mesh)))
    keep = np.minimum(grid, np.array(x.mesh) - grid).max(axis=1) <= radius
    phase = np.exp(2j * np.pi * ((grid / x.mesh) @ grid[keep].T))
    projector = phase @ phase.conj().T / len(grid)

    def propagator(orb, energy):
        weights = np.exp(-taus[:, None] * energy[:, None, :])
        return np.einsum("kia,kja,kta->ktij", orb, orb.conj(), weights)

    occ = propagator(x.o, -x.eo)
    vir = propagator(x.v, x.ev)
    left = np.einsum("kh,htij->ktij", projector, occ)
    second = np.einsum("kh,htij->ktij", projector, vir) if three else vir
    third = left if three else occ
    total = 0.0
    for q, z in enumerate(cores):
        ka = x.diff[:, x.diff[0, q]]
        transfer = x.diff[x.diff[0, ka]]  # -k-l-q
        total += np.einsum(
            "uitj,klrs,kuir,kusi,ltsj,ltjr->",
            z,
            x.kernel[transfer].conj(),
            left,
            second[ka],
            third,
            vir[ka],
            optimize=True,
        ).real
    return -total / (2 * len(grid) ** 2)


def test_gamma_spin_and_sign():
    one = np.ones((1, 1, 1))
    x = Factors((1, 1, 1), np.zeros((1, 1)), np.ones((1, 1)), one, one, one)
    z = np.full((1, 1, 1, 1, 1), -0.25)
    assert sosex.exchange(x, z, [0]) == pytest.approx(0.125, abs=1e-14)


def test_core_exchange_against_dense_and_fft():
    x, cores, taus = problem((2, 3, 2))
    dense = fft = 0.0
    for block in convolution.iter_solve(x, taus):
        t = block.dense(x)
        dense -= np.vdot(x.dense_exchange(block.q), t).real / 2
        w, u = np.linalg.eigh(-t)
        fft += x.sosex(block.q, u * np.sqrt(np.maximum(w, 0)), batch=8)
    value = sosex.exchange(x, cores, taus)
    assert abs(value) > 1e-6
    assert abs(value - dense / len(cores)) < 1e-12
    assert abs(value - fft / len(cores)) < 1e-12
    assert abs(value - sosex_local.exchange(x, cores, taus, radius=1)) < 1e-12


def test_shells_and_bound():
    data = problem((1, 2, 5))
    prepared = sosex.prepare(*data, bounds=True)
    bounds, shells = prepared.bounds(), prepared.shells()
    assert len(bounds) == len(shells) == 3
    assert bounds[0] >= bounds[1] > bounds[2] == 0
    for radius, energy in enumerate(shells.cumsum()):
        assert abs(energy - shells.sum()) <= bounds[radius] + 1e-12
        assert abs(energy - filtered(*data, radius)) < 1e-12
    subset = prepared.shells(1, block=1, workers=2)
    np.testing.assert_allclose(subset, shells[:2], atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "mesh,radius", [((2, 3, 2), 0), ((1, 1, 9), 1), ((2, 2, 4), 1)]
)
def test_partial_dft(mesh, radius):
    data = problem(mesh)
    expected = filtered(*data, radius, three=True)
    actual = sosex_local.exchange(*data, radius=radius, batch=23)
    assert abs(actual - expected) < 1e-12


@pytest.mark.slow
def test_silicon_fixed_fit(tmp_path):
    """Separate the error in T from the error in contracting a given T."""
    from kisdf_rccd.direct import closed, energies
    from kisdf_rccd.systems import orbitals

    mf = orbitals("Si", "szv", 2, tmp_path)
    x = Factors.build(mf, (2, 2, 2), 32)
    taus = convolution.shared_taus(x, 4)
    blocks = list(convolution.iter_solve(x, taus))
    p = x.o.shape[1]
    cores = np.stack([b.core for b in blocks]).reshape(len(blocks), 4, p, 4, p)
    exchange = sosex.exchange(x, cores, taus)
    assert "diff" not in vars(x)

    reference, projected = [], []
    for block in blocks:
        gap, u = x.transitions(block.q)
        b = u @ u.conj().T
        k = x.dense_exchange(block.q)
        reference.append(energies(closed(gap, b), b, k))
        projected.append(energies(block.dense(x), b, k))
    direct = np.mean([b.energy for b in blocks])
    np.testing.assert_allclose(
        [direct, exchange], np.mean(projected, axis=0), atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        [direct, exchange], np.mean(reference, axis=0), atol=1e-5, rtol=0
    )
