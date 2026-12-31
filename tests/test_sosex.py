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


def filtered(x, cores, taus, radius, *, three=False, displacement=None):
    """Project one or three propagators by explicit DFT, then sum over q,k,l."""
    grid = np.array(list(np.ndindex(x.mesh)))
    keep = np.minimum(grid, np.array(x.mesh) - grid).max(axis=1) <= radius
    if displacement is not None:
        keep = np.arange(len(grid)) == displacement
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
        )
    result = -total / (2 * len(grid) ** 2)
    return result.real if displacement is None else result


@pytest.mark.parametrize("symmetry", ["complex", "time_reversal", "real", "even"])
def test_displacement_symmetry(symmetry):
    x, _, taus = problem((1, 1, 5))
    if symmetry in ("time_reversal", "even"):
        for a in (x.o, x.v, x.eo, x.ev, x.kernel):
            if symmetry == "time_reversal":
                a[0] = a[0].real
                a[[-1, -2]] = a[[1, 2]].conj()
            else:
                a[[-1, -2]] = a[[1, 2]]
    if symmetry == "real":
        for a in (x.o, x.v, x.kernel):
            a[:] = a.real
    z = convolution.solve_cores(x, taus)
    if symmetry == "time_reversal":
        np.testing.assert_allclose(z, z[[0, 4, 3, 2, 1]].conj(), atol=1e-13, rtol=0)
    if symmetry == "even":
        # Make the sufficient condition exact even if eigh rounds partners differently.
        z[[-1, -2]] = z[[1, 2]]
    if symmetry == "real":
        z = z.real
    ex = sosex.prepare(x, z, taus)
    terms = np.array([filtered(x, z, taus, 2, displacement=r) for r in range(5)])
    np.testing.assert_allclose(
        [ex._term(r, 2) for r in range(5)], terms.real, atol=1e-13, rtol=0
    )
    if symmetry in ("real", "even"):
        assert ex.pairable
        expected = terms[1].conj() if symmetry == "real" else terms[1]
        assert abs(terms[-1] - expected) < 1e-13
    else:
        assert not ex.pairable
        assert abs(terms[1].real - terms[-1].real) > 1e-7


@pytest.mark.parametrize("bounds", [True, "gram"])
def test_half_period_and_paired_shells(bounds):
    x, z, taus = problem((1, 2, 6))
    x.o, x.v, x.kernel = x.o.real, x.v.real, x.kernel.real
    ex = sosex.prepare(x, z.real, taus, bounds=bounds)
    assert ex.pairable
    direct = np.array([filtered(x, z.real, taus, r) for r in range(4)])
    np.testing.assert_allclose(
        ex.shells(workers=2).cumsum(), direct, atol=1e-13, rtol=0
    )
    assert np.all(np.abs(direct - direct[-1]) <= ex.bounds() + 1e-13)
    with pytest.raises(ValueError, match="workspace_bytes"):
        ex.shells(workspace_bytes=0)


def test_gamma_spin_and_sign():
    one = np.ones((1, 1, 1))
    x = Factors((1, 1, 1), np.zeros((1, 1)), np.ones((1, 1)), one, one, one)
    z = np.full((1, 1, 1, 1, 1), -0.25)
    assert sosex.exchange(x, z, [0]) == pytest.approx(0.125, abs=1e-14)


def check_fft_precision(x, cores, taus):
    xp = x.xp
    default = sosex.prepare(x, cores, taus)
    single = sosex.prepare(x, cores, taus, fft_precision="fp32")
    assert single.fft_precision == "fp32"
    for name in ("vir_hat", "kernel_hat", "core_hat"):
        assert getattr(default, name).dtype == xp.complex128
        assert getattr(single, name).dtype == xp.complex64
    assert single.occ_hat.dtype == single.o.dtype == cores.dtype == xp.complex128
    assert single.weights.dtype == xp.float64
    shells = single.shells(block=2)
    assert shells.dtype == xp.float64
    xp.testing.assert_allclose(shells, default.shells(block=2), rtol=2e-6, atol=1e-12)
    energy = sosex.exchange(x, cores, taus, block=2, fft_precision="fp32")
    assert energy == pytest.approx(float(shells.sum()), abs=1e-14)
    reference = sosex.exchange(x, cores, taus, block=2, fft_precision="fp64")
    assert energy == pytest.approx(reference, rel=2e-6)
    for func in (sosex.prepare, sosex.exchange):
        with pytest.raises(ValueError, match="fft_precision"):
            func(x, cores, taus, fft_precision="fp16")


def test_fft_precision():
    check_fft_precision(*problem((1, 2, 3)))


def check_cancelling_core(xp):
    # With identical sample rows, the large rank-one part is exactly null.
    # Storing the core in FP32 erases both -1/4 diagonal corrections.
    a = xp.ones((1, 2, 1))
    x = Factors((1, 1, 1), xp.zeros((1, 1)), xp.ones((1, 1)), a, a, xp.eye(2)[None], xp)
    z = xp.array([[-1e8 - 0.25, 1e8], [1e8, -1e8 - 0.25]]).reshape(1, 1, 2, 1, 2)
    ref = sosex.prepare(x, z, [0], bounds="gram")
    with pytest.warns(RuntimeWarning, match="FP32 cancellation.*FP64"):
        guarded = sosex.prepare(x, z, [0], bounds="gram", fft_precision="fp32")
    assert guarded.fft_precision == "fp64"
    xp.testing.assert_array_equal(guarded.shells(), ref.shells())
    xp.testing.assert_array_equal(guarded.bounds(), ref.bounds())
    with pytest.warns(RuntimeWarning, match="FP32 cancellation"):
        assert sosex.exchange(x, z, [0], fft_precision="fp32") == 0.5


def test_cancelling_core():
    check_cancelling_core(np)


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


def test_gram_bound_against_explicit_right_transitions():
    x, cores, _ = problem((1, 2, 5))
    taus = np.array([0.15, 0.68])
    n, p, _ = x.o.shape
    m = len(taus)
    fast = sosex.prepare(x, cores, taus, bounds=True)
    tight = sosex.prepare(x, cores, taus, bounds="gram")
    norms = np.zeros((m, p))
    for q, block in enumerate(cores):
        ka = x.diff[:, x.diff[0, q]]
        gap = x.ev[ka, None, :] - x.eo[:, :, None]
        rho = np.einsum("kpi,kpa->kiap", x.o, x.v[ka].conj())
        w = np.einsum("tkia,kiap->kiatp", np.exp(-taus[:, None, None, None] * gap), rho)
        y = block.reshape(m * p, m * p) @ w.reshape(-1, m * p).conj().T
        norms += np.linalg.norm(y, axis=1).reshape(m, p)
    vir = np.fft.ifftn(tight.vir_hat.reshape(*x.mesh, m, p, p), axes=(0, 1, 2)) * n
    b = abs(vir.reshape(n, m, p, p)).max(axis=0)
    c = np.linalg.norm(x.o, axis=2).max(axis=0)
    d = np.linalg.norm(x.v, axis=2).max(axis=0)
    weight = np.einsum(
        "tsi,s,ps,p,ti->tip", b, c, abs(x.kernel).sum(axis=0), d, norms
    ) / (2 * n**1.5)
    np.testing.assert_allclose(
        tight.error_weight, np.minimum(fast.error_weight, weight), rtol=1e-11
    )
    shells = tight.shells()
    assert np.all(abs(shells.cumsum() - shells.sum()) <= tight.bounds() + 1e-12)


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
