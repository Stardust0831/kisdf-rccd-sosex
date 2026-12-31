"""Check the CuPy path against an independent dense CPU calculation."""

import numpy as np
import pytest
from test_convolution import system
from test_sosex import check_cancelling_core, check_fft_precision, problem

from kisdf_rccd import convolution, sosex, sosex_local
from kisdf_rccd.direct import closed, energies
from kisdf_rccd.isdf import Factors

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def cp():
    cp = pytest.importorskip("cupy", exc_type=ImportError)
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA unavailable ({exc})")
    if not available:
        pytest.skip("No CUDA device")
    return cp


def on_gpu(x, cp):
    arrays = x.eo, x.ev, x.o, x.v, x.kernel
    return Factors(x.mesh, *map(cp.asarray, arrays), xp=cp)


def test_cupy_complex_sosex(cp):
    rng = np.random.default_rng(103)

    def orbitals():
        return (rng.normal(size=(3, 2, 1)) + 1j * rng.normal(size=(3, 2, 1))) / 3

    mesh = (3, 1, 1)
    kernel = np.tile(np.eye(2, dtype=complex), (3, 1, 1))
    arrays = (np.zeros((3, 1)), np.ones((3, 1)), orbitals(), orbitals(), kernel)
    cpu = Factors(mesh, *arrays)
    gpu = on_gpu(cpu, cp)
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


def test_galerkin(cp, tmp_path):
    x = system()
    gpu = on_gpu(x, cp)
    taus = [0.08, 0.7]
    actual = convolution.moments(gpu, 0.73, order=2)
    assert isinstance(actual, cp.ndarray)
    np.testing.assert_allclose(
        actual.get(), convolution.moments(x, 0.73, order=2), rtol=0, atol=1e-11
    )
    cpu_blocks = convolution.iter_solve(x, taus, diagnostics=True)
    gpu_blocks = convolution.iter_solve(gpu, cp.asarray(taus), diagnostics=True)
    for ref, block in zip(cpu_blocks, gpu_blocks, strict=True):
        assert (block.q, block.rank) == (ref.q, ref.rank)
        for attr in ("energy", "residual_norm", "interaction_norm"):
            assert type(getattr(block, attr)) is float
            assert abs(getattr(block, attr) - getattr(ref, attr)) < 1e-11
        np.testing.assert_allclose(
            block.dense(gpu).get(), ref.dense(x), rtol=0, atol=1e-11
        )
    path = tmp_path / "cores.npy"
    np.save(path, convolution.solve_cores(x, taus))
    saved = np.load(path, mmap_mode="r")
    cores = convolution.solve_cores(gpu, taus)
    np.testing.assert_allclose(cores.get(), saved, rtol=0, atol=1e-11)
    args = taus, 2, (5, 0, 2), (1, 1, 0)
    expected = convolution.core_element(x, saved, *args)
    for z in (saved, cores):
        assert abs(complex(convolution.core_element(gpu, z, *args)) - expected) < 1e-11


def test_exchange_shells(cp):
    x = system((1, 2, 5))
    gpu = on_gpu(x, cp)
    taus = [0, 0.65]
    cores = convolution.solve_cores(x, taus)
    cpu = (x, cores, taus)
    cuda = (gpu, cp.asarray(cores), taus)
    ref = sosex.prepare(*cpu, bounds=True)
    actual = sosex.prepare(*cuda, bounds=True)
    # Independent accumulation for the (1, 2, 5) mesh in C order.
    power = np.zeros((3, *ref.error_weight.shape))
    np.add.at(power, [0, 1, 2, 2, 1, 1, 1, 2, 2, 1], abs(ref.occ_hat) ** 2)
    expected = [
        (np.sqrt(power[r + 1 :].sum(axis=0)) * ref.error_weight).sum() for r in range(3)
    ]
    np.testing.assert_allclose(actual.bounds().get(), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(ref.bounds(), expected, atol=1e-12, rtol=0)
    gram = sosex.prepare(*cpu, bounds="gram").bounds()
    np.testing.assert_allclose(
        sosex.prepare(*cuda, bounds="gram").bounds().get(), gram, atol=1e-11, rtol=1e-11
    )
    assert np.all(gram <= np.asarray(expected) + 1e-12)
    np.testing.assert_allclose(
        actual.shells(block=2, workers=2).get(), ref.shells(), atol=1e-11, rtol=0
    )
    for radius in (None, 1, 0):
        assert abs(sosex.exchange(*cuda, radius) - sosex.exchange(*cpu, radius)) < 1e-11
    independent = sosex.prepare(gpu, convolution.solve_cores(gpu, taus), taus)
    np.testing.assert_allclose(
        independent.shells().get(), ref.shells(), atol=1e-11, rtol=0
    )
    assert (
        abs(
            sosex_local.exchange(*cuda, radius=1) - sosex_local.exchange(*cpu, radius=1)
        )
        < 1e-11
    )


def test_fft_precision(cp):
    x = on_gpu(system((1, 2, 3)), cp)
    taus = [0.0, 0.65]
    check_fft_precision(x, convolution.solve_cores(x, taus), taus)


def test_cancelling_core(cp):
    check_cancelling_core(cp)


@pytest.mark.parametrize(
    "mesh,real", [((1, 2, 5), False), ((2, 3, 6), True), ((3, 3, 4), False)]
)
@pytest.mark.parametrize("precision,atol", [("fp64", 1e-13), ("fp32", 2e-8)])
def test_displacement_batches(cp, mesh, real, precision, atol):
    x, z, taus = problem(mesh)
    if real:
        x.o, x.v, x.kernel, z = x.o.real, x.v.real, x.kernel.real, z.real
    cuda = on_gpu(x, cp), cp.asarray(z), taus
    for bounds in (True, "gram"):
        ex = sosex.prepare(*cuda, bounds=bounds, fft_precision=precision)
        assert ex.pairable == real
        ref = cp.zeros(max(mesh) // 2 + 1)
        for i, radius in enumerate(sosex._distances(mesh)):
            ref[radius] += ex._term(i, 2)
        before = ex.bounds()
        for budget in (1, 90_000, 1 << 24):
            actual = ex.shells(block=2, workspace_bytes=budget)
            cp.testing.assert_allclose(actual, ref, rtol=0, atol=atol)
            cp.testing.assert_allclose(actual.sum(), ref.sum(), rtol=0, atol=atol)
            cp.testing.assert_allclose(
                ex.shells(1, workspace_bytes=budget), ref[:2], rtol=0, atol=atol
            )
        cp.testing.assert_array_equal(before, ex.bounds())


def test_vanishing_transfers(cp):
    o = np.tile([1, 0, 0, 1], 3).reshape(6, 2, 1).astype(complex)
    e = np.ones((6, 1))
    x = Factors((6, 1, 1), -0.4 * e, 0.5 * e, o, 1 - o, np.tile(np.eye(2), (6, 1, 1)))
    x.kernel[1] = 0
    gpu = on_gpu(x, cp)
    blocks = list(convolution.iter_solve(gpu, [0, 1], diagnostics=True))
    assert [b.rank for b in blocks] == [0, 0, 0, 2, 0, 2]
    for b in blocks:
        if b.rank == 0:
            assert b.energy == 0 and not cp.any(b.core)
    assert blocks[1].residual_norm == blocks[1].interaction_norm == 0
    np.testing.assert_allclose(
        convolution.solve_cores(gpu, [0, 1]).get(),
        convolution.solve_cores(x, [0, 1]),
        atol=1e-11,
        rtol=0,
    )


def test_large_terms_preserve_fp64_reduction(cp):
    x, z, taus = problem((2, 3, 6))
    ex = sosex.prepare(on_gpu(x, cp), cp.asarray(z * 1e8), taus)
    reference = cp.zeros(4)
    for r, shell in enumerate(sosex._distances(x.mesh)):
        reference[shell] += ex._term(r, 3)
    cp.testing.assert_array_equal(ex.shells(), reference)


@pytest.fixture
def bloch_pairs():
    from kisdf_rccd.systems import crystal

    mesh = (3, 1, 1)
    mf = crystal("Si", "szv", 1, grid=9)
    mf.kpts = mf.cell.make_kpts(mesh)
    rng = np.random.default_rng(915)
    n = mf.cell.nao
    no = mf.cell.nelectron // 2
    # Independent complex rotations on the two time-reversed partners.
    mf.mo_coeff = np.array(
        [
            np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
            for _ in mf.kpts
        ]
    )
    mf.mo_occ = np.tile(np.where(np.arange(n) < no, 2, 0), (len(mf.kpts), 1))
    mf.mo_energy = np.tile(np.arange(n, dtype=float), (len(mf.kpts), 1))
    return mf, mesh


@pytest.mark.parametrize("weighted_fit", [False, True])
def test_build_complex_bloch_pairs(cp, bloch_pairs, weighted_fit):
    from kisdf_rccd import isdf

    mf, mesh = bloch_pairs
    no = mf.cell.nelectron // 2
    coords = mf.cell.get_uniform_grids()
    mo = np.asarray(mf.cell.eval_gto("PBCGTOval", coords, kpts=mf.kpts)) @ mf.mo_coeff
    o, v = mo[:, :, :no], mo[:, :, no:]
    ids = isdf.select(o, v, 10)
    x = Factors.build(mf, mesh, len(ids), cp, weighted_fit=weighted_fit)
    np.testing.assert_allclose(x.o.get(), o[:, ids], atol=1e-12, rtol=0)
    np.testing.assert_allclose(x.v.get(), v[:, ids], atol=1e-12, rtol=0)
    energies = (mf.mo_energy[:, :no], mf.mo_energy[:, no:]) if weighted_fit else None
    ka = isdf.shift(mesh, np.arange(len(o)), 1)
    z = isdf.fit(o, v, ids, ka, np, energies=energies)
    reference = isdf.project(mf.cell, coords, z, mf.kpts[1], np)
    np.testing.assert_allclose(x.kernel[1].get(), reference, atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(
        x.kernel[2].get(), reference.conj(), atol=1e-9, rtol=1e-10
    )


def test_weighted_fit_gram_and_single_fft(cp, bloch_pairs):
    mf, mesh = bloch_pairs
    x = Factors.build(mf, mesh, 10, cp, weighted_fit=True)
    taus = convolution.shared_taus(x, 2)
    cores = convolution.solve_cores(x, taus)
    ref = sosex.prepare(x, cores, taus, bounds="gram")
    single = sosex.prepare(x, cores, taus, bounds="gram", fft_precision="fp32")
    assert single.error_weight.dtype == cp.float64
    cp.testing.assert_allclose(single.bounds(), ref.bounds(), rtol=1e-12)
    cp.testing.assert_allclose(single.shells(), ref.shells(), rtol=2e-6, atol=1e-12)
