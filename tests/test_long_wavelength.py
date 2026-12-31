"""Independent FFTDF, shifted-band and dense exchange checks on CPU and CUDA."""

import numpy as np
import pytest

from kisdf_rccd import convolution, sosex
from kisdf_rccd.direct import closed, energies
from kisdf_rccd.isdf import Factors, active_occupied
from kisdf_rccd.long_wavelength import _overlap, crossed_exchange, optical_limit
from kisdf_rccd.scan import correlation
from kisdf_rccd.systems import crystal


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def xp(request):
    if request.param == "cpu":
        return np
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("No GPU")
    return cp


@pytest.fixture(scope="module")
def lih():
    mf = crystal("LiH", "szv", 2, 15)
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.slow
def test_core_selection(lih):
    for bad in (-1, 2, 0.5, True, [1]):
        with pytest.raises(ValueError, match="frozen"):
            active_occupied(lih, bad)
    assert active_occupied(lih, np.int64(1)) == slice(1, 2)


@pytest.mark.slow
def test_frozen_reference(lih):
    from kisdf_rccd.reference import benchmark

    result = benchmark(lih.copy(), frozen=1)
    np.testing.assert_allclose(result["gdf"][2:], result["kmp2"], atol=1e-13, rtol=0)
    assert abs(result["gdf"][0] - result["krpa"]) < 1e-12


@pytest.mark.slow
def test_frozen_fftdf(xp):
    # Two momenta, one active occupied and one virtual per k.
    mf = crystal("LiH", "szv", 1, 19)
    mesh = (2, 1, 1)
    mf.kpts = mf.cell.make_kpts(mesh)
    mf.kernel()
    assert mf.converged
    kpts = mf.kpts
    coeff = np.asarray(mf.mo_coeff)
    o, v = coeff[:, :, 1:2], coeff[:, :, 2:]
    x = Factors.build(mf, mesh, 4, xp, frozen=1)
    assert x.o.shape[2] == x.v.shape[2] == 1
    taus = [0.0]
    cores = convolution.solve_cores(x, taus)
    exact = []
    for q, block in enumerate(convolution.iter_solve(x, taus)):
        b = np.empty((2, 2), complex)
        k = np.empty_like(b)
        for i, j in np.ndindex(2, 2):
            a, c = (i + q) % 2, (j + q) % 2
            b[i, j] = mf.with_df.ao2mo(
                (v[a], o[i], o[j], v[c]), kpts[[a, i, j, c]], compact=False
            ).item()
            k[i, j] = (
                mf.with_df.ao2mo(
                    (v[c].conj(), o[i], v[a], o[j].conj()),
                    kpts[[c, i, a, j]],
                    compact=False,
                ).item()
                / 2
            )
        gap = np.asarray(mf.mo_energy)[[q, 1 - q], 2] - np.asarray(mf.mo_energy)[:, 1]
        ref = energies(closed(gap, b), b, k)
        exact.append(ref[1])
        d, u = x.transitions(q)
        fitted = u @ u.conj().T
        pair = energies(closed(d, fitted, xp), fitted, x.dense_exchange(q), xp)
        e, et, f = x.compressed(q, nw=48)
        values = [float(y) for y in (*pair, e, et, x.sosex(q, f), block.energy)]
        np.testing.assert_allclose(
            values, [*ref, ref[0], ref[0], ref[1], ref[0]], atol=1e-13, rtol=0
        )
    shells = sosex.prepare(x, cores, taus).shells()
    assert abs(float(shells.sum()) - np.mean(exact)) < 1e-13


def test_exchange_vertex(xp):
    rng = np.random.default_rng(18)

    def random(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / 4

    nk, no, nv = 5, 2, 3
    cross = random((3, nk, no, nv))
    f = random((nk * no * nv, 7))
    x = Factors(
        (nk, 1, 1), None, None, np.empty((nk, 1, no)), np.empty((nk, 1, nv)), None, xp
    )
    for q in (0, 2):
        k = np.zeros((nk, no, nv, nk, no, nv), complex)
        for i in range(nk):
            j = (-i - q) % nk
            k[i, :, :, j] = (
                np.einsum("dib,dja->iajb", cross[:, i], cross[:, j].conj()) / 6
            )
        k = k.reshape(len(f), len(f))
        ref = np.vdot(k, f @ f.conj().T).real / 2
        assert abs(float(crossed_exchange(x, q, xp.asarray(f), cross)) - ref) < 1e-13


@pytest.mark.slow
def test_defaults(lih, xp):
    args = (lih, 2, 4, False, xp)
    baseline = correlation(*args)
    zero = correlation(*args, frozen=0, q0=False)
    for old, new in zip(baseline["rows"], zero["rows"], strict=True):
        assert (old["d"], old["dt"], old["cuts"][0.0]["x"]) == (
            new["d"],
            new["dt"],
            new["cuts"][0.0]["x"],
        )


@pytest.fixture(scope="module")
def silicon():
    mf = crystal("Si", "szv", 2, 25, lattice=5.44)
    mf.kernel()
    assert mf.converged
    return mf


@pytest.fixture(scope="module")
def probes(silicon):
    return [optical_limit(silicon, (2,) * 3, step=h) for h in (4e-3, 2e-3, 1e-3)]


@pytest.mark.slow
def test_projector(silicon, probes):
    np.testing.assert_allclose(
        _overlap(silicon.cell, silicon.kpts, np.zeros(3)),
        silicon.get_ovlp(),
        rtol=0,
        atol=1e-7,
    )
    for field in ("head", "exx"):
        a, b, c = [getattr(r, field) for r in probes]
        assert np.linalg.norm(c - b) < 0.34 * np.linalg.norm(b - a)
    head = probes[-1].head.reshape(3, -1)
    metric = head @ head.conj().T
    np.testing.assert_allclose(
        metric, np.eye(3) * metric.trace() / 3, rtol=0, atol=1e-6
    )
    assert probes[-1].exx.min() > 0


@pytest.mark.slow
def test_frozen_optical_energy(silicon, probes):
    result = correlation(silicon, 2, 4, False, np, frozen=1, q0=True)
    assert result["frozen"] == 1
    assert abs(result["exx_shift"] - probes[-1].exx.mean()) < 1e-10
    zero = result["rows"][0]
    assert zero["d"] < zero["d_bare"]
    assert np.isfinite(zero["cuts"][0.0]["x"])
    x = Factors.build(silicon, (2,) * 3, 32, frozen=1)
    for column, (energy, _, _) in zip(
        probes[-1].head, result["directions"], strict=True
    ):
        expected, _, _ = x.compressed(0, head=column[:, 1:])
        assert abs(expected - energy) < 1e-12


@pytest.mark.slow
def test_optical_response(silicon, probes, xp):
    x = Factors.build(silicon, (2,) * 3, 32, xp)
    d, u = x.transitions(0)
    for column in probes[-1].head:
        a = xp.column_stack((u, xp.asarray(column).ravel()))
        pi = a.conj().T @ ((2 / d)[:, None] * a)
        assert float(xp.linalg.norm(pi - pi.conj().T)) < 1e-12
        assert float(xp.linalg.eigvalsh(pi).min()) > -1e-12
        b = a @ a.conj().T
        t = closed(d, b, xp)
        e, _, _ = x.compressed(0, nw=64, head=column)
        assert abs(float(e - xp.vdot(b, t).real / 2)) < 1e-13
