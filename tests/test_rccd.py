"""Run with python -m pytest. Slow tests use periodic SCF."""

import numpy as np
import pytest
from pyscf import gto, mp, scf

from kisdf_rccd.compressed import projected, trace_energy, woodbury
from kisdf_rccd.direct import casida, closed, energies, iterate, molecular, residual
from kisdf_rccd.isdf import Factors


def check_block(d, b, k):
    t = closed(d, b)
    e, x = energies(t, b, k)
    assert residual(d, b, t) < 1e-13
    assert abs(e - casida(d, b)) < 1e-13
    ti = iterate(d, b)
    assert abs(e - energies(ti, b, k)[0]) < 1e-13
    assert np.linalg.norm(t - ti) < 1e-13
    assert np.linalg.eigvalsh(t)[0] > -1
    return e, x


@pytest.mark.parametrize(
    "atom",
    [
        "O 0 0 0; H .7586 0 .5043; H -.7586 0 .5043",
        "N 0 0 0; N 0 0 1.098",
        "Li 0 0 0; H 0 0 1.596",
        "He 0 0 0",
        "H 0 0 0; H 0 0 .7414",
    ],
)
def test_molecule(atom):
    mol = gto.M(atom=atom, basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    d, b, k = molecular(mf)
    e, x = check_block(d, b, k)
    second = energies(-b / (d[:, None] + d), b, k)
    ref = mp.MP2(mf).run(with_t2=False)
    assert abs(second[0] - 2 * ref.e_corr_os) < 1e-13
    assert abs(second[1] - (ref.e_corr_ss - ref.e_corr_os)) < 1e-13
    if mol.nelectron == 2:
        assert abs(x + 0.5 * e) < 1e-14


def test_casida_weak_coupling():
    # Rationalized one-mode energy for a unit gap.
    b = 1e-12
    expected = -((b / (np.sqrt(1 + 2 * b) + 1)) ** 2)
    actual = casida(np.ones(1), np.array([[b]]))
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)


def test_stability_and_zero_coupling():
    d = np.array([0.25, 2.0, 4.0])
    b = np.zeros((3, 3))
    assert np.linalg.norm(closed(d, b)) == 0
    e, f = woodbury(d, b[:, :1])
    assert e == 0 and f.shape == (3, 0)
    with pytest.raises(ValueError, match="gap"):
        closed(d - 0.25, b)
    with pytest.raises(ValueError, match="Unstable"):
        closed(d, -np.eye(3))


def test_cayley_woodbury_and_projection():
    rng = np.random.default_rng(8)
    u = (rng.normal(size=(36, 6)) + 1j * rng.normal(size=(36, 6))) / 12
    b = u @ u.conj().T
    for d in (np.full(36, 1.2), np.linspace(0.1, 2.0, 36)):
        t = closed(d, b)
        e, _ = check_block(d, b, b / 2)
        log, f = woodbury(d, u, nw=48)
        a = projected(d, u)
        assert abs(log - e) < 1e-11
        err = np.linalg.norm(t + f @ f.conj().T)
        alt = np.linalg.norm(t + a @ a.conj().T)
        if np.ptp(d) == 0:
            assert max(err, alt) < 1e-13
        else:
            assert 1e-4 < err < alt
            # Adding rational Krylov probes should recover the missing directions.
            q = np.linalg.qr(
                np.hstack([u / (d[:, None] + s) for s in (0, 0.1, 0.5, 2, 10)])
            )[0]
            _, improved = woodbury(d, u, nw=48, probe=q)
            assert np.linalg.norm(t + improved @ improved.conj().T) < err / 100
            assert abs(trace_energy(u, improved) - e) < abs(trace_energy(u, f) - e)


def test_complex_exchange_fft():
    """A non-self-inverse q, no real-orbital or inversion gauge assumed."""
    rng = np.random.default_rng(36)

    def rand(*shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / 3

    mesh = (3, 2, 1)
    nk, p, no, nv = 6, 5, 2, 3
    o, v = rand(nk, p, no), rand(nk, p, nv)
    z = rand(nk, p, p)
    kernel = z @ z.conj().swapaxes(1, 2)
    x = Factors(mesh, np.zeros((nk, no)), np.ones((nk, nv)), o, v, kernel)
    for q in (0, 2, 5):
        d, u = x.transitions(q)
        b = u @ u.conj().T
        k = x.dense_exchange(q)
        e, ex = check_block(d, b, k)
        _, f = woodbury(d, u, nw=40)
        assert np.linalg.norm(closed(d, b) + f @ f.conj().T) < 1e-13
        assert abs(e - trace_energy(u, f)) < 1e-13
        assert abs(ex - x.sosex(q, f)) < 1e-13
        assert abs(ex - x.sosex(q, f, legacy=True)) < 1e-13


def test_separated_polarizability():
    rng = np.random.default_rng(7)

    def rand(*shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / 4

    o, v, z = rand(3, 7, 3), rand(3, 7, 5), rand(3, 7, 7)
    eo = -np.tile([0.06, 0.7, 8.0], (3, 1))
    ev = np.tile([0.05, 0.7, 1.0, 2.0, 5.0], (3, 1))
    x = Factors((3, 1, 1), eo, ev, o, v, z @ z.conj().swapaxes(1, 2))
    d, u = x.transitions(1)
    c = x.root(1)
    for w in (0.0, 0.15, 4.0, 100.0):
        pi = -c.conj().T @ x.polarizability(1, w) @ c
        ref = u.conj().T @ ((2 * d / (d * d + w * w))[:, None] * u)
        np.testing.assert_allclose(pi, ref, atol=1e-13, rtol=1e-13)
    e, et, f = x.compressed(1, nw=20)
    e0, et0, f0 = x.compressed(1, nw=20, separate=False)
    assert (
        max(
            abs(e - e0),
            abs(et - et0),
            np.linalg.norm(f @ f.conj().T - f0 @ f0.conj().T),
        )
        < 1e-13
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", ["LiH", "Si"])
def test_periodic_gdf(name, tmp_path):
    from pyscf.pbc import df
    from pyscf.pbc.mp import kmp2

    from kisdf_rccd.reference import blocks
    from kisdf_rccd.systems import orbitals

    mf = orbitals(name, "szv", 2, tmp_path)
    mf.with_df = df.GDF(mf.cell, mf.kpts).build()
    ref, _ = kmp2.kernel(kmp2.KMP2(mf), mf.mo_energy, mf.mo_coeff, with_t2=False)
    second = []
    x = Factors.build(mf, (2, 2, 2), 8 * mf.cell.nao)
    errors = []
    for q, (d, b, k) in enumerate(blocks(mf)):
        e, ex = check_block(d, b, k)
        gap, u = x.transitions(q)
        log, f = woodbury(gap, u, nw=48)
        t = closed(gap, u @ u.conj().T)
        assert abs(log - np.vdot(u @ u.conj().T, t).real / 2) < 1e-12
        assert np.linalg.norm(t + f @ f.conj().T) < 0.03
        errors.append((log - e, x.sosex(q, f) - ex))
        second.append(energies(-b / (d[:, None] + d), b, k))
    direct, exchange = np.mean(second, axis=0)
    assert abs(direct - 2 * ref.e_corr_os) < 1e-13
    assert abs(exchange - (ref.e_corr_ss - ref.e_corr_os)) < 1e-13
    assert np.all(np.abs(np.mean(errors, axis=0)) < [1e-3, 5e-4])


@pytest.mark.slow
def test_nonreal_q_against_pyscf_fftdf():
    """At a non-TRIM, compare individual complex elements, including Umklapp."""
    from pyscf.pbc import dft

    from kisdf_rccd.systems import crystal

    mesh = (3, 1, 1)
    cell = crystal("LiH", "szv", 1).cell
    kp = cell.make_kpts(mesh)
    mf = dft.KRKS(cell, kp, xc="pbe")
    mf.grids = dft.gen_grid.UniformGrids(cell)
    mf.kernel()
    assert mf.converged
    x = Factors.build(mf, mesh, 18)
    o = np.asarray(mf.mo_coeff)[:, :, :2]
    v = np.asarray(mf.mo_coeff)[:, :, 2:]
    for q in (1, 2):
        _, u = x.transitions(q)
        b, k = u @ u.conj().T, x.dense_exchange(q)
        i, j = 2, 0
        a, c = (i + q) % 3, (j + q) % 3
        direct = mf.with_df.ao2mo(
            (v[a], o[i], o[j], v[c]), kp[[a, i, j, c]], compact=False
        )
        exchange = mf.with_df.ao2mo(
            (v[c].conj(), o[i], v[a], o[j].conj()), kp[[-c, i, a, -j]], compact=False
        )
        np.testing.assert_allclose(b[4:, :2], 2 * direct / 3, atol=1e-7, rtol=0)
        np.testing.assert_allclose(k[4:, :2], exchange / 3, atol=1e-7, rtol=0)
