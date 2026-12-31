"""Explicit-spin molecular and periodic comparisons in Hartree."""

import numpy as np
import pytest
from pyscf import dft, gto, mp, scf
from pyscf.pbc import dft as pbc_dft
from pyscf.pbc import gto as pbc_gto

from kisdf_rccd import convolution, sosex, sosex_local
from kisdf_rccd.direct import (
    casida,
    closed,
    energies,
    molecular,
    residual,
    spin_components,
)
from kisdf_rccd.isdf import Factors
from kisdf_rccd.systems import crystal


def solve(d, b, k):
    t = closed(d, b)
    e, x = energies(t, b, k)
    assert residual(d, b, t) <= 1e-13
    assert abs(e - casida(d, b)) <= 1e-13
    return np.array([e, x])


@pytest.mark.parametrize(
    "atom",
    ["O 0 0 0; H .757 0 .586; H -.757 0 .586", "N 0 0 0; N 0 0 1.098", "He 0 0 0"],
)
@pytest.mark.parametrize("ks", [False, True])
def test_restricted_limit(atom, ks):
    mol = gto.M(atom=atom, basis="def2-svp", verbose=0)
    mf = (dft.RKS(mol, xc="pbe") if ks else scf.RHF(mol)).run(conv_tol=1e-12)
    assert mf.converged
    expected = solve(*molecular(mf))
    actual = solve(*molecular(mf.to_uks() if ks else mf.to_uhf()))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("atom,charge", [("H 0 0 0", 0), ("H 0 0 0; H 0 0 1.0584", 1)])
@pytest.mark.parametrize("ks", [False, True])
def test_one_electron(atom, charge, ks):
    mol = gto.M(atom=atom, basis="def2-svp", spin=1, charge=charge, verbose=0)
    mf = dft.UKS(mol, xc="pbe") if ks else scf.UHF(mol)
    mf.kernel()
    assert mf.converged
    d, b, k = molecular(mf)
    assert len(d) == mol.nao - 1
    e, x = solve(d, b, k)
    assert e < -1e-3 and abs(e + x) <= 1e-14


@pytest.mark.parametrize(
    "atom,spin",
    [
        ("O 0 0 0; H 0 0 .9697", 1),
        ("O 0 0 0; O 0 0 1.2075", 2),
        ("N 0 0 0; H .799 0 .647; H -.799 0 .647", 1),
    ],
)
def test_ump2(atom, spin):
    mol = gto.M(atom=atom, spin=spin, basis="def2-svp", verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    d, b, k = molecular(mf)
    solve(d, b, k)
    na, nb = (n * (mol.nao - n) for n in mol.nelec)
    assert len(d) == na + nb and na != nb
    assert (
        np.linalg.norm(b[:na, na:]) > 0
        and not k[:na, na:].any()
        and not k[na:, :na].any()
    )
    pt = mp.UMP2(mf)
    pt.kernel(with_t2=False)
    prediction = spin_components(-b / (d[:, None] + d), b, k, na)
    np.testing.assert_allclose(
        prediction, [pt.e_corr_ss, pt.e_corr_os], rtol=0, atol=1e-13
    )


def dense(x):
    result = []
    for q in range(len(x.kernel)):
        d, u = x.transitions(q)
        b = u @ u.conj().T
        result.append(solve(d, b, x.dense_exchange(q)))
    return np.mean(result, axis=0)


def compact(x, nodes):
    blocks = list(convolution.iter_solve(x, nodes))
    cores = x.xp.stack([block.core for block in blocks]).reshape(
        len(x.kernel), len(nodes), len(x.kernel[0]), len(nodes), -1
    )
    prepared = sosex.prepare(x, cores, nodes, bounds="gram")
    shells = prepared.shells()
    assert abs(float(shells[1:].sum())) <= float(prepared.bounds()[0]) + 1e-13
    return np.array([np.mean([b.energy for b in blocks]), float(shells.sum())])


def test_frozen_open_shell():
    # Five minimal-basis orbitals, three alpha and two beta occupations.
    mol = gto.M(
        atom="H 0 0 0; H .8 0 0; H 0 1 0; H 0 0 1.2; H 1 1 .7",
        basis="sto-3g",
        spin=1,
        verbose=0,
    )
    mf = scf.UHF(mol)
    rng = np.random.default_rng(31)
    orth = np.linalg.cholesky(mf.get_ovlp()).T
    mf.mo_coeff = np.array(
        [
            np.linalg.solve(orth, np.linalg.qr(rng.normal(size=(5, 5)))[0])
            for _ in range(2)
        ]
    )
    mf.mo_occ = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
    mf.mo_energy = np.tile(np.arange(5.0), (2, 1))
    d, b, k = molecular(mf)
    # Drop two alpha and three beta core excitations from the full ERIs.
    keep = [2, 3, 4, 5, 9, 10, 11]
    sub = np.ix_(keep, keep)
    ref = solve(d[keep], b[sub], k[sub])
    np.testing.assert_allclose(solve(*molecular(mf, frozen=1)), ref, atol=1e-13, rtol=0)
    x = Factors.build(mf, (1, 1, 1), 7, frozen=1, weighted=True, weighted_fit=True)
    assert [c.o.shape[-1] for c in x.channels] == [2, 1]
    np.testing.assert_allclose(dense(x), ref, atol=1e-13, rtol=0)
    np.testing.assert_allclose(compact(x, [0.0]), ref, atol=1e-13, rtol=0)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["LiH", "Si"])
def test_restricted_crystal(name):
    mesh = (2, 1, 1)
    mf = crystal(name, "szv", 1, grid=13)
    mf.kpts = mf.cell.make_kpts(mesh)
    mf.kernel()
    assert mf.converged
    r, u = [Factors.build(ref, mesh, 8, weighted_fit=True) for ref in (mf, mf.to_uks())]
    np.testing.assert_allclose(dense(u), dense(r), rtol=0, atol=1e-13)
    np.testing.assert_allclose(compact(u, [0.0]), compact(r, [0.0]), rtol=0, atol=1e-13)


@pytest.fixture(scope="module")
def hydrogen_cell():
    mesh = (2, 1, 1)
    cell = pbc_gto.M(
        atom="H 0 0 0; H .79 .1 0; H 1.8 1.36 .48",
        a=np.diag([4.4, 4.7, 4.9]),
        basis="gth-szv",
        pseudo="gth-pbe",
        mesh=[15] * 3,
        spin=1,
        verbose=0,
    )
    mf = pbc_dft.KUKS(cell, cell.make_kpts(mesh), xc="pbe")
    mf.nelec = (4, 2)
    mf.grids = pbc_dft.gen_grid.UniformGrids(cell)
    mf.chkfile = None
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    return mf, mesh


def hydrogen_factors(system, xp):
    mf, mesh = system
    return Factors.build(mf, mesh, 6, xp, weighted=True, weighted_fit=True)


@pytest.mark.slow
def test_periodic_uks(hydrogen_cell):
    x = hydrogen_factors(hydrogen_cell, np)
    assert [c.o.shape[-1] for c in x.channels] == [2, 1]
    nodes = convolution.shared_taus(x, 2)
    np.testing.assert_allclose(compact(x, nodes), dense(x), rtol=0, atol=1e-13)
    cores = convolution.solve_cores(x, nodes)
    t = next(convolution.iter_solve(x, nodes))
    full = t.dense(x)
    left, right = (0, 0, 1, 0), (1, 1, 0, 0)
    assert abs(full[1, 6]) > 1e-9
    assert abs(t.element(x, left, right) - full[1, 6]) < 1e-13
    assert (
        abs(convolution.core_element(x, cores, nodes, 0, left, right) - full[1, 6])
        < 1e-13
    )
    assert abs(sosex_local.exchange(x, cores, nodes, radius=1) - dense(x)[1]) < 1e-13
    mf, mesh = hydrogen_cell
    frozen = Factors.build(mf, mesh, 4, frozen=1)
    assert [c.o.shape[-1] for c in frozen.channels] == [1, 0]
    np.testing.assert_allclose(
        compact(frozen, [0.0]), dense(frozen), rtol=0, atol=1e-13
    )


@pytest.mark.gpu
@pytest.mark.slow
def test_periodic_uks_cuda(hydrogen_cell, cp):
    cpu, gpu = [hydrogen_factors(hydrogen_cell, xp) for xp in (np, cp)]
    ref = dense(cpu)
    host = compact(cpu, convolution.shared_taus(cpu, 2))
    device = compact(gpu, convolution.shared_taus(gpu, 2))
    print(
        "Periodic FP64 (dense, CPU, CUDA)", ref.tolist(), host.tolist(), device.tolist()
    )
    np.testing.assert_allclose(device, host, atol=1e-13, rtol=0)
    np.testing.assert_allclose(device, ref, atol=1e-13, rtol=0)


def spin_system(xp, empty):
    # Independent complex phases at opposite k expose shift and conjugation errors.
    rng = np.random.default_rng(583)
    n, p = (1, 3) if empty else (3, 4)

    def sample(nb):
        z = rng.normal(size=(n, p, nb))
        if not empty:
            z = z + 1j * rng.normal(size=z.shape)
        return xp.asarray(z / 4, dtype=complex)

    no = (1, 0) if empty else (2, 1)
    nv = tuple(3 - i for i in no)
    return Factors(
        (n, 1, 1),
        tuple(xp.zeros((n, i)) for i in no),
        tuple(xp.ones((n, i)) for i in nv),
        tuple(map(sample, no)),
        tuple(map(sample, nv)),
        xp.tile(xp.eye(p), (n, 1, 1)),
        xp,
    )


@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("cuda", marks=pytest.mark.gpu)]
)
@pytest.mark.parametrize("empty", [False, True])
def test_spin_compression(backend, empty, request):
    xp = np if backend == "numpy" else request.getfixturevalue("cp")
    cpu = spin_system(np, empty)
    x = spin_system(xp, empty)
    q = 0 if empty else 1
    d, u = cpu.transitions(q)
    b = u @ u.conj().T
    k = cpu.dense_exchange(q)
    ref = solve(d, b, k)
    if empty:
        assert abs(ref.sum()) < 1e-14 and ref[0] < 0
    else:
        assert np.linalg.norm(b[:6, 6:]) > 0 and not k[:6, 6:].any()
        assert np.linalg.norm(k.imag) > 0
    for separate in (True, False):
        log, trace, f = x.compressed(q, nw=48, separate=separate)
        assert abs(float(log) - ref[0]) < 1e-13 and abs(float(trace) - ref[0]) < 1e-13
        for legacy in (True, False):
            assert abs(float(x.sosex(q, f, legacy=legacy)) - ref[1]) < 1e-13
    nodes = [0.0]
    np.testing.assert_allclose(compact(x, nodes), dense(cpu), atol=1e-13, rtol=0)
    cores = convolution.solve_cores(x, nodes)
    fp32 = sosex.prepare(x, cores, nodes, fft_precision="fp32", bounds="gram")
    assert fp32.fft_precision == "fp32"
    assert abs(float(fp32.shells().sum()) - dense(cpu)[1]) < 1e-7
    with pytest.warns(RuntimeWarning, match="cancellation risk"):
        guarded = sosex.prepare(x, cores * 1e16, nodes, fft_precision="fp32")
    assert all(c.fft_precision == "fp64" for c in guarded.channels)


@pytest.mark.gpu
def test_joint_unweighted_fit(hydrogen_cell, cp):
    mf, mesh = hydrogen_cell
    ref = Factors.build(mf, mesh, 5)
    cuda = Factors.build(mf, mesh, 5, cp)
    np.testing.assert_allclose(cuda.kernel.get(), ref.kernel, atol=1e-11, rtol=1e-11)
    for q in range(len(mf.kpts)):
        d, u = ref.transitions(q)
        gap, a = cuda.transitions(q)
        np.testing.assert_allclose(gap.get(), d, rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            (a @ a.conj().T).get(), u @ u.conj().T, rtol=0, atol=1e-12
        )


@pytest.mark.gpu
@pytest.mark.slow
def test_fftdf_general_mesh(cp):
    from benchmarks.fft_reference import fftdf

    # Conjugate the actually sampled virtual, including its arbitrary phase.
    mf = crystal("LiH", "szv", 1, grid=15)
    mesh = (3, 1, 1)
    kp = mf.kpts = mf.cell.make_kpts(mesh)
    mf.kernel()
    assert mf.converged
    coeff = np.asarray(mf.mo_coeff, dtype=complex)
    coeff *= np.exp(1j * np.arange(coeff.shape[0] * coeff.shape[-1]).reshape(3, 1, -1))
    mf.mo_coeff = coeff
    o, v = coeff[:, :, :2], coeff[:, :, 2:]
    for q, (_, b, k) in enumerate(fftdf(mf, mesh)):
        i, j = 2, 0
        a, c = (i + q) % 3, (j + q) % 3
        direct = mf.with_df.ao2mo(
            (v[a], o[i], o[j], v[c]), kp[[a, i, j, c]], compact=False
        )
        exchange = mf.with_df.ao2mo(
            (v[c].conj(), o[i], v[a], o[j].conj()), kp[[-c, i, a, -j]], compact=False
        )
        np.testing.assert_allclose(b[4:, :2].get(), 2 * direct / 3, rtol=0, atol=1e-13)
        np.testing.assert_allclose(k[4:, :2].get(), exchange / 3, rtol=0, atol=1e-13)
