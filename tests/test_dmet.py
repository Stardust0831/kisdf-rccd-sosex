"""Independent checks of Schmidt embedding, full-pair fitting and energy partition."""

import numpy as np
import pytest
from pyscf import fci
from pyscf.lo import orth
from pyscf.pbc import df, gto, scf

from kisdf_rccd import gpu_dmet as dmet
from kisdf_rccd.isdf import Factors, shift


def periodic(mesh):
    cell = gto.M(
        atom="H 0 0 0; H 1.1 0 0",
        a=np.eye(3) * 3.2,
        basis="gth-szv",
        pseudo="gth-pbe",
        mesh=[7] * 3,
        precision=1e-10,
        verbose=0,
    )
    mf = scf.KRHF(cell, cell.make_kpts(mesh), exxdiv=None)
    s = mf.get_ovlp()
    u = np.array([[0.8, -0.6], [0.6, 0.8]])
    mf.mo_coeff = dmet.localize(s) @ u
    mf.mo_energy = np.tile([-0.6, 0.3], (len(s), 1))
    mf.mo_occ = np.tile([2.0, 0.0], (len(s), 1))
    return mf, s


def test_meta_lowdin():
    cell = gto.M(
        atom="Li 0 0 0; H 1.6 0 0",
        a=np.eye(3) * 5,
        basis="gth-dzvp",
        pseudo="gth-pbe",
        verbose=0,
    )
    s = cell.pbc_intor("int1e_ovlp", hermi=1)
    ref = orth.orth_ao(
        cell, method="meta_lowdin", pre_orth_ao=None, s=s, adjust_phase=False
    )
    actual = dmet.localize(s[None], method="meta_lowdin", cell=cell)[0]
    np.testing.assert_allclose(actual, ref, atol=1e-11, rtol=0)


def test_rank_deficient_fragment_and_input():
    dm = np.diag([2.0, 0.0, 2.0, 0.0])[None]
    dm[0, :2, :2] = 1
    s = np.eye(4)[None]
    a, b = dmet.baths(dm, s, (1,) * 3, [[0, 2], [1, 3]])
    assert (a.nelec, b.nelec) == (4, 2)
    for bath in (a, b):
        assert bath.coeff.shape == (1, 4, 3)
        np.testing.assert_allclose(
            bath.density @ bath.density, 2 * bath.density, atol=1e-13
        )
    with pytest.raises(ValueError, match="determinant"):
        list(dmet.baths(dm / 2, s, (1,) * 3, [[0]]))
    with pytest.raises(ValueError, match="fragment"):
        list(dmet.baths(dm, s, (1,) * 3, [[2, 2]]))


def test_complex_eri_and_projected_hf():
    mesh = (1, 3, 2)
    rng = np.random.default_rng(3749)

    def rand(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    c = rand(6, 3, 2)
    z = rand(6, 3, 3)
    kernel = z @ z.conj().swapaxes(1, 2)
    x = Factors(mesh, None, None, c[:, :, :1], c[:, :, 1:], kernel)
    rows = []
    for q in range(6):
        ka = shift(mesh, np.arange(6), q)
        rows.append(np.einsum("kip,kir->ipr", c.conj(), c[ka]) / np.sqrt(6))
    ref = np.einsum("qiba,qij,qjcd->abcd", np.conj(rows), kernel, rows)
    for step in (1, 4, 6):
        np.testing.assert_allclose(
            dmet.contract(x, c, block=step), ref, atol=1e-11, rtol=0
        )
    with pytest.raises(ValueError, match="positive"):
        dmet.contract(x, c, block=0)


@pytest.mark.parametrize("weighted", [False, True])
def test_explicit_k_ao2mo_and_environment(weighted):
    mesh = (3, 1, 1)
    mf, s = periodic(mesh)
    (b,) = dmet.baths(mf.make_rdm1(), s, mesh, [range(6)])
    x = Factors.build(mf, mesh, 32, all_pairs=True, weighted_fit=weighted)
    eri = df.FFTDF(mf.cell, mf.kpts).ao2mo_7d(b.coeff)
    expected = eri.sum(axis=(0, 1, 2)) / len(s)
    imp = dmet.embed(x, mf.mo_coeff, s, np.zeros_like(s), b, block=2)
    assert b.nelec == 6
    np.testing.assert_allclose(imp.eri, expected, atol=2e-7, rtol=0)
    np.testing.assert_allclose(imp.environment, 0, atol=1e-10, rtol=0)


def model(xp):
    h = xp.asarray([[0.0, -0.7], [-0.7, 0.4]])
    g = xp.zeros((2,) * 4)
    g[0, 0, 0, 0] = g[1, 1, 1, 1] = 0.3
    b = dmet.Bath(None, xp.ones((2, 2)), 2, 2)
    return dmet.Impurity(h, xp.zeros_like(h), g, b)


def test_ccsd_full_space_and_charge_match():
    full = model(np)
    e = fci.direct_spin1.kernel(full.hcore, full.eri, 2, 2)[0]
    assert dmet.solve(full).energy == pytest.approx(e, abs=1e-9)
    full.bath.nfrag = 1
    assert abs(dmet.solve(full, "MP2").electrons - 1) > 0.02
    result = dmet.solve_fragments([full], "MP2", target=1, bracket=(-0.8, 0.1))
    assert result.mu == pytest.approx(-0.4, abs=1e-8)
    assert result.electrons == pytest.approx(1.0, abs=1e-8)


@pytest.mark.gpu
@pytest.mark.parametrize("weighted", [False, True])
def test_gpu_integrals_and_energy(cp, weighted):
    mesh = (3, 1, 1)
    mf, s = periodic(mesh)
    h = np.tile([[0.0, -0.7], [-0.7, 0.4]], (3, 1, 1))

    def problem(xp):
        x = Factors.build(mf, mesh, 5, xp, all_pairs=True, weighted_fit=weighted)
        (b,) = dmet.baths(
            mf.make_rdm1(), s, mesh, [[0]], xp, method="meta_lowdin", cell=mf.cell
        )
        return dmet.embed(x, mf.mo_coeff, s, h, b)

    cpu, gpu = problem(np), problem(cp)
    # Bath signs can differ between LAPACK and cuSOLVER.
    signs = np.sign(
        (cpu.bath.coeff.conj() * gpu.bath.coeff.get()).sum(axis=(0, 1)).real
    )
    pair = np.outer(signs, signs)
    np.testing.assert_allclose(
        cpu.eri, gpu.eri.get() * pair[:, :, None, None] * pair, atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        cpu.environment, gpu.environment.get() * pair, atol=1e-8, rtol=0
    )
    for solver in ("MP2", "CCSD"):
        a, b = (dmet.solve(z, solver) for z in (cpu, gpu))
        assert abs(a.energy - b.energy) < 1e-8
        assert abs(a.electrons - b.electrons) < 1e-8


@pytest.mark.parametrize("fragments", [[[0], [0]], [[0], [2]], [[0]]])
def test_charge_requires_primitive_cell_tiling(fragments):
    mesh = (3, 1, 1)
    mf, _ = periodic(mesh)
    with pytest.raises(ValueError, match="fragment tiling"):
        dmet.kernel(mf, mesh, fragments, 12, target=2)


def test_full_gamma_kernel():
    mesh = (1, 1, 1)
    mf, s = periodic(mesh)
    c = dmet.localize(s)[0].real
    eri = df.FFTDF(mf.cell).ao2mo(c, compact=False)
    h = c.T @ mf.get_hcore()[0].real @ c
    energy = fci.direct_spin1.kernel(h, eri, 2, 2)[0]
    result = dmet.kernel(mf, mesh, [[0, 1]], 8, target=2)
    assert abs(result.energy - energy) < 1e-8
    assert abs(result.electrons - 2) < 1e-9
    assert result.mu == 0
    ov = Factors.build(mf, mesh, 1)
    with pytest.raises(ValueError, match="all_pairs"):
        dmet.embedded_values(ov, mf.mo_coeff, s, None)


@pytest.mark.gpu
def test_kernel_matches_shared_charge(cp):
    mesh = (3, 1, 1)
    mf, _ = periodic(mesh)

    def solve(xp):
        return dmet.kernel(
            mf,
            mesh,
            [[0], [1]],
            12,
            xp,
            solver="MP2",
            target=2,
            weighted_fit=True,
            bracket=(-0.5, 0.5),
        )

    cpu, gpu = solve(np), solve(cp)
    assert abs(cpu.energy - gpu.energy) < 1e-8
    assert abs(cpu.mu - gpu.mu) < 1e-8
    assert abs(gpu.electrons - 2) < 1e-8
