"""End-to-end tests against independent PySCF solvers and FFTDF integrals."""

import numpy as np
import pytest
from pyscf import ao2mo, cc, dft, fci, gto, scf
from pyscf.pbc import gto as pgto
from pyscf.pbc import scf as pscf

from kisdf_rccd.embedding import Fragment, Reference, embed


def chain(n, ks=False):
    mol = gto.M(
        atom=[("H", (0.0, 0.0, i * 0.92)) for i in range(n)],
        spin=n % 2,
        basis="sto-3g",
        verbose=0,
    )
    if ks:
        mf = dft.UKS(mol, xc="pbe") if n % 2 else dft.RKS(mol, xc="pbe")
        mf.grids.level = 0
    else:
        mf = scf.UHF(mol) if n % 2 else scf.RHF(mol)
    mf.run(conv_tol=1e-13)
    assert mf.converged
    return mf


def close(x, y, tol=1e-12):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol)


@pytest.mark.parametrize("method", ["CCSD", "CCSD(T)", "FCI"])
@pytest.mark.parametrize("projected", [False, True])
def test_filled_spin(method, projected):
    mol = gto.M(atom="He 0 0 0; H 0 0 1", spin=1, basis="sto-3g", verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged and mol.nelec == (2, 1)
    ref = Reference(mf)
    fragments = [Fragment(ref, [i]) for i in range(2 if projected else 1)]
    result = embed(ref, fragments, threshold=0, method=method, projected=projected)
    close(result.totals, fci.FCI(mf).kernel()[0])


def test_filled_spin_with_triples():
    # A filled alpha shell still permits beta-beta-beta triples. Compare to
    # the independent spin-orbital solver, which has no empty spin blocks.
    mol = gto.M(
        atom=[("He" if i % 2 else "H", (0, 0, i * 0.9)) for i in range(6)],
        spin=3,
        basis="sto-3g",
        verbose=0,
    )
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged and mol.nelec == (6, 3)
    solver = cc.GCCSD(mf.to_ghf()).run(
        conv_tol=1e-13, conv_tol_normt=1e-11, max_cycle=300
    )
    assert solver.converged
    triples = solver.ccsd_t()
    assert abs(triples) > 1e-10
    ref = Reference(mf)
    result = embed(ref, [Fragment(ref, [0])], threshold=0)
    close(result.totals, solver.e_tot + triples, 1e-10)


def test_empty_spin():
    mol = gto.M(atom="H 0 0 0; H 0 0 1", spin=2, basis="6-31g", verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged and mol.nelec == (2, 0)
    ref = Reference(mf)
    fragments = [Fragment(ref, [i]) for i in range(mol.nao)]
    exact = fci.FCI(mf).kernel()[0]
    assert abs(exact - mf.e_tot) > 1e-6
    for method in ("CCSD", "CCSD(T)", "FCI"):
        result = embed(ref, fragments, threshold=0, method=method, projected=True)
        close(result.totals, exact)


@pytest.mark.parametrize("n", [3, 4])
def test_full_molecule(n):
    mf = chain(n)
    ref = Reference(mf)
    fragments = [Fragment(ref, [i]) for i in range(n)]
    ring = ref.ring()
    exact = fci.FCI(mf).kernel()[0]
    result = embed(ref, fragments[:1], threshold=0, method="FCI")
    close(result.totals, exact)
    close(result.local, ring)
    close(
        embed(ref, fragments, threshold=0, method="FCI", projected=True).totals, exact
    )
    solver = cc.CCSD(mf).run(conv_tol=1e-13, conv_tol_normt=1e-11, max_cycle=300)
    assert solver.converged
    for method, e in [
        ("CCSD", solver.e_tot),
        ("CCSD(T)", solver.e_tot + solver.ccsd_t()),
    ]:
        result = embed(ref, fragments[:1], threshold=0, method=method)
        close(result.totals, e)
    partition = embed(ref, fragments, threshold=0, projected=True)
    close(partition.local, ring)
    close(partition.totals, e)
    with pytest.raises(ValueError, match="overlap"):
        embed(ref, [fragments[0]] * 2, projected=True)


@pytest.mark.parametrize("n", [3, 4])
def test_ks_exx_and_fci(n):
    mf = chain(n, True)
    ref = Reference(mf)
    hf = mf.to_hf()
    close(ref.exx, hf.energy_tot(dm=mf.make_rdm1()))
    frag = Fragment(ref, [1])
    result = embed(ref, [frag], method="FCI", threshold=0)
    close(result.totals, fci.FCI(hf).kernel()[0])


@pytest.mark.parametrize("bath", ["MP2", "dRPA"])
def test_schmidt_bno_and_environment(bath):
    mf = chain(6)
    ref = Reference(mf)
    frag = Fragment(ref, [2, 3], bath=bath)
    o, v = frag.orbitals()[0]
    c = np.column_stack((o, v))
    assert c.shape == (6, 4)
    close(c.T @ c, np.eye(4))
    close((c @ c.T)[[2, 3]], np.eye(6)[[2, 3]])
    d = ref.occupied[0] @ ref.occupied[0].T
    close(d @ c, c @ np.diag([1, 1, 0, 0]))
    h = frag.hamiltonian()
    # Independent frozen-density Coulomb and exchange in the AO basis.
    env = ref.x @ frag.occ[0][1]
    ao_h = mf.get_hcore() + mf.get_veff(dm=2 * env @ env.T)
    a = ref.x @ h.coefficients[0]
    close(h.h1[0], a.T @ ao_h @ a)
    for b, w in frag.bno[0]:
        assert w.shape == (1,) and w[0] > 0
        close(c.T @ b, 0)
    sizes = [len(frag.hamiltonian(t).h1[0]) for t in (None, 1e-2, 1e-5, 0)]
    assert sizes == sorted(sizes) and sizes[-1] == 6
    for ids in ([], [0, 0], [-1], [6]):
        with pytest.raises(ValueError):
            Fragment(ref, ids)
    with pytest.raises(ValueError, match="threshold"):
        frag.hamiltonian(-1)


def crystal(n, mesh):
    cell = pgto.M(
        atom=[("H", (0.0, 0.0, i * 0.87)) for i in range(n)],
        a=4.9 * np.eye(3),
        basis="gth-szv",
        pseudo="gth-pbe",
        mesh=[9] * 3,
        spin=n % 2,
        precision=1e-10,
        verbose=0,
    )
    cls = pscf.KUHF if n % 2 else pscf.KRHF
    mf = cls(cell, cell.make_kpts(mesh), exxdiv=None)
    if n % 2:
        mf.nelec = tuple(int(x * np.prod(mesh)) for x in cell.nelec)
    mf.chkfile = None
    mf.run(conv_tol=1e-12)
    assert mf.converged
    return mf


@pytest.mark.slow
@pytest.mark.parametrize("n", [2, 3])
def test_fft_grid_fci(n):
    mesh = (1, 1, 1)
    mf = crystal(n, mesh)
    ref = Reference(mf, mesh, points=None)
    # Independent AO FFTDF and FCI in the orthogonalized full cell.
    x = ref.x.real
    g = mf.with_df.ao2mo(x, compact=False).reshape((n,) * 4)
    h = x.T @ mf.get_hcore()[0].real @ x
    full = fci.direct_spin1.kernel(h, g, n, mf.cell.nelec, ecore=mf.energy_nuc())[0]
    result = embed(ref, [Fragment(ref, [0])], threshold=0, method="FCI")
    close(result.local, result.full)
    close(result.totals, full)
    # Independently solve a molecular CC problem with the cell's bare
    # pseudopotential, FFTDF integrals and original AO metric.
    mol = gto.M(charge=-n, spin=n % 2, verbose=0)
    m = scf.UHF(mol) if n % 2 else scf.RHF(mol)
    m.get_hcore = lambda *args: mf.get_hcore()[0].real
    m.get_ovlp = lambda *args: mf.get_ovlp()[0].real
    m._eri = ao2mo.restore(4, mf.with_df.get_eri(), n)
    m.mo_coeff = np.asarray(mf.mo_coeff).real.squeeze()
    m.mo_energy = np.asarray(mf.mo_energy).squeeze()
    m.mo_occ = np.asarray(mf.mo_occ).squeeze()
    m.e_tot, m.converged = mf.e_tot, True
    solver = cc.CCSD(m).run(conv_tol=1e-13, conv_tol_normt=1e-11, max_cycle=300)
    assert solver.converged
    for method, e in [
        ("CCSD", solver.e_corr),
        ("CCSD(T)", solver.e_corr + solver.ccsd_t()),
    ]:
        result = embed(ref, [Fragment(ref, [0])], threshold=0, method=method)
        close(result.totals, mf.e_tot + e)


@pytest.mark.slow
@pytest.mark.parametrize("n", [2, 3])
def test_supercell_momentum_and_full_limit(n):
    mesh = (3, 1, 1)
    mf = crystal(n, mesh)
    ref = Reference(mf, mesh, points=24)
    h = Fragment(ref, range(n)).hamiltonian(0)
    close(h.ring() / 3, ref.ring())
    # Independently evaluate the same fitted Hamiltonian in a common
    # spatial basis by undoing the alpha/beta rotations of the full space.
    eye = np.eye(ref.size)
    g = ref.eri(0, 0, eye, eye, eye, eye)
    d = [o @ o.T for o in ref.occupied]
    h0 = [
        f
        - ref.mult * np.einsum("pqrs,rs->pq", g, sum(d))
        + np.einsum("prsq,rs->pq", g, ds)
        for f, ds in zip(ref.fock, d, strict=True)
    ]
    nelec = tuple(int(m * 3) for m in mf.cell.nelec)
    if n == 2:
        exact = fci.direct_spin1.kernel(h0[0], g, len(g), nelec, tol=1e-14)[0]
    else:
        exact = fci.direct_uhf.kernel(h0, (g, g, g), len(g), nelec, tol=1e-14)[0]
    close(
        ref.exx + (exact - h.determinant) / 3,
        embed(ref, [Fragment(ref, [0])], threshold=0, method="FCI").totals,
    )


@pytest.mark.gpu
def test_cuda_embedding(cp):
    mesh = (3, 1, 1)
    mf = crystal(3, mesh)
    cpu, gpu = (Reference(mf, mesh, points=12, xp=xp) for xp in (np, cp))
    close(gpu.ring(), cpu.ring(), 1e-9)
    for bath in ("MP2", "dRPA"):
        a, b = (Fragment(r, [0, 1], bath=bath) for r in (cpu, gpu))
        for x, y in zip(a.bno, b.bno, strict=True):
            for (_, u), (_, v) in zip(x, y, strict=True):
                close(u, v, 1e-9)
    close(a.hamiltonian().ring(), b.hamiltonian().ring(), 1e-9)
    h = b.hamiltonian(0)
    close(h.ring() / 3, gpu.ring())
