"""CPU and CUDA tests with independent transition, AO and many-body references."""

from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import ao2mo, dft, fci, gto, scf
from pyscf.pbc import df as pdf
from pyscf.pbc import gto as pgto
from pyscf.pbc import scf as pscf

from kisdf_rccd.crpa import Block, LocalSpace, band_window, hubbard, interactions
from kisdf_rccd.isdf import Factors, host
from kisdf_rccd.systems import crystal


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def xp(request):
    return np if request.param == "cpu" else request.getfixturevalue("cp")


def model(xp, spin):
    rng = np.random.default_rng(781)
    nk, p = 3, 5

    def matrix(n):
        shape = (nk, p, n)
        return xp.asarray((rng.normal(size=shape) + 1j * rng.normal(size=shape)) / 4)

    z = matrix(3)  # Singular Coulomb kernel of rank three.
    kernel = z @ z.conj().swapaxes(1, 2)

    def channel(n):
        return (
            xp.tile(xp.linspace(-0.8, -0.4, n), (nk, 1)),
            xp.asarray(rng.uniform(0.1, 2, (nk, 4 - n))),
            matrix(n),
            matrix(4 - n),
        )

    data = channel(2)
    if spin:
        data = tuple(zip(data, channel(1), strict=True))
    return Factors((nk, 1, 1), *data, kernel, xp, local=matrix(2))


@pytest.mark.parametrize("spin", [True, False])
def test_limits_and_split(xp, spin):
    x = model(xp, spin)
    q = 1
    v = host(x.kernel[q])
    d, rho = map(host, x.density(q))
    empty, full = (Block(x, q, band_window(x, sel)) for sel in ([], slice(None)))
    assert (
        abs(float(empty.energy()) - float(x.compressed(q, separate=False)[0])) <= 1e-13
    )
    assert full.energy() == 0
    w = band_window(x, ([0, 2], [0, 1]) if spin else [0, 2])
    active = Block(x, q, w)
    # Explicitly keep the two mixed directions and the environment-only row.
    ids = [0, 4, 8] + ([12, 15, 18] if spin else [])
    for omega in (0.0, 0.3, 10.0):
        scale = x.degeneracy / len(x.kernel) * 2 * d / (d**2 + omega**2)

        def dense(coeff):
            chi = rho.conj().T @ (coeff[:, None] * rho)
            return np.linalg.solve(np.eye(len(v)) + v @ chi, v)

        np.testing.assert_allclose(
            host(empty.screened(omega)), dense(scale), atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(host(full.screened(omega)), v, atol=1e-14, rtol=0)
        assert not full.pi(omega).any()
        scale[ids] = 0
        np.testing.assert_allclose(
            host(active.screened(omega)), dense(scale), atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            host(active.pi(omega) + active.pi(omega, "active")),
            host(active.pi(omega, "full")),
            rtol=0,
            atol=1e-13,
        )


def test_fractional_spin_and_local_pairs(xp):
    x = model(xp, True)
    w = tuple(np.random.default_rng(i).uniform(size=(3, 4)) for i in range(2))
    b = Block(x, 2, w)
    fast = Block(x, 2, w, separate=True)
    for part in ("active", "rest", "full"):
        np.testing.assert_allclose(
            host(fast.pi(0.51, part)), host(b.pi(0.51, part)), rtol=0, atol=1e-13
        )
    assert abs(float(fast.energy(nw=8) - b.energy(nw=8))) < 1e-13
    bare, screened = interactions(x, w, (0, 1, 1e6))
    # Reference forms all k,l sums, independent of pair aggregation.
    t = host(x.local)
    expected = 0
    for q, v in enumerate(host(x.kernel)):
        for k in range(3):
            for l in range(3):
                expected += (
                    np.einsum(
                        "ip,ij,jt,ir,js->prst",
                        t[(k + q) % 3].conj(),
                        v,
                        t[(l + q) % 3],
                        t[k],
                        t[l].conj(),
                    )
                    / 27
                )
    np.testing.assert_allclose(host(bare), expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(host(screened[-1]), expected, rtol=0, atol=1e-11)
    u, j = hubbard(screened)
    assert (xp.diff(u) > 0).all() and (xp.diff(j) > 0).all()


@pytest.mark.parametrize("spin", [0, 1])
@pytest.mark.parametrize("ks", [False, True])
def test_molecular_projection(xp, spin, ks):
    mol = gto.M(
        atom="H 0 0 0; H 0 0 .85", charge=spin, spin=spin, basis="6-31g", verbose=0
    )
    if ks:
        mf = (dft.UKS if spin else dft.RKS)(mol, xc="pbe")
    else:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    mf.kernel()
    assert mf.converged
    # Include all AO products in the fit, even those outside the OV span.
    space = LocalSpace.from_mf(mf, np.eye(mol.nao))
    x = Factors.build(mf, (1, 1, 1), 24, xp, targets=space.coeff, weighted_fit=True)
    v, wr = interactions(x, space.weights)
    ref = ao2mo.kernel(mol, space.coeff[0], compact=False).reshape((mol.nao,) * 4)
    np.testing.assert_allclose(host(v), ref, rtol=0, atol=2e-11)
    np.testing.assert_allclose(host(wr[0]), host(v), rtol=0, atol=1e-14)
    h = space.hamiltonian(wr[0])
    if not ks:
        ref_energy = fci.FCI(mf).kernel()[0]
        assert abs(h.fci(mol.nelec)[0] - ref_energy) < 2e-8
        assert abs(h.ecore - mol.energy_nuc()) < 2e-8


def test_fractional_molecular_dyson(xp):
    mol = gto.M(atom="H 0 0 0; H 0 0 .8", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    # A rotated two-orbital span, with both ends of an OV pair entangled.
    m = mf.mo_coeff
    t = np.column_stack((0.8 * m[:, 0] + 0.6 * m[:, 2], 0.6 * m[:, 1] + 0.8 * m[:, 3]))
    space = LocalSpace.from_mf(mf, t)
    np.testing.assert_allclose(space.weights[0], [[0.64, 0.36, 0.36, 0.64]], atol=1e-13)
    x = Factors.build(mf, (1, 1, 1), 16, xp, targets=space.coeff)
    v, w = interactions(x, space.weights, (0, 0.25))
    pairs = (m[:, :1], m[:, 1:])

    def eri(*args):
        return ao2mo.general(mol, args, compact=False)

    b, y = eri(*pairs, *pairs), eri(*pairs, t, t)
    gap = mf.mo_energy[1:] - mf.mo_energy[0]
    for freq, actual in zip((0, 0.25), w, strict=True):
        scale = 4 * (1 - 0.64 * np.array([0.36, 0.36, 0.64])) * gap / (gap**2 + freq**2)
        ref = eri(t, t, t, t) - y.T @ np.linalg.solve(np.diag(1 / scale) + b, y)
        np.testing.assert_allclose(host(actual).reshape(4, 4), ref, atol=1e-12, rtol=0)
    for interaction in (v, w[0]):
        h = space.hamiltonian(interaction)
        # Recover the reference by contracting the normal-ordered terms.
        d = space.density[0]
        energy = h.ecore + np.trace((space.fock[0] + h.h1[0]) @ d)
        assert abs(energy - mf.e_tot) <= 1e-13


@pytest.mark.slow
def test_periodic_projector(xp):
    mesh = (2, 1, 1)
    mf = crystal("LiH", "szv", 1, grid=13)
    mf.kpts = mf.cell.make_kpts(mesh)
    mf.kernel()
    assert mf.converged
    estimates = []
    for ref in (mf, mf.to_uks()):
        a = LocalSpace.from_mf(ref, np.eye(mf.cell.nao)[:, :2])
        assert np.allclose(a.weights[0].sum(axis=1), 2)
        x = Factors.build(ref, mesh, 6, xp, targets=a.coeff, weighted_fit=True)
        bare, wr = interactions(x, a.weights)
        estimates.append(host(wr))
        assert hubbard(wr[0])[0] < hubbard(bare)[0]
    np.testing.assert_allclose(*estimates, rtol=0, atol=1e-10)


def test_degenerate_bloch_projector(xp):
    rng = np.random.default_rng(42)
    mesh = (3, 1, 1)
    mo = np.tile(np.eye(3, dtype=complex), (3, 1, 1))
    e = np.tile([-0.5, 0.4, 0.4], (3, 1))
    mf = SimpleNamespace(
        cell=True,
        mol=SimpleNamespace(nao=3),
        to_kscf=lambda: mf,
        mo_coeff=mo,
        get_ovlp=lambda: np.tile(np.eye(3), (3, 1, 1)),
        mo_occ=np.tile([2, 0, 0], (3, 1)),
        mo_energy=e,
        e_tot=0.0,
    )
    # Time-reversed AO samples and a fixed local span. Only -k changes gauge.
    ao = rng.normal(size=(3, 5, 3)) * 0.5 + 0j
    ao[1] += 0.5j * rng.normal(size=(5, 3))
    ao[2] = ao[1].conj()
    targets = np.array([[0.8, 0], [0.6, 0], [0, 1]])
    u, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    ref = None
    for rotation in (np.eye(2), u):
        mo[2, 1:, 1:] = rotation
        space = LocalSpace.from_mf(mf, targets)
        phi = xp.asarray(ao @ mo)
        x = Factors(
            mesh,
            xp.asarray(e[:, :1]),
            xp.asarray(e[:, 1:]),
            phi[:, :, :1],
            phi[:, :, 1:],
            xp.tile(xp.eye(5), (3, 1, 1)),
            xp,
            local=xp.asarray(ao @ space.coeff),
        )
        if ref is None:
            # The original basis diagonalizes the virtual projector.
            w = (np.tile([0.64, 0.36, 1.0], (3, 1)),)
            ref = host(interactions(x, w, (0, 0.25))[1])
        for separate in (False, True):
            _, wr = interactions(x, space.weights, (0, 0.25), separate=separate)
            wr = host(wr)
            np.testing.assert_allclose(wr, ref, atol=1e-13, rtol=0)
            np.testing.assert_allclose(
                wr, wr.transpose(0, 3, 4, 1, 2), atol=1e-14, rtol=0
            )


def test_even_response_complex_pairs(xp):
    # A complex determinant at a self-inverse q. The two transition
    # directions must enter the dielectric before inversion.
    x = model(xp, False)
    o, v, local = (host(a[:1]) for a in (x.o, x.v, x.local))
    eye = np.eye(o.shape[1])
    x = Factors(
        (1, 1, 1),
        x.eo[:1],
        x.ev[:1],
        x.o[:1],
        x.v[:1],
        xp.asarray(eye[None]),
        xp,
        local=x.local[:1],
    )
    gap = host(x.ev[0])[None, :] - host(x.eo[0])[:, None]
    rho = (o[0].conj()[:, :, None] * v[0, :, None, :]).reshape(len(eye), -1)
    chi = ((rho * (4 / gap.ravel())) @ rho.conj().T).real
    pairs = (local[0].conj()[:, :, None] * local[0, :, None, :]).reshape(len(eye), -1)
    expected = pairs.conj().T @ np.linalg.solve(eye + chi, pairs)
    for separate in (False, True):
        _, w = interactions(x, band_window(x, []), separate=separate)
        np.testing.assert_allclose(
            host(w[0]).swapaxes(0, 1).reshape(4, 4), expected, rtol=0, atol=1e-13
        )


@pytest.mark.parametrize("periodic", [False, True])
def test_no_excitations(xp, periodic):
    if periodic:
        cell = pgto.M(
            atom="He 0 0 0", a=np.eye(3) * 4, mesh=[9] * 3, basis="sto-3g", verbose=0
        )
        mf = pscf.KRHF(cell, cell.make_kpts((1, 1, 1)), exxdiv=None)
        mf.mo_coeff = mf.get_ovlp() ** -0.5
        mf.mo_energy, mf.mo_occ = np.array([[-0.8]]), np.array([[2.0]])
        ref = pdf.FFTDF(cell).ao2mo(mf.mo_coeff[0].real, compact=False).item()
    else:
        mol = gto.M(atom="He 0 0 0", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).run()
        ref = ao2mo.kernel(mol, mf.mo_coeff, compact=False).item()
    space = LocalSpace.from_mf(mf, np.eye(1))
    x = Factors.build(mf, (1, 1, 1), 4, xp, targets=space.coeff, weighted_fit=True)
    assert x.nph == 0
    assert x.transitions(0)[1].shape == (0, 1)
    assert not x.polarizability(0, 0).any()
    assert x.compressed(0)[0] == 0
    for separate in (False, True):
        block = Block(x, 0, space.weights, separate=separate)
        assert block.energy() == 0
        assert not block.pi(part="full").any()
        v, wr = interactions(x, space.weights, (0, 1), separate=separate)
        np.testing.assert_allclose(host(v), ref, rtol=0, atol=1e-13)
        np.testing.assert_allclose(host(wr), ref, rtol=0, atol=1e-13)


def test_invalid_weights():
    x = model(np, False)
    with pytest.raises(ValueError, match="weights"):
        Block(x, 0, (np.ones((3, 4)) * 1.01,))
    with pytest.raises(ValueError, match="frequency"):
        Block(x, 0, band_window(x, [])).pi(-1)
