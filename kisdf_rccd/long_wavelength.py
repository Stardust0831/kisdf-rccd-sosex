"""Long-wavelength limits on a 3D insulating, time-reversal invariant mesh."""

from dataclasses import dataclass

import numpy as np
from pyscf.pbc.df.ft_ao import ft_aopair_kpts

from .compressed import singular_factors, truncate
from .isdf import active_occupied, band_energies


@dataclass(frozen=True)
class OpticalLimit:
    """Three Cartesian derivatives and the finite exchange term after Ewald.

    head[d,k,i,a] is the conjugate transition density divided by |q|,
    including sqrt(8 pi / (volume Nk)). The first axis is averaged, never
    summed into a single three-channel Coulomb interaction.
    """

    head: np.ndarray
    cross: np.ndarray
    exx: np.ndarray


def _overlap(cell, k, step):
    # Arbitrary displacements are not generally commensurate with a BvK cell.
    return ft_aopair_kpts(
        cell,
        np.zeros((1, 3)),
        q=step,
        kptjs=k + step,
        bvk_kmesh=2 * np.asarray(cell.nimgs) + 1,
    )[:, 0]


def optical_limit(mf, mesh, *, frozen=0, step=1e-3):
    """Central differences of the occupied projector at fixed SCF density.

    get_bands evaluates the full Bloch Hamiltonian, including nonlocal GTH.
    Fourier overlap integrals remove the Bloch phase before differentiation.
    The exchange curvature always uses the entire occupied manifold.
    """
    cell = mf.cell
    k = np.asarray(mf.kpts)
    if cell.dimension != 3 or not np.allclose(
        cell.make_kpts(mesh), k, rtol=0, atol=1e-9
    ):
        raise ValueError("Expected an ordered 3D Gamma-centered mesh")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Expected a positive finite step in inverse bohr")
    occ = active_occupied(mf, frozen)
    no = occ.stop
    e = band_energies(mf)
    if e[:, no:].min() <= e[:, :no].max():
        raise ValueError("Positive indirect gap required")
    c = np.asarray(mf.mo_coeff)
    ch = c.conj().swapaxes(1, 2)
    dm = mf.make_rdm1()
    nk = len(k)
    factor = 4 * np.pi / (cell.vol * nk)
    head = []
    exx = []

    def projector(q, co):
        # W[m,j] = <u_m(k)|u_j(k+q)> for all m and occupied j.
        w = ch @ _overlap(cell, k, q) @ co
        wo = w[:, :no]
        projected = wo[:, occ] @ w[:, no:].conj().swapaxes(1, 2)
        return projected, np.sum(abs(wo) ** 2) / nk

    _, center = projector(np.zeros(3), c[:, :, :no])
    for delta in np.eye(3) * step:
        sides = []
        for q in (delta, -delta):
            energy, shifted = mf.get_bands(k + q, dm_kpts=dm)
            energy = np.asarray(energy)
            if energy[:, no:].min() <= energy[:, :no].max():
                raise ValueError("Gap closed on the shifted mesh")
            sides.append(projector(q, np.asarray(shifted)[:, :, :no]))
        (plus, sp), (minus, sm) = sides
        # <i|dP_occ|a> = -<i|da>. No band matching inside degenerate spaces.
        head.append((minus - plus).conj() * (np.sqrt(2 * factor) / (2 * step)))
        exx.append(factor * ((center - sp) + (center - sm)) / (2 * step**2))
    head = np.asarray(head)
    # Express the time-reversed virtuals in the actual gauge at k.
    neg = np.ravel_multi_index(-np.indices(mesh).reshape(3, -1), mesh, mode="wrap")
    rotate = ch[:, no:] @ mf.get_ovlp() @ c[neg, :, no:].conj()
    return OpticalLimit(head, head @ rotate.conj(), np.asarray(exx))


def crossed_exchange(factors, q, f, cross):
    """Missing exchange vertex for T=-FF^H, per direct transfer.

    Only l=-k-q has zero exchanged transfer. The two factors of 1/2
    undo the spin factor in the head and contract K with T, respectively.
    """
    xp = factors.xp
    nk, _, no = factors.o.shape
    partner = factors.diff[factors.diff[0, q]]
    t = f.reshape(nk, no, factors.v.shape[-1], -1)
    total = 0.0
    for c in xp.asarray(cross):
        a = c @ t[partner].transpose(0, 2, 1, 3).reshape(nk, c.shape[-1], -1)
        a = a.reshape(nk, no, no, -1)
        total += xp.vdot(a[partner].swapaxes(1, 2), a).real
    return total / (4 * len(cross))


def direction_energies(x, limit, nw, cuts):
    """Per-direction q=0 energies before the final 1/Nk mesh weight."""
    cross = x.xp.asarray(limit.cross)
    for head in limit.head:
        e, et, f = x.compressed(0, nw, head=head)
        if any(cuts):
            rotated, s = singular_factors(f, x.xp)
        exchange = {}
        for cut in cuts:
            g = truncate(rotated, s, cut) if cut else f
            exchange[cut] = (
                float(x.sosex(0, g)),
                float(crossed_exchange(x, 0, g, cross)),
            )
        yield float(e), float(et), exchange
