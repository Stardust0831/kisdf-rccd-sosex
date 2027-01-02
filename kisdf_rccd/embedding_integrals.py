"""Translate the local basis once and contract only requested orbital pairs."""

import numpy as np
from pyscf import ao2mo
from pyscf.pbc.tools.k2gamma import get_phase

from . import direct
from .isdf import Factors


def host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _real(a):
    if np.max(abs(a.imag), initial=0) > 2e-7:
        raise ValueError("Real orbitals require a time-reversal symmetric reference")
    return a.real


def _lowdin(s):
    w, u = np.linalg.eigh(s)
    if np.min(w) < 1e-10:
        raise ValueError("Linearly dependent AO basis")
    return (u / np.sqrt(w)[..., None, :]) @ u.conj().swapaxes(-1, -2)


class Reference:
    """Real orthonormal supercell coordinates, ordered by translation then AO.

    Energies are per primitive cell. The determinant defines the normal-ordering
    reference, also for KS input. Keep its EXX Fock distinct from its spectrum.
    """

    def __init__(self, mf, mesh=None, *, points=96, xp=np):
        self.xp = xp
        self.factors = None
        if hasattr(mf, "cell"):
            if mesh is None:
                mesh = (1, 1, 1)
            mf = mf.to_kscf()
            self.factors = Factors.build(mf, mesh, points, xp, all_pairs=True)
            _, phase = get_phase(mf.cell, mf.kpts, mesh)
        else:
            if mesh is not None:
                raise ValueError("Molecular references do not use a k mesh")
            phase = np.ones((1, 1))
        self.nk, self.nao = len(phase), mf.mol.nao
        self.mf = mf
        s = np.asarray(mf.get_ovlp()).reshape(self.nk, self.nao, self.nao)
        x = _lowdin(s)
        self.x = x[0]
        shape = (-1, self.nk, self.nao, self.nao)
        coeff = np.asarray(mf.mo_coeff).reshape(shape)
        occ = np.asarray(mf.mo_occ).reshape(*coeff.shape[:2], -1)
        eps = np.asarray(mf.mo_energy).reshape(occ.shape)
        self.mult = 2 if len(occ) == 1 else 1
        if len(occ) > 2 or not np.all((occ == 0) | (occ == self.mult)):
            raise ValueError("Expected integer RHF/RKS or UHF/UKS occupations")
        hf = mf.to_hf() if hasattr(mf, "xc") else mf
        dm = mf.make_rdm1()
        h = hf.get_hcore()
        v = hf.get_veff(mf.mol, dm)
        self.exx = float(hf.energy_tot(dm, h, v))
        f = np.asarray(h + v).reshape(shape)
        self.fock, self.spectrum, self.occupied, self.virtual = [], [], [], []
        self.values = []

        def unfold(a):
            return _real(
                np.einsum(
                    "Rk,kij,Sk->RiSj", phase, a, phase.conj(), optimize=True
                ).reshape(self.size, self.size)
            )

        for i, (c, n, e, fi) in enumerate(zip(coeff, occ, eps, f, strict=True)):
            u = x @ s @ c
            uh = u.conj().swapaxes(1, 2)
            d = unfold((u * (n / self.mult)[:, None, :]) @ uh)
            lam, vec = np.linalg.eigh(d)
            if np.max(abs(lam - np.rint(lam))) > 1e-7:
                raise ValueError("Reference is not an idempotent determinant")
            self.occupied.append(vec[:, lam > 0.5])
            self.virtual.append(vec[:, lam < 0.5])
            self.fock.append(unfold(x @ fi @ x))
            self.spectrum.append(unfold((u * e[:, None, :]) @ uh))
            if self.factors is not None:
                fac = self.factors.channels[i]
                ao = xp.concatenate((fac.o, fac.v), axis=2) @ xp.asarray(uh)
                # chi_R(I,S) = 1/N sum_k exp(ik(S-R)) chi_k(I).
                blocks = xp.asarray(phase.T.conj() / np.sqrt(self.nk))
                vals = (
                    self.factors.fft(
                        ao[:, :, None, :] * blocks[:, None, :, None], inverse=True
                    )
                    * self.nk
                )
                self.values.append(vals.real.reshape(self.nk, -1, self.size))

    @property
    def size(self):
        return self.nao * self.nk

    def eri(self, i, j, a, b, c, d):
        """(a_i b_i | c_j d_j), chemist's convention, real supercell basis."""
        shape = tuple(x.shape[1] for x in (a, b, c, d))
        if not all(shape):
            return np.zeros(shape)
        if self.factors is None:
            coeff = tuple(self.x @ x for x in (a, b, c, d))
            return ao2mo.general(self.mf.mol, coeff, compact=False).reshape(shape)
        xp = self.xp
        fac = self.factors

        def pairs(spin, left, right):
            vals = self.values[spin]
            return (vals @ xp.asarray(left))[:, :, :, None] * (
                vals @ xp.asarray(right)
            )[:, :, None, :]

        # Fourier transform one side and apply V(q). Chunk the other side by
        # cell so that a fragment x all-virtual MP2 bath fits on the device.
        left = pairs(i, a, b).reshape(self.nk, len(fac.kernel[0]), -1)
        potential = fac.fft(fac.kernel @ fac.fft(left), inverse=True).real
        result = xp.zeros((shape[0] * shape[1], shape[2] * shape[3]))
        vc = self.values[j] @ xp.asarray(c)
        vd = self.values[j] @ xp.asarray(d)
        for l, r, s in zip(potential, vc, vd, strict=True):
            result += l.T @ (r[:, :, None] * s[:, None, :]).reshape(len(r), -1)
        return host(result).reshape(shape)

    def ring(self):
        """Full dRPA and additive SOSEX per cell with the same fitted kernel."""
        xp, fac = self.xp, self.factors
        if fac is None:
            gap, b, k = (xp.asarray(a) for a in direct.molecular(self.mf))
            return host(xp.stack(direct.energies(direct.closed(gap, b, xp), b, k, xp)))
        total = xp.zeros(2)
        for q in range(self.nk):
            gap, rho = fac.density(q)
            b = (fac.degeneracy / self.nk) * (rho @ fac.kernel[q] @ rho.conj().T)
            t = direct.closed(gap, b, xp)
            total += xp.stack(direct.energies(t, b, fac.dense_exchange(q), xp))
        return host(total) / self.nk
