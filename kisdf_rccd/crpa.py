"""Constrained RPA on k-ISDF factors, in atomic units.

Weights are diagonal band populations of an orthogonal projector. This is
weighted cRPA for entangled bands, exact transition exclusion for a window.
Use the same local AO coefficients in Factors.build(targets=...) and
LocalSpace.from_mf. Orbital arrays use each spin's occupied-then-virtual order.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .compressed import frequencies, log_integrand
from .direct import frozen_count, hermitian
from .isdf import Factors, shift


def band_window(x, window):
    """Zero-based band slice or list, or one per spin in an (alpha, beta) tuple."""
    windows = (
        window
        if x.unrestricted and isinstance(window, tuple)
        else [window] * len(x.channels)
    )
    out = []
    for ch, sel in zip(x.channels, windows, strict=True):
        w = x.xp.zeros((len(x.kernel), ch.eo.shape[-1] + ch.ev.shape[-1]))
        w[:, sel] = 1
        out.append(w)
    return tuple(out)


def _weights(x, weights):
    out = []
    for ch, w in zip(x.channels, weights, strict=True):
        w = x.xp.asarray(w)
        no = ch.eo.shape[-1]
        if (
            w.shape != (len(x.kernel), no + ch.ev.shape[-1])
            or w.dtype.kind == "c"
            or not x.xp.all((w >= 0) & (w <= 1))
        ):
            raise ValueError("Expected per-spin band weights[k,n] in [0,1]")
        if no and ch.ev.shape[-1]:
            out.append((ch, w[:, :no], w[:, no:]))
    return out


def _parts(hole, particle, part):
    if part == "active":
        return [(hole, particle)]
    if part == "rest":
        # Avoid cancellation for a weak residual response.
        return [(1 - hole, None), (hole, 1 - particle)]
    if part == "full":
        return [(None, None)]
    raise ValueError("Expected full, active or rest polarization")


def _scale(orbitals, weights, xp):
    return orbitals if weights is None else orbitals * xp.sqrt(weights[:, None, :])


def _local_pairs(local, ka, xp):
    """Fourier component of a home-cell Wannier pair, including 1/Nk."""
    nk, p, n = local.shape
    pairs = xp.einsum("kip,kir->ipr", local.conj(), local[ka])
    return pairs.reshape(p, n * n) / nk


def _check_frequency(omega):
    if not np.isfinite(omega) or omega < 0:
        raise ValueError("Expected a finite nonnegative imaginary frequency")


class Block:
    """One momentum transfer. Reuse its Coulomb root for every frequency.

    separate=True uses the repository's separable resolvent without a
    particle-hole table. Otherwise evaluate the weighted transition Gram.
    """

    def __init__(self, x, q, weights, *, separate=False):
        self.x, self.q, self.xp = x, q, x.xp
        self.channels = _weights(x, weights)
        self.ka = shift(x.mesh, np.arange(len(x.kernel)), q)
        self.c = x.root(q)
        self.separate = separate
        self.bare = all(
            bool(self.xp.all(h == 1) & self.xp.all(a == 1)) for _, h, a in self.channels
        )

    @cached_property
    def transitions(self):
        d, u = self.x.transitions(self.q, self.c)
        keep = self.xp.concatenate(
            [(h[:, :, None] * a[self.ka, None, :]).ravel() for _, h, a in self.channels]
        )
        return d, u, keep

    def _separate(self, omega, part):
        chi = 0
        for ch, h, a in self.channels:
            for i, j in _parts(h, a, part):
                scaled = Factors(
                    ch.mesh,
                    ch.eo,
                    ch.ev,
                    _scale(ch.o, i, self.xp),
                    _scale(ch.v, j, self.xp),
                    ch.kernel,
                    self.xp,
                    degeneracy=ch.degeneracy,
                )
                chi = chi + scaled.polarizability(self.q, omega)
        return hermitian(-self.c.conj().T @ chi @ self.c)

    def pi(self, omega=0.0, part="rest"):
        """Positive response in the Coulomb root basis."""
        _check_frequency(omega)
        if self.separate:
            return self._separate(omega, part)
        d, u, keep = self.transitions
        r = u / (d**2 + omega * omega)[:, None]
        if part == "active":
            r *= keep[:, None]
        elif part == "rest":
            r *= (1 - keep)[:, None]
        elif part != "full":
            raise ValueError("Expected full, active or rest polarization")
        return hermitian(u.conj().T @ ((2 * d[:, None]) * r))

    def _chol(self, omega, part):
        return self.xp.linalg.cholesky(self.xp.eye(len(self.c)) + self.pi(omega, part))

    def energy(self, nw=32, part="rest"):
        """dRPA log integral per q. Average over q for energy per cell."""
        if self.separate:
            gap = self.xp.concatenate(
                [
                    self.xp.stack(
                        (
                            (ch.ev[self.ka].min(axis=1) - ch.eo.max(axis=1)).min(),
                            (ch.ev[self.ka].max(axis=1) - ch.eo.min(axis=1)).max(),
                        )
                    )
                    for ch, _, _ in self.channels
                ]
            )
        else:
            gap = self.transitions[0]
        total = 0.0
        for w, dw in frequencies(gap, nw, self.xp):
            total += dw * log_integrand(self._chol(w, part), self.xp)
        return total / (2 * np.pi)

    def screened(self, omega=0.0, *, pairs=None, part="rest"):
        """W or pairs^H W pairs. Only solve with the positive dielectric."""
        if part == "rest" and self.bare:
            _check_frequency(omega)
            v = self.x.kernel[self.q]
            return v.copy() if pairs is None else hermitian(pairs.conj().T @ v @ pairs)
        if self.xp is np:
            from scipy.linalg import solve_triangular
        else:
            from cupyx.scipy.linalg import solve_triangular

        rhs = self.c.conj().T
        if pairs is not None:
            rhs = rhs @ pairs
        y = solve_triangular(self._chol(omega, part), rhs, lower=True)
        return hermitian(y.conj().T @ y)


def interactions(x, weights, omega=(0.0,), *, separate=False):
    """Return (bare[p,q,r,s], screened[w,p,q,r,s]) in chemists' order."""
    if x.local is None:
        raise ValueError("Build factors with local targets")
    xp = x.xp
    nk, _, n = x.local.shape
    bare = xp.zeros((n * n, n * n), dtype=xp.result_type(x.local, x.kernel))
    result = xp.zeros((len(omega), *bare.shape), dtype=bare.dtype)
    for q in range(nk):
        block = Block(x, q, weights, separate=separate)
        pairs = _local_pairs(x.local, block.ka, xp)
        bare += pairs.conj().T @ x.kernel[q] @ pairs
        for j, w in enumerate(omega):
            result[j] += block.screened(w, pairs=pairs)

    def tensor(a):
        return (a / nk).reshape(*a.shape[:-2], n, n, n, n).swapaxes(-4, -3)

    return tensor(bare), tensor(result)


def hubbard(eri):
    """Mean diagonal U and mean exchange J over distinct orbital pairs."""
    n = eri.shape[-1]
    i, j = np.triu_indices(n, 1)
    p = np.arange(n)
    u = eri[..., p, p, p, p].real.mean(axis=-1)
    javg = eri[..., i, j, j, i].real.mean(axis=-1) if n > 1 else u * 0
    return u, javg


@dataclass
class Hamiltonian:
    """Static spin-resolved one-body matrices, shared ERIs and scalar shift."""

    h1: tuple
    eri: np.ndarray
    ecore: float

    def fci(self, nelec, **kwargs):
        """PySCF real FCI for a chosen (Nalpha, Nbeta) sector."""
        from pyscf import fci

        h1, eri = np.real_if_close(np.asarray(self.h1)), np.real_if_close(self.eri)
        if np.iscomplexobj(h1) or np.iscomplexobj(eri):
            raise ValueError("PySCF FCI requires real integrals")
        if len(h1) == 1:
            solver = fci.direct_spin1
            h1 = h1[0]
        else:
            solver = fci.direct_uhf
            eri = (eri,) * 3
        return solver.kernel(h1, eri, len(self.eri), nelec, ecore=self.ecore, **kwargs)


@dataclass
class LocalSpace:
    """Local orbitals and projected mean-field data, in a common spin basis."""

    coeff: np.ndarray
    weights: tuple
    density: tuple
    fock: tuple
    reference_energy: float

    @classmethod
    def from_mf(cls, mf, targets, *, frozen=0):
        """Symmetric orthonormalization within the supplied AO span at each k.

        A 2-D matrix denotes the same AO combination at every k. Use the
        returned coeff, not the trial functions, for the joint ISDF fit.
        """
        periodic = hasattr(mf, "cell")
        if periodic:
            mf = mf.to_kscf()
        s = np.asarray(mf.get_ovlp()).reshape(-1, mf.mol.nao, mf.mol.nao)
        nk, nao, _ = s.shape
        t = np.asarray(targets)
        if t.ndim == 2:
            t = np.broadcast_to(t, (nk, *t.shape))
        if t.ndim != 3 or t.shape[:2] != (nk, nao) or not t.shape[2]:
            raise ValueError("Expected nonempty targets[k,AO,p]")
        eig, v = np.linalg.eigh(t.conj().swapaxes(1, 2) @ s @ t)
        if np.any(eig[:, 0] <= 1e-12 * eig[:, -1]):
            raise ValueError("Linearly dependent local targets")
        c = t @ (v / np.sqrt(eig[:, None, :])) @ v.conj().swapaxes(1, 2)
        occ = np.asarray(mf.mo_occ)
        occ = occ.reshape(-1, nk, occ.shape[-1])
        frozen = frozen_count(frozen, np.count_nonzero(occ[:, 0], axis=-1))
        coeff = np.asarray(mf.mo_coeff).reshape(len(occ), nk, nao, -1)
        eps = np.asarray(mf.mo_energy).reshape(occ.shape)
        if not periodic:
            # Rebuild at the final density. Stored eigenvalues can be from
            # the preceding iteration or a one-electron core diagonalization.
            fock = np.asarray(mf.get_fock(dm=mf.make_rdm1())).reshape(
                len(occ), nao, nao
            )
        w, d, f = [], [], []
        for spin, (mo, en, pop) in enumerate(zip(coeff, eps, occ, strict=True)):
            b = mo.conj().swapaxes(1, 2) @ s @ c
            bh = b.conj().swapaxes(1, 2)
            if not np.allclose(bh @ b, np.eye(c.shape[-1]), atol=1e-8, rtol=0):
                raise ValueError("Local targets outside the MO span")
            if not np.all((pop == 0) | (pop == 2 // len(occ))):
                raise ValueError("Integer occupations required")
            rho = pop * (len(occ) / 2)
            d.append((bh @ (rho[..., None] * b)).mean(axis=0))
            if periodic:
                f.append((bh @ (en[..., None] * b)).mean(axis=0))
            else:
                f.append(c[0].conj().T @ fock[spin] @ c[0])
            ordered = np.argsort(-rho, axis=1, kind="stable")[:, frozen:]
            prob = np.take_along_axis((abs(b) ** 2).sum(axis=2), ordered, axis=1)
            if prob.max() > 1 + 1e-8:
                raise ValueError("Invalid projector weights")
            prob[abs(prob - 1) < 1e-12] = 1
            w.append(prob.clip(0, 1))
        return cls(c, tuple(w), tuple(d), tuple(f), float(mf.e_tot))

    def hamiltonian(self, eri):
        """Normal order around the reference using this interaction throughout.

        Remove the projected Hartree and same-spin exchange of the local
        reference density. Fix the scalar by its mean-field expectation.
        The caller chooses the charge sector for a noninteger projection.
        """
        if hasattr(eri, "get"):
            eri = eri.get()
        eri = np.asarray(eri)
        if eri.shape != (self.coeff.shape[-1],) * 4:
            raise ValueError("Expected one local four-index interaction")
        g = 2 // len(self.density)
        hartree = np.einsum("pqrs,sr->pq", eri, g * sum(self.density))
        h1, ecore = [], self.reference_energy
        for d, f in zip(self.density, self.fock, strict=True):
            v = hartree - np.einsum("psrq,sr->pq", eri, d)
            h1.append(hermitian(f - v))
            ecore -= g * np.trace((f - 0.5 * v) @ d).real
        return Hamiltonian(tuple(h1), eri, float(ecore))
