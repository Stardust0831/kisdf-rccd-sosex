"""Ring and wavefunction solvers for one spin-resolved embedded Hamiltonian."""

import itertools
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from pyscf import ao2mo, cc, fci, gto, scf
from scipy.linalg import block_diag

from . import direct
from .isdf import host


def _project(p, q, t):
    # Project one occupied index, averaging equivalent placements.
    return (np.einsum("ik,kjab->ijab", p, t) + np.einsum("jk,ikab->ijab", q, t)) / 2


def converge_cc(solver, eris):
    """Continue stalled DIIS with damped updates at the same tolerances."""
    solver.conv_tol = 1e-13
    solver.conv_tol_normt = 1e-11
    solver.max_cycle = 160
    solver.kernel(eris=eris)
    if not solver.converged:
        solver.diis = False
        solver.iterative_damping = 0.7
        solver.max_cycle = 300
        solver.kernel(solver.t1, solver.t2, eris=eris)
    if not solver.converged:
        raise RuntimeError("CCSD did not converge")
    return solver.e_corr, solver.t1, solver.t2


@dataclass
class Hamiltonian:
    counts: list
    focks: list
    eri: dict
    spectra: list
    weights: list
    coefficients: list
    xp: object

    @property
    def restricted(self):
        return len(self.counts) == 1

    @property
    def projected(self):
        return any(not np.array_equal(w, np.eye(len(w))) for w in self.weights)

    @cached_property
    def h1(self):
        """Undo active normal ordering only. The frozen Hartree and exchange remain."""
        h = []
        for i, f in enumerate(self.focks):
            a = f.copy()
            for j, n in enumerate(self.counts):
                g = self.eri[i, j]
                a -= (2 if self.restricted else 1) * np.einsum(
                    "pqii->pq", g[:, :, :n, :n]
                )
                if i == j:
                    a += np.einsum("piiq->pq", g[:, :n, :n, :])
            h.append(a)
        return h

    def ring(self):
        """Direct and exchange traces, with the same occupied projector as CC."""
        gaps, rotations, weights = [], [], []
        for n, f, p in zip(self.counts, self.spectra, self.weights, strict=True):
            eo, o = np.linalg.eigh(f[:n, :n])
            ev, v = np.linalg.eigh(f[n:, n:])
            gaps.append((ev - eo[:, None]).ravel())
            rotations.append((o, v))
            weights.append(o.T @ p @ o)
        d = np.concatenate(gaps)
        if len(d) == 0:
            return np.zeros(2)
        b, k = np.empty((len(d), len(d))), np.zeros((len(d), len(d)))
        offset = np.cumsum([0, *map(len, gaps)])
        for i, (o, v) in enumerate(rotations):
            n = len(o)
            left = slice(offset[i], offset[i + 1])
            for j, (u, w) in enumerate(rotations):
                m = len(u)
                right = slice(offset[j], offset[j + 1])
                g = self.eri[i, j][:n, n:, :m, m:]
                a = np.einsum("iajb,ik,ac,jl,bd->kcld", g, o, v, u, w, optimize=True)
                shape = (len(gaps[i]), len(gaps[j]))
                b[left, right] = (2 if self.restricted else 1) * a.reshape(shape)
                if i == j:
                    k[left, left] = a.swapaxes(1, 3).reshape(shape)
        xp = self.xp
        t = host(direct.closed(xp.asarray(d), xp.asarray(b), xp))
        if self.projected:
            for i, p in enumerate(weights):
                if gaps[i].size:
                    rows = slice(offset[i], offset[i + 1])
                    t[rows] = (p @ t[rows].reshape(len(p), -1)).reshape(t[rows].shape)
        return np.array(direct.energies(t, b, k))

    @cached_property
    def determinant(self):
        return (2 if self.restricted else 1) * sum(
            np.trace((h + f)[:n, :n]) / 2
            for h, f, n in zip(self.h1, self.focks, self.counts, strict=True)
        )

    def _mf(self):
        # Disjoint AO blocks accommodate independent alpha/beta Schmidt spaces.
        # The MO spaces themselves contain only the corresponding spin block.
        counts = self.counts * 2 if self.restricted else self.counts
        mol = gto.M(verbose=0, charge=-sum(counts), spin=counts[0] - counts[1])
        mol.incore_anyway = True
        mf = scf.RHF(mol) if self.restricted else scf.UHF(mol)
        h = block_diag(*self.h1)
        n = len(h)
        eye = np.eye(n)
        blocks = np.cumsum([0, *map(len, self.h1)])
        coeff, occ, energies = [], [], []
        slices = [slice(a, b) for a, b in itertools.pairwise(blocks)]
        g = np.zeros((n,) * 4)
        for i, s in enumerate(slices):
            coeff.append(eye[:, s])
            occ.append((np.arange(len(self.h1[i])) < self.counts[i]).astype(float))
            energies.append(self.focks[i].diagonal())
            for j, t in enumerate(slices):
                g[s, s, t, t] = self.eri[i, j]
        mf.get_hcore = lambda *args: h
        mf.get_ovlp = lambda *args: eye
        mf._eri = ao2mo.restore(4, g, n)
        if self.restricted:
            mf.mo_coeff, mf.mo_occ, mf.mo_energy = coeff[0], 2 * occ[0], energies[0]
        else:
            mf.mo_coeff, mf.mo_occ, mf.mo_energy = (
                tuple(coeff),
                tuple(occ),
                tuple(energies),
            )
        mf.e_tot = self.determinant
        mf.converged = True
        return mf

    def _fci(self):
        counts = self.counts * 2 if self.restricted else self.counts
        n = max(map(len, self.h1))
        h, g = [], []
        # PySCF direct_uhf takes equal orbital counts. Decoupled unused
        # virtuals in the smaller channel cannot mix with the physical CI.
        for i in (0, len(self.counts) - 1):
            hi = self.h1[i]
            h.append(block_diag(hi, np.eye(n - len(hi)) * 1e6))
        for i, j in ((0, 0), (0, len(self.counts) - 1), (len(self.counts) - 1,) * 2):
            a = self.eri[i, j]
            g.append(np.pad(a, [(0, n - k) for k in a.shape]))
        solver = fci.direct_uhf.FCISolver()
        solver.conv_tol = 1e-14
        e, ci = solver.kernel(h, g, n, tuple(counts))
        if not solver.converged:
            raise RuntimeError("Embedded FCI did not converge")
        if not self.projected:
            return e - self.determinant
        # Reference-to-CI transition blocks give the singles and full doubles,
        # including zero-sized blocks for a filled or empty spin sector.
        c0 = ci[0, 0]
        if abs(c0) < 1e-10:
            raise ValueError("FCI projection requires a nonzero determinant overlap")
        ref = np.zeros_like(ci)
        ref[0, 0] = 1
        dm1, dm2 = solver.trans_rdm12s(ref, ci, n, tuple(counts))
        p = self.weights * 2 if self.restricted else self.weights
        f = self.focks * 2 if self.restricted else self.focks
        total = 0.0
        for i, m in enumerate(counts):
            total += np.vdot(f[i][:m, m:], p[i] @ dm1[i][m : len(f[i]), :m].T)
        for (i, j), a in zip(((0, 0), (0, 1), (1, 1)), g, strict=True):
            m, l = counts[i], counts[j]
            t = dm2[2 * i + j][:m, m:, :l, l:].transpose(0, 2, 1, 3)
            ovov = a[:m, m:, :l, l:]
            total += (0.5 if i == j else 1.0) * np.einsum(
                "iajb,ijab", ovov, _project(p[i], p[j], t)
            )
        return total / c0

    def _cc(self, triples):
        mf = self._mf()
        solver = cc.CCSD(mf) if self.restricted else cc.UCCSD(mf)
        eris = solver.ao2mo()
        e, t1, t2 = converge_cc(solver, eris)
        if not self.projected:
            return e + (solver.ccsd_t(eris=eris) if triples else 0.0)
        p, q = self.weights[0], self.weights[-1]
        if self.restricted:
            a, b = p @ t1, _project(p, p, t2)

            def shift(sign):
                return t1 + sign * a, t2 + sign * b
        else:
            a = (p @ t1[0], q @ t1[1])
            b = (_project(p, p, t2[0]), _project(p, q, t2[1]), _project(q, q, t2[2]))

            def shift(sign):
                return (
                    tuple(x + sign * y for x, y in zip(t1, a, strict=True)),
                    tuple(x + sign * y for x, y in zip(t2, b, strict=True)),
                )

        # CC energy is linear in t2 and linear + quadratic in t1. Polarize
        # the quadratic part. (T) is homogeneous quadratic in (t1,t2).
        def energy(u, v):
            return solver.energy(u, v, eris=eris)

        neg = -a if self.restricted else tuple(-x for x in a)
        linear = (energy(a, b) - energy(neg, b)) / 2
        uplus, vplus = shift(1)
        uminus, vminus = shift(-1)
        zero = (
            np.zeros_like(a) if self.restricted else tuple(np.zeros_like(x) for x in a)
        )
        result = (
            energy(zero, b) + (energy(uplus, b) - energy(uminus, b)) / 4 + linear / 2
        )
        if triples:
            result += (
                solver.ccsd_t(uplus, vplus, eris=eris)
                - solver.ccsd_t(uminus, vminus, eris=eris)
            ) / 4
        return result

    def solve(self, method="CCSD(T)"):
        if method not in ("CCSD", "CCSD(T)", "FCI"):
            raise ValueError("Expected CCSD, CCSD(T) or FCI")
        rank = sum(
            min(n, len(f) - n) for n, f in zip(self.counts, self.focks, strict=True)
        ) * (2 if self.restricted else 1)
        if not rank:
            return 0.0
        if method == "FCI":
            return self._fci()
        triples = method == "CCSD(T)" and rank >= 3
        if triples and any(
            n == len(f) for n, f in zip(self.counts, self.focks, strict=True)
        ):
            # Freeze a filled spectator in the Fock term. PySCF handles an
            # empty spin in (T), but divides by zero for zero virtuals.
            counts = [
                n if n < len(f) else 0
                for n, f in zip(self.counts, self.focks, strict=True)
            ]
            weights = [w[:n, :n] for n, w in zip(counts, self.weights, strict=True)]
            return replace(self, counts=counts, weights=weights)._cc(True)
        return self._cc(triples)
