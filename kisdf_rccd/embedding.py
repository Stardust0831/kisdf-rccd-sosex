"""Schmidt baths and subtractive WFT in direct RPA (+ SOSEX)."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import direct
from .embedding_integrals import Reference
from .embedding_solvers import Hamiltonian
from .isdf import host

__all__ = ["Fragment", "Reference", "embed"]


def _split(basis, indices, tol):
    # The two projections D|F> and (1-D)|F> together span F plus exactly
    # one bath orbital for each fractionally occupied Schmidt eigenvector.
    _, s, vh = np.linalg.svd(basis[indices], full_matrices=True)
    n = np.count_nonzero(s > tol)
    return basis @ vh[:n].T, basis @ vh[n:].T


def _canonical(f, c):
    e, u = np.linalg.eigh(c.T @ f @ c)
    return c @ u, e


def _natural(env, basis, dm):
    c = basis.T @ env
    w, v = np.linalg.eigh(c.T @ dm @ c)
    return env @ v[:, ::-1], np.maximum(w[::-1], 0)


class Fragment:
    """Indices of orthonormal Loewdin AOs in one or more translated cells."""

    def __init__(self, ref, indices, *, tol=1e-10, bath="MP2"):
        self.ref = ref
        if bath not in ("MP2", "dRPA"):
            raise ValueError("Expected MP2 or dRPA natural orbitals")
        self.bath = bath
        ids = np.asarray(list(indices))
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or min(ids) < 0
            or max(ids) >= ref.size
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Expected distinct in-range fragment AO indices")
        self.indices = ids
        self.occ = [_split(c, ids, tol) for c in ref.occupied]
        self.vir = [_split(c, ids, tol) for c in ref.virtual]

    @cached_property
    def bno(self):
        """Hole and particle natural orbitals from local correlated pairs.

        Keep one hole in the Schmidt occupied space. The partner hole and both
        particles are unrestricted. Trace their Gram densities over all spin
        partners before diagonalizing in the environment complement.
        """
        ref = self.ref
        if self.bath == "dRPA":
            return list(zip(self._rpa_bath(True), self._rpa_bath(False), strict=True))
        occ = [
            _canonical(f, o) for f, o in zip(ref.spectrum, ref.occupied, strict=True)
        ]
        vir = [_canonical(f, v) for f, v in zip(ref.spectrum, ref.virtual, strict=True)]
        holes = [np.zeros((len(e), len(e))) for _, e in occ]
        particles = [np.zeros((len(e), len(e))) for _, e in vir]
        for s, (o, _) in enumerate(self.occ):
            u, ei = _canonical(ref.spectrum[s], o)
            v, ea = vir[s]
            for t, (w, ej) in enumerate(occ):
                z, eb = vir[t]
                if not (len(ei) and len(ej) and len(ea) and len(eb)):
                    continue
                den = (
                    ea[None, :, None, None]
                    - ei[:, None, None, None]
                    + eb[None, None, None, :]
                    - ej[None, None, :, None]
                )
                if den.min() <= 0:
                    raise ValueError("MP2 bath requires positive excitation gaps")
                amp = -ref.eri(s, t, u, v, w, z) / den
                # The single spatial channel represents both alpha and beta.
                if s == t:
                    same = amp - amp.swapaxes(1, 3)
                    self._trace(s, t, same, 0.5, holes, particles)
                if s != t or ref.mult == 2:
                    self._trace(s, t, amp, 1.0, holes, particles)
        return [
            (
                _natural(self.occ[i][1], o[0], holes[i]),
                _natural(self.vir[i][1], v[0], particles[i]),
            )
            for i, (o, v) in enumerate(zip(occ, vir, strict=True))
        ]

    def _rpa_bath(self, holes):
        """Quasiboson Y Y^T density with the opposite leg confined to DMET."""
        ref, pairs, gaps = self.ref, [], []
        for i, f in enumerate(ref.spectrum):
            o, eo = _canonical(f, ref.occupied[i] if holes else self.occ[i][0])
            v, ev = _canonical(f, self.vir[i][0] if holes else ref.virtual[i])
            pairs.append((o, v))
            gaps.append((ev - eo[:, None]).ravel())
        d = np.concatenate(gaps)
        offsets = np.cumsum([0, *map(len, gaps)])
        b = np.empty((len(d), len(d)))
        for i, (o, v) in enumerate(pairs):
            for j in range(i + 1):
                rows = slice(offsets[i], offsets[i + 1])
                cols = slice(offsets[j], offsets[j + 1])
                g = ref.eri(i, j, o, v, *pairs[j])
                b[rows, cols] = ref.mult * g.reshape(len(gaps[i]), len(gaps[j]))
                b[cols, rows] = b[rows, cols].T
        xp = ref.xp
        t = direct.closed(xp.asarray(d), xp.asarray(b), xp)
        # Y Y^T = T (I - T^2)^(-1) T. Divide restricted charge
        # fluctuations equally between the two spin channels.
        density = (
            host(t @ xp.linalg.solve(xp.eye(len(t)) - t @ t, t)) / ref.mult
            if len(t)
            else b
        )
        for i, (o, v) in enumerate(pairs):
            rows = slice(offsets[i], offsets[i + 1])
            block = density[rows, rows].reshape((o.shape[1], v.shape[1]) * 2)
            if holes:
                yield _natural(self.occ[i][1], o, np.einsum("iaja->ij", block))
            else:
                yield _natural(self.vir[i][1], v, np.einsum("iaib->ab", block))

    @staticmethod
    def _trace(s, t, amp, weight, holes, particles):
        def gram(axis):
            a = np.moveaxis(amp, axis, 0).reshape(amp.shape[axis], -1)
            return a @ a.T

        holes[t] += weight * gram(2)
        particles[s] += weight * 0.5 * gram(1)
        particles[t] += weight * 0.5 * gram(3)

    def orbitals(self, threshold=None):
        """None means minimal DMET, zero includes even exact null directions."""
        if threshold is not None and (threshold < 0 or not np.isfinite(threshold)):
            raise ValueError("Expected a finite non-negative BNO threshold")

        def expand(pair, i, kind):
            base, env = pair
            if threshold is None:
                return base
            if threshold:
                env, w = self.bno[i][kind]
                env = env[:, w >= threshold]
            return np.column_stack((base, env))

        return [
            (expand(o, i, 0), expand(v, i, 1))
            for i, (o, v) in enumerate(zip(self.occ, self.vir, strict=True))
        ]

    def hamiltonian(self, threshold=None, *, project=False):
        """Project the EXX-normal-ordered Hamiltonian, preserving its Fock term."""
        r = self.ref
        coeff, counts, weights, focks, spectra = [], [], [], [], []
        for i, (o, v) in enumerate(self.orbitals(threshold)):
            f = r.fock[i]
            o, _ = _canonical(f, o)
            v, _ = _canonical(f, v)
            c = np.column_stack((o, v))
            coeff.append(c)
            counts.append(o.shape[1])
            weights.append(
                o[self.indices].T @ o[self.indices] if project else np.eye(o.shape[1])
            )
            focks.append(c.T @ f @ c)
            spectra.append(c.T @ r.spectrum[i] @ c)
        eri = {}
        for i, a in enumerate(coeff):
            for j in range(i, len(coeff)):
                b = coeff[j]
                g = r.eri(i, j, a, a, b, b)
                eri[i, j] = g
                eri[j, i] = g.transpose(2, 3, 0, 1)
        return Hamiltonian(counts, focks, eri, spectra, weights, coeff, r.xp)


@dataclass(frozen=True)
class Result:
    """Per-cell energies. Low-level arrays contain dRPA and additive SOSEX."""

    exx: float
    full: np.ndarray
    local: np.ndarray
    high: float

    @property
    def totals(self):
        return self.exx + self.high + np.cumsum(self.full - self.local)


def embed(
    ref, fragments, *, threshold=None, method="CCSD(T)", projected=False, full=None
):
    """Replace the local correlation once, in either one cluster or a partition.

    Single-cluster subtraction applies to the whole supercell. For a periodic
    partition give representative fragments of one cell (translation symmetry
    is assumed). Other cells are equivalent. Disjoint incomplete partitions
    leave all unassigned occupied weight at the low level.
    """
    fragments = list(fragments)
    if not fragments or any(f.ref is not ref for f in fragments):
        raise ValueError("Expected fragments from this reference")
    if not projected and len(fragments) != 1:
        raise ValueError("Multiple corrections require projected=True")
    if projected:
        ids = np.concatenate([f.indices for f in fragments]) % ref.nao
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Fragment projectors must not overlap under translation")
    if full is None:
        full = ref.ring()
    low, high = np.zeros(2), 0.0
    for frag in fragments:
        h = frag.hamiltonian(threshold, project=projected)
        low += h.ring()
        high += h.solve(method)
    norm = 1 if projected else ref.nk
    return Result(ref.exx, full, low / norm, high / norm)
