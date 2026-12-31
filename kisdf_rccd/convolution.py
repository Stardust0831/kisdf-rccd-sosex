"""Laplace–Galerkin drCCD with all-transfer FFT moments.

The transition matrix R[kia,I] = o[k,I,i] v[k+q,I,a]* follows Factors.transitions.
The shared, unweighted basis W_t = exp(-tau_t Delta) R gives T = W Z W^H.
Only the optional inspection routines on Block visit individual transitions.
"""

from dataclasses import dataclass
from math import comb, prod

import numpy as np

from .direct import closed, hermitian
from .isdf import shift


def _fft(xp):
    if xp is np:
        from scipy import fft
    else:
        from cupyx.scipy import fft
    return fft


def _inputs(factors):
    xp = factors.xp
    mesh = tuple(factors.mesh)
    o, v = (xp.asarray(x, complex) for x in (factors.o, factors.v))
    eo, ev = (xp.asarray(x, float) for x in (factors.eo, factors.ev))
    if (
        len(mesh) != 3
        or min(mesh) < 1
        or prod(mesh) != len(o)
        or o.ndim != 3
        or v.ndim != 3
        or o.shape[:2] != v.shape[:2]
        or eo.shape != o.shape[::2]
        or ev.shape != v.shape[::2]
        or min(*o.shape, *v.shape) == 0
    ):
        raise ValueError("Expected (Nk,P,nband) orbitals and (Nk,nband) energies")
    if not all(xp.isfinite(x).all() for x in (o, v, eo, ev)):
        raise ValueError("Nonfinite orbital data")
    if ev.min() <= eo.max():
        raise ValueError("Positive indirect gap required")
    return o, v, eo, ev, mesh


def _times(taus):
    # Distinct time sums serve as host dictionary keys, even on the GPU.
    if hasattr(taus, "__cuda_array_interface__"):
        taus = taus.get()
    taus = np.asarray(taus, float)
    if (
        taus.ndim != 1
        or not taus.size
        or not np.isfinite(taus).all()
        or np.any(taus < 0)
    ):
        raise ValueError("Expected finite nonnegative Laplace nodes")
    return taus


def shared_taus(factors, m):
    """Heuristic shared nodes from the extrema of all excitation gaps."""
    inputs = [_inputs(x) for x in factors.active]
    if m < 1:
        raise ValueError("At least one time node required")
    gap = min(ev.min() - eo.max() for _, _, eo, ev, _ in inputs)
    width = max(ev.max() - eo.min() for _, _, eo, ev, _ in inputs)
    return np.r_[0.0, np.geomspace(2 / float(width), 4 / float(gap), m - 1)]


def _moments(o, v, eo, ev, mesh, s, order, xp):
    # The midpoint cancels from each product and both exponentials decay.
    mu = eo.max() + 0.5 * (ev.min() - eo.max())
    n, p, _ = o.shape
    axes = (0, 1, 2)
    fft = _fft(xp)

    def propagate(x, energy):
        w = xp.exp(-s * energy)
        for _ in range(order + 1):
            gram = (x * w[:, None, :]) @ x.conj().swapaxes(1, 2)
            yield fft.fftn(gram.reshape(*mesh, p, p), axes=axes)
            w = w * energy

    occ = [a.conj() for a in propagate(o, mu - eo)]
    vir = list(propagate(v, ev - mu))
    out = xp.empty((order + 1, n, p, p), complex)
    for j in range(order + 1):
        spec = sum(comb(j, a) * occ[a] * vir[j - a] for a in range(j + 1))
        # The inverse FFT returns a sum over k. The spin/mesh weight is in U.
        h = fft.ifftn(spec, axes=axes).reshape(n, p, p)
        out[j] = (h + h.conj().swapaxes(1, 2)) * 0.5
    return out


def _combined_moments(inputs, s, order, xp):
    h = _moments(*inputs[0], s, order, xp)
    for data in inputs[1:]:
        h += _moments(*data, s, order, xp)
    return h


def moments(factors, s, order=1):
    """R^H Delta^j exp(-s Delta) R for every transfer, indexed by j,q,I,J."""
    if order not in (0, 1, 2) or not np.isfinite(s) or s < 0:
        raise ValueError("Expected nonnegative time and order 0, 1 or 2")
    return _combined_moments([_inputs(x) for x in factors.active], s, order, factors.xp)


def _row(factors, taus, q, index):
    xp = factors.xp
    if factors.unrestricted:
        spin, *index = index
        factors = factors.channels[spin]
    k, i, a = index
    ka = shift(factors.mesh, k, q)
    rho = factors.o[k, :, i] * factors.v[ka, :, a].conj()
    decay = xp.exp(-xp.asarray(taus) * (factors.ev[ka, a] - factors.eo[k, i]))
    return xp.outer(decay, rho).ravel()


def core_element(factors, cores, taus, q, left, right):
    """Read a single T element from saved cores, touching only transfer q.

    Use (k,i,a) for restricted or (spin,k,i,a) for explicit spins (0 or 1).
    """
    taus = _times(taus)
    a, b = (_row(factors, taus, q, index) for index in (left, right))
    return a @ factors.xp.asarray(cores[q]).reshape(len(a), len(b)) @ b.conj()


@dataclass
class Block:
    """Projected amplitude T = Q tbar Q^H, Q = W transform, for one transfer."""

    q: int
    taus: np.ndarray
    transform: np.ndarray
    tbar: np.ndarray
    energy: float
    residual_norm: float | None = None
    interaction_norm: float | None = None

    @property
    def rank(self):
        return len(self.tbar)

    @property
    def core(self):
        """Z on flattened (time, point) pairs. No transition index."""
        return hermitian(self.transform @ self.tbar @ self.transform.conj().T)

    def element(self, factors, left, right):
        """Evaluate one amplitude, using the indices of core_element."""

        a = _row(factors, self.taus, self.q, left) @ self.transform
        b = _row(factors, self.taus, self.q, right) @ self.transform
        return a @ self.tbar @ b.conj()

    def basis(self, factors):
        """Expand Q for this q only, in (spin,k,i,a) order."""
        xp = factors.xp
        d, rho = factors.density(self.q)
        p = rho.shape[1]
        result = xp.zeros((len(d), self.rank), complex)
        for j, s in enumerate(self.taus):
            result += xp.exp(-s * d)[:, None] * (
                rho @ self.transform[j * p : (j + 1) * p]
            )
        return result

    def apply(self, factors, vector):
        """Apply T to a vector or matrix without forming T."""
        qmat = self.basis(factors)
        return qmat @ (self.tbar @ (qmat.conj().T @ factors.xp.asarray(vector)))

    def dense(self, factors):
        """Expand T for small-system checks only."""
        qmat = self.basis(factors)
        return qmat @ self.tbar @ qmat.conj().T


def _norms(a, a2, t, qu, lu, g, full, xp):
    """Full residual and interaction norms via orthogonal block Grams.

    qu = Q^H U, lu = Q^H Delta U, g = U^H U and B = U U^H.
    With P = I - Q Q^H the off-diagonal residual block is
    (P Delta Q) t + (P U) y^H, and the outer block is (P U) (P U)^H.
    """
    y = qu + t @ qu
    inner = a @ t + t @ a + y @ y.conj().T
    norm2 = xp.linalg.norm(inner) ** 2
    if not full:
        bb, bf, ff = a2 - a @ a, lu - a @ qu, g - qu.conj().T @ qu
        cross = (
            xp.vdot(t, bb @ t)
            + 2 * xp.vdot(t, bf @ y.conj().T)
            + xp.vdot(y.conj().T, ff @ y.conj().T)
        ).real
        # Gram differences lose precision close to a zero residual.
        norm2 += 2 * xp.maximum(0.0, cross) + xp.linalg.norm(ff) ** 2
    return float(xp.sqrt(norm2)), float(xp.linalg.norm(g))


def _block(q, taus, c, table, nph, s_tol, noise, diagnostics, xp):
    """Project in the Coulomb-weighted basis [exp(-tau Delta) U], U = R C."""
    m, p = len(taus), len(c)

    def gram(j):
        out = xp.empty((m, p, m, p), complex)
        for i, t in enumerate(taus):
            for k in range(i + 1):
                sub = c.conj().T @ table[t + taus[k]][j] @ c
                out[i, :, k, :] = sub
                out[k, :, i, :] = sub.conj().T
        return hermitian(out.reshape(m * p, m * p))

    eig, vec = xp.linalg.eigh(gram(0))
    # A whole transfer may vanish by symmetry. Never normalize FFT noise
    # against itself, even when the largest local eigenvalue is positive.
    threshold = xp.maximum(s_tol * eig[-1], noise * xp.linalg.norm(c) ** 2)
    rank = int(xp.count_nonzero(eig > threshold))
    # eigh sorts ascending. Slice once to avoid two dynamic mask allocations.
    keep = slice(len(eig) - rank, None)
    orth = vec[:, keep] / xp.sqrt(eig[keep])
    transform = (c @ orth.reshape(m, p, rank)).reshape(m * p, rank)

    def project(j):
        return hermitian(orth.conj().T @ gram(j) @ orth)

    def coupling(j):
        return transform.conj().T @ xp.vstack([table[t][j] for t in taus]) @ c

    qu = coupling(0)
    a = project(1)
    b = hermitian(qu @ qu.conj().T)
    if rank:
        # Rotate the projected gap to diagonal form for the existing solver.
        d, u = xp.linalg.eigh(a)
        t = hermitian(u @ closed(d, hermitian(u.conj().T @ b @ u), xp) @ u.conj().T)
    else:
        t = xp.zeros_like(b)
    result = Block(q, taus, transform, t, float(0.5 * xp.vdot(b, t).real))
    if diagnostics:
        g = c.conj().T @ table[0.0][0] @ c
        result.residual_norm, result.interaction_norm = _norms(
            a, project(2), t, qu, coupling(1), g, rank == nph, xp
        )
    return result


def iter_solve(factors, taus, s_tol=1e-10, diagnostics=False):
    """Stream one Block per q from shared FFT moments.

    Drop overlap eigenvalues at the FFT noise floor or below s_tol times
    the largest eigenvalue of the block. Average Block.energy over q.
    Diagnostics use a second gap moment to estimate the full Frobenius
    residual, with cancellation near zero.
    """
    xp = factors.xp
    inputs = [_inputs(x) for x in factors.active]
    n, p, _ = inputs[0][0].shape
    nph = factors.nph
    taus = _times(taus)
    if not 0 < s_tol < 1:
        raise ValueError("Expected 0 < s_tol < 1")
    kernel = factors.kernel
    if (
        kernel.shape != (n, p, p)
        or not xp.isfinite(kernel).all()
        or not xp.allclose(kernel, kernel.conj().swapaxes(1, 2), atol=1e-12, rtol=1e-10)
    ):
        raise ValueError("Expected Hermitian kernel with shape (Nk,P,P)")
    order = 2 if diagnostics else 1
    times = np.unique(np.r_[0.0, taus, np.add.outer(taus, taus).ravel()])
    # Pack only the upper triangle across q, unpack one transfer at a time.
    i, j = xp.triu_indices(p)
    stored = {}
    for s in times:
        h = _combined_moments(inputs, s, order, xp)
        stored[s] = xp.ascontiguousarray(h[:, :, i, j].transpose(1, 0, 2))
        del h
    # Estimate the absolute roundoff scale across transfers at the least
    # damped time in the overlap. The Coulomb weights enter in _block.
    noise = 32 * np.finfo(float).eps * abs(stored[2 * taus.min()][:, 0]).max()
    for q in range(n):
        table = {}
        for s, packed in stored.items():
            a = xp.empty((order + 1, p, p), complex)
            a[:, i, j] = packed[q]
            a[:, j, i] = packed[q].conj()
            table[s] = a
        c = factors.root(q) * np.sqrt(factors.degeneracy / n)
        yield _block(q, taus, c, table, nph, s_tol, noise, diagnostics, xp)


def solve_cores(factors, taus, s_tol=1e-10):
    """Return Z[q,t,I,u,J] with just one momentum axis for SOSEX or storage."""
    n, p, _ = factors.kernel.shape
    taus = _times(taus)
    m = len(taus)
    z = factors.xp.empty((n, m, p, m, p), complex)
    for block in iter_solve(factors, taus, s_tol):
        z[block.q] = block.core.reshape(m, p, m, p)
    return z
