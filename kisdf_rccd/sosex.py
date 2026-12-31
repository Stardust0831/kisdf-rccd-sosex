"""Traditional SOSEX from Laplace–Galerkin cores on a regular mesh (CPU).

With the Factors convention D=o*v.conj(), define O_t(k)=o exp[-t(mu-eo)] o^H
and A_t(k)=v exp[-t(ev-mu)] v^H. For fixed time/point indices t,u,I,J,P,S,
the exchange integrand is

    O_t(k)[I,P] A_t(k+q)[S,I] O_u(l)[S,J] A_u(l+q)[J,P]
    * V(-k-l-q)[P,S].conj() Z(q)[t,I,u,J].

Here V=2*kernel/Nk. Sum over k,l,q and all indices, take the real part and
multiply by -1/(4 Nk). Only the first O line is optionally truncated.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from operator import index

import numpy as np
from scipy import fft

from .convolution import _inputs, _times


def _transform(a, mesh):
    axes = tuple(range(len(mesh)))
    return fft.fftn(a.reshape(*mesh, *a.shape[1:]), axes=axes).reshape(a.shape)


def _distances(mesh):
    grid = np.indices(mesh).reshape(len(mesh), -1)
    return np.minimum(grid, np.asarray(mesh)[:, None] - grid).max(axis=0)


def _prop(x, decay):
    return (x[:, None] * decay[:, :, None, :]) @ x.conj().swapaxes(1, 2)[:, None]


def _lines(factors, cores, taus):
    """Single-momentum arrays shared by both real-space contractions."""
    o, v, eo, ev, mesh = _inputs(factors)
    n, p, _ = o.shape
    taus = _times(taus)
    m = len(taus)
    kernel, cores = np.asarray(factors.kernel), np.asarray(cores)
    if kernel.shape != (n, p, p) or cores.shape != (n, m, p, m, p):
        raise ValueError("Expected kernel[q,P,S] and cores[q,t,I,u,J]")
    if not np.isfinite(kernel).all() or not np.isfinite(cores).all():
        raise ValueError("Nonfinite integrals or amplitudes")
    mu = eo.max() + 0.5 * (ev.min() - eo.max())
    weights = np.exp(-taus[None, :, None] * (mu - eo[:, None, :]))
    occ = _prop(o, weights)
    vir = _prop(v, np.exp(-taus[None, :, None] * (ev[:, None, :] - mu)))
    return o, weights, occ, vir, kernel * (2 / n), cores, mesh


@dataclass
class Exchange:
    """Shared transforms for scanning the cutoff on one occupied propagator."""

    mesh: tuple
    o: np.ndarray
    weights: np.ndarray
    occ_hat: np.ndarray
    vir_hat: np.ndarray
    kernel_hat: np.ndarray
    core_hat: np.ndarray
    error_weight: np.ndarray | None

    def bounds(self):
        """Upper bounds on absolute cutoff errors in Ha/cell, indexed by radius.

        Parseval bounds the mean absolute omitted O_t by the square root of
        its tail power. This bound excludes any error in the supplied cores.
        """
        if self.error_weight is None:
            raise ValueError("Use prepare(..., bounds=True)")
        distance = _distances(self.mesh)
        result = np.zeros(distance.max() + 1)
        tail = np.zeros_like(self.error_weight)
        power = np.zeros((len(result), *tail.shape))
        np.add.at(power, distance, abs(self.occ_hat) ** 2)
        for radius in range(distance.max(), 0, -1):
            tail += power[radius]
            result[radius - 1] = (np.sqrt(tail) * self.error_weight).sum()
        return result

    def _term(self, r, block):
        # Expand O_t(k) in displacements r. Substituting k=-x-l-q separates
        # the sums over x and q into two FFTs indexed by l. In forward phases,
        # X_l=FFT[V*_hat(w+r) A_t_hat(w)], Y_l=FFT[Z_hat(w) A_u_hat(r-w)].
        n, m, p, _ = self.occ_hat.shape
        no = self.o.shape[-1]
        grid = np.arange(n).reshape(self.mesh)
        axes = tuple(range(len(self.mesh)))
        offset = np.unravel_index(r, self.mesh)
        plus = np.roll(grid, tuple(-x for x in offset), axis=axes).ravel()
        minus = np.roll(np.flip(grid), tuple(x + 1 for x in offset), axis=axes).ravel()
        g = self.kernel_hat[plus]
        d = self.vir_hat[minus].swapaxes(-1, -2)
        oc = self.o.conj()
        total = 0j
        for t in range(m):
            b = self.vir_hat[:, t].swapaxes(-1, -2)
            for i in range(0, p, block):
                sel = slice(i, i + block)
                a = self.occ_hat[r, t, sel, :]
                if not np.any(a):
                    continue
                x = _transform(g[:, None, :, :] * b[:, sel, None, :], self.mesh)
                # Split O_u(l)[S,J] into orbital products to avoid P^4 storage.
                x = (x.reshape(n, -1, p) @ self.o).reshape(n, len(a), p, no)
                x *= a[None, :, :, None]
                for u in range(m):
                    z = self.core_hat[:, t, sel, u, :]
                    y = _transform(z[:, :, None, :] * d[:, u, None, :, :], self.mesh)
                    y = (y.reshape(n, -1, p) @ oc).reshape(x.shape)
                    total += np.einsum("lipa,lipa,la->", x, y, self.weights[:, u])
        return -total.real / (4 * n)

    def shells(self, radius=None, block=None, *, workers=1):
        """Contributions by wrapped infinity-norm shell in Ha/cell.

        Use cumsum() for successive cutoff energies. Each worker handles one
        displacement at a time, with at most block points along the I axis.
        """
        dist = _distances(self.mesh)
        radius = dist.max() if radius is None else min(index(radius), dist.max())
        if radius < 0:
            raise ValueError("radius must be nonnegative")
        n, _, p, _ = self.occ_hat.shape
        if block is None:
            # Target about 32 MiB per FFT work array in the I dimension.
            block = max(1, (32 << 20) // (n * p * p * 16))
        if block < 1:
            raise ValueError("block must be positive")
        shells = np.zeros(radius + 1)
        selected = np.flatnonzero(dist <= radius)
        if workers == 1:
            for r in selected:
                shells[dist[r]] += self._term(r, block)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                values = pool.map(partial(self._term, block=block), selected)
                for r, val in zip(selected, values, strict=True):
                    shells[dist[r]] += val
        return shells


def _error_weight(occ, vir, kernel, cores):
    # Maximize A over k, use |O_u(l)[S,J]| <= c_S c_J, then sum |V| and
    # |Z| over their independent momenta. The remaining sums over S,J separate.
    _, m, p, _ = occ.shape
    vmax = abs(kernel).sum(axis=0)
    zmax = abs(cores).sum(axis=0)
    b = abs(vir).max(axis=0)
    c = np.sqrt(np.maximum(0.0, occ.diagonal(axis1=-2, axis2=-1).real.max(axis=0)))
    w = np.zeros((m, p, p))
    for t in range(m):
        for u in range(m):
            w[t] += ((b[t].T * c[u]) @ vmax.T) * ((zmax[t, :, u, :] * c[u]) @ b[u])
    return w * 0.25


def prepare(factors, cores, taus, *, bounds=False):
    """Transform all momenta once, optionally preparing a cutoff error bound."""
    o, weights, occ, vir, kernel, cores, mesh = _lines(factors, cores, taus)
    n = len(o)
    error_weight = _error_weight(occ, vir, kernel, cores) if bounds else None
    # Average only orbital propagators. The sums over x and q are unscaled.
    return Exchange(
        mesh,
        o,
        weights,
        _transform(occ, mesh) / n,
        _transform(vir, mesh) / n,
        _transform(kernel.conj(), mesh),
        _transform(cores, mesh),
        error_weight,
    )


def exchange(factors, cores, taus, radius=None, *, block=None):
    """Return q-averaged SOSEX in Ha/cell for cores from solve_cores.

    radius=None keeps all displacements, exact for the input amplitudes.
    Keeping L displacements costs O(L Nk log Nk) at fixed cell and time grid.
    """
    return float(prepare(factors, cores, taus).shells(radius, block).sum())
