"""Traditional SOSEX from Laplace–Galerkin cores on a regular mesh.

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

from .convolution import _fft, _inputs, _times, moments


def _transform(a, mesh, fft):
    axes = tuple(range(len(mesh)))
    return fft.fftn(a.reshape(*mesh, *a.shape[1:]), axes=axes).reshape(a.shape)


def _distances(mesh):
    grid = np.indices(mesh).reshape(len(mesh), -1)
    return np.minimum(grid, np.asarray(mesh)[:, None] - grid).max(axis=0)


def _prop(x, decay):
    return (x[:, None] * decay[:, :, None, :]) @ x.conj().swapaxes(1, 2)[:, None]


def _lines(factors, cores, taus):
    """Single-momentum arrays shared by both real-space contractions."""
    xp = factors.xp
    o, v, eo, ev, mesh = _inputs(factors)
    n, p, _ = o.shape
    taus = xp.asarray(_times(taus))
    m = len(taus)
    kernel, cores = xp.asarray(factors.kernel), xp.asarray(cores)
    if kernel.shape != (n, p, p) or cores.shape != (n, m, p, m, p):
        raise ValueError("Expected kernel[q,P,S] and cores[q,t,I,u,J]")
    if not xp.isfinite(kernel).all() or not xp.isfinite(cores).all():
        raise ValueError("Nonfinite integrals or amplitudes")
    mu = eo.max() + 0.5 * (ev.min() - eo.max())
    weights = xp.exp(-taus[None, :, None] * (mu - eo[:, None, :]))
    occ = _prop(o, weights)
    vir = _prop(v, xp.exp(-taus[None, :, None] * (ev[:, None, :] - mu)))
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
    xp: object = np

    def bounds(self):
        """Upper bounds on absolute cutoff errors in Ha/cell, indexed by radius.

        Parseval bounds the mean absolute omitted O_t by the square root of
        its tail power. This bound excludes any error in the supplied cores.
        """
        if self.error_weight is None:
            raise ValueError("Use prepare(..., bounds=True)")
        xp = self.xp
        distance = _distances(self.mesh)
        result = xp.zeros(distance.max() + 1)
        tail = xp.zeros_like(self.error_weight)
        # Group before summing so repeated shell indices need no atomic adds.
        for radius in range(distance.max(), 0, -1):
            rows = xp.asarray(np.flatnonzero(distance == radius))
            tail += (abs(self.occ_hat[rows]) ** 2).sum(axis=0)
            result[radius - 1] = (xp.sqrt(tail) * self.error_weight).sum()
        return result

    def _term(self, r, block):
        # Expand O_t(k) in displacements r. Substituting k=-x-l-q separates
        # the sums over x and q into two FFTs indexed by l. In forward phases,
        # X_l=FFT[V*_hat(w+r) A_t_hat(w)], Y_l=FFT[Z_hat(w) A_u_hat(r-w)].
        xp = self.xp
        fft = _fft(xp)
        n, m, p, _ = self.occ_hat.shape
        no = self.o.shape[-1]
        grid = xp.arange(n).reshape(self.mesh)
        axes = tuple(range(len(self.mesh)))
        offset = np.unravel_index(r, self.mesh)
        plus = xp.roll(grid, tuple(-x for x in offset), axis=axes).ravel()
        minus = xp.roll(xp.flip(grid), tuple(x + 1 for x in offset), axis=axes).ravel()
        g = self.kernel_hat[plus]
        d = self.vir_hat[minus].swapaxes(-1, -2)
        oc = self.o.conj()
        total = 0j
        for t in range(m):
            b = self.vir_hat[:, t].swapaxes(-1, -2)
            for i in range(0, p, block):
                sel = slice(i, i + block)
                a = self.occ_hat[r, t, sel, :]
                if xp is np and not np.any(a):
                    continue
                x = _transform(g[:, None, :, :] * b[:, sel, None, :], self.mesh, fft)
                # Split O_u(l)[S,J] into orbital products to avoid P^4 storage.
                x = (x.reshape(n, -1, p) @ self.o).reshape(n, len(a), p, no)
                x *= a[None, :, :, None]
                for u in range(m):
                    z = self.core_hat[:, t, sel, u, :]
                    y = _transform(
                        z[:, :, None, :] * d[:, u, None, :, :], self.mesh, fft
                    )
                    y = (y.reshape(n, -1, p) @ oc).reshape(x.shape)
                    total += xp.einsum("lipa,lipa,la->", x, y, self.weights[:, u])
        return -total.real / (4 * n)

    def shells(self, radius=None, block=None, *, workers=1):
        """Contributions by wrapped infinity-norm shell in Ha/cell.

        Use cumsum() for successive cutoff energies. Each worker handles one
        displacement at a time, with at most block points along the I axis.
        On CUDA the current stream processes all displacements sequentially.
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
        shells = self.xp.zeros(radius + 1)
        selected = np.flatnonzero(dist <= radius)
        if workers == 1 or self.xp is not np:
            for r in selected:
                shells[dist[r]] += self._term(r, block)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                values = pool.map(partial(self._term, block=block), selected)
                for r, val in zip(selected, values, strict=True):
                    shells[dist[r]] += val
        return shells


def _error_weight(occ, vir, kernel, cores, xp):
    # Maximize A over k, use |O_u(l)[S,J]| <= c_S c_J, then sum |V| and
    # |Z| over their independent momenta. The remaining sums over S,J separate.
    _, m, p, _ = occ.shape
    vmax = abs(kernel).sum(axis=0)
    zmax = abs(cores).sum(axis=0)
    b = abs(vir).max(axis=0)
    c = xp.sqrt(xp.maximum(0.0, occ.diagonal(axis1=-2, axis2=-1).real.max(axis=0)))
    w = xp.zeros((m, p, p))
    for t in range(m):
        for u in range(m):
            w[t] += ((b[t].T * c[u]) @ vmax.T) * ((zmax[t, :, u, :] * c[u]) @ b[u])
    return w * 0.25


def _gram_weight(factors, taus, occ, vir, kernel, cores):
    """Contract the right transition line before bounding the absolute value.

    For each left row (t,I), ||Z_q W_q^H||² is diag(Z_q M_q Z_q^H).
    At fixed x,q the map l -> k = -x-l-q permutes the mesh. Cauchy
    over l therefore pairs that norm with sqrt(Nk) times the RMS tail
    of the first occupied line. The outer coefficient is 1/(4 Nk).
    """
    xp = factors.xp
    n, m, p, _ = occ.shape
    z = cores.reshape(n, m * p, m, p)
    power = xp.zeros((n, m * p))
    for u, t in enumerate(taus):
        for v in range(u + 1):
            h = moments(factors, t + taus[v], order=0)[0]
            cross = (z[:, :, u] @ h) * z[:, :, v].conj()
            power += (1 if u == v else 2) * cross.real.sum(axis=-1)
    c = xp.linalg.norm(factors.o, axis=2).max(axis=0)
    d = xp.linalg.norm(factors.v, axis=2).max(axis=0)
    b = abs(vir).max(axis=0).swapaxes(1, 2)
    a = (b * c) @ abs(kernel).sum(axis=0).T
    norms = xp.sqrt(xp.maximum(power, 0)).sum(axis=0).reshape(m, p, 1)
    weight = a * d * norms / (4 * n**0.5)
    # Near a null row, roundoff in the Gram can lose all significant
    # digits. Retain the triangle bound there and cap the other rows.
    triangle = _error_weight(occ, vir, kernel, cores, xp)
    positive = (power > 0).all(axis=0).reshape(m, p, 1)
    return xp.where(positive, xp.minimum(weight, triangle), triangle)


def prepare(factors, cores, taus, *, bounds=False, fft_precision="fp64"):
    """Transform all momenta once, optionally preparing a cutoff error bound.

    True uses absolute core entries. "gram" also contracts the right
    transition line and retains the tighter estimate for each left pair.
    fft_precision="fp32" uses complex64 for the inner FFTs and their
    pointwise products. Bounds cover truncation only, excluding roundoff.
    """
    if fft_precision not in ("fp64", "fp32"):
        raise ValueError("Expected fft_precision of fp64 or fp32")
    o, weights, occ, vir, kernel, cores, mesh = _lines(factors, cores, taus)
    n = len(o)
    xp = factors.xp
    fft = _fft(xp)
    error_weight = None
    if bounds == "gram":
        error_weight = _gram_weight(factors, _times(taus), occ, vir, kernel, cores)
    elif bounds:
        error_weight = _error_weight(occ, vir, kernel, cores, xp)

    def work(x):
        return x.astype(xp.complex64) if fft_precision == "fp32" else x

    # Average only orbital propagators. The sums over x and q are unscaled.
    return Exchange(
        mesh,
        o,
        weights,
        _transform(occ, mesh, fft) / n,
        work(_transform(vir, mesh, fft) / n),
        work(_transform(kernel.conj(), mesh, fft)),
        work(_transform(cores, mesh, fft)),
        error_weight,
        xp,
    )


def exchange(factors, cores, taus, radius=None, *, block=None, fft_precision="fp64"):
    """Return q-averaged SOSEX in Ha/cell for cores from solve_cores.

    radius=None keeps all displacements. As in prepare, fft_precision
    controls only the inner FFTs and their pointwise products.
    Keeping L displacements costs O(L Nk log Nk) at fixed cell and time grid.
    """
    prepared = prepare(factors, cores, taus, fft_precision=fft_precision)
    return float(prepared.shells(radius, block).sum())
