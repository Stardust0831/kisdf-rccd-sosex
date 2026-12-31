"""Traditional SOSEX from Laplace–Galerkin cores on a regular mesh.

With the Factors convention D=o*v.conj(), define O_t(k)=o exp[-t(mu-eo)] o^H
and A_t(k)=v exp[-t(ev-mu)] v^H. For fixed time/point indices t,u,I,J,P,S,
the exchange integrand is

    O_t(k)[I,P] A_t(k+q)[S,I] O_u(l)[S,J] A_u(l+q)[J,P]
    * V(-k-l-q)[P,S].conj() Z(q)[t,I,u,J].

Here V=2*kernel/Nk. Sum over k,l,q and all indices, take the real part and
multiply by -1/(4 Nk). For explicit spins this same coefficient applies
to each like-spin block of the shared core. No mixed-spin propagators
occur in exchange. Only the first O line is optionally truncated.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from operator import index
from warnings import warn

import numpy as np

from .convolution import _fft, _inputs, _times, moments


def _transform(a, mesh, fft):
    axes = tuple(range(len(mesh)))
    return fft.fftn(a.reshape(*mesh, *a.shape[1:]), axes=axes).reshape(a.shape)


def _distances(mesh):
    grid = np.indices(mesh).reshape(len(mesh), -1)
    return np.minimum(grid, np.asarray(mesh)[:, None] - grid).max(axis=0)


def _negative(mesh):
    return np.ravel_multi_index(-np.indices(mesh).reshape(3, -1), mesh, mode="wrap")


def _pairable(mesh, xp, *lines):
    # Conjugation reverses the Fourier phase if every momentum tensor is
    # real. Reversing k,l,q does so if each tensor is even. Time reversal
    # does BOTH and therefore leaves R unchanged. Never test with allclose.
    if max(mesh) <= 2:
        return False
    if all(not bool(xp.any(a.imag)) for a in lines):
        return True
    negative = xp.asarray(_negative(mesh))
    return all(bool(xp.array_equal(a, a[negative])) for a in lines)


def _batches(n, m, p, no, itemsize, budget, block, count):
    # Per displacement: kernel + all shifted virtual lines and a gather.
    # Per point: FFT product, plan scratch, contiguous FP64 GEMM input
    # and occupied projections/reduction. Excludes resident input arrays.
    fixed = n * p * p * itemsize * (1 + 2 * m)
    point = n * p * (p * (3 * itemsize + 16) + 5 * no * 16)
    batch = min(count, 4, max(1, budget // (fixed + 2 * point)))
    width = min(block, max(1, (budget // batch - fixed) // point))
    return batch, width


def _project(a, b, o, mesh, fft):
    d, p, _, n = b.shape
    if n <= 27:
        # For tiny meshes a strided transform can feed GEMM directly.
        h = a.transpose(3, 0, 1, 2)[:, :, :, None] * b.transpose(3, 0, 1, 2)[:, :, None]
        h = fft.fftn(h.reshape(*mesh, -1), axes=(0, 1, 2), overwrite_x=True)
    else:
        from cupy import cublas

        # Contiguous (R,I,P,S,kx,ky,kz) scratch for one in-place cuFFT.
        # GEAM writes column-major output, so its transpose is a C view.
        h = a[:, :, None] * b[:, None]
        h = fft.fftn(h.reshape(-1, *mesh), axes=(1, 2, 3), overwrite_x=True)
        h = h.reshape(-1, n)
        h = cublas.geam("N", "N", 1, h, 0, h).T
    return (h.reshape(n, -1, p) @ o).reshape(n, d, a.shape[1], p, -1)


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
    pairable: bool = False

    @property
    def fft_precision(self):
        """Effective inner FFT precision, including any safety fallback."""
        return "fp32" if self.vir_hat.dtype == self.xp.complex64 else "fp64"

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

    def _batch(self, rows, block, oc):
        xp = self.xp
        fft = _fft(xp)
        n, m, p, _ = self.occ_hat.shape
        grid = np.indices(self.mesh).reshape(3, 1, -1)
        offset = np.asarray(np.unravel_index(rows, self.mesh))[:, :, None]

        def shifted(sign):
            ids = np.ravel_multi_index(offset + sign * grid, self.mesh, mode="wrap")
            return xp.asarray(ids)

        def layout(a):
            return a.copy() if n > 27 else a

        g = layout(self.kernel_hat[shifted(1)].transpose(0, 2, 3, 1))
        d = layout(self.vir_hat[shifted(-1)].transpose(2, 0, 4, 3, 1))
        rows = xp.asarray(rows)
        total = xp.zeros(len(rows))
        for t in range(m):
            b = layout(self.vir_hat[:, t].transpose(2, 1, 0))
            for i in range(0, p, block):
                sel = slice(i, i + block)
                x = _project(b[None, sel], g, self.o, self.mesh, fft)
                x *= self.occ_hat[rows, t, sel, :][None, :, :, :, None]
                for u in range(m):
                    z = layout(self.core_hat[:, t, sel, u, :].transpose(1, 2, 0))
                    y = _project(z[None], d[u], oc, self.mesh, fft)
                    # Reduce contiguous point/orbital dimensions before l.
                    w = self.weights[:, u, None, None, None, :]
                    total += ((x * y).real * w).sum(axis=(2, 3, 4)).sum(axis=0)
                    del y
                del x
        return -total / (4 * n)

    def shells(self, radius=None, block=None, *, workers=1, workspace_bytes=None):
        """Contributions by wrapped infinity-norm shell in Ha/cell.

        Use cumsum() for successive cutoff energies. Each worker handles one
        displacement at a time, with at most block points along the I axis.
        CUDA batches displacements on the current stream. workspace_bytes
        targets temporary storage, with a minimum of one point at one R.
        It excludes inputs, cached cuFFT plans and allocator overhead.
        """
        dist = _distances(self.mesh)
        radius = dist.max() if radius is None else min(index(radius), dist.max())
        if radius < 0:
            raise ValueError("radius must be nonnegative")
        n, m, p, _ = self.occ_hat.shape
        xp = self.xp
        if workspace_bytes is not None and index(workspace_bytes) < 1:
            raise ValueError("workspace_bytes must be positive")
        if block is not None and index(block) < 1:
            raise ValueError("block must be positive")
        # Retain the original point grouping in the serial contraction.
        serial = block or max(1, (32 << 20) // (n * p * p * 16))
        shells = xp.zeros(radius + 1)
        selected = np.flatnonzero(dist <= radius)
        weights = np.ones(n)
        if self.pairable:
            neg = _negative(self.mesh)
            selected = selected[selected <= neg[selected]]
            weights[selected] += selected < neg[selected]
        if xp is not np:
            pool = xp.get_default_memory_pool()
            free = xp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
            if pool.get_limit():
                free = min(free, pool.get_limit() - pool.used_bytes())
            budget = min(workspace_bytes or 2 << 30, free // 3)
            batch, width = _batches(
                n,
                m,
                p,
                self.o.shape[-1],
                self.vir_hat.itemsize,
                budget,
                block or p,
                len(selected),
            )
            oc = self.o.conj()
            first = self._batch(selected[:batch], width, oc)
            # Large on-site energies can cancel between shells (semicore
            # states). Use the original FP64 reduction order if p rounding
            # steps at this scale could exceed 1e-13 Ha. This is a warning
            # heuristic, independent of the rigorous spatial cutoff bounds.
            sensitive = self.vir_hat.itemsize == 16 and (
                float(abs(first).sum()) * p * np.finfo(float).eps > 1e-13
            )
            if not sensitive:
                parts = [first]
                for j in range(batch, len(selected), batch):
                    parts.append(self._batch(selected[j : j + batch], width, oc))
                values = xp.concatenate(parts) * xp.asarray(weights[selected])
                for r in range(radius + 1):
                    shells[r] = values[
                        xp.asarray(np.flatnonzero(dist[selected] == r))
                    ].sum()
                return shells
            serial = min(serial, width)
        if workers == 1 or xp is not np:
            for r in selected:
                shells[dist[r]] += weights[r] * self._term(r, serial)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                values = pool.map(partial(self._term, block=serial), selected)
                for r, val in zip(selected, values, strict=True):
                    shells[dist[r]] += weights[r] * val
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


def _fp32_scale(occ, vir, kernel, cores, xp):
    """RMS roundoff indicator in Ha/cell for the full displacement sum.

    Under incoherent accumulation, the two inner FFTs contribute N, the
    averaged occupied transform 1/sqrt(N), and the N² m² P⁴ summands
    contribute N m P² before the 1/(4N) normalization. This is a screening
    heuristic, independent of the cutoff bound and of any selected radius.
    """
    n, m, p, _ = occ.shape

    def rms(a):
        return xp.linalg.norm(a) / np.sqrt(a.size)

    factor = float(np.finfo(np.float32).eps) * np.sqrt(n) * m * p**2 / 4
    return float(factor * (rms(occ) * rms(vir)) ** 2 * rms(kernel) * rms(cores))


@dataclass
class SpinExchange:
    """Independent same-spin contractions of the joint screened amplitude."""

    channels: tuple[Exchange, ...]

    @property
    def fft_precision(self):
        return self.channels[0].fft_precision

    @property
    def pairable(self):
        return all(x.pairable for x in self.channels)

    def bounds(self):
        return sum(x.bounds() for x in self.channels)

    def shells(self, radius=None, block=None, *, workers=1, workspace_bytes=None):
        return sum(
            x.shells(radius, block, workers=workers, workspace_bytes=workspace_bytes)
            for x in self.channels
        )


def prepare(factors, cores, taus, *, bounds=False, fft_precision="fp64"):
    """Transform all momenta once, optionally preparing a cutoff error bound.

    True uses absolute core entries. "gram" also contracts the right
    transition line and retains the tighter estimate for each left pair.
    fft_precision="fp32" requests complex64 for inner FFTs and their
    products. Large cancellation risk warns and keeps FP64 before casting.
    Inspect Exchange.fft_precision for the effective precision. Bounds
    cover truncation only, excluding roundoff.
    """
    if fft_precision not in ("fp64", "fp32"):
        raise ValueError("Expected fft_precision of fp64 or fp32")
    channels = factors.active
    lines = [_lines(x, cores, taus) for x in channels]
    xp = factors.xp
    if fft_precision == "fp32":
        scale = sum(_fp32_scale(*line[2:6], xp) for line in lines)
        if not np.isfinite(scale) or scale > 1e-4:
            warn(
                f"SOSEX FP32 cancellation risk (RMS indicator {scale:.3g} Ha/cell). "
                "Using FP64 for the inner FFTs.",
                RuntimeWarning,
                stacklevel=2,
            )
            fft_precision = "fp64"
    fft = _fft(xp)
    _, _, _, _, kernel, cores, mesh = lines[0]

    def work(x):
        return x.astype(xp.complex64) if fft_precision == "fp32" else x

    kernel_hat = work(_transform(kernel.conj(), mesh, fft))
    core_hat = work(_transform(cores, mesh, fft))
    exchanges = tuple(
        _prepare_channel(x, line, taus, bounds, work, kernel_hat, core_hat)
        for x, line in zip(channels, lines, strict=True)
    )
    return SpinExchange(exchanges) if factors.unrestricted else exchanges[0]


def _prepare_channel(factors, line, taus, bounds, work, kernel_hat, core_hat):
    o, weights, occ, vir, kernel, cores, mesh = line
    n = len(o)
    xp = factors.xp
    fft = _fft(xp)
    pairable = _pairable(mesh, xp, occ, vir, kernel, cores)
    error_weight = None
    if bounds == "gram":
        error_weight = _gram_weight(factors, _times(taus), occ, vir, kernel, cores)
    elif bounds:
        error_weight = _error_weight(occ, vir, kernel, cores, xp)

    # Average only orbital propagators. The sums over x and q are unscaled.
    return Exchange(
        mesh,
        o,
        weights,
        _transform(occ, mesh, fft) / n,
        work(_transform(vir, mesh, fft) / n),
        kernel_hat,
        core_hat,
        error_weight,
        xp,
        pairable,
    )


def exchange(
    factors,
    cores,
    taus,
    radius=None,
    *,
    block=None,
    fft_precision="fp64",
    workspace_bytes=None,
):
    """Return q-averaged SOSEX in Ha/cell for cores from solve_cores.

    radius=None keeps all displacements. As in prepare, fft_precision
    controls only the inner FFTs and their pointwise products.
    Keeping L displacements costs O(L Nk log Nk) at fixed cell and time grid.
    """
    prepared = prepare(factors, cores, taus, fft_precision=fft_precision)
    return float(prepared.shells(radius, block, workspace_bytes=workspace_bytes).sum())
