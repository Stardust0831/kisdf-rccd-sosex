"""Fixed-radius O(Nk) alternative. Truncate three single-particle lines.

For fixed orbital count, time grid and radius, the partial DFTs take O(Nk)
and the remaining translation loops have constant size but a large prefactor.
Use the one-line FFT route in sosex.exchange for larger radii.
"""

from math import prod
from operator import index

import numpy as np

from .sosex import _lines


def _signed(x, n):
    return (x + n // 2) % n - n // 2


def _size(mesh, radius):
    return tuple(min(n, 2 * radius + 1) for n in mesh)


def _partial(a, mesh, radius, xp):
    """Unnormalized separable DFT on a wrapped box of target displacements."""
    y = a.reshape(*mesh, *a.shape[1:])
    for n, h in zip(mesh, _size(mesh, radius), strict=True):
        freq = _signed(xp.arange(h), h)
        phases = xp.exp((-2j * np.pi / n) * xp.outer(xp.arange(n), freq))
        y = xp.tensordot(y, phases, axes=(0, 0))
    return xp.moveaxis(y.reshape(*a.shape[1:], -1), -1, 0)


def _where(r, mesh, radius):
    return np.ravel_multi_index(
        _signed(r, np.asarray(mesh)[:, None]), _size(mesh, radius), mode="wrap"
    )


def exchange(factors, cores, taus, *, radius, batch=None):
    """Return q-averaged SOSEX (Ha/cell) with three propagator cutoffs.

    Retain O_t(a), A_t(b), O_u(c) within radius. Momentum conservation
    fixes the other displacements at a+b-c for A_u, a+b for V* and c-b
    for Z. Their coefficients are evaluated over the full momentum mesh.

    With L retained displacements, the contraction visits L^3 triples in
    groups of at most batch. Use the full-mesh limit only for small tests.
    """
    if factors.unrestricted:
        return sum(
            exchange(x, cores, taus, radius=radius, batch=batch) for x in factors.active
        )
    radius = index(radius)
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    xp = factors.xp
    _, _, occ, vir, kernel, cores, mesh = _lines(factors, cores, taus)
    n, m, p, _ = occ.shape
    if batch is None:
        batch = max(1, min(8192, (8 << 20) // (p**3 * 16)))
    if batch < 1:
        raise ValueError("batch must be positive")
    a = _partial(occ, mesh, radius, xp) / n
    b = _partial(vir, mesh, 3 * radius, xp) / n
    g = _partial(kernel.conj(), mesh, 2 * radius, xp)
    z = _partial(cores, mesh, 2 * radius, xp)
    size = _size(mesh, radius)
    grid = _signed(np.indices(size).reshape(len(mesh), -1), np.asarray(size)[:, None])
    length = prod(size)
    total = 0j
    for start in range(0, length**3, batch):
        ia, ib, ic = np.unravel_index(
            np.arange(start, min(start + batch, length**3)), (length,) * 3
        )
        aa, bb, cc = grid[:, ia], grid[:, ib], grid[:, ic]
        ig = _where(aa + bb, mesh, 2 * radius)
        iz = _where(cc - bb, mesh, 2 * radius)
        iv = _where(bb, mesh, 3 * radius)
        idv = _where(aa + bb - cc, mesh, 3 * radius)
        ia, ic, ig, iz, iv, idv = map(xp.asarray, (ia, ic, ig, iz, iv, idv))
        for t in range(m):
            # a_IP b_SI g_PS, followed by the sum over S.
            left = (
                a[ia, t, :, :, None]
                * b[iv, t].swapaxes(1, 2)[:, :, None, :]
                * g[ig, None, :, :]
            )
            for u in range(m):
                y = left.reshape(len(ia), -1, p) @ a[ic, u]
                right = (
                    z[iz, t, :, u, :][:, :, None, :]
                    * b[idv, u].swapaxes(1, 2)[:, None, :, :]
                )
                total += xp.einsum("aij,aij->", y, right.reshape(y.shape))
    return float(-0.25 * total.real)
