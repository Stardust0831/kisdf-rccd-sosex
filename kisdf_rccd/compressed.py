"""Frequency-space dRPA and low-rank Cayley amplitudes, B = U U^H."""

from functools import lru_cache

import numpy as np

from .direct import closed, hermitian


@lru_cache(None)
def quadrature(nw):
    x, w = np.polynomial.legendre.leggauss(nw)
    return (1 + x) / (1 - x), 2 * w / (1 - x) ** 2


def frequencies(gap, nw, xp):
    scale = float(xp.sqrt(gap.min() * gap.max()))
    omega, weight = quadrature(nw)
    return zip(omega * scale, weight * scale, strict=True)


def log_integrand(chol, xp):
    """log det(I + Pi) - Tr(Pi), stable in the high-frequency tail."""
    delta = chol.diagonal().real ** 2 - 1
    off = xp.tril(chol, -1)
    return (xp.log1p(delta) - delta).sum() - xp.vdot(off, off).real


def woodbury(gap, u, nw=32, xp=np, probe=None, response=None):
    """Return logdet dRPA and F with T approx -F F^H.

    Accumulate only H @ probe for H=Z-I, using the resolvent difference.
    A Nyström approximation to H gives a second small Woodbury inverse.
    """
    n, p = u.shape
    if probe is None:
        probe = xp.linalg.qr(u, mode="reduced")[0] if n > p else u
    y = xp.zeros_like(probe)
    eye = xp.eye(p)
    energy = 0.0
    for w, dw in frequencies(gap, nw, xp):
        r = u / (gap**2 + w * w)[:, None]
        pi = hermitian(
            u.conj().T @ ((2 * gap[:, None]) * r) if response is None else response(w)
        )
        chol = xp.linalg.cholesky(eye + pi)
        energy += dw * log_integrand(chol, xp)
        if xp is np:
            from scipy.linalg import cho_solve

            s = cho_solve((chol, True), r.conj().T @ probe, check_finite=False)
        else:
            from cupyx.scipy.linalg import solve_triangular

            s = solve_triangular(chol, r.conj().T @ probe, lower=True)
            s = solve_triangular(chol, s, lower=True, trans="C")
        y += (dw * (4 / np.pi) * w * w) * (r @ s)

    # H ~= Y (Q^H Y)^+ Y^H. Fold the Cayley transform into its small metric.
    metric = hermitian(2 * (probe.conj().T @ y) + y.conj().T @ y)
    val, vec = xp.linalg.eigh(metric)
    keep = val > val[-1] * 1e-13
    f = y @ (vec[:, keep] / xp.sqrt(val[keep]))
    return energy / (2 * np.pi), f


def projected(gap, u, xp=np):
    """Algebraic alternative: project both Delta and U into range(U)."""
    val, vec = xp.linalg.eigh(hermitian(u.conj().T @ u))
    keep = val > val[-1] * 1e-12
    q = u @ (vec[:, keep] / xp.sqrt(val[keep]))
    d, c = xp.linalg.eigh(hermitian(q.conj().T @ (gap[:, None] * q)))
    q = q @ c
    r = q.conj().T @ u
    t = closed(d, r @ r.conj().T, xp)
    w, v = xp.linalg.eigh(-t)
    return q @ (v * xp.sqrt(xp.maximum(w, 0)))


def trace_energy(u, f, xp=np):
    """Tr(B T) / 2 with T = -F F^H."""
    c = u.conj().T @ f
    return -0.5 * xp.vdot(c, c).real


def singular_factors(f, xp=np):
    """Rotate F to descending left singular vectors scaled by sigma."""
    w, v = xp.linalg.eigh(hermitian(f.conj().T @ f))
    return f @ v[:, ::-1], xp.sqrt(xp.maximum(w[::-1], 0))


def truncate(f, sigma, rtol):
    """Retain singular values >= rtol*sigma_max from singular_factors."""
    if not 0 <= rtol <= 1:
        raise ValueError("Expected a relative singular-value threshold in [0,1]")
    if not len(sigma):
        return f
    return f[:, : int((sigma >= rtol * sigma[0]).sum())]
