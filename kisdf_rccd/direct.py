"""Spin-summed direct ring CCD on one Hermitian transition block.

Include 2 / Nk in B and 1 / Nk in the exchange integrals K. The caller
averages the energies over q. No frequency grid is used here.
"""

from math import fsum

import numpy as np
from scipy import linalg


def hermitian(a):
    return (a + a.conj().T) * 0.5


def closed(gap, b, xp=np):
    """Stabilizing Cayley solution, even when sqrt(W) is close to Delta."""
    if not xp.all(xp.isfinite(gap) & (gap > 0)):
        raise ValueError("Positive finite excitation gaps required")
    d = xp.sqrt(gap)
    f = (2 * d[:, None] * b) * d
    w = f.copy()
    w.ravel()[:: len(d) + 1] += gap**2
    lam, u = xp.linalg.eigh(w)
    if not (lam[0] > 0):
        raise ValueError("Unstable direct RPA block")
    # R=sqrt(W), D=R-Delta. Solve R D + D Delta = F in the mixed basis.
    diff = u @ ((u.conj().T @ f) / (xp.sqrt(lam)[:, None] + gap))
    h = hermitian(diff / d[:, None] / d)  # Z - I
    return hermitian(xp.linalg.solve(2 * xp.eye(len(d)) + h, -h))


def energies(t, b, k, xp=np):
    """Per-q dRPA and additive SOSEX, in Hartree."""
    return xp.vdot(b, t).real / 2, -xp.vdot(k, t).real / 2


def residual(gap, b, t):
    a = b + np.diag(gap)
    return np.linalg.norm(b + a @ t + t @ a + t @ b @ t)


def iterate(gap, b, tol=4e-15, maxiter=1000):
    """Independent damped fixed point iteration with the bare denominator."""
    denom = gap[:, None] + gap
    t = np.zeros_like(b)
    # Bound the initial mixing by the largest screened-to-bare ratio.
    scale = np.sqrt(gap)
    damping = 1 / (1 + linalg.eigvalsh(b / scale[:, None] / scale)[-1])
    for _ in range(maxiter):
        bt = b @ t
        r = b + denom * t + bt + bt.conj().T + t @ bt
        if np.linalg.norm(r) < tol:
            return t
        t -= damping * r / denom
    raise RuntimeError("Riccati iteration did not converge")


def casida(gap, b, *, raw=False):
    """Independent positive Casida frequencies as singular values of a factor."""
    # W = C C^H. SVD avoids squaring the condition number for the low modes.
    d = np.sqrt(gap)
    c = d[:, None] * linalg.cholesky(np.diag(gap) + 2 * b, lower=True)
    if raw:
        omega = linalg.svdvals(c)
        return fsum(np.concatenate((omega, -gap, -b.diagonal().real))) * 0.5
    u, omega, _ = linalg.svd(c)
    # tr(D^-1 W) = tr(D + 2B). Complete the square to avoid subtracting
    # tr(B): shift_ij = (omega_j - gap_i) U_ij / (2 sqrt(gap_i)).
    shift = ((b * d) @ u) / (gap[:, None] + omega)
    return -np.vdot(shift, shift).real


def molecular(mf):
    """Real restricted orbitals. Return Delta, B and (ib|ja)."""
    from pyscf import ao2mo

    o, v = mf.mo_coeff[:, mf.mo_occ == 2], mf.mo_coeff[:, mf.mo_occ == 0]
    no, nv = o.shape[1], v.shape[1]
    eps = mf.mo_energy
    gap = (eps[mf.mo_occ == 0] - eps[mf.mo_occ == 2, None]).ravel()
    j = ao2mo.general(mf.mol, (o, v, o, v), compact=False)
    k = j.reshape(no, nv, no, nv).transpose(0, 3, 2, 1).reshape(j.shape)
    return gap, 2 * j, k
