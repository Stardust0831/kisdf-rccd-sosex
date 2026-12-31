"""Direct ring CCD on one Hermitian transition block.

Include 2 / Nk in restricted B or 1 / Nk in explicit-spin B. In both
cases K contains 1 / Nk and connects only like spins. Average over q.
"""

from math import fsum

import numpy as np
from scipy import linalg


def hermitian(a):
    return (a + a.conj().T) * 0.5


def closed(gap, b, xp=np, *, refine=False):
    """Stabilizing Cayley solution, even when sqrt(W) is close to Delta."""
    if not xp.all(xp.isfinite(gap) & (gap > 0)):
        raise ValueError("Positive finite excitation gaps required")
    if not len(gap):
        return xp.zeros_like(b)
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
    eye = xp.eye(len(d))
    t = hermitian(xp.linalg.solve(2 * eye + h, -h))
    if refine:
        # One Newton step for ill-conditioned blocks. L = Delta + (I+T) B
        # has right eigenvectors V=(I+T) Delta^-1/2 U. In that basis the
        # linearized equation L X + X L^H = -residual is elementwise.
        m = eye + t
        v = m @ (u / d[:, None])
        r = (gap[:, None] + gap) * t + m @ b @ m
        y = xp.linalg.solve(v, r)
        y = xp.linalg.solve(v, y.conj().T)
        w = xp.sqrt(lam)
        t = hermitian(t - v @ (y / (w[:, None] + w)) @ v.conj().T)
    return t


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


def spin_components(t, b, k, nalpha, xp=np):
    """Return SS and OS contributions to dRPA + SOSEX for explicit spins.

    nalpha is the number of alpha transitions. With T=-B/(Delta_i+Delta_j)
    and canonical UHF orbitals these are the UMP2 correlation components.
    """
    aa, bb = slice(nalpha), slice(nalpha, None)
    same = sum(sum(energies(t[s, s], b[s, s], k[s, s], xp)) for s in (aa, bb))
    opposite = xp.vdot(b[aa, bb], t[aa, bb]).real
    return same, opposite


def frozen_count(frozen, counts):
    """Remove a common core, allowing one empty spin but no frozen virtuals."""
    if frozen is None:
        frozen = 0
    if (
        isinstance(frozen, (bool, np.bool_))
        or not isinstance(frozen, (int, np.integer))
        or not 0 <= frozen <= min(counts)
        or frozen == max(counts)
    ):
        raise ValueError("frozen must be an integer leaving active occupied orbitals")
    return int(frozen)


def molecular_orbitals(mf, frozen):
    """Yield active occupied and virtual energies and coefficients per spin."""
    occ = np.atleast_2d(mf.mo_occ)
    mult = 2 if len(occ) == 1 else 1
    if len(occ) > 2 or not np.all((occ == mult) | (occ == 0)):
        raise ValueError("Expected integer RHF/RKS or UHF/UKS occupations")
    core = frozen_count(frozen, np.count_nonzero(occ, axis=1))
    coeff = np.asarray(mf.mo_coeff).reshape(len(occ), -1, occ.shape[1])
    for c, e, n in zip(coeff, np.atleast_2d(mf.mo_energy), occ, strict=True):
        i, a = np.flatnonzero(n == mult)[core:], n == 0
        yield e[i], e[a], c[:, i], c[:, a]


def molecular(mf, *, frozen=0):
    """Return Delta, B, K for real RHF/RKS or UHF/UKS orbitals.

    Unrestricted transitions are ordered (spin, i, a) with alpha first.
    Both spins screen each other, even when evaluating like-spin exchange.
    """
    from pyscf import ao2mo

    gaps, pairs = [], []
    for eo, ev, o, v in molecular_orbitals(mf, frozen):
        gaps.append((ev - eo[:, None]).ravel())
        pairs.append((o, v))
    mult = 2 if len(pairs) == 1 else 1
    gap = np.concatenate(gaps)
    b = np.empty((len(gap), len(gap)))
    k = np.zeros_like(b)
    offsets = np.cumsum([0, *map(len, gaps)])
    for i, (o, v) in enumerate(pairs):
        row = slice(offsets[i], offsets[i + 1])
        for j in range(i + 1):
            if not gaps[i].size or not gaps[j].size:
                continue
            col = slice(offsets[j], offsets[j + 1])
            eri = ao2mo.general(mf.mol, (o, v, *pairs[j]), compact=False)
            b[row, col] = mult * eri
            if i != j:
                b[col, row] = eri.T
            else:
                no, nv = o.shape[1], v.shape[1]
                k[row, row] = (
                    eri.reshape(no, nv, no, nv).transpose(0, 3, 2, 1).reshape(eri.shape)
                )
    return gap, b, k
