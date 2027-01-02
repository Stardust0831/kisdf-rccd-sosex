"""Restricted periodic DMET for ordered Gamma-centred meshes (NumPy or CuPy).

A fragment is a list of localized orbital indices, in cell-major C order.
The molecular impurity interface requires time reversal and real orbitals.
"""

from dataclasses import dataclass

import numpy as np

from .isdf import Factors, host


def _adj(x):
    return x.conj().swapaxes(-2, -1)


def _real(a, xp, tol=1e-7):
    if xp.iscomplexobj(a) and float(xp.max(abs(a.imag))) > tol:
        raise ValueError("Expected a time-reversal symmetric real embedding")
    return a.real


def _fft(mesh, a, xp, inverse=False):
    op = xp.fft.ifftn if inverse else xp.fft.fftn
    return op(a.reshape(*mesh, *a.shape[1:]), axes=(0, 1, 2), norm="ortho").reshape(
        a.shape
    )


def localize(s, xp=np, *, method="lowdin", cell=None):
    """Batched symmetric or core/valence/Rydberg meta-Lowdin (no pre-ANO)."""
    s = xp.asarray(s)
    n = s.shape[-1]
    if method == "meta_lowdin" and cell is not None:
        from pyscf.lo.nao import _core_val_ryd_list

        groups = _core_val_ryd_list(cell)
    elif method == "lowdin":
        groups = [list(range(n))]
    else:
        raise ValueError("Use lowdin or supply a cell for meta_lowdin")
    eye = xp.eye(n)
    c = xp.zeros_like(s, dtype=xp.result_type(s, float))
    done = []
    for group in groups:
        if not group:
            continue
        x = eye[:, group]
        if done:
            prev = c[:, :, done]
            x = x - prev @ (_adj(prev) @ s @ x)
        w, u = xp.linalg.eigh(_adj(x) @ s @ x)
        if float(w.min()) <= 1e-12:
            raise ValueError("Linearly dependent local orbitals")
        c[:, :, group] = ((x @ u) / xp.sqrt(w[:, None, :])) @ _adj(u)
        done.extend(group)
    return c


@dataclass
class Bath:
    coeff: object
    density: object
    nfrag: int
    nelec: int

    def project(self, op, xp=np):
        """Project a k-diagonal operator on the normalized embedding."""
        return _real((_adj(self.coeff) @ xp.asarray(op) @ self.coeff).sum(axis=0), xp)


def baths(
    dm,
    overlap,
    mesh,
    fragments,
    xp=np,
    *,
    method="lowdin",
    cell=None,
    tol=1e-8,
    complete=False,
):
    """Schmidt baths, optionally requiring one complete primitive-cell tiling."""
    s, dm = xp.asarray(overlap), xp.asarray(dm)
    nk, n, _ = s.shape
    if nk != np.prod(mesh) or dm.shape != s.shape:
        raise ValueError("Incompatible k-point mesh, density and overlap")
    if complete:
        fragments = tuple(fragments)
        ids = np.concatenate(fragments) if fragments else np.array([])
        if not np.array_equal(np.sort(ids % n), np.arange(n)):
            raise ValueError(
                "Charge matching requires a complete, nonoverlapping fragment tiling"
            )
    c = localize(s, xp, method=method, cell=cell)
    dual = s @ c
    d = (_adj(dual) @ dm @ dual) * 0.5
    if max(float(abs(d - _adj(d)).max()), float(abs(d @ d - d).max())) > 1e-6:
        raise ValueError("Expected a closed-shell determinant")
    for frag in fragments:
        ids = np.asarray(frag)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or len(ids) == 0
            or len(np.unique(ids)) != len(ids)
            or ids.min() < 0
            or ids.max() >= nk * n
        ):
            raise ValueError("Invalid fragment orbital indices")
        nf = len(ids)
        f = xp.zeros((nk * n, nf))
        f[ids, xp.arange(nf)] = 1
        fk = _fft(mesh, f.reshape(nk, n, nf), xp)
        off = _real(_fft(mesh, d @ fk, xp, True), xp).reshape(nk * n, nf)
        off[ids] = 0
        u, sigma, _ = xp.linalg.svd(off, full_matrices=False)
        bath = u[:, sigma > tol]
        b = xp.concatenate((f, bath), axis=1)
        bk = _fft(mesh, b.reshape(nk, n, -1), xp)
        active = 2 * _real((_adj(bk) @ d @ bk).sum(axis=0), xp)
        count = float(active.trace())
        nelec = 2 * round(count / 2)
        if abs(count - nelec) > 1e-6:
            raise ValueError("Nonintegral active density, check bath cutoff")
        yield Bath(c @ bk, active, nf, nelec)


def embedded_values(factors: Factors, mo, overlap, bath):
    """Map complete MO point values into normalized embedded Bloch orbitals."""
    xp = factors.xp
    if factors.unrestricted or factors.degeneracy != 2 or not factors.all_pairs:
        raise ValueError("Use restricted Factors.build(..., all_pairs=True)")
    mo, s = xp.asarray(mo), xp.asarray(overlap)
    if mo.shape != s.shape or factors.o.shape[-1] + factors.v.shape[-1] != mo.shape[-1]:
        raise ValueError("Expected all occupied and virtual bands")
    return xp.concatenate((factors.o, factors.v), axis=-1) @ (_adj(mo) @ s @ bath.coeff)


def pair_rows(factors, values):
    """L[q,I,pr] = sum_k phi[k,I,p]* phi[k+q,I,r] / sqrt(Nk)."""
    xp = factors.xp
    phi = _fft(factors.mesh, values, xp, True)
    pairs = phi[..., :, None].conj() * phi[..., None, :]
    return _fft(factors.mesh, pairs.reshape(*phi.shape[:2], -1), xp)


def contract(factors, values, *, block=8):
    """Chemists' ERIs. L^H V L conjugates the left pair, hence its transpose."""
    xp = factors.xp
    if block < 1:
        raise ValueError("Expected a positive q block")
    nk, _, n = values.shape
    left = pair_rows(factors, values)
    kernel = factors.kernel
    if nk == 1 and not bool(xp.any(values.imag)) and not bool(xp.any(kernel.imag)):
        left, kernel = (
            xp.ascontiguousarray(left.real),
            xp.ascontiguousarray(kernel.real),
        )
    out = xp.zeros((n * n, n * n), dtype=xp.result_type(left, kernel))
    for i in range(0, nk, block):
        lq = left[i : i + block]
        right = kernel[i : i + block] @ lq
        out += _adj(lq.reshape(-1, n * n)) @ right.reshape(-1, n * n)
    return out.reshape((n,) * 4).swapaxes(0, 1)


def veff(eri, dm, xp=np):
    """Restricted J - K/2 for a spin-summed density in the embedding."""
    return xp.einsum("pqrs,sr->pq", eri, dm) - 0.5 * xp.einsum("prsq,rs->pq", eri, dm)


def fitted_veff(factors, values):
    """Project full-crystal J - K/2 directly, without a supercell ERI tensor."""
    xp = factors.xp
    occ = factors.o
    nk = len(occ)
    charge = (abs(occ) ** 2).sum(axis=(0, 2)) * (2 / nk)
    potential = factors.kernel[0] @ charge
    j = (_adj(values) @ (values * potential[None, :, None])).sum(axis=0)
    # Exchange is a circular k convolution of V with occupied projectors.
    density = occ @ _adj(occ)
    exchange = factors.fft(factors.vfft * factors.fft(density), inverse=True)
    k = (_adj(values) @ exchange @ values).sum(axis=0) / nk
    return _real(j - k, xp)


@dataclass
class Impurity:
    hcore: object
    environment: object
    eri: object
    bath: Bath


def embed(factors, mo, overlap, hcore, bath, *, hf_potential=None, block=8):
    """Subtract active HF from a fitted or externally supplied total HF potential."""
    xp = factors.xp
    values = embedded_values(factors, mo, overlap, bath)
    eri = _real(contract(factors, values, block=block), xp)
    total = (
        fitted_veff(factors, values)
        if hf_potential is None
        else bath.project(hf_potential, xp)
    )
    return impurity(hcore, total, eri, bath, xp)


def impurity(hcore, total, eri, bath, xp=np):
    """Combine projected total HF potential and embedded integrals."""
    env = total - veff(eri, bath.density, xp)
    return Impurity(bath.project(hcore, xp), env, eri, bath)


@dataclass
class Result:
    energy: float
    electrons: float
    mu: float


def solve(impurity, solver="CCSD", mu=0.0):
    """PySCF restricted impurity. Return fragment electronic energy and charge."""
    from pyscf import ao2mo, cc, gto, mp, scf

    if solver not in ("CCSD", "MP2"):
        raise ValueError("Expected MP2 or CCSD")
    b = impurity.bath
    nf, n = b.nfrag, len(b.density)
    core, env, eri, guess = map(
        host, (impurity.hcore, impurity.environment, impurity.eri, b.density)
    )
    h = core + env
    h[np.arange(nf), np.arange(nf)] -= mu
    mol = gto.M(verbose=0)
    mol.incore_anyway = True
    mol.nelectron = b.nelec
    mol.nao = n
    mf = scf.RHF(mol)
    mf.chkfile = None
    mf.get_hcore = lambda *args: h
    mf.get_ovlp = lambda *args: np.eye(n)
    mf._eri = ao2mo.restore(8, np.ascontiguousarray(eri), n)
    mf.conv_tol = 1e-11
    mf.kernel(dm0=guess)
    if not mf.converged:
        raise RuntimeError("Impurity RHF did not converge")
    if b.nelec == 0 or b.nelec == 2 * n:
        d = mf.make_rdm1()
        d2 = np.einsum("pq,rs->pqrs", d, d) - 0.5 * np.einsum("ps,rq->pqrs", d, d)
    else:
        if solver == "MP2":
            post = mp.MP2(mf)
            post.kernel()
        else:
            post = cc.CCSD(mf)
            post.conv_tol = 1e-10
            post.conv_tol_normt = 1e-8
            post.kernel()
            if not post.converged:
                raise RuntimeError("Impurity CCSD did not converge")
            post.solve_lambda()
            if not post.converged_lambda:
                raise RuntimeError("CCSD lambda did not converge")
        d = post.make_rdm1(ao_repr=True)
        d2 = post.make_rdm2(ao_repr=True)
    if abs(d.trace() - b.nelec) > 1e-7:
        raise RuntimeError("Impurity density lost electrons")
    # mu is a constraint, not a physical contribution to the energy.
    energy = np.einsum("pq,pq", (core + env * 0.5)[:nf], d[:nf])
    energy += 0.5 * np.einsum("pqrs,pqrs", eri[:nf], d2[:nf])
    return Result(float(energy), float(d[:nf, :nf].trace()), mu)


def solve_fragments(
    impurities, solver="CCSD", *, target=None, bracket=(-0.1, 0.1), tol=1e-7
):
    """One shot, or adjust a shared chemical potential for a complete tiling."""
    from scipy.optimize import brentq

    parts = tuple(impurities)
    if not parts:
        raise ValueError("No fragments")
    results = {}

    def residual(mu):
        if mu not in results:
            rows = [solve(part, solver, mu) for part in parts]
            results[mu] = Result(
                sum(r.energy for r in rows), sum(r.electrons for r in rows), mu
            )
        return results[mu].electrons - (0 if target is None else target)

    error = residual(0.0)
    if target is None or abs(error) <= tol:
        return results[0.0]
    mu = brentq(residual, *bracket, xtol=1e-11)
    if abs(residual(mu)) > tol:
        raise RuntimeError("Chemical potential root failed charge tolerance")
    return results[mu]


def kernel(
    mf,
    mesh,
    fragments,
    p,
    xp=np,
    *,
    solver="CCSD",
    method="lowdin",
    weighted_fit=False,
    target=None,
    bracket=(-0.1, 0.1),
    block=8,
):
    """Fit once, construct all fragment Hamiltonians, solve with a shared mu.

    Pass a primitive-cell tiling and target=mf.cell.nelectron for charge
    matching. The returned electronic energy excludes nuclear repulsion.
    """
    mf = mf.to_kscf()
    s = xp.asarray(mf.get_ovlp())
    spaces = tuple(
        baths(
            mf.make_rdm1(),
            s,
            mesh,
            fragments,
            xp,
            method=method,
            cell=mf.cell,
            complete=target is not None,
        )
    )
    factors = Factors.build(mf, mesh, p, xp, all_pairs=True, weighted_fit=weighted_fit)
    h = xp.asarray(mf.get_hcore())
    mo = xp.asarray(mf.mo_coeff)
    parts = [embed(factors, mo, s, h, b, block=block) for b in spaces]
    return solve_fragments(parts, solver, target=target, bracket=bracket)
