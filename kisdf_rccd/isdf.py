"""Periodic occupied-virtual ISDF on an ordered Gamma-centered PySCF mesh."""

from functools import cached_property

import numpy as np
from pyscf.pbc import tools

from .direct import hermitian


def differences(mesh):
    grid = np.indices(mesh).reshape(3, -1)
    return np.ravel_multi_index(grid[:, :, None] - grid[:, None], mesh, mode="wrap")


def shift(mesh, k, q):
    """Flat k+q on the wrapped mesh for one transfer, without a pair table."""
    points = np.unravel_index(k, mesh)
    step = np.unravel_index(q, mesh)
    return np.ravel_multi_index(
        tuple(a + b for a, b in zip(points, step, strict=True)), mesh, mode="wrap"
    )


def band_energies(mf):
    """Keep PySCF's zero columns inert, including in quadrature scaling."""
    e = np.array(mf.mo_energy, copy=True)
    present = np.any(np.asarray(mf.mo_coeff) != 0, axis=1)
    if np.any(~present & (np.asarray(mf.mo_occ) != 0)):
        raise ValueError("Missing occupied orbitals")
    # PySCF pads linearly dependent k blocks with zero columns at 1e30 Ha.
    # Their matrix elements vanish for any finite positive denominator.
    e[~present] = e[present].max()
    return e


def select(o, v, p, xp=np, *, energies=None, tol=1e-13):
    """Pivot the all-q OV Gram one column at a time on the entire grid.

    Every occupied k is paired with every virtual k'. Optional reciprocal
    gaps weight the Gram, i.e. the pair features carry the square root weight.
    """
    ng = o.shape[1]
    x = o.transpose(1, 0, 2).reshape(ng, -1).conj()
    y = v.transpose(1, 0, 2).reshape(ng, -1)
    if energies is None:
        left = xp.ones((x.shape[1], 1))
        right = xp.ones((y.shape[1], 1))
    else:
        eo, ev = energies
        gap = ev.ravel()[None, :] - eo.ravel()[:, None]
        if not xp.all(gap > 0):
            raise ValueError("Positive indirect gap required")
        # Factor only the small band-pair weight, never the grid Gram.
        u, s, vh = xp.linalg.svd(1 / gap, full_matrices=False)
        keep = s > xp.finfo(s.dtype).eps * s[0]
        left, right = u[:, keep] * s[keep], vh[keep].T
    diag = (((abs(x) ** 2) @ left) * ((abs(y) ** 2) @ right)).sum(axis=1)
    threshold = float(diag.max()) * tol
    factor = xp.empty((min(ng, p), ng), dtype=diag.dtype)
    ids = []
    for j in range(len(factor)):
        pivot = int(diag.argmax())
        if diag[pivot] <= threshold:
            break
        a = x @ (x[pivot].conj()[:, None] * left)
        b = y @ (y[pivot].conj()[:, None] * right)
        col = (a * b).sum(axis=1).real
        if j:
            col -= factor[:j, pivot] @ factor[:j]
        factor[j] = col / xp.sqrt(diag[pivot])
        diag -= factor[j] ** 2
        diag[pivot] = -xp.inf
        ids.append(pivot)
    if not ids:
        raise ValueError("Empty occupied-virtual product space")
    return np.asarray(ids)


def fit(o, v, ids, ka, xp):
    """Least squares of rho_ka(r)=o_k(r)* v_{k+q}(r) using two-point Grams."""
    nk, ng = o.shape[:2]
    p = len(ids)
    oh = o[:, ids].transpose(0, 2, 1).conj()
    vh = v[ka][:, ids].transpose(0, 2, 1).conj()

    def gram(rows):
        s = (o[:, rows] @ oh).conj()
        s *= v[:, rows][ka] @ vh
        return s.sum(axis=0)

    w, u = xp.linalg.eigh(hermitian(gram(ids)))
    keep = w > w[-1] * 1e-12
    inv = (u[:, keep] / w[keep]) @ u[:, keep].conj().T
    z = xp.empty((ng, p), dtype=o.dtype)
    step = max(1, (64 << 20) // (nk * p * o.itemsize))
    for i in range(0, ng, step):
        batch = slice(i, i + step)
        z[batch] = gram(batch) @ inv
    return z


def project(cell, coords, z, q, xp):
    """V = Z^H v_q Z. The G=0 convention is PySCF FFTDF, exx=False."""
    ng, p = z.shape
    z *= xp.exp(-1j * xp.asarray(coords @ q))[:, None]
    freq = xp.fft.fftn(z.T.reshape(p, *cell.mesh), axes=(1, 2, 3)).reshape(p, ng)
    coul = xp.asarray(tools.get_coulG(cell, q))
    return hermitian((freq.conj() * coul) @ freq.T) * (cell.vol / ng**2)


class Factors:
    """All transfer kernels plus point values O[k,P,i] and X[k,P,a]."""

    def __init__(self, mesh, eo, ev, o, v, kernel, xp=np):
        self.mesh, self.xp = mesh, xp
        self.eo, self.ev, self.o, self.v = eo, ev, o, v
        self.kernel = kernel

    @cached_property
    def vfft(self):
        """Forward kernel transform for Factors.sosex."""
        return self.fft(self.kernel)

    @cached_property
    def diff(self):
        """Only transition-space methods need the quadratic pair table."""
        return differences(self.mesh)

    @classmethod
    def build(cls, mf, mesh, p, xp=np, *, weighted=False):
        cell = mf.cell
        if not np.allclose(cell.make_kpts(mesh), mf.kpts, rtol=0, atol=1e-9):
            raise ValueError("Expected an ordered Gamma-centered PySCF grid")
        no = cell.nelectron // 2
        occ = np.asarray(mf.mo_occ)
        if not (np.all(occ[:, :no] == 2) and np.all(occ[:, no:] == 0)):
            raise ValueError("Need a gapped restricted determinant at every k")
        coords = cell.get_uniform_grids()
        ao = np.asarray(cell.eval_gto("PBCGTOval", coords, kpts=mf.kpts))
        mo = xp.asarray(ao) @ xp.asarray(mf.mo_coeff)
        o, v = mo[:, :, :no], mo[:, :, no:]
        e = xp.asarray(band_energies(mf))
        weights = (e[:, :no], e[:, no:]) if weighted else None
        ids = select(o, v, p, xp, energies=weights)
        k = np.arange(len(mo))
        negative = np.ravel_multi_index(
            -np.indices(mesh).reshape(3, -1), mesh, mode="wrap"
        )
        kernel = xp.empty((len(mo), len(ids), len(ids)), dtype=mo.dtype)
        for i, q in enumerate(cell.make_kpts(mesh, wrap_around=True)):
            neg = negative[i]
            if neg < i:
                kernel[i] = kernel[neg].conj()
            else:
                z = fit(o, v, ids, shift(mesh, k, i), xp)
                u = project(cell, coords, z, q, xp)
                kernel[i] = u.real if i == neg else u
        return cls(mesh, e[:, :no], e[:, no:], o[:, ids], v[:, ids], kernel, xp)

    def fft(self, x, inverse=False):
        f = self.xp.fft.ifftn if inverse else self.xp.fft.fftn
        return f(x.reshape(*self.mesh, *x.shape[1:]), axes=(0, 1, 2)).reshape(x.shape)

    def transitions(self, q, root=None):
        """Return gap and U with B=(2/Nk) rho^H V rho = U U^H."""
        xp = self.xp
        ka = self.diff[:, self.diff[0, q]]
        gap = (self.ev[ka, None, :] - self.eo[:, :, None]).ravel()
        if not xp.all(xp.isfinite(gap) & (gap > 0)):
            raise ValueError("Positive finite excitation gaps required")
        rho = self.o[:, :, :, None] * self.v[ka, :, None, :].conj()
        if root is None:
            root = self.root(q)
        return gap, rho.transpose(0, 2, 3, 1).reshape(len(gap), -1) @ (
            root * np.sqrt(2 / len(ka))
        )

    def root(self, q):
        w, c = self.xp.linalg.eigh(self.kernel[q])
        return c * self.xp.sqrt(self.xp.maximum(w, 0))

    def polarizability(self, q, omega):
        """Bare chi0 on interpolation points, without a transition table.

        For x in [s/sqrt(2),s*sqrt(2)], expand 1/(x+y-iw) geometrically.
        The ratio has modulus <= 0.172 for every virtual energy and frequency.
        """
        xp = self.xp
        ka = self.diff[:, self.diff[0, q]]
        v = self.v[ka]
        mu = (self.ev.min() + self.eo.max()) / 2
        x, z = mu - self.eo, self.ev[ka] - mu - 1j * omega
        if x.min() <= 0:
            raise ValueError("Positive indirect gap required")
        lo = float(x.min())
        chi = xp.zeros_like(self.kernel[q])
        for j in range(int(np.floor(np.log2(float(x.max()) / lo))) + 1):
            lower = lo * 2**j
            s = lower * np.sqrt(2)
            a = ((x >= lower) & (x < 2 * lower)) * (2 * s / (x + s))
            b = 1 / (z + s)
            rx, rz = (x - s) / (x + s), (z - s) / (z + s)
            for _ in range(20):
                occ = (self.o.conj() * a[:, None]) @ self.o.swapaxes(1, 2)
                vir = (v * b.real[:, None]) @ v.conj().swapaxes(1, 2)
                chi += (occ * vir).sum(axis=0)
                a *= rx
                b *= rz
        return (-4 / len(ka)) * hermitian(chi)

    def compressed(self, q, nw=32, *, separate=None):
        """Return logdet energy, amplitude-contracted energy and low-rank F."""
        from .compressed import trace_energy, woodbury

        c = self.root(q)
        d, u = self.transitions(q, c)
        if separate is None:
            separate = self.eo.shape[1] * self.ev.shape[1] > u.shape[1]
        response = None
        if separate:

            def response(w):
                return -c.conj().T @ self.polarizability(q, w) @ c

        e, f = woodbury(d, u, nw, self.xp, response=response)
        return e, trace_energy(u, f, self.xp), f

    def sosex(self, q, f, batch=2, *, legacy=False):
        """-Tr(K T)/2 for T=-F F^H. Convolve V[-k-l-q] against C[l,s,r]."""
        xp = self.xp
        nk, _p, no = self.o.shape
        ka = self.diff[:, self.diff[0, q]]
        v = self.v[ka].transpose(0, 2, 1)
        f = f.reshape(nk, no, v.shape[1], f.shape[-1])
        grid = np.indices(self.mesh).reshape(len(self.mesh), -1)
        phase = xp.asarray(np.exp(-2j * np.pi * (grid[:, q] / self.mesh @ grid))) / nk
        total = 0.0
        for i in range(0, f.shape[-1], batch):
            t = f[..., i : i + batch].transpose(0, 3, 1, 2)
            c = (self.o.conj()[:, None] @ t) @ v[:, None]
            if legacy:
                y = self.fft(c.swapaxes(2, 3)) * self.vfft[:, None]
                total += xp.vdot(c, self.fft(y, inverse=True)[self.diff[0, ka]]).real
            else:
                h = self.fft(c)
                cross = (h[self.diff[0]].conj() * h.swapaxes(2, 3)).sum(axis=1)
                total += (phase @ (cross * self.vfft).sum(axis=(1, 2))).real
        return total / (2 * nk)

    def dense_exchange(self, q):
        """Dense baseline only. Explicit (bar b i | a bar j) / Nk."""
        xp = self.xp
        nk, p, no = self.o.shape
        nv = self.v.shape[-1]
        ka = self.diff[:, self.diff[0, q]]
        k = xp.empty((nk, no, nv, nk, no, nv), dtype=self.o.dtype)
        for i, ai in enumerate(ka):
            d = self.diff[self.diff[0, ai]]
            left = self.o[i, :, :, None] * self.v[ka, :, None, :]
            right = self.o[:, :, :, None] * self.v[ai, :, None, :]
            tmp = self.kernel[d] @ right.reshape(nk, p, -1).conj()
            block = left.reshape(nk, p, -1).swapaxes(1, 2) @ tmp
            k[i] = block.reshape(nk, no, nv, no, nv).transpose(1, 4, 0, 3, 2)
        return k.reshape(nk * no * nv, -1) / nk
