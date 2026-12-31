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


def active_occupied(mf, frozen=0):
    """Occupied slice for a restricted determinant, with a common core at all k."""
    no = mf.cell.nelectron // 2
    occ = np.asarray(mf.mo_occ)
    if not (np.all(occ[:, :no] == 2) and np.all(occ[:, no:] == 0)):
        raise ValueError("Need a gapped restricted determinant at every k")
    if frozen is None:
        frozen = 0
    if (
        isinstance(frozen, (bool, np.bool_))
        or not isinstance(frozen, (int, np.integer))
        or not 0 <= frozen < no
    ):
        raise ValueError("frozen must be an integer in [0, nocc)")
    return slice(int(frozen), no)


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
        diag = (abs(x) ** 2).sum(axis=1) * (abs(y) ** 2).sum(axis=1)

        def column(pivot):
            return ((x @ x[pivot].conj()) * (y @ y[pivot].conj())).real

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

        def column(pivot):
            a = x @ (x[pivot].conj()[:, None] * left)
            b = y @ (y[pivot].conj()[:, None] * right)
            return (a * b).sum(axis=1).real

    threshold = float(diag.max()) * tol
    factor = xp.empty((min(ng, p), ng), dtype=diag.dtype)
    ids = []
    for j in range(len(factor)):
        pivot = int(diag.argmax())
        if diag[pivot] <= threshold:
            break
        col = column(pivot)
        if j:
            col -= factor[:j, pivot] @ factor[:j]
        factor[j] = col / xp.sqrt(diag[pivot])
        diag -= factor[j] ** 2
        diag[pivot] = -xp.inf
        ids.append(pivot)
    if not ids:
        raise ValueError("Empty occupied-virtual product space")
    return np.asarray(ids)


def _interpolate(cross, ids, xp):
    w, u = xp.linalg.eigh(hermitian(cross[ids]))
    keep = w > w[-1] * 1e-12
    inv = (u[:, keep] / w[keep]) @ u[:, keep].conj().T
    return cross @ inv


def fit(o, v, ids, ka, xp, *, energies=None):
    """Fit o_k(r)* v_{k+q}(r), optionally minimizing sum |error|²/gap."""
    nk, ng = o.shape[:2]
    p = len(ids)
    if energies is None:
        oh = o[:, ids].transpose(0, 2, 1).conj()
        vh = v[:, ids][ka].transpose(0, 2, 1).conj()

        def gram(rows):
            s = (o[:, rows] @ oh).conj()
            s *= v[:, rows][ka] @ vh
            return s.sum(axis=0)

        width = p
    else:
        eo, ev = energies
        gap = ev[ka, None, :] - eo[:, :, None]
        if not xp.all(gap > 0):
            raise ValueError("Positive excitation gaps required")

        def pairs(rows):
            a = o[:, rows].transpose(1, 0, 2).conj()
            b = v[:, rows][ka].transpose(1, 0, 2)
            return (a[:, :, :, None] * b[:, :, None, :]).reshape(len(a), -1)

        right = pairs(ids).conj().T / gap.reshape(-1, 1)

        def gram(rows):
            return pairs(rows) @ right

        width = o.shape[2] * v.shape[2]

    cross = xp.empty((ng, p), dtype=o.dtype)
    step = max(1, (64 << 20) // (nk * width * o.itemsize))
    for i in range(0, ng, step):
        batch = slice(i, i + step)
        cross[batch] = gram(batch)
    return _interpolate(cross, ids, xp)


def _fft_grams(mesh, o, v, ids, transfers, xp):
    """Cross-Grams G[q,r,I] from k correlations on grid slabs."""
    nk, ng = o.shape[:2]
    p = len(ids)
    step = max(1, (64 << 20) // (nk * p * o.itemsize))
    grams = xp.empty((len(transfers), ng, p), dtype=o.dtype)
    oh, vh = (x[:, ids].conj().swapaxes(1, 2) for x in (o, v))
    axes = (0, 1, 2)
    for i in range(0, ng, step):
        rows = slice(i, i + step)
        # IFFT(conj(FFT(A)) FFT(B))[q] = sum_k A[k]* B[k+q].
        a = xp.fft.fftn((o[:, rows] @ oh).reshape(*mesh, -1), axes=axes)
        b = xp.fft.fftn((v[:, rows] @ vh).reshape(*mesh, -1), axes=axes)
        xp.conjugate(a, out=a)
        b *= a
        del a
        block = xp.fft.ifftn(b, axes=axes).reshape(nk, -1, p)
        grams[:, rows] = block[transfers]
        del b, block
    return grams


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
    def build(cls, mf, mesh, p, xp=np, *, weighted=False, weighted_fit=False, frozen=0):
        """Freeze the lowest occupied bands before point selection and fitting.

        Inverse gaps can weight point selection and the fit independently.
        """
        cell = mf.cell
        if not np.allclose(cell.make_kpts(mesh), mf.kpts, rtol=0, atol=1e-9):
            raise ValueError("Expected an ordered Gamma-centered PySCF grid")
        occ = active_occupied(mf, frozen)
        coords = cell.get_uniform_grids()
        k = np.arange(len(mf.kpts))
        negative = np.ravel_multi_index(
            -np.indices(mesh).reshape(3, -1), mesh, mode="wrap"
        )
        transfers = k[k <= negative]
        # Only real atomic basis functions obey this relation directly.
        # Keep the actual MO rotations at both k points.
        ao = cell.eval_gto("PBCGTOval", coords, kpts=np.asarray(mf.kpts)[transfers])
        basis = xp.asarray(np.asarray(ao))
        coeff = xp.asarray(mf.mo_coeff)
        mo = xp.empty((len(k), len(coords), coeff.shape[-1]), dtype=complex)
        mo[transfers] = basis @ coeff[transfers]
        other = np.flatnonzero(transfers < negative[transfers])
        if len(other):
            partners = negative[transfers[other]]
            mo[partners] = basis[other].conj() @ coeff[partners]
        del ao, basis
        o, v = mo[:, :, occ], mo[:, :, occ.stop :]
        e = xp.asarray(band_energies(mf))
        energies = (e[:, occ], e[:, occ.stop :])
        ids = select(o, v, p, xp, energies=energies if weighted else None)
        kernel = xp.empty((len(mo), len(ids), len(ids)), dtype=mo.dtype)
        grams = None
        if xp is not np and not weighted_fit:
            free, _ = xp.cuda.runtime.memGetInfo()
            pool = xp.get_default_memory_pool()
            available = free + pool.free_bytes()
            if pool.get_limit():
                available = min(available, pool.get_limit() - pool.used_bytes())
            # Leave room for the slab FFTs, eigensolver and projection.
            cache_bytes = len(transfers) * len(coords) * len(ids) * mo.itemsize
            if cache_bytes <= available // 4:
                try:
                    grams = _fft_grams(mesh, o, v, ids, transfers, xp)
                except xp.cuda.memory.OutOfMemoryError:
                    # Fragmentation can rule out a single contiguous cache.
                    pass
        qpts = cell.make_kpts(mesh, wrap_around=True)
        for j, i in enumerate(transfers):
            neg = negative[i]
            if grams is None:
                z = fit(
                    o,
                    v,
                    ids,
                    shift(mesh, k, i),
                    xp,
                    energies=energies if weighted_fit else None,
                )
            else:
                z = _interpolate(grams[j], ids, xp)
            u = project(cell, coords, z, qpts[i], xp)
            kernel[i] = u.real if i == neg else u
            if neg != i:
                kernel[neg] = u.conj()
            del z
        return cls(mesh, *energies, o[:, ids], v[:, ids], kernel, xp)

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

    def compressed(self, q, nw=32, *, separate=None, head=None):
        """Return logdet energy, amplitude-contracted energy and low-rank F."""
        from .compressed import trace_energy, woodbury

        c = self.root(q)
        d, u = self.transitions(q, c)
        if head is not None:
            if q != 0 or separate:
                raise ValueError("Optical column requires the explicit q=0 response")
            u = self.xp.column_stack((u, self.xp.asarray(head).ravel()))
            separate = False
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
