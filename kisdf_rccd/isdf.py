"""ISDF for molecules and ordered Gamma-centered meshes."""

from functools import cached_property

import numpy as np
from pyscf.pbc import tools

from .direct import frozen_count, hermitian, molecular_orbitals


def host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def differences(mesh):
    grid = np.indices(mesh).reshape(3, -1)
    return np.ravel_multi_index(grid[:, :, None] - grid[:, None], mesh, mode="wrap")


def negative_indices(mesh):
    """Flat indices of -k on a wrapped mesh."""
    return np.ravel_multi_index(-np.indices(mesh).reshape(3, -1), mesh, mode="wrap")


def shift(mesh, k, q):
    """Flat k+q on the wrapped mesh for one transfer, without a pair table."""
    points = np.unravel_index(k, mesh)
    step = np.unravel_index(q, mesh)
    return np.ravel_multi_index(
        tuple(a + b for a, b in zip(points, step, strict=True)), mesh, mode="wrap"
    )


def _occupied_slices(mf, frozen):
    """Use each spin's original occupancy as the start of its virtual space."""
    occ = np.asarray(mf.mo_occ)
    mult = 2 if occ.ndim == 2 else 1
    if mult == 2:
        occ = occ[None]
    counts = np.count_nonzero(occ[:, 0], axis=-1)
    expected = np.arange(occ.shape[-1]) < counts[:, None, None]
    if (
        len(counts) * mult != 2
        or mult * counts.sum() != mf.cell.nelectron
        or not np.array_equal(occ, np.broadcast_to(mult * expected, occ.shape))
    ):
        raise ValueError("Need integer, constant occupied bands per spin at every k")
    core = frozen_count(frozen, counts)
    return tuple(slice(core, int(n)) for n in counts)


def active_occupied(mf, frozen=0):
    """Occupied slice for restricted FFTDF, GDF and optical-limit references."""
    bands = _occupied_slices(mf, frozen)
    if len(bands) != 1:
        raise ValueError("Need a restricted determinant at every k")
    return bands[0]


def band_energies(mf):
    """Keep PySCF's zero columns inert, including in quadrature scaling."""
    e = np.array(mf.mo_energy, copy=True)
    present = np.any(np.asarray(mf.mo_coeff) != 0, axis=-2)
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
    return _pivots([_features(o, v, xp, energies)], p, xp, tol)


def _features(o, v, xp, energies):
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

    return diag, column


def _mean_gram(parts):
    """Average independent spin and optional local-pair Grams in place."""
    result = next(parts)
    count = 1
    for count, part in enumerate(parts, 2):
        result += part
    if count > 1:
        result *= 1 / count
    return result


def _pivots(features, p, xp, tol=1e-13):
    # The concatenated transition Gram is a sum of like-spin Grams.
    # Averaging keeps exactly the restricted scale for duplicated channels.
    diag = _mean_gram(d for d, _ in features)
    ng = len(diag)
    threshold = float(diag.max()) * tol
    factor = xp.empty((min(ng, p), ng), dtype=diag.dtype)
    ids = []
    for j in range(len(factor)):
        pivot = int(diag.argmax())
        if diag[pivot] <= threshold:
            break
        col = _mean_gram(column(pivot) for _, column in features)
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
    return _interpolate(_cross(o, v, ids, ka, xp, energies), ids, xp)


def _pairs(o, v, ka, rows):
    a = o[:, rows].transpose(1, 0, 2).conj()
    b = v[:, rows][ka].transpose(1, 0, 2)
    return (a[:, :, :, None] * b[:, :, None, :]).reshape(len(a), -1)


def _gaps(energies, ka, xp):
    eo, ev = energies
    gap = ev[ka, None, :] - eo[:, :, None]
    if not xp.all(gap > 0):
        raise ValueError("Positive excitation gaps required")
    return gap.ravel()


def _small_fit(active, ids, ka, xp, weighted):
    # Avoid squaring the condition number of the joint features when the
    # whole pair table fits in one slab. Match the Gram cutoff.
    parts = []
    for o, v, en in active:
        part = _pairs(o, v, ka, slice(None))
        if weighted and en is not None:
            part /= xp.sqrt(_gaps(en, ka, xp))
        parts.append(part)
    rows = xp.concatenate(parts, axis=1)
    return rows @ xp.linalg.pinv(rows[ids], rcond=1e-6)


def _cross(o, v, ids, ka, xp, energies):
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
        gap = _gaps(energies, ka, xp)
        right = _pairs(o, v, ka, ids).conj().T / gap[:, None]

        def gram(rows):
            return _pairs(o, v, ka, rows) @ right

        width = o.shape[2] * v.shape[2]

    cross = xp.empty((ng, p), dtype=o.dtype)
    step = max(1, (64 << 20) // (nk * width * o.itemsize))
    for i in range(0, ng, step):
        batch = slice(i, i + step)
        cross[batch] = gram(batch)
    return cross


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
    if z.dtype.kind != "c":
        z = z.astype(complex)
    z *= xp.exp(-1j * xp.asarray(coords @ q))[:, None]
    freq = xp.fft.fftn(z.T.reshape(p, *cell.mesh), axes=(1, 2, 3)).reshape(p, ng)
    coul = xp.asarray(tools.get_coulG(cell, q))
    return hermitian((freq.conj() * coul) @ freq.T) * (cell.vol / ng**2)


def _local_pair(local, nspin):
    # Unit weight relative to the mean spin Gram, also in the bare limit.
    return local * np.sqrt(max(nspin, 1)), local


def _select_active(data, p, xp, weighted, local=None, *, full=(), weighted_fit=False):
    """Select on OV or full products, with optional local probes."""
    if full and p is None:
        return [], np.arange(full[0].shape[1])
    ov = [(o, v, (eo, ev)) for eo, ev, o, v in data if o.shape[-1] and v.shape[-1]]
    active = [(mo, mo, None) for mo in full] if full else ov
    if local is not None:
        active.append((*_local_pair(local, len(active)), None))
    if not active:
        raise ValueError("Empty occupied-virtual product space")
    ids = _pivots(
        [_features(o, v, xp, en if weighted else None) for o, v, en in active], p, xp
    )
    if full and weighted_fit:
        # Add both directions of the inverse-gap OV Gram to the full fit.
        active.extend(ov)
        active.extend((v, o, (-ev, -eo)) for o, v, (eo, ev) in ov)
    return active, ids


def _selected(data, ids):
    selected = [(eo, ev, o[:, ids], v[:, ids]) for eo, ev, o, v in data]
    return tuple(zip(*selected, strict=True)) if len(data) == 2 else selected[0]


def _molecular_fit(cls, mf, p, xp, weighted, weighted_fit, frozen, targets):
    """Fit real molecular OV products on atom-centered points at Gamma.

    Project the Coulomb operator with PySCF J builds on interpolation
    densities in the AO basis, without forming the dense OV interaction.
    """
    from pyscf import dft, scf

    orbitals = list(molecular_orbitals(mf, frozen))
    grid = dft.gen_grid.Grids(mf.mol)
    grid.level = 0
    ao = xp.asarray(dft.numint.eval_ao(mf.mol, grid.build().coords))
    data = [
        (
            xp.asarray(eo[None]),
            xp.asarray(ev[None]),
            (ao @ xp.asarray(o))[None],
            (ao @ xp.asarray(v))[None],
        )
        for eo, ev, o, v in orbitals
    ]
    local = None if targets is None else ao[None] @ xp.asarray(targets)
    active, ids = _select_active(data, p, xp, weighted, local)
    pairs = xp.concatenate([_pairs(o, v, [0], ids) for o, v, _ in active], axis=1)
    if weighted_fit:
        weights = 1 / xp.sqrt(
            xp.concatenate(
                [
                    _gaps(en, [0], xp) if en is not None else xp.ones(o.shape[-1] ** 2)
                    for o, _, en in active
                ]
            )
        )
        inverse = xp.linalg.pinv(pairs * weights, rcond=1e-6) * weights[:, None]
    else:
        inverse = xp.linalg.pinv(pairs, rcond=1e-6)
    inverse = host(inverse)
    dm = np.zeros((len(ids), mf.mol.nao, mf.mol.nao))
    start = 0
    blocks = [(o, v) for _, _, o, v in orbitals if o.shape[1] and v.shape[1]]
    if targets is not None:
        blocks.append(_local_pair(targets[0], len(blocks)))
    for o, v in blocks:
        stop = start + o.shape[1] * v.shape[1]
        block = inverse[start:stop].T.reshape(len(ids), o.shape[1], v.shape[1])
        dm += o @ block @ v.T
        start = stop
    j, _ = scf.hf.get_jk(mf.mol, dm, hermi=0, with_k=False)
    kernel = hermitian(np.einsum("pij,qij->pq", dm, j))
    return cls(
        (1, 1, 1),
        *_selected(data, ids),
        xp.asarray(kernel[None]),
        xp,
        local=None if local is None else local[:, ids],
    )


class Factors:
    """Shared transfer kernels and orbital data, optionally in (alpha,beta) pairs.

    Restricted arrays have shapes O[k,P,i], X[k,P,a], eo[k,i], ev[k,a].
    For explicit spins pass pairs of those arrays, with no padding between
    spins. Channel views share the same kernel and use single-spin weights.
    """

    def __init__(
        self,
        mesh,
        eo,
        ev,
        o,
        v,
        kernel,
        xp=np,
        *,
        degeneracy=2,
        local=None,
        all_pairs=False,
    ):
        self.mesh, self.xp = mesh, xp
        self.eo, self.ev, self.o, self.v = eo, ev, o, v
        self.kernel = kernel
        self.local = local
        self.all_pairs = all_pairs
        self.unrestricted = isinstance(o, tuple)
        if self.unrestricted and len(o) != 2:
            raise ValueError("Expected alpha and beta channels")
        self.degeneracy = 1 if self.unrestricted else degeneracy

    @property
    def channels(self):
        if not self.unrestricted:
            return (self,)
        return tuple(
            Factors(
                self.mesh,
                *data,
                self.kernel,
                self.xp,
                degeneracy=1,
                local=self.local,
                all_pairs=self.all_pairs,
            )
            for data in zip(self.eo, self.ev, self.o, self.v, strict=True)
        )

    @property
    def active(self):
        channels = tuple(x for x in self.channels if x.o.shape[2] and x.v.shape[2])
        if not channels:
            raise ValueError("Empty occupied-virtual product space")
        return channels

    @property
    def nph(self):
        return sum(len(x.o) * x.o.shape[2] * x.v.shape[2] for x in self.channels)

    @cached_property
    def vfft(self):
        """Forward kernel transform for Factors.sosex."""
        return self.fft(self.kernel)

    @cached_property
    def diff(self):
        """Only transition-space methods need the quadratic pair table."""
        return differences(self.mesh)

    @classmethod
    def build(
        cls,
        mf,
        mesh,
        p,
        xp=np,
        *,
        weighted=False,
        weighted_fit=False,
        frozen=0,
        all_pairs=False,
        targets=None,
    ):
        """Freeze the lowest occupied bands before point selection and fitting.

        Inverse gaps can weight point selection and the fit independently.
        Periodic all_pairs selects on every orbital pair. Its weighted_fit
        adds inverse-gap OV and VO products to the uniform fit. Use p=None
        with all_pairs for a small, uncompressed FFT-grid reference.
        Optional AO coefficients targets[k,AO,p] add all local pair products
        to the fit and return their orbital samples as local[k,I,p].
        """
        if all_pairs and (frozen or weighted or not hasattr(mf, "cell")):
            raise ValueError(
                "Full pairs require periodic, unfrozen, unweighted selection"
            )
        if targets is not None:
            targets = np.asarray(targets)
            if targets.ndim == 2:
                targets = targets[None]
            if (
                targets.ndim != 3
                or targets.shape[:2] != (np.prod(mesh), mf.mol.nao)
                or not targets.shape[2]
            ):
                raise ValueError("Expected nonempty targets[k,AO,p]")
        if not hasattr(mf, "cell"):
            if tuple(mesh) != (1, 1, 1):
                raise ValueError("Molecular orbitals require a (1, 1, 1) mesh")
            if targets is not None and np.iscomplexobj(targets):
                raise ValueError("Molecular targets must be real")
            return _molecular_fit(
                cls, mf, p, xp, weighted, weighted_fit, frozen, targets
            )
        mf = mf.to_kscf()
        cell = mf.cell
        if not np.allclose(cell.make_kpts(mesh), mf.kpts, rtol=0, atol=1e-9):
            raise ValueError("Expected an ordered Gamma-centered PySCF grid")
        bands = _occupied_slices(mf, frozen)
        unrestricted = len(bands) == 2
        coords = cell.get_uniform_grids()
        k = np.arange(len(mf.kpts))
        negative = negative_indices(mesh)
        transfers = k[k <= negative]
        # Only real atomic basis functions obey this relation directly.
        # Keep the actual MO rotations at both k points.
        ao = cell.eval_gto("PBCGTOval", coords, kpts=np.asarray(mf.kpts)[transfers])
        basis = xp.asarray(np.asarray(ao))
        e = xp.asarray(band_energies(mf)).reshape(len(bands), len(k), -1)
        coeff = xp.asarray(mf.mo_coeff).reshape(*e.shape[:2], -1, e.shape[-1])
        other = np.flatnonzero(transfers < negative[transfers])
        partners = negative[transfers[other]]

        def sample(c, basis):
            mo = xp.empty((len(k), len(coords), c.shape[-1]), dtype=complex)
            mo[transfers] = basis @ c[transfers]
            if len(other):
                mo[partners] = basis[other].conj() @ c[partners]
            return mo

        local = None if targets is None else sample(xp.asarray(targets), basis)
        orbitals = [sample(c, basis) for c in coeff]
        del ao, basis
        data = [
            (eps[:, occ], eps[:, occ.stop :], mo[:, :, occ], mo[:, :, occ.stop :])
            for mo, eps, occ in zip(orbitals, e, bands, strict=True)
        ]
        active, ids = _select_active(
            data,
            p,
            xp,
            weighted,
            local,
            full=orbitals if all_pairs else (),
            weighted_fit=weighted_fit,
        )
        kernel = xp.empty((len(k), len(ids), len(ids)), dtype=complex)
        pair_bytes = sum(o.nbytes * v.shape[-1] for o, v, _ in active)
        small = unrestricted and pair_bytes <= 64 << 20
        grams = None
        if active and xp is not np and not weighted_fit and not small:
            free, _ = xp.cuda.runtime.memGetInfo()
            pool = xp.get_default_memory_pool()
            available = free + pool.free_bytes()
            if pool.get_limit():
                available = min(available, pool.get_limit() - pool.used_bytes())
            # Leave room for the slab FFTs, eigensolver and projection.
            cache_bytes = len(transfers) * len(coords) * len(ids) * kernel.itemsize
            if len(active) * cache_bytes <= available // 4:
                try:
                    grams = _mean_gram(
                        _fft_grams(mesh, o, v, ids, transfers, xp) for o, v, _ in active
                    )
                except xp.cuda.memory.OutOfMemoryError:
                    # Fragmentation can rule out a single contiguous cache.
                    pass
        qpts = cell.make_kpts(mesh, wrap_around=True)
        for j, i in enumerate(transfers):
            neg = negative[i]
            if not active:
                z = xp.eye(len(coords), dtype=complex)
            elif small:
                z = _small_fit(active, ids, shift(mesh, k, i), xp, weighted_fit)
            elif grams is None:
                ka = shift(mesh, k, i)
                cross = _mean_gram(
                    _cross(o, v, ids, ka, xp, en if weighted_fit else None)
                    for o, v, en in active
                )
                z = _interpolate(cross, ids, xp)
                del cross
            else:
                z = _interpolate(grams[j], ids, xp)
            u = project(cell, coords, z, qpts[i], xp)
            kernel[i] = u.real if i == neg else u
            if neg != i:
                kernel[neg] = u.conj()
            del z
        return cls(
            mesh,
            *_selected(data, ids),
            kernel,
            xp,
            local=None if local is None else local[:, ids],
            all_pairs=all_pairs,
        )

    def fft(self, x, inverse=False):
        f = self.xp.fft.ifftn if inverse else self.xp.fft.fftn
        return f(x.reshape(*self.mesh, *x.shape[1:]), axes=(0, 1, 2)).reshape(x.shape)

    def density(self, q):
        """Unweighted gap and transition rows R, ordered by (spin,k,i,a)."""
        xp = self.xp
        if self.local is not None and not self.nph:
            return xp.empty(0), self.kernel[q, :0]
        if self.unrestricted:
            gaps, rows = zip(*(x.density(q) for x in self.active), strict=True)
            return xp.concatenate(gaps), xp.concatenate(rows)
        ka = shift(self.mesh, np.arange(len(self.o)), q)
        gap = (self.ev[ka, None, :] - self.eo[:, :, None]).ravel()
        if not xp.all(xp.isfinite(gap) & (gap > 0)):
            raise ValueError("Positive finite excitation gaps required")
        rho = self.o[:, :, :, None] * self.v[ka, :, None, :].conj()
        return gap, rho.transpose(0, 2, 3, 1).reshape(len(gap), -1)

    def transitions(self, q, root=None):
        """Return gap and U with B=(degeneracy/Nk) R V R^H = U U^H."""
        gap, rho = self.density(q)
        if root is None:
            root = self.root(q)
        return gap, rho @ (root * np.sqrt(self.degeneracy / len(self.kernel)))

    def root(self, q):
        w, c = self.xp.linalg.eigh(self.kernel[q])
        return c * self.xp.sqrt(self.xp.maximum(w, 0))

    def polarizability(self, q, omega):
        """Bare chi0 on interpolation points, without a transition table.

        For x in [s/sqrt(2),s*sqrt(2)], expand 1/(x+y-iw) geometrically.
        The ratio has modulus <= 0.172 for every virtual energy and frequency.
        """
        if self.local is not None and not self.nph:
            return self.xp.zeros_like(self.kernel[q])
        if self.unrestricted:
            return sum(x.polarizability(q, omega) for x in self.active)
        xp = self.xp
        ka = self.diff[:, self.diff[0, q]]
        v = self.v[ka]
        mu = (self.ev.min() + self.eo.max()) / 2
        x, z = mu - self.eo, self.ev[ka] - mu - 1j * omega
        if x.min() <= 0:
            raise ValueError("Positive indirect gap required")
        lo = float(x.min())
        chi = xp.zeros_like(
            self.kernel[q], dtype=xp.result_type(self.kernel, self.o, self.v)
        )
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
        return (-2 * self.degeneracy / len(ka)) * hermitian(chi)

    def compressed(self, q, nw=32, *, separate=None, head=None):
        """Return logdet energy, amplitude-contracted energy and low-rank F."""
        from .compressed import trace_energy, woodbury

        c = self.root(q)
        d, u = self.transitions(q, c)
        if not len(d):
            return 0.0, 0.0, u[:, :0]
        if head is not None:
            if q != 0 or separate:
                raise ValueError("Optical column requires the explicit q=0 response")
            u = self.xp.column_stack((u, self.xp.asarray(head).ravel()))
            separate = False
        if separate is None:
            separate = self.nph > len(self.kernel) * u.shape[1]
        response = None
        if separate:

            def response(w):
                return -c.conj().T @ self.polarizability(q, w) @ c

        e, f = woodbury(d, u, nw, self.xp, response=response)
        return e, trace_energy(u, f, self.xp), f

    def sosex(self, q, f, batch=2, *, legacy=False):
        """-Tr(K T)/2 for T=-F F^H. Convolve V[-k-l-q] against C[l,s,r]."""
        if self.unrestricted:
            start, total = 0, 0.0
            for x in self.active:
                stop = start + x.nph
                x.vfft = self.vfft
                total += x.sosex(q, f[start:stop], batch, legacy=legacy)
                start = stop
            return total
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
        if self.unrestricted:
            k = xp.zeros(
                (self.nph, self.nph),
                dtype=xp.result_type(self.kernel, *self.o, *self.v),
            )
            start = 0
            for x in self.active:
                stop = start + x.nph
                k[start:stop, start:stop] = x.dense_exchange(q)
                start = stop
            return k
        nk, p, no = self.o.shape
        nv = self.v.shape[-1]
        ka = self.diff[:, self.diff[0, q]]
        k = xp.empty(
            (nk, no, nv, nk, no, nv), dtype=xp.result_type(self.kernel, self.o, self.v)
        )
        for i, ai in enumerate(ka):
            d = self.diff[self.diff[0, ai]]
            left = self.o[i, :, :, None] * self.v[ka, :, None, :]
            right = self.o[:, :, :, None] * self.v[ai, :, None, :]
            tmp = self.kernel[d] @ right.reshape(nk, p, -1).conj()
            block = left.reshape(nk, p, -1).swapaxes(1, 2) @ tmp
            k[i] = block.reshape(nk, no, nv, no, nv).transpose(1, 4, 0, 3, 2)
        return k.reshape(nk * no * nv, -1) / nk
