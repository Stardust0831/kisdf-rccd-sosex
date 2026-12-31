"""Full-grid FFTDF on a 2x2x2 mesh and dense solves for fixed fitted interactions."""

import argparse
from pathlib import Path

import cupy as cp
import cupyx
import numpy as np

from kisdf_rccd.bench import now
from kisdf_rccd.direct import closed, energies
from kisdf_rccd.isdf import (
    Factors,
    active_occupied,
    band_energies,
    differences,
    project,
)
from kisdf_rccd.systems import orbitals

from .cuda_galerkin import save


def fftdf(mf, *, frozen=0):
    """Use every grid point. Here -k=k modulo a reciprocal vector."""
    cell = mf.cell
    mesh = (2,) * 3
    if not np.allclose(cell.make_kpts(mesh), mf.kpts):
        raise ValueError("Expected a 2x2x2 ordered mesh")
    coords = cell.get_uniform_grids()
    ao = cp.asarray(np.asarray(cell.eval_gto("PBCGTOval", coords, kpts=mf.kpts)))
    eps = cp.asarray(band_energies(mf))
    mo = ao @ cp.asarray(mf.mo_coeff)
    nk, ng, nb = mo.shape
    occ = active_occupied(mf, frozen)
    no = occ.stop - occ.start
    nv = nb - occ.stop
    qpts = cell.make_kpts(mesh, wrap_around=True)
    diff = differences(mesh)
    o = mo[:, :, occ].conj()
    v = mo[:, :, occ.stop :]

    def coulomb(q, virtual):
        pairs = o[:, :, :, None] * virtual[diff[q], :, None, :]
        z = pairs.transpose(1, 0, 2, 3).reshape(ng, -1)
        return project(cell, coords, z, qpts[q], cp) / nk

    # Cross pairs (i,bar b) carry the conjugated virtual at l+q.
    cross = cp.stack([coulomb(q, v.conj()) for q in range(nk)])
    cross = cross.reshape(nk, nk, no, nv, nk, no, nv)
    i, j = np.indices((nk, nk))
    for q in range(nk):
        gap = (eps[diff[q], None, occ.stop :] - eps[:, occ, None]).ravel()
        b = 2 * coulomb(q, v)
        k = cross[diff[diff[q]], i, :, :, j, :, :]
        k = k.transpose(0, 2, 5, 1, 4, 3).reshape(b.shape)
        yield gap, b, k


def fitted(x):
    for q in range(len(x.o)):
        gap, u = x.transitions(q)
        yield gap, u @ u.conj().T, x.dense_exchange(q)


def run(name, n, p, directory, *, frozen=0):
    mf = orbitals(name, "dzvp", n, directory)
    start = now()
    if p:
        x = Factors.build(mf, (n,) * 3, p, cp, weighted_fit=True, frozen=frozen)
        blocks = fitted(x)
    else:
        blocks = fftdf(mf, frozen=frozen)
    rows = []
    for gap, b, k in blocks:
        pair = energies(closed(gap, b, cp), b, k, cp)
        rows.append([float(a) for a in pair])
    d, ex = np.mean(rows, axis=0)
    return {
        "material": name,
        "n": n,
        "p": p,
        "frozen": frozen,
        "drpa_ha": d,
        "sosex_ha": ex,
        "seconds": now() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material")
    parser.add_argument("n", type=int)
    parser.add_argument("p", type=int, help="0 for full-grid FFTDF")
    parser.add_argument("--frozen", type=int, default=0)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    args.directory.mkdir(exist_ok=True)
    suffix = f"-fc{args.frozen}" if args.frozen else ""
    path = args.output / f"reference-{args.material}-{args.n}-{args.p}{suffix}.csv"
    with cupyx.errstate(linalg="raise"):
        row = run(args.material, args.n, args.p, args.directory, frozen=args.frozen)
    print(row)
    save(path, [row])
