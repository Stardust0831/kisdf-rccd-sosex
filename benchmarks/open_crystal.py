"""Collinear triplet O2 crystal model, KUKS to batched SOSEX."""

from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from pyscf.pbc import dft, gto

from kisdf_rccd import convolution, sosex
from kisdf_rccd.direct import closed, energies
from kisdf_rccd.isdf import Factors

from .open_molecules import save

MESH = (2, 2, 1)


def reference():
    cell = gto.M(
        atom="O 0 0 -.60375; O 0 0 .60375",
        a=np.diag([3.8, 3.8, 4.9]),
        basis="gth-dzvp",
        pseudo="gth-pbe",
        mesh=[19, 19, 25],
        spin=2,
        precision=1e-9,
        verbose=2,
    )
    mf = dft.KUKS(cell, cell.make_kpts(MESH), xc="pbe")
    # PySCF's k-point nelec counts electrons in the entire Born-von Karman cell.
    mf.nelec = tuple(n * len(mf.kpts) for n in cell.nelec)
    mf.grids = dft.gen_grid.UniformGrids(cell)
    mf.chkfile = None
    mf.conv_tol = 1e-10
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("Unconverged KUKS")
    return mf


def now():
    cp.cuda.get_current_stream().synchronize()
    return perf_counter()


def dense(x):
    pairs = []
    for q in range(len(x.kernel)):
        d, u = x.transitions(q)
        b = u @ u.conj().T
        e = energies(closed(d, b, cp), b, x.dense_exchange(q), cp)
        pairs.append([float(v) for v in e])
    return np.mean(pairs, axis=0)


def run(x, m):
    pool = cp.get_default_memory_pool()
    cp.fft.config.get_plan_cache().clear()
    pool.free_all_blocks()
    start = now()
    taus = convolution.shared_taus(x, m)
    p = x.kernel.shape[-1]
    cores = cp.empty((len(x.kernel), m, p, m, p), complex)
    energy, ranks = [], []
    for block in convolution.iter_solve(x, taus):
        cores[block.q] = block.core.reshape(m, p, m, p)
        energy.append(block.energy)
        ranks.append(block.rank)
    del block
    solved = now()
    ex = sosex.prepare(x, cores, taus, bounds="gram")
    bounds = ex.bounds().get()
    ready = now()
    shells = ex.shells().get()
    end = now()
    return {
        "m": m,
        "mean_rank": np.mean(ranks),
        "drpa_Ha": np.mean(energy),
        "sosex_Ha": shells.sum(),
        "omit_nonlocal_Ha": shells[1:].sum(),
        "gram_bound_Ha": bounds[0],
        "galerkin_s": solved - start,
        "prepare_s": ready - solved,
        "shells_s": end - ready,
        "pool_MiB": pool.total_bytes() / 2**20,
    }


def main():
    mf = reference()
    gap = []
    for e, no in zip(np.asarray(mf.mo_energy), mf.cell.nelec, strict=True):
        gap.append(e[:, no:].min() - e[:, :no].max())
    if min(gap) <= 0:
        raise ValueError("Metallic reference")
    print(mf.e_tot, gap, flush=True)
    rows = []
    for p in (48, 72):
        start = now()
        x = Factors.build(mf, MESH, p, cp, weighted_fit=True)
        build = now() - start
        size = (
            sum(a.nbytes for pair in (x.eo, x.ev, x.o, x.v) for a in pair)
            + x.kernel.nbytes
        )
        d, k = dense(x)
        for m in (2, 4, 6):
            row = {
                "PBE_Ha": mf.e_tot,
                "gap_a_Ha": gap[0],
                "gap_b_Ha": gap[1],
                "points": x.kernel.shape[1],
                "nph": x.nph,
                "factors_MiB": size / 2**20,
                "build_s": build,
                "dense_drpa_Ha": d,
                "dense_sosex_Ha": k,
            }
            row.update(run(x, m))
            rows.append(row)
            print(row, flush=True)
            save(Path("open_crystal.csv"), rows)


if __name__ == "__main__":
    main()
