"""Shared-node convergence and post-fit CUDA timings on a frozen ISDF fit."""

import argparse
from pathlib import Path

import cupy as cp
import cupyx
import numpy as np

from kisdf_rccd import convolution, sosex
from kisdf_rccd.bench import now
from kisdf_rccd.isdf import Factors
from kisdf_rccd.systems import orbitals

from .cuda_galerkin import save


def solve(x, taus):
    n, p = x.o.shape[:2]
    m = len(taus)
    z = cp.empty((n, m, p, m, p), complex)
    energies, ranks = [], []
    for block in convolution.iter_solve(x, taus):
        z[block.q] = block.core.reshape(m, p, m, p)
        energies.append(block.energy)
        ranks.append(block.rank)
    return z, np.mean(energies), np.mean(ranks)


def measure(x, m, precision):
    taus = convolution.shared_taus(x, m)
    start = now()
    z, d, rank = solve(x, taus)
    split = now()
    ex = sosex.prepare(x, z, taus, bounds="gram", fft_precision=precision)
    del z
    bounds = ex.bounds()
    ready = now()
    shells = ex.shells()
    stop = now()
    return {
        "m": m,
        "precision": precision,
        "effective_precision": ex.fft_precision,
        "mean_rank": rank,
        "solve_s": split - start,
        "prepare_bounds_s": ready - split,
        "shells_s": stop - ready,
        "total_s": stop - start,
        "drpa_ha": d,
        "sosex_ha": float(shells.sum()),
        "bound0_ha": float(bounds[0]),
        "paired": ex.pairable,
    }


def run(args):
    args.directory.mkdir(exist_ok=True)
    args.output.mkdir(exist_ok=True)
    mf = orbitals(args.material, "dzvp", args.n, args.directory)
    x = Factors.build(mf, (args.n,) * 3, args.p, cp, weighted_fit=True)
    # Warm up solver, bound and contraction kernels independently of reported work.
    measure(x, 1, args.precision)
    for m in args.nodes:
        key = f"{args.material}-{args.n}-{args.p}-{m}-{args.precision}"
        out = args.output / f"laplace-{key}.csv"
        if out.exists():
            continue
        cp.fft.config.get_plan_cache().clear()
        cp.get_default_memory_pool().free_all_blocks()
        row = {"material": args.material, "n": args.n, "p": x.o.shape[1]}
        row.update(measure(x, m, args.precision))
        print(row, flush=True)
        save(out.with_suffix(".part"), [row])
        out.with_suffix(".part").replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material")
    parser.add_argument("n", type=int)
    parser.add_argument("p", type=int)
    parser.add_argument("nodes", nargs="+", type=int)
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    with cupyx.errstate(linalg="raise"):
        run(parser.parse_args())
