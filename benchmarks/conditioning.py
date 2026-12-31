"""V100 spectrum and one-parameter ablations for a fixed set of orbitals."""

import argparse
from pathlib import Path
from unittest.mock import patch

import cupy as cp
import cupyx
import numpy as np

from kisdf_rccd import convolution, isdf, sosex
from kisdf_rccd.direct import hermitian
from kisdf_rccd.systems import orbitals

from .cuda_galerkin import save


def spectrum(w, rank, name):
    lo, hi, retained = float(w[0]), float(w[-1]), float(w[-rank])
    return {
        name + "_rank": rank,
        name + "_min": lo,
        name + "_max": hi,
        name + "_cond": hi / lo if lo > 0 else "singular",
        name + "_min_kept": retained,
        name + "_cond_kept": hi / retained,
    }


def norms(a, name):
    return {name + "_max": float(abs(a).max()), name + "_fro": float(cp.linalg.norm(a))}


def build(mf, mesh, p, weighted_fit, cutoff, *, frozen=0):
    # Inspect the actual sample Gram, including the FFT cross-Gram path.
    fit = []
    interpolate = isdf._interpolate

    def observe(cross, ids, xp):
        w, u = xp.linalg.eigh(hermitian(cross[ids]))
        keep = w > w[-1] * cutoff
        fit.append(spectrum(w, int(keep.sum()), "fit"))
        if cutoff == 1e-12:
            return interpolate(cross, ids, xp)
        return cross @ ((u[:, keep] / w[keep]) @ u[:, keep].conj().T)

    with patch.object(isdf, "_interpolate", observe):
        x = isdf.Factors.build(
            mf, mesh, p, cp, weighted_fit=weighted_fit, frozen=frozen
        )
    negative = x.diff[0]
    reps = np.flatnonzero(np.arange(len(negative)) <= negative)
    by_q = dict(zip(reps, fit, strict=True))
    return x, [by_q[min(i, j)] for i, j in enumerate(negative)]


def solve(x, taus, s_tol, fit, params):
    n, p = x.o.shape[:2]
    m = len(taus)
    z = cp.empty((n, m, p, m, p), complex)
    details = []
    solver = convolution.iter_solve(x, taus, s_tol)
    eigh = cp.linalg.eigh
    spectra = []

    def record(a, *args, **kwargs):
        val, u = eigh(a, *args, **kwargs)
        # First time-by-point eigensolve in each block is its weighted Gram.
        if a.shape == (m * p, m * p) and not spectra:
            spectra.append(val)
        return val, u

    for q in range(n):
        with patch.object(cp.linalg, "eigh", record):
            b = next(solver)
        z[q] = b.core.reshape(m, p, m, p)
        details.append(
            {
                **params,
                "q": q,
                **fit[q],
                **norms(x.kernel[q], "kernel"),
                **norms(x.kernel[q] * (2 / n), "v"),
                **spectrum(spectra.pop(), b.rank, "m0"),
                **norms(z[q], "z"),
                "drpa_ha": b.energy,
            }
        )
    return z, details


def measure(x, fit, taus, params, output):
    key = "-".join(map(str, params.values()))
    z, rows = solve(x, taus, params["s_tol"], fit, params)
    ex = sosex.prepare(x, z, taus, bounds="gram")
    shells = ex.shells().get()
    row = {
        **params,
        "mean_rank": np.mean([r["m0_rank"] for r in rows]),
        "drpa_ha": np.mean([r["drpa_ha"] for r in rows]),
        "sosex_ha": shells.sum(),
        "onsite_ha": shells[0],
        "shell1_ha": shells[1],
        "bound0_ha": float(ex.bounds()[0]),
        "fit_min_rank": min(r["fit_rank"] for r in rows),
        "m0_min_kept": min(r["m0_min_kept"] for r in rows),
    }
    for k in (
        "fit_cond_kept",
        "m0_cond_kept",
        "kernel_max",
        "kernel_fro",
        "v_max",
        "v_fro",
        "z_max",
        "z_fro",
    ):
        row[k] = max(r[k] for r in rows)
    print(
        key, *[f"{float(v):.6g}" for v in list(row.values())[len(params) :]], flush=True
    )
    save(output / f"spectra-{key}.csv", rows)
    save(output / f"case-{key}.csv", [row])


def run(args):
    args.directory.mkdir(exist_ok=True)
    args.output.mkdir(exist_ok=True)
    mf = orbitals(args.material, "dzvp", args.n, args.directory)
    for cut in args.fit_tol:
        x, fit = build(mf, (args.n,) * 3, args.p, args.weighted_fit, cut)
        taus = convolution.shared_taus(x, 2)
        for s_tol in args.s_tol if cut == 1e-12 else [1e-10]:
            params = {
                "material": args.material,
                "n": args.n,
                "p": args.p,
                "weighted_fit": args.weighted_fit,
                "fit_tol": cut,
                "s_tol": s_tol,
            }
            measure(x, fit, taus, params, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material")
    parser.add_argument("n", type=int)
    parser.add_argument("p", type=int)
    parser.add_argument("--weighted-fit", action="store_true")
    parser.add_argument("--fit-tol", type=float, nargs="+", default=[1e-12])
    parser.add_argument("--s-tol", type=float, nargs="+", default=[1e-10])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    with cupyx.errstate(linalg="raise"):
        run(parser.parse_args())
