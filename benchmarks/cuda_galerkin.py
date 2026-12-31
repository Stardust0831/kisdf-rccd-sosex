"""CPU/CUDA Galerkin comparison. Run each backend in a fresh process."""

import argparse
import csv
import resource
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import cupy as cp
import numpy as np

from kisdf_rccd import convolution, sosex
from kisdf_rccd.bench import Peak
from kisdf_rccd.isdf import Factors
from kisdf_rccd.systems import orbitals

from .galerkin import model


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fit(directory, basis, n, p, weighted):
    """Freeze the fit once before timing either backend."""
    mf = orbitals("Si", basis, n, directory)
    start = perf_counter()
    x = Factors.build(mf, (n,) * 3, p, cp, weighted=weighted)
    cp.cuda.get_current_stream().synchronize()
    print("fit", basis, n, p, perf_counter() - start)
    return {
        key: cp.asnumpy(getattr(x, key)) for key in ("eo", "ev", "o", "v", "kernel")
    }


def sensitivity(cpu, gpu, taus, tolerances, output, *, check_shells=False, workers=8):
    """Separate sensitivity to the computed cores from roundoff in bounds()."""

    def solve(x, tol):
        n, p = x.o.shape[:2]
        blocks = list(convolution.iter_solve(x, taus, tol))
        z = x.xp.stack([b.core for b in blocks]).reshape(n, len(taus), p, len(taus), p)
        return np.mean([b.energy for b in blocks]), np.mean([b.rank for b in blocks]), z

    def bounds(x, z):
        return cp.asnumpy(sosex.prepare(x, z, taus, bounds=True).bounds())

    rows = []
    for tol in tolerances:
        d, rank, z = solve(cpu, tol)
        e, rank_gpu, u = solve(gpu, tol)
        a = bounds(cpu, z)
        b = bounds(gpu, u)
        c = bounds(gpu, cp.asarray(z))
        rows.append(
            {
                "n": cpu.mesh[0],
                "p": cpu.o.shape[1],
                "m": len(taus),
                "s_tol": tol,
                "mean_rank_cpu": rank,
                "mean_rank_gpu": rank_gpu,
                "drpa_cpu_ha": d,
                "drpa_gpu_minus_cpu_ha": e - d,
                "bound0_cpu_ha": a[0],
                "bound_max_delta_ha": abs(b - a).max(),
                "cpu_core_bound_max_delta_ha": abs(c - a).max(),
                "core_max_delta": abs(z - u.get()).max(),
            }
        )
        if check_shells:
            host = sosex.prepare(cpu, z, taus).shells(workers=workers)
            device = sosex.prepare(gpu, u, taus).shells().get()
            rows[-1].update(
                sosex_cpu_ha=host.sum(),
                sosex_gpu_minus_cpu_ha=device.sum() - host.sum(),
                shell_max_delta_ha=abs(device - host).max(),
                shells_cpu_ha=" ".join(map(str, host)),
                shells_gpu_ha=" ".join(map(str, device)),
            )
    save(output, rows)


def run(args):
    n = args.size
    key = f"{args.basis}-{n}-{args.points}"
    if args.weighted:
        key += "-weighted"
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.basis == "model":
        if args.backend == "fit":
            return
        x = model(n)
        arrays = [x.eo, x.ev, x.o, x.v, x.kernel]
    else:
        path = args.directory / f"Si-fit-{key}.npz"
        if args.backend == "fit" and not path.exists():
            values = fit(args.directory, args.basis, n, args.points, args.weighted)
            tmp = path.with_suffix(".part.npz")
            np.savez(tmp, **values)
            tmp.replace(path)
        if args.backend == "fit":
            return
        with np.load(path) as data:
            arrays = [data[name] for name in ("eo", "ev", "o", "v", "kernel")]
    cpu = Factors((n,) * 3, *arrays)
    taus = [0, 1] if args.basis == "model" else convolution.shared_taus(cpu, args.nodes)
    if args.backend == "scan":
        gpu = Factors(cpu.mesh, *map(cp.asarray, arrays), xp=cp)
        prefix = "parity" if args.check_shells else "scan"
        path = args.directory / f"{prefix}-{key}-{args.nodes}.csv"
        sensitivity(
            cpu,
            gpu,
            taus,
            args.tolerances,
            path,
            check_shells=args.check_shells,
            workers=args.workers,
        )
        return
    xp = np if args.backend == "cpu" else cp
    x = cpu if xp is np else Factors(cpu.mesh, *map(cp.asarray, arrays), xp=cp)
    workers = args.workers if xp is np else 1

    def now():
        if xp is cp:
            cp.cuda.get_current_stream().synchronize()
        return perf_counter()

    def timed(function, *a, **kw):
        times = []
        for _ in range(args.repeat):
            start = now()
            result = function(*a, **kw)
            times.append(now() - start)
        return result, median(times)

    # Warm up the eigensolvers, FFT plans and contraction kernels.
    energies = [b.energy for b in convolution.iter_solve(x, taus, args.tol)]
    # Measure live allocations separately to keep callbacks out of timings.
    with Peak() if xp is cp else nullcontext() as pool:
        warm = convolution.solve_cores(x, taus, args.tol)
        prep = sosex.prepare(x, warm, taus, bounds=True)
        prep.bounds()
        prep.shells(0, args.block, workers=workers)
        del prep, warm
    peak = pool.peak / 2**20 if pool else 0
    cores, solve_s = timed(convolution.solve_cores, x, taus, args.tol)
    prep, prepare_s = timed(sosex.prepare, x, cores, taus, bounds=True)
    bounds, bounds_s = timed(prep.bounds)
    print(
        args.backend, key, "dRPA", np.mean(energies), "bounds", bounds, "solve", solve_s
    )
    rows = []
    for radius in (1, None):
        pool_peak = peak
        if xp is cp:
            with Peak() as live:
                prep.shells(radius, args.block)
            pool_peak = max(peak, live.peak / 2**20)
        shells, seconds = timed(prep.shells, radius, args.block, workers=workers)
        print(args.backend, key, radius, shells, seconds)
        rows.append((radius, seconds, pool_peak, cp.asnumpy(shells)))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    same_core = ""
    if xp is cp:
        ref = sosex.prepare(cpu, cores.get(), taus, bounds=True)
        same_core = abs(ref.bounds() - bounds.get()).max()
    output = args.directory / f"{key}-{len(taus)}-{args.tol}-{args.backend}.csv"
    measurements = []
    for radius, seconds, pool_peak, shells in rows:
        measurements.append(
            {
                "basis": args.basis,
                "n": n,
                "nk": n**3,
                "p": x.o.shape[1],
                "m": len(taus),
                "s_tol": args.tol,
                "backend": args.backend,
                "workers": workers,
                "block": args.block or "auto",
                "repeat": args.repeat,
                "radius": radius if radius is not None else "full",
                "solve_s": solve_s,
                "prepare_s": prepare_s,
                "bounds_s": bounds_s,
                "shells_s": seconds,
                "peak_rss_mib": rss,
                "peak_pool_mib": pool_peak,
                "drpa_ha": np.mean(energies),
                "sosex_ha": shells.sum(),
                "cutoff_error_ha": shells.sum() - rows[-1][-1].sum(),
                "shells_ha": " ".join(map(str, shells)),
                "bounds_ha": " ".join(map(str, cp.asnumpy(bounds))),
                "fixed_core_bound_max_delta_ha": same_core,
            }
        )
    save(output, measurements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["fit", "cpu", "gpu", "scan"])
    parser.add_argument("basis", choices=["model", "szv", "dzvp"])
    parser.add_argument("size", type=int)
    parser.add_argument("points", type=int)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument(
        "--check-shells",
        action="store_true",
        help="also contract all displacements at each scan threshold",
    )
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument(
        "--tolerances",
        type=float,
        nargs="+",
        default=[1e-10, 1e-6, 1e-4, 1e-3, 1e-2, 3e-2],
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--block", type=int)
    parser.add_argument("--directory", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.basis == "model" and (args.points != 2 or args.nodes != 2 or args.weighted):
        parser.error("The two-band model uses two points, two times and no ISDF fit")
    run(args)
