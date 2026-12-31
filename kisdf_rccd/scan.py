"""Frozen-orbital P sweep, including the cost of truncating F_T."""

import json
import sys
from time import perf_counter

import numpy as np

from .compressed import singular_factors, truncate
from .isdf import Factors
from .systems import orbitals

CUTS = (0.1, 0.05, 0.03, 0.01, 0.003, 0.001, 0.0001)


def clock(xp):
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()
    return perf_counter()


def correlation(
    mf, n, ratio, weighted, xp, cuts=(0.0,), nw=32, compare=False, *, weighted_fit=False
):
    """Integrate on a full nonmagnetic mesh via time-reversed q pairs."""
    start = clock(xp)
    x = Factors.build(
        mf,
        (n,) * 3,
        ratio * mf.cell.nao,
        xp,
        weighted=weighted,
        weighted_fit=weighted_fit,
    )
    result = {
        "p": x.o.shape[1],
        "build_s": clock(xp) - start,
        "grid": int(mf.cell.mesh[0]),
        "ratio": ratio,
        "weighted": weighted,
        "weighted_fit": weighted_fit,
        "nw": nw,
    }
    print("BUILD", json.dumps(result), flush=True)
    if compare:
        # Warm FFT plan, reduction kernels and both exchange paths.
        _, _, f0 = x.compressed(0, nw)
        f0, s0 = singular_factors(f0, xp)
        truncate(f0, s0, 0.01)
        for legacy in (True, False):
            x.sosex(0, f0[:, :3], legacy=legacy)
    rows = []
    for q, neg in enumerate(x.diff[0]):
        if q > neg:
            continue
        t = clock(xp)
        e, et, f = x.compressed(q, nw)
        row = {
            "q": q,
            "weight": 1 if q == neg else 2,
            "d": float(e),
            "dt": float(et),
            "solve_s": clock(xp) - t,
            "r": f.shape[1],
        }
        if compare:
            t = clock(xp)
            row["legacy"] = float(x.sosex(q, f, legacy=True))
            row["legacy_s"] = clock(xp) - t
        if any(cuts):
            t = clock(xp)
            rotated, s = singular_factors(f, xp)
            row["svd_s"] = clock(xp) - t
        row["cuts"] = {}
        for cut in cuts:
            t = clock(xp)
            g = truncate(rotated, s, cut) if cut else f
            ex = float(x.sosex(q, g))
            row["cuts"][cut] = {"rank": g.shape[1], "x": ex, "seconds": clock(xp) - t}
        rows.append(row)
    result["rows"] = rows
    return result


def main(name, n, directory, ratios, weight, mode="sweep"):
    import cupy as cp
    import cupyx

    mf = orbitals(name, "dzvp", n, directory)
    pareto = mode == "pareto"
    with cupyx.errstate(linalg="raise"):
        for ratio in ratios:
            data = correlation(
                mf,
                n,
                ratio,
                weight,
                cp,
                (0.0, *CUTS) if pareto else (0.0,),
                compare=pareto,
            )
            data.update(name=name, n=n, mode=mode)
            print("RESULT", json.dumps(data, allow_nan=False), flush=True)


if __name__ == "__main__":
    _, name, n, directory, ratios, weight, *args = sys.argv
    main(name, int(n), directory, map(int, ratios.split(",")), bool(int(weight)), *args)
