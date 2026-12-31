"""Frozen-orbital P sweep, including the cost of truncating F_T."""

import argparse
import json
from time import perf_counter

import numpy as np

from .compressed import singular_factors, truncate
from .isdf import Factors
from .long_wavelength import crossed_exchange, direction_energies, optical_limit
from .systems import orbitals

CUTS = (0.1, 0.05, 0.03, 0.01, 0.003, 0.001, 0.0001)


def clock(xp):
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()
    return perf_counter()


def correlation(
    mf,
    n,
    ratio,
    weighted,
    xp,
    cuts=(0.0,),
    nw=32,
    compare=False,
    *,
    weighted_fit=False,
    frozen=0,
    q0=False,
    step=1e-3,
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
        frozen=frozen,
    )
    limit = optical_limit(mf, (n,) * 3, frozen=frozen, step=step) if q0 else None
    return integrate(
        x,
        cuts,
        nw,
        compare,
        limit,
        {
            "build_s": clock(xp) - start,
            "grid": int(mf.cell.mesh[0]),
            "ratio": ratio,
            "weighted": weighted,
            "weighted_fit": weighted_fit,
            **({"frozen": int(frozen)} if frozen else {}),
        },
    )


def integrate(x, cuts, nw, compare=False, limit=None, metadata=None):
    """Solve one fixed fit. With an optical limit, preserve the bare data as well."""
    xp = x.xp
    result = {
        "p": x.kernel.shape[1],
        **(metadata or {}),
        "nw": nw,
    }
    if limit is not None:
        cross = xp.asarray(limit.cross)
        result["exx_shift"] = float(limit.exx.mean())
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
            if limit is not None:
                item = row["cuts"][cut]
                item["x_bare"] = ex
                item["x_cross"] = float(crossed_exchange(x, q, g, cross))
                item["x"] += item["x_cross"]
        rows.append(row)
    if limit is not None:
        directions = list(direction_energies(x, limit, nw, cuts))
        result["directions"] = directions
        zero = rows[0]
        zero["d_bare"] = zero["d"]
        zero["d"], zero["dt"] = map(float, np.mean([r[:2] for r in directions], axis=0))
        for cut in cuts:
            item = zero["cuts"][cut]
            value, extra = np.mean([r[2][cut] for r in directions], axis=0)
            item.update(x=float(value + extra), x_cross=float(extra))
    result["rows"] = rows
    return result


def main(
    name, n, directory, ratios, weight, mode="sweep", *, frozen=0, q0=False, step=1e-3
):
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
                frozen=frozen,
                q0=q0,
                step=step,
            )
            data.update(name=name, n=n, mode=mode)
            print("RESULT", json.dumps(data, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("n", type=int)
    parser.add_argument("directory")
    parser.add_argument("ratios", type=lambda value: list(map(int, value.split(","))))
    parser.add_argument("weight", type=lambda value: bool(int(value)))
    parser.add_argument("mode", nargs="?", default="sweep")
    parser.add_argument("--frozen", type=int, default=0)
    parser.add_argument("--q0", action="store_true")
    parser.add_argument("--step", type=float, default=1e-3)
    main(**vars(parser.parse_args()))
