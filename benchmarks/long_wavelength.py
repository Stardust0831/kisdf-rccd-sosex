"""Matched PBE, exchange and correlation calculations on cubic insulators."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from kisdf_rccd.compressed import quadrature
from kisdf_rccd.eos import exact_exchange
from kisdf_rccd.isdf import Factors, band_energies
from kisdf_rccd.long_wavelength import OpticalLimit, optical_limit
from kisdf_rccd.scan import integrate
from kisdf_rccd.systems import crystal

VOLUMES = (5.44, 5.35, 5.395, 5.53, 5.62)
MATERIALS = ("LiH", "BN", "SiC", "MgO")
CASES = [("Si", n, a) for n in (5, 4, 3, 2) for a in VOLUMES] + [
    (name, n, None) for n in (4, 3, 2) for name in MATERIALS
]


def reference(mf, mesh, path, xp):
    if path.exists():
        with np.load(path) as data:
            mf.mo_coeff, mf.mo_energy, mf.mo_occ = data["c"], data["e"], data["occ"]
            mf.e_tot = float(data["pbe"])
            mf.converged = True
            return float(data["rest"]), float(data["exx"])
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("PBE failed")
    rest = mf.e_tot - mf.scf_summary["exc"]
    exx = exact_exchange(mf, mesh, xp)
    tmp = path.with_suffix(".part.npz")
    np.savez(
        tmp,
        c=mf.mo_coeff,
        e=mf.mo_energy,
        occ=mf.mo_occ,
        pbe=mf.e_tot,
        rest=rest,
        exx=exx,
    )
    tmp.replace(path)
    return rest, exx


def probes(mf, mesh, path, steps):
    for step in steps:
        target = path / f"probe-{step}.npz"
        if target.exists():
            with np.load(target) as values:
                limit = OpticalLimit(**values)
        else:
            limit = optical_limit(mf, mesh, step=step)
            tmp = target.with_suffix(".part.npz")
            np.savez(tmp, **vars(limit))
            tmp.replace(target)
        print(
            step,
            limit.exx,
            np.sum(abs(limit.head) ** 2, axis=(1, 2, 3)) / 2,
            flush=True,
        )
        yield step, limit


def measure(mf, n, p, limit, xp):
    x = Factors.build(mf, (n,) * 3, p, xp, weighted_fit=p == 156)
    cut = 0.01
    data = integrate(x, (cut,), 32, limit=limit)
    nk = n**3
    rows = data["rows"]
    zero = rows[0]
    d = sum(r["weight"] * r.get("d_bare", r["d"]) for r in rows) / nk

    def exchange(key):
        return sum(r["weight"] * r["cuts"][cut][key] for r in rows) / nk

    sosex = exchange("x_bare")
    cross = exchange("x_cross")
    directions = data["directions"]
    return {
        "p": p,
        "drpa_ha": d,
        "sosex_ha": sosex,
        "delta_exx_ha": limit.exx.mean(),
        "delta_drpa_ha": (zero["d"] - zero["d_bare"]) / nk,
        "delta_t_ha": exchange("x") - cross - sosex,
        "delta_k_ha": cross,
        "drpa_spread_ha": np.ptp([r[0] for r in directions]) / nk,
        "sosex_spread_ha": np.ptp([sum(r[2][cut]) for r in directions]) / nk,
    }


def convergence(mf, n, limits, xp):
    """Independent Schur complement check, including a body diagonal."""
    x = Factors.build(mf, (n,) * 3, 156, xp, weighted_fit=True)
    d, u = x.transitions(0)
    scale = float(xp.sqrt(d.min() * d.max()))
    eye = xp.eye(u.shape[1])
    omega, weights = quadrature(32)
    heads = []
    for _, limit in limits:
        axes = limit.head.reshape(3, -1).T
        heads.extend([axes, axes.sum(axis=1, keepdims=True) / np.sqrt(3)])
    h = xp.asarray(np.hstack(heads))

    def response(w):
        r = (2 * d / (d * d + w * w))[:, None]
        a = (abs(h) ** 2 * r).sum(axis=0)
        b = u.conj().T @ (r * h)
        c = eye + u.conj().T @ (r * u)
        return a, a - (b.conj() * xp.linalg.solve(c, b)).sum(axis=0).real

    static = 1 + response(0)[1]
    head_only, full = 0.0, 0.0
    for w, weight in zip(omega * scale, weights * scale, strict=True):
        a, screened = response(w)
        head_only += weight * (xp.log1p(a) - a)
        full += weight * (xp.log1p(screened) - a)
    norm = 2 * np.pi * n**3
    for i, (step, limit) in enumerate(limits):
        axes = slice(4 * i, 4 * i + 3)
        drpa = float(full[axes].mean()) / norm
        yield {
            "step": step,
            "epsilon": float(static[axes].mean()),
            "delta_exx_ha": limit.exx.mean(),
            "head_ha": float(head_only[axes].mean()) / norm,
            "delta_drpa_ha": drpa,
            "diagonal_delta_ha": float(full[4 * i + 3]) / norm - drpa,
        }


def main():
    import cupy as cp
    import cupyx

    from .cuda_galerkin import save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=int, choices=range(len(CASES)))
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--steps", type=float, nargs="+", default=[0.001])
    parser.add_argument("--points", type=int, nargs="+", default=[])
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    name, n, a = CASES[args.case]
    path = args.directory / f"{name}-{n}-{a}"
    path.mkdir(exist_ok=True, parents=True)
    mf = crystal(name, "dzvp", n, 25 if a else 21, lattice=a)
    start = perf_counter()
    with cupyx.errstate(linalg="raise"):
        rest, exx = reference(mf, (n,) * 3, path / "pbe.npz", cp)
        print(name, n, a, mf.e_tot, rest, exx, perf_counter() - start, flush=True)
        limits = list(probes(mf, (n,) * 3, path, args.steps))
        print("Shifts", len(limits), perf_counter() - start, flush=True)
        e = band_energies(mf)
        no = mf.cell.nelectron // 2
        if args.diagnose:
            checks = [
                dict(material=name, n=n, **r) for r in convergence(mf, n, limits, cp)
            ]
            save(path / "steps.csv", checks)
        for p in args.points:
            output = path / f"energies-{p}.csv"
            if output.exists():
                continue
            step, limit = limits[0]
            row = dict(
                material=name,
                n=n,
                lattice_A=mf.cell.a[0, 1] * 2,
                step=step,
                gap_ha=e[:, no:].min() - e[:, :no].max(),
                rest_ha=rest,
                exx_ha=exx,
                **measure(mf, n, p, limit, cp),
            )
            print(row, perf_counter() - start, flush=True)
            tmp = output.with_suffix(".part")
            save(tmp, [row])
            tmp.replace(output)
            cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    main()
