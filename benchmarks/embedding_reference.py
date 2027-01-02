"""Generate independent FFTDF crystal references and cache converged orbitals."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf.pbc import cc, scf

from kisdf_rccd.systems import crystal


def reference(name, n, directory):
    grid = {"LiH": 17, "Si": 21, "BN": 27, "SiC": 27}[name]
    system = crystal(name, "szv", n, grid=grid)
    mf = scf.KRHF(system.cell, system.kpts, exxdiv=None)
    mf.chkfile = None
    mf.conv_tol = 1e-10
    mf.max_cycle = 100
    path = Path(directory) / f"{name}-{n}-{grid}-hf.npz"
    if path.exists():
        with np.load(path) as data:
            mf.mo_coeff, mf.mo_energy, mf.mo_occ = data["c"], data["e"], data["occ"]
            mf.e_tot = float(data["energy"])
            mf.converged = True
            return mf, float(data["scf_s"]), float(data["corr"]), float(data["cc_s"])
    start = perf_counter()
    mf.kernel()
    scf_s = perf_counter() - start
    if not mf.converged:
        raise RuntimeError(f"{name} SCF did not converge")
    nocc = mf.cell.nelectron // 2
    eps = np.asarray(mf.mo_energy)
    gap = eps[:, nocc:].min() - eps[:, :nocc].max()
    print(name, n, mf.e_tot, "gap", gap, "SCF", scf_s, flush=True)
    corr = cc_s = np.nan
    if n == 2:
        start = perf_counter()
        solver = cc.KCCSD(mf)
        solver.conv_tol = 1e-9
        solver.conv_tol_normt = 1e-7
        solver.max_cycle = 100
        solver.kernel()
        if not solver.converged:
            raise RuntimeError(f"{name} KCCSD did not converge")
        corr = solver.e_corr
        cc_s = perf_counter() - start
        print(name, "KCCSD", corr, cc_s, flush=True)
    tmp = path.with_suffix(".part.npz")
    np.savez(
        tmp,
        c=mf.mo_coeff,
        e=eps,
        occ=mf.mo_occ,
        energy=mf.e_tot,
        corr=corr,
        scf_s=scf_s,
        cc_s=cc_s,
    )
    tmp.replace(path)
    return mf, scf_s, corr, cc_s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("n", type=int, choices=(2, 3))
    parser.add_argument("directory", nargs="?", default=".")
    args = parser.parse_args()
    reference(args.name, args.n, args.directory)
