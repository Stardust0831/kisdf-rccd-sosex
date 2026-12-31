"""Matched real-space and reciprocal-grid fcc cohesive energies on CUDA."""

import argparse
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from pyscf.data.nist import HARTREE2EV
from pyscf.pbc import dft, gto, scf

from kisdf_rccd.direct import closed, energies

from .fft_reference import fftdf
from .open_molecules import save

# Tran et al., arXiv:1903.00284, Table III. CCSD(T), no zero point energy.
LATTICE = {"Ne": 4.30, "Ar": 5.25}
REFERENCE = {"Ne": 26, "Ar": 88}


def evaluate(symbol, grid, scale, n):
    a = scale * LATTICE[symbol]
    cell = gto.M(
        a=(np.ones((3, 3)) - np.eye(3)) * a / 2,
        atom=f"{symbol} 0 0 0",
        basis="gth-dzvp",
        pseudo="gth-pbe",
        mesh=[grid * scale] * 3,
        precision=1e-9,
        max_memory=8000,
        verbose=2,
    )
    mesh = (n // scale,) * 3
    kpts = cell.make_kpts(mesh)
    mf = dft.KRKS(cell, kpts, xc="pbe")
    mf.grids = dft.gen_grid.UniformGrids(cell)
    mf.chkfile = None
    mf.conv_tol = 1e-10
    start = perf_counter()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("PBE failed to converge")
    exx = scf.KRHF(cell, kpts, exxdiv="ewald").energy_tot(dm=mf.make_rdm1())
    print(symbol, grid, scale, mf.e_tot, exx, flush=True)
    scf_seconds = perf_counter() - start
    start = perf_counter()
    values = []
    for gap, b, k in fftdf(mf, mesh):
        t = closed(gap, b, cp)
        values.append([float(e) for e in energies(t, b, k, cp)])
    drpa, sosex = np.mean(values, axis=0)
    return {
        "PBE": mf.e_tot,
        "EXX": exx,
        "dRPA": drpa,
        "SOSEX": sosex,
        "scf_exx_s": scf_seconds,
        "fftdf_ring_s": perf_counter() - start,
    }


def run(name, grid, n):
    bulk, atom = [evaluate(name, grid, scale, n) for scale in (1, n)]
    row = {
        "element": name,
        "a_angstrom": LATTICE[name],
        "grid": grid,
        "n": n,
        "reference_meV": REFERENCE[name],
    }
    for label, data in (("bulk", bulk), ("dilute", atom)):
        row.update({f"{label}_{key}": value for key, value in data.items()})
    for key in ("PBE", "EXX", "dRPA", "SOSEX"):
        row[f"{key}_meV"] = (atom[key] - bulk[key]) * 1000 * HARTREE2EV
    row["EXX_RPA_meV"] = row["EXX_meV"] + row["dRPA_meV"]
    row["EXX_RPA_SOSEX_meV"] = row["EXX_RPA_meV"] + row["SOSEX_meV"]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=LATTICE)
    parser.add_argument("grid", type=int)
    parser.add_argument("--n", type=int, default=2, choices=[2, 3])
    args = parser.parse_args()
    row = run(args.name, args.grid, args.n)
    print(row)
    save(Path(f"fcc-{args.name}-{args.grid}-{args.n}.csv"), [row])
