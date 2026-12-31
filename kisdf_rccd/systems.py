"""Frozen PBE orbitals for comparing correlation methods on the same mesh."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf.pbc import dft, gto


def crystal(name, basis, n, grid=21, *, lattice=None):
    """Two atoms in a primitive fcc cell. Lengths in angstrom."""
    a, r, elements = {
        "LiH": (4.083, 0.5, ("Li", "H")),
        "Si": (5.431, 0.25, ("Si", "Si")),
        "BN": (3.615, 0.25, ("B", "N")),
        "SiC": (4.36, 0.25, ("Si", "C")),
        "MgO": (4.212, 0.5, ("Mg", "O")),
    }[name]
    if lattice is not None:
        a = lattice
    cell = gto.M(
        atom=[(elements[0], (0, 0, 0)), (elements[1], (r * a,) * 3)],
        a=(np.ones((3, 3)) - np.eye(3)) * a / 2,
        basis="gth-" + basis,
        pseudo="gth-pbe",
        mesh=[grid] * 3,
        precision=1e-8,
        max_memory=6000,
        verbose=2,
    )
    mf = dft.KRKS(cell, cell.make_kpts([n] * 3), xc="pbe")
    mf.grids = dft.gen_grid.UniformGrids(cell)
    mf.chkfile = None
    mf.conv_tol = 1e-9
    return mf


def orbitals(name, basis, n, directory):
    path = Path(directory) / f"{name}-{basis}-{n}.npz"
    mf = crystal(name, basis, n)
    if path.exists():
        with np.load(path) as data:
            mf.mo_coeff, mf.mo_energy, mf.mo_occ = data["c"], data["e"], data["occ"]
            mf.e_tot = float(data["energy"])
            mf.converged = True
        return mf
    start = perf_counter()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF failed for {path.stem}")
    print("SCF", path.stem, mf.e_tot, perf_counter() - start, "s")
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, c=mf.mo_coeff, e=mf.mo_energy, occ=mf.mo_occ, energy=mf.e_tot)
    tmp.replace(path)
    return mf


if __name__ == "__main__":
    _, name, basis, n, path = sys.argv
    mf = orbitals(name, basis, int(n), path)
    e = np.asarray(mf.mo_energy)
    no = mf.cell.nelectron // 2
    print("bands", e.shape, "nocc", no, "gap", e[:, no:].min() - e[:, :no].max())
