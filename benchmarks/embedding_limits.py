"""Full fitted supercell controls for separating fit, triples and bath errors."""

import argparse
from pathlib import Path

import cupy as cp
import numpy as np
from pyscf.data.nist import HARTREE2EV

from benchmarks.embedding_reference import reference
from benchmarks.open_molecules import save
from kisdf_rccd.embedding import Fragment, Reference


def limits(name, directory, points):
    mf, _, truth, _ = reference(name, 2, directory)
    ref = Reference(mf, (2, 2, 2), points=points, xp=cp)
    # This explicit full-space validation intentionally retains every MO.
    h = Fragment(ref, range(ref.nao)).hamiltonian(0)
    full = ref.ring()
    local = h.ring() / ref.nk
    cc = h.solve("CCSD") / ref.nk
    cct = h.solve("CCSD(T)") / ref.nk
    error = np.max(np.abs(np.cumsum(full - local)))
    scale = HARTREE2EV * 1000 / mf.cell.natm
    row = {
        "system": name,
        "KCCSD": truth,
        "fitted_CCSD": cc,
        "fitted_CCSD_T": cct,
        "fit_meV_atom": scale * (cc - truth),
        "triples_meV_atom": scale * (cct - cc),
        "max_subtraction_Ha": error,
    }
    print(row, flush=True)
    save(Path(directory) / f"limit-{name}.csv", [row])
    if error > 1e-12:
        raise ValueError("Inconsistent full and local ring energies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--directory", default=".")
    parser.add_argument("--points", type=int, default=96)
    args = parser.parse_args()
    limits(args.name, args.directory, args.points)
