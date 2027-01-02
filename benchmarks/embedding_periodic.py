"""One translated cell as impurity. All output energies are per primitive cell."""

import argparse
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from pyscf.data.nist import HARTREE2EV

from benchmarks.embedding_reference import reference
from benchmarks.open_molecules import save
from kisdf_rccd.embedding import Fragment, Reference


def measure(name, n, directory, points, thresholds):
    mf, scf_s, truth, cc_s = reference(name, n, directory)
    start = perf_counter()
    ref = Reference(mf, (n,) * 3, points=points, xp=cp)
    full = ref.ring()
    ring_s = perf_counter() - start
    frag = Fragment(ref, range(ref.nao))
    start = perf_counter()
    occ, vir = frag.bno[0]
    bno_s = perf_counter() - start
    print(name, n, "ring", full, ring_s, "BNO", bno_s, "occupations", occ[1], vir[1])
    rows = []
    path = Path(directory) / f"periodic-{name}-{n}.csv"
    for cutoff in [None, *thresholds]:
        start = perf_counter()
        h = frag.hamiltonian(cutoff, project=True)
        nocc = h.counts[0]
        nvir = len(h.h1[0]) - nocc
        print(name, n, cutoff, nocc, nvir, flush=True)
        local = h.ring()
        setup_s = perf_counter() - start
        start = perf_counter()
        high = h.solve()
        solve_s = perf_counter() - start
        extra = bno_s if cutoff is not None else 0.0
        rpa, sosex = high + np.cumsum(full - local)
        row = {
            "system": name,
            "n": n,
            "points": len(ref.factors.kernel[0]),
            "threshold": "DMET" if cutoff is None else cutoff,
            "no": nocc,
            "nv": nvir,
            "EXX": ref.exx,
            "KCCSD": truth if n == 2 else "",
            "dRPA": full[0],
            "dRPA_SOSEX": sum(full),
            "local_dRPA": local[0],
            "local_dRPA_SOSEX": sum(local),
            "cluster": high,
            "embed_dRPA": rpa,
            "embed_SOSEX": sosex,
            "scf_s": scf_s,
            "kccsd_s": cc_s if n == 2 else "",
            "full_ring_s": ring_s,
            "bno_s": extra,
            "local_setup_s": setup_s,
            "local_wft_s": solve_s,
            "total_s": ring_s + extra + setup_s + solve_s,
        }
        for key in ("cluster", "embed_dRPA", "embed_SOSEX", "dRPA", "dRPA_SOSEX"):
            row[key + "_meV_atom"] = (
                (row[key] - truth) * HARTREE2EV * 1000 / mf.cell.natm if n == 2 else ""
            )
        print(row, flush=True)
        rows.append(row)
        save(path, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("n", type=int, choices=(2, 3))
    parser.add_argument("--directory", default=".")
    parser.add_argument("--points", type=int, default=96)
    parser.add_argument(
        "--thresholds", nargs="*", type=float, default=[1e-3, 3e-4, 1e-4]
    )
    args = parser.parse_args()
    measure(args.name, args.n, args.directory, args.points, args.thresholds)
