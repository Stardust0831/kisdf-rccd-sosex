"""Molecular BNO thresholds, independent PySCF CCSD(T) and H-chain FCI."""

import argparse
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from pyscf import cc, dft, fci, gto, scf

from benchmarks.open_molecules import SPECIES, converge, save
from kisdf_rccd.embedding import Fragment, Reference
from kisdf_rccd.embedding_solvers import converge_cc

CASES = [(s, 0.0, ref) for s in ("O", "O2", "H2O", "OH") for ref in ("HF", "PBE")]
CASES += [("H6", r, "HF") for r in (0.9, 1.4, 1.8)]
CASES += [("C2H6", r, "HF") for r in (1.54, 2.0, 2.5)]


def geometry(name, r):
    if name == "H6":
        return [("H", (0, 0, i * r)) for i in range(6)], 0
    if name == "C2H6":
        xyz = []
        for i in (0, 1):
            sign = 2 * i - 1
            xyz.append(("C", (0, 0, sign * r / 2)))
            for angle in np.arange(3) * 2 * np.pi / 3 + i * np.pi / 3:
                d = 1.09 * np.sqrt(8) / 3
                xyz.append(
                    (
                        "H",
                        (
                            d * np.cos(angle),
                            d * np.sin(angle),
                            sign * (r / 2 + 1.09 / 3),
                        ),
                    )
                )
        return xyz, 0
    atom, _, spin = SPECIES[name]
    return atom, spin


def measure(case, directory):
    name, r, reference = CASES[case]
    atom, spin = geometry(name, r)
    basis = "sto-3g" if r else "def2-svp"
    mol = gto.M(
        atom=atom,
        basis=basis,
        spin=spin,
        verbose=2,
        symmetry="C2v" if reference == "PBE" and spin else False,
    )
    if reference == "PBE":
        mf = dft.UKS(mol, xc="pbe") if spin else dft.RKS(mol, xc="pbe")
    else:
        mf = scf.UHF(mol) if spin else scf.RHF(mol)
    mf = converge(mf)
    if mol.symmetry:
        # Symmetry-adapted UKS lacks to_hf(). Keep its orbitals unchanged.
        mf = mf.view(dft.uks.UKS)
        mol.symmetry = False
    ref = Reference(mf, xp=cp)
    # Central bond, two carbon 2s/2pz pairs, or one oxygen valence shell.
    ids = {"H6": [2, 3], "C2H6": [1, 4, 9, 12]}.get(name, [1, 3, 4, 5])
    frag = Fragment(ref, ids)
    full = ref.ring()
    fci_total = ""
    if name == "H6":
        fci_total = fci.FCI(mf).kernel()[0]
    # Keep KS and HF references separate. For KS the full CC calculation
    # also uses the frozen determinant, semicanonicalized within each block.
    reference_mf = mf.to_hf() if reference == "PBE" else mf.copy()
    reference_mf.e_tot = ref.exx
    f = np.array(reference_mf.get_fock(), ndmin=3)
    c = np.array(mf.mo_coeff, ndmin=3)
    for fi, ci, ni in zip(f, c, np.atleast_2d(mf.mo_occ), strict=True):
        for mask in (ni > 0, ni == 0):
            u = ci[:, mask]
            ci[:, mask] = u @ np.linalg.eigh(u.T @ fi @ u)[1]
    reference_mf.mo_coeff = c if spin else c[0]
    start = perf_counter()
    solver = cc.CCSD(reference_mf)
    eris = solver.ao2mo()
    converge_cc(solver, eris)
    truth = ref.exx + solver.e_corr + solver.ccsd_t(eris=eris)
    cc_s = perf_counter() - start
    rows = []
    for cutoff in (None, 1e-2, 1e-3, 1e-4, 1e-5, 0.0):
        start = perf_counter()
        h = frag.hamiltonian(cutoff)
        local = h.ring()
        high = h.solve()
        elapsed = perf_counter() - start
        estimates = ref.exx + high + np.cumsum(full - local)
        dims = list(map(len, h.h1))
        row = {
            "system": name,
            "distance_A": r or "",
            "basis": basis,
            "orbitals": reference,
            "threshold": "DMET" if cutoff is None else cutoff,
            "n_alpha": dims[0],
            "n_beta": dims[-1],
            "n_full": ref.size,
            "EXX": ref.exx,
            "dRPA": ref.exx + full[0],
            "dRPA_SOSEX": ref.exx + sum(full),
            "local_dRPA": local[0],
            "local_SOSEX": local[1],
            "local_WFT": high,
            "embed_dRPA": estimates[0],
            "embed_SOSEX": estimates[1],
            "CCSD_T": truth,
            "FCI": fci_total,
            "full_wft_s": cc_s,
            "local_s": elapsed,
        }
        print(name, r, reference, cutoff, dims, truth, estimates - truth, flush=True)
        rows.append(row)
        save(Path(directory) / f"molecule-{case:02d}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=int, choices=range(len(CASES)))
    parser.add_argument("--directory", default=".")
    args = parser.parse_args()
    measure(args.case, args.directory)
