"""Fixed-geometry all-electron def2-SVP benchmark, all energies in Hartree."""

import csv
from pathlib import Path

import cupy as cp
from pyscf import cc, dft, gto, mp, scf
from pyscf.data.nist import HARTREE2EV

from kisdf_rccd.direct import (
    casida,
    closed,
    energies,
    molecular,
    residual,
    spin_components,
)

WATER = "O 0 0 0; H .75695 0 .58588; H -.75695 0 .58588"
# Geometry in angstrom, charge and N_alpha - N_beta
SPECIES = {
    "H": ("H 0 0 0", 0, 1),
    "H2+": ("H 0 0 0; H 0 0 1.0584", 1, 1),
    "O": ("O 0 0 0", 0, 2),
    "OH": ("O 0 0 0; H 0 0 .9697", 0, 1),
    "NH2": ("N 0 0 0; H .799 0 .647; H -.799 0 .647", 0, 1),
    "CH3": ("C 0 0 0; H 1.079 0 0; H -.5395 .93444 0; H -.5395 -.93444 0", 0, 1),
    "CN": ("C 0 0 0; N 0 0 1.1718", 0, 1),
    "O2": ("O 0 0 0; O 0 0 1.2075", 0, 2),
    "NO": ("N 0 0 0; O 0 0 1.1508", 0, 1),
    "H2O": (WATER, 0, 0),
    "H2O+": (WATER, 1, 1),
}
REACTIONS = {
    "vertical_IE_H2O": {"H2O+": 1, "H2O": -1},
    "De_O2": {"O": 2, "O2": -1},
    "De_OH": {"O": 1, "H": 1, "OH": -1},
}


def converge(mf):
    mf.conv_tol = 1e-12
    mf.max_cycle = 120
    mf.kernel()
    if not mf.converged:
        mf = mf.newton().run()
    if not mf.converged:
        raise RuntimeError("SCF did not converge")
    return mf


def ring(mf, prefix):
    d, b, k = molecular(mf)
    t = closed(cp.asarray(d), cp.asarray(b), cp, refine=True).get()
    rpa, x = energies(t, b, k)
    return {
        f"{prefix}_dRPA": rpa,
        f"{prefix}_SOSEX": x,
        f"{prefix}_residual": residual(d, b, t),
        f"{prefix}_casida_error": abs(rpa - casida(d, b)),
    }


def evaluate(name):
    atom, charge, spin = SPECIES[name]
    mol = gto.M(atom=atom, charge=charge, spin=spin, basis="def2-svp", verbose=2)
    hf = converge(scf.UHF(mol))
    ks = converge(dft.UKS(mol, xc="pbe"))
    exx = hf.energy_tot(dm=ks.make_rdm1())
    row = {
        "system": name,
        "spin": spin,
        "S2_UHF": hf.spin_square()[0],
        "S2_PBE": ks.spin_square()[0],
        "UHF": hf.e_tot,
        "PBE": ks.e_tot,
        "EXX_PBE": exx,
    }
    row.update(ring(hf, "UHF"))
    row.update(ring(ks, "PBE"))
    d, b, k = molecular(hf)
    na = mol.nelec[0]
    ss, os = spin_components(-b / (d[:, None] + d), b, k, na * (mol.nao - na))
    if mol.nelectron == 1:
        # No electron pairs. PySCF's post-HF drivers assume occupied beta orbitals.
        ss_ref = os_ref = triples = 0.0
        ccsd = hf.e_tot
    else:
        pt = mp.UMP2(hf)
        pt.kernel(with_t2=False)
        ss_ref, os_ref = pt.e_corr_ss, pt.e_corr_os
        coupled = cc.UCCSD(hf).run(conv_tol=1e-9, max_cycle=120)
        if not coupled.converged:
            raise RuntimeError(f"Unconverged UCCSD for {name}")
        ccsd = coupled.e_tot
        triples = coupled.ccsd_t()
    row.update(
        SS=ss_ref,
        OS=os_ref,
        SS_error=abs(ss - ss_ref),
        OS_error=abs(os - os_ref),
        UMP2=hf.e_tot + ss_ref + os_ref,
        UCCSD=ccsd,
        UCCSD_T=ccsd + triples,
    )
    for prefix, energy in (("UHF", hf.e_tot), ("PBE", exx)):
        row[f"RPA_on_{prefix}"] = energy + row[f"{prefix}_dRPA"]
        row[f"SOSEX_on_{prefix}"] = row[f"RPA_on_{prefix}"] + row[f"{prefix}_SOSEX"]
    return row


def save(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    path = Path("open_molecules.csv")
    rows = {}
    if path.exists():
        with path.open() as source:
            rows = {r["system"]: r for r in csv.DictReader(source)}
    for name in SPECIES:
        if name not in rows:
            rows[name] = evaluate(name)
            save(path, list(rows.values()))
            print(name, rows[name]["UCCSD_T"], flush=True)
    reactions = []
    for label, stoich in REACTIONS.items():
        for key in (
            "UCCSD_T",
            "PBE",
            "UHF",
            "UMP2",
            "UCCSD",
            "RPA_on_UHF",
            "SOSEX_on_UHF",
            "RPA_on_PBE",
            "SOSEX_on_PBE",
        ):
            value = sum(n * float(rows[s][key]) for s, n in stoich.items()) * HARTREE2EV
            if key == "UCCSD_T":
                reference = value
            reactions.append(
                {
                    "reaction": label,
                    "method": key,
                    "energy_eV": value,
                    "error_eV": value - reference,
                }
            )
    save(Path("open_reactions.csv"), reactions)


if __name__ == "__main__":
    main()
