"""Local p-shell cRPA dispersion, dense FFTDF checks and embedding energies."""

import argparse
from pathlib import Path

import cupy as cp
import cupyx
import numpy as np
from pyscf import ao2mo, cc, fci, gto, scf
from pyscf.cc.eom_rccsd import EOMEESpinFlip
from pyscf.data.nist import HARTREE2EV as EV
from pyscf.pbc.lib.kpts_helper import get_kconserv

from kisdf_rccd.crpa import Block, LocalSpace, band_window, hubbard, interactions
from kisdf_rccd.isdf import Factors, project
from kisdf_rccd.systems import orbitals

from .cuda_galerkin import save
from .open_molecules import SPECIES, converge

OMEGA = (0, 0.1, 0.5, 1, 2, 10)
MATERIALS = ("Si", "BN", "SiC", "MgO")


def p_shell(mf):
    """First contracted p shell on the second atom."""
    labels = mf.mol.ao_labels(fmt=False)
    ids = [
        i for i, (atom, _, nl, _) in enumerate(labels) if atom == 1 and nl.endswith("p")
    ][:3]
    if len(ids) != 3:
        raise ValueError(f"Missing p shell in {labels}")
    return LocalSpace.from_mf(mf, np.eye(mf.mol.nao)[:, ids])


def fftdf(mf, mesh, space):
    """Direct static Dyson solve over all transitions, without ISDF or a V root."""
    cell = mf.cell
    coords = cell.get_uniform_grids()
    ao = cp.asarray(np.asarray(cell.eval_gto("PBCGTOval", coords, kpts=mf.kpts)))
    local = ao @ cp.asarray(space.coeff)
    coeff, energies = space.weights.rotate(
        0, np.asarray(mf.mo_coeff), np.asarray(mf.mo_energy)
    )
    mo = ao @ cp.asarray(coeff)
    eps = cp.asarray(energies)
    proj = cp.asarray(space.weights[0])
    no = cell.nelectron // 2
    nk, ng, m = local.shape
    plus = get_kconserv(cell, mf.kpts)[:, 0]
    bare, screened = 0, 0

    def transitions(ka):
        gap = eps[ka, None, no:] - eps[:, :no, None]
        rest = 1 - proj[:, :no, None] * proj[ka, None, no:]
        # Each direction carries the restricted spin degeneracy.
        s = cp.sqrt(2 * rest.ravel() / (nk * gap.ravel()))
        rho = mo[:, :, :no, None].conj() * mo[ka, :, None, no:]
        return rho.transpose(1, 0, 2, 3).reshape(ng, -1) * s

    for ka, q in zip(plus, cell.make_kpts(mesh, wrap_around=True), strict=True):
        forward = transitions(ka)
        minus = np.argsort(ka)
        backward = forward if np.array_equal(minus, ka) else transitions(minus)
        t = (local[:, :, :, None].conj() * local[ka, :, None, :]).mean(axis=0)
        z = cp.column_stack((forward, backward.conj(), t.reshape(ng, -1)))
        v = project(cell, coords, z, q, cp)
        size = 2 * forward.shape[1]
        a, b = v[:size, :size], v[:size, size:]
        u = v[size:, size:]
        bare += u
        screened += u - b.conj().T @ cp.linalg.solve(cp.eye(size) + a, b)
    return tuple((v / nk).reshape((m,) * 4).swapaxes(0, 1) for v in (bare, screened))


def dispersion(name, n, mf, p, space):
    x = Factors.build(mf, (n,) * 3, p, cp, targets=space.coeff, weighted_fit=True)
    bare, wr = interactions(x, space.weights, OMEGA)
    u0, j0 = hubbard(bare * EV)
    u, j = hubbard(wr * EV)
    zero = band_window(x, [])
    _, full = interactions(x, zero)
    ufull = float(hubbard(full[0] * EV)[0])
    for i, omega in enumerate(OMEGA):
        yield {
            "system": name,
            "n": n,
            "points": x.kernel.shape[-1],
            "omega_ha": omega,
            "bare_u_ev": float(u0),
            "bare_j_ev": float(j0),
            "full_u_static_ev": ufull,
            "u_ev": float(u[i]),
            "j_ev": float(j[i]),
            "reduction_pct": float(100 * (1 - u[i] / u0)),
        }


def spectra(directory):
    for name in MATERIALS:
        for n in (2, 3, 4):
            mf = orbitals(name, "dzvp", n, directory)
            print("dispersion", name, n, flush=True)
            yield from dispersion(name, n, mf, 256, p_shell(mf))
    atom, charge, spin = SPECIES["O2"]
    mf = converge(
        scf.UHF(gto.M(atom=atom, basis="def2-svp", charge=charge, spin=spin, verbose=2))
    )
    print("O2", mf.spin_square(), flush=True)
    yield from dispersion("O2", 1, mf, 384, p_shell(mf))


def convergence(directory, tensors):
    mesh = (2,) * 3
    for name in MATERIALS:
        mf = orbitals(name, "dzvp", 2, directory)
        space = p_shell(mf)
        v, w = fftdf(mf, mesh, space)
        u0, j0 = hubbard(w * EV)
        print("FFTDF", name, float(u0), float(j0), flush=True)
        for p in (64, 128, 192, 256, 384):
            for weighted in (False, True):
                x = Factors.build(
                    mf, mesh, p, cp, targets=space.coeff, weighted_fit=weighted
                )
                bare, wr = interactions(x, space.weights)
                u, j = hubbard(wr[0] * EV)
                error = abs(wr[0] - w) * (1000 * EV)
                if p == 256 and weighted:
                    values = cp.stack([v, bare, w, wr[0]]).get() * EV
                    for index in np.ndindex(w.shape):
                        a, b, c, d = values[(slice(None), *index)]
                        tensors.append(
                            {
                                "system": name,
                                "n": 2,
                                "points": p,
                                "weighted_fit": weighted,
                                **dict(zip("pqrs", index, strict=True)),
                                "fftdf_v_ev": a.real,
                                "fftdf_v_imag_ev": a.imag,
                                "v_ev": b.real,
                                "v_imag_ev": b.imag,
                                "fftdf_w_ev": c.real,
                                "fftdf_w_imag_ev": c.imag,
                                "w_ev": d.real,
                                "w_imag_ev": d.imag,
                            }
                        )
                yield {
                    "system": name,
                    "n": 2,
                    "points": x.kernel.shape[-1],
                    "weighted_fit": weighted,
                    "fftdf_u_ev": float(u0),
                    "fftdf_j_ev": float(j0),
                    "u_ev": float(u),
                    "j_ev": float(j),
                    "du_mev": float((u - u0) * 1000),
                    "dj_mev": float((j - j0) * 1000),
                    "max_w_mev": float(error.max()),
                    "rms_w_mev": float(cp.sqrt((error**2).mean())),
                    "max_bare_mev": float(abs(bare - v).max() * 1000 * EV),
                }


def limits(directory):
    mesh = (2,) * 3
    mf = orbitals("Si", "dzvp", 2, directory)
    x = Factors.build(mf, mesh, 128, cp, weighted_fit=True)
    empty, all_bands = (band_window(x, sl) for sl in ([], slice(None)))
    for q in range(len(x.kernel)):
        b, a = Block(x, q, empty), Block(x, q, all_bands)
        err, bare, residual, full, relative = 0.0, 0.0, 0.0, 0.0, 0.0
        d, rho = x.density(q)
        v = x.kernel[q]
        for w in OMEGA:
            # Unsymmetrized Dyson reference (I + V chi) W = V.
            chi = rho.conj().T @ (
                (4 / len(x.kernel) * d / (d * d + w * w))[:, None] * rho
            )
            exact = cp.linalg.solve(cp.eye(len(v)) + v @ chi, v)
            wr = b.screened(w)
            full = max(full, float(abs(wr - b.screened(w, part="full")).max()))
            err = max(err, float(abs(wr - exact).max()))
            relative = max(
                relative, float(cp.linalg.norm(wr - exact) / cp.linalg.norm(exact))
            )
            bare = max(bare, float(abs(a.screened(w) - v).max()))
            residual = max(residual, float(abs(a.pi(w)).max()))
        e = float(b.energy())
        ref = float(x.compressed(q, separate=False)[0])
        yield {
            "system": "Si",
            "n": 2,
            "points": len(v),
            "q": q,
            "empty_drpa_ha": e,
            "woodbury_ha": ref,
            "energy_error_ha": abs(e - ref),
            "empty_w_max_ha": full,
            "dyson_max_ha": err,
            "dyson_relative_frobenius": relative,
            "full_w_max_ha": bare,
            "full_pi_max": residual,
        }


def embedding(directory):
    """Compare static active FCI to all-electron CC and FCI references."""
    for name, distances in (("H", (0.74, 1.5, 2.0)), ("Li", (1.6, 2.4))):
        for r in distances:
            print(name, r, flush=True)
            mol = gto.M(atom=f"{name} 0 0 0; H 0 0 {r}", basis="6-31g", verbose=2)
            mf = converge(scf.RHF(mol))
            coupled = cc.CCSD(mf).run(
                conv_tol=1e-11, conv_tol_normt=1e-9, max_cycle=200
            )
            if not coupled.converged:
                raise RuntimeError("CCSD failed")
            ecc = coupled.e_tot + coupled.ccsd_t()
            # Use the spin-flip sector to avoid redundant diagonal entries
            # in the antisymmetric triplet doubles for a two-electron system.
            eom = EOMEESpinFlip(coupled)
            eom.conv_tol = 1e-10
            gaps, _ = eom.kernel(nroots=3)
            if not np.all(eom.converged):
                raise RuntimeError("EOM failed")
            gap = min(gaps) * EV
            nocc = mol.nelectron // 2
            ref = fci.FCI(mf)
            singlet = ref.kernel()[0]
            triplet = ref.kernel(nelec=(nocc + 1, nocc - 1))[0]
            if nocc == 1 and abs(gap - (triplet - singlet) * EV) > 1e-6:
                raise RuntimeError("Two-electron EOM gap disagrees with FCI")
            for norb in (2, 3 if name == "H" else 4):
                window = slice(nocc - 1, nocc - 1 + norb)
                space = LocalSpace.from_mf(mf, mf.mo_coeff[:, window])
                x = Factors.build(
                    mf, (1, 1, 1), 128, cp, weighted_fit=True, targets=space.coeff
                )
                v, w = interactions(x, band_window(x, window))
                exact = ao2mo.kernel(mol, space.coeff[0], compact=False).reshape(
                    (norb,) * 4
                )
                bare_fit_error = float(abs(v.get() - exact).max())
                for method, eri in (("bare", v), ("crpa", w[0])):
                    h = space.hamiltonian(eri)
                    gs = h.fci((1, 1))[0]
                    st = (h.fci((2, 0))[0] - gs) * EV
                    yield {
                        "system": "H2" if name == "H" else "LiH",
                        "bond_angstrom": r,
                        "orbitals": norb,
                        "method": method,
                        "points": len(x.kernel[0]),
                        "max_bare_fit_error_ha": bare_fit_error,
                        "rhf_ha": mf.e_tot,
                        "active_fci_ha": gs,
                        "ccsd_t_ha": ecc,
                        "full_fci_ha": singlet,
                        "ground_error_mev": (gs - ecc) * 1000 * EV,
                        "active_gap_ev": st,
                        "eom_gap_ev": gap,
                        "full_fci_gap_ev": (triplet - singlet) * EV,
                        "gap_error_mev": (st - gap) * 1000,
                    }


if __name__ == "__main__":
    runs = {f.__name__: f for f in (spectra, convergence, limits, embedding)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=runs)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    tables = {}
    with cupyx.errstate(linalg="raise"):
        if args.run == "convergence":
            tables["tensors"] = []
            tables["convergence"] = list(convergence(args.directory, tables["tensors"]))
        else:
            tables[args.run] = list(runs[args.run](args.directory))
    for name, rows in tables.items():
        path = args.output / f"crpa_{name}.csv"
        save(path.with_suffix(".part"), rows)
        path.with_suffix(".part").replace(path)
        print(path.name, len(rows))
