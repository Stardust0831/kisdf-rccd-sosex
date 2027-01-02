"""Same-node FFTDF and full-pair k-ISDF periodic embedding benchmarks."""

import argparse
import csv
import resource
from pathlib import Path
from time import perf_counter

import cupy as cp
import cupyx
import numpy as np
from pyscf.pbc import df, scf, tools

from kisdf_rccd import gpu_dmet as dmet
from kisdf_rccd.bench import Peak, now
from kisdf_rccd.isdf import Factors, differences
from kisdf_rccd.systems import orbitals

MEV = 27211.386245988


def save(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def fftdf(cell, mesh, baths):
    """Standard PySCF FFTDF on the equivalent Born-von Karman cell."""
    sup = tools.super_cell(cell, mesh) if np.prod(mesh) > 1 else cell
    ref = df.FFTDF(sup)
    integrals = []
    for b in baths:
        n = len(b.density)
        c = np.fft.ifftn(b.coeff.reshape(*mesh, -1, n), axes=(0, 1, 2), norm="ortho")
        if abs(c.imag).max() > 1e-7:
            raise ValueError("Expected real supercell coefficients")
        integrals.append(
            ref.ao2mo(c.real.reshape(-1, n), compact=False).reshape((n,) * 4)
        )
    return integrals


def hamiltonians(baths, eris, h, v, xp):
    return [
        dmet.impurity(h, b.project(v, xp), g, b, xp)
        for b, g in zip(baths, eris, strict=True)
    ]


def solve(parts):
    stats = {}
    for method in ("MP2", "CCSD"):
        start = now()
        result = dmet.solve_fragments(parts, method)
        stats[method.lower() + "_s"] = now() - start
        stats[method.lower() + "_ha"] = result.energy
        stats[method.lower() + "_nelec"] = result.electrons
    return stats


def prepare(mf, directory, name):
    """Exact total Hartree and exchange for a fixed determinant, no Ewald shift."""
    path = directory / (name + ".npz")
    if not path.exists():
        hf = scf.KRHF(mf.cell, mf.kpts, exxdiv=None)
        v = hf.get_veff(dm_kpts=mf.make_rdm1())
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, v=v)
        tmp.replace(path)
    with np.load(path) as data:
        return data["v"]


def time_reversal(mf, mesh):
    """Restore time reversal after finite-precision periodic SCF."""
    neg = differences(mesh)[0]

    def paired(a):
        return (a + a[neg].conj()) / 2

    dual = mf.get_ovlp() @ mf.mo_coeff
    f = (dual * np.asarray(mf.mo_energy)[:, None, :]) @ dmet._adj(dual)
    mf.mo_energy, mf.mo_coeff = mf.eig(paired(f), mf.get_ovlp())
    return paired


def run(material, n, directory, output, grid=13):
    mesh = (n,) * 3
    mf = orbitals(material, "szv", n, directory)
    cell = mf.cell
    paired = time_reversal(mf, mesh)
    h = paired(mf.get_hcore())
    cell.mesh = [grid] * 3
    dm, s = mf.make_rdm1(), mf.get_ovlp()
    v = paired(prepare(mf, directory, f"hf-tr-{material}-{n}-{grid}"))
    fragments = [np.arange(lo, hi) for lo, hi in cell.aoslice_by_atom()[:, 2:]]
    list(dmet.baths(dm, s, mesh, fragments))
    list(dmet.baths(dm, s, mesh, fragments, cp))
    start = perf_counter()
    cpu = list(dmet.baths(dm, s, mesh, fragments))
    cpu_bath = perf_counter() - start
    # Use identical orbitals, including the arbitrary rotation of degenerate baths.
    start = now()
    gpu = list(dmet.baths(dm, s, mesh, fragments, cp))
    gpu_bath = now() - start
    aligned = [dmet.Bath(b.coeff.get(), b.density.get(), b.nfrag, b.nelec) for b in gpu]
    assert [b.nelec for b in cpu] == [b.nelec for b in aligned]
    start = now()
    ref = fftdf(cell, mesh, aligned)
    cpu_transform = now() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    exact = hamiltonians(aligned, ref, h, v, np)
    solve(exact)
    baseline = solve(exact)
    shared = dict(
        material=material,
        n=n,
        grid=grid,
        nao=cell.nao,
        nemb_max=max(len(b.density) for b in cpu),
        cpu_bath_s=cpu_bath,
        cpu_fftdf_s=cpu_transform,
        cpu_peak_rss_mib=rss,
        gpu_bath_s=gpu_bath,
        **{"ref_" + key: val for key, val in baseline.items()},
    )
    print("reference", shared)
    rows = []
    path = output / f"dmet-{material}-{n}.csv"
    points = [4, 8, 16, 24] if n <= 3 else [16]
    warm = Factors.build(mf, mesh, 4 * cell.nao, cp, all_pairs=True)
    for b in gpu:
        dmet.embed(warm, mf.mo_coeff, s, h, b)
    del warm
    for ratio in points:
        for weighted in (False, True) if n <= 3 else (False,):
            start = now()
            with Peak() as mem:
                x = Factors.build(
                    mf,
                    mesh,
                    ratio * cell.nao,
                    cp,
                    all_pairs=True,
                    weighted_fit=weighted,
                )
                fit = now() - start
                start = now()
                values = [dmet.embedded_values(x, mf.mo_coeff, s, b) for b in gpu]
                eris = [dmet._real(dmet.contract(x, a), cp) for a in values]
                transform = now() - start
                start = now()
                parts = hamiltonians(gpu, eris, h, v, cp)
                env = now() - start
            start = now()
            with Peak() as full_mem:
                fitted = [
                    dmet.impurity(h, dmet.fitted_veff(x, a), g, b, cp)
                    for a, g, b in zip(values, eris, gpu, strict=True)
                ]
                full_env = now() - start
            errors = [abs(a - b.get()).max() for a, b in zip(ref, eris, strict=True)]
            stats = solve(parts)
            full_stats = solve(fitted)
            row = dict(
                **shared,
                p_req=ratio * cell.nao,
                p=x.kernel.shape[1],
                weighted_fit=weighted,
                fit_s=fit,
                gpu_transform_s=transform,
                environment_s=env,
                fitted_environment_s=full_env,
                gpu_peak_mib=mem.peak / 2**20,
                full_peak_mib=max(full_mem.peak, mem.peak) / 2**20,
                eri_max_ha=max(errors),
                **stats,
                **{"full_" + k: v for k, v in full_stats.items()},
            )
            for method in ("mp2", "ccsd"):
                key = method + "_ha"
                row[method + "_mev_atom"] = (
                    MEV * (stats[key] - baseline[key]) / cell.natm
                )
                row["full_" + method + "_mev_atom"] = (
                    MEV * (full_stats[key] - baseline[key]) / cell.natm
                )
            print(material, n, row["p"], weighted, max(errors), row["ccsd_mev_atom"])
            rows.append(row)
            save(path, rows)
            if n == 2 and ratio == 24 and weighted:
                matched = []
                for method in ("MP2", "CCSD"):
                    for source, inputs in (
                        ("FFTDF", exact),
                        ("ISDF", parts),
                        ("ISDF_HF", fitted),
                    ):
                        result = dmet.solve_fragments(
                            inputs, method, target=cell.nelectron
                        )
                        matched.append(
                            {
                                "material": material,
                                "n": n,
                                "method": method,
                                "source": source,
                                "p": row["p"] if source != "FFTDF" else 0,
                                "target": cell.nelectron,
                                "mu_ha": result.mu,
                                "nelec": result.electrons,
                                "electronic_ha": result.energy,
                            }
                        )
                save(output / f"matched-{material}.csv", matched)
            del x, values, parts, eris, fitted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("Si", "BN", "LiH"))
    parser.add_argument("n", type=int)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True)
    args.output.mkdir(exist_ok=True)
    with cupyx.errstate(linalg="raise"):
        run(args.material, args.n, args.directory, args.output)
