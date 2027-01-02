"""Explicit Gamma supercells. Use a fresh process per size for peak RSS."""

import argparse
import resource
from pathlib import Path

import cupy as cp
import cupyx
import numpy as np
from pyscf.pbc import df
from pyscf.pbc.tools import k2gamma

from kisdf_rccd import gpu_dmet as dmet
from kisdf_rccd.bench import Peak, now
from kisdf_rccd.isdf import Factors
from kisdf_rccd.systems import crystal

from .dmet import fftdf, save, time_reversal

SHAPES = {8: (2, 2, 1), 16: (2, 2, 2), 32: (4, 2, 2), 64: (4, 4, 2)}
GAMMA = (1, 1, 1)


def supercell(atoms):
    shape = SHAPES[atoms]
    ref = crystal("Si", "szv", 1)
    ref.kpts = ref.cell.make_kpts(shape)
    ref.kernel()
    if not ref.converged:
        raise RuntimeError("Si SCF did not converge")
    time_reversal(ref, shape)
    ref.cell.mesh = np.array([13] * 3)
    mf = k2gamma.k2gamma(ref, kmesh=shape).to_kscf()
    return mf


def run(atoms, output, *, gdf=False):
    mf = supercell(atoms)
    s, dm = mf.get_ovlp(), mf.make_rdm1()
    fragments = [np.arange(4)]
    list(dmet.baths(dm, s, GAMMA, fragments, cp))
    start = now()
    (b,) = dmet.baths(dm, s, GAMMA, fragments, cp)
    bath = now() - start
    cpu = dmet.Bath(b.coeff.get(), b.density.get(), b.nfrag, b.nelec)
    start = now()
    (ref,) = fftdf(mf.cell, GAMMA, [cpu])
    cpu_time = now() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print("FFTDF", atoms, cpu_time, rss)
    p = 4 * mf.cell.nao
    # Warm the small embedding contractions independently of the large fit.
    probe = Factors.build(mf, GAMMA, 8, cp, all_pairs=True)
    dmet.contract(probe, dmet.embedded_values(probe, mf.mo_coeff, s, b))
    del probe
    cp.get_default_memory_pool().free_all_blocks()
    start = now()
    with Peak() as peak:
        x = Factors.build(mf, GAMMA, p, cp, all_pairs=True)
        fit = now() - start
    start = now()
    with Peak() as local:
        values = dmet.embedded_values(x, mf.mo_coeff, s, b)
        eri = dmet.contract(x, values)
    transform = now() - start
    row = {
        "atoms": atoms,
        "nao": mf.cell.nao,
        "nemb": len(b.density),
        "grid_points": np.prod(mf.cell.mesh),
        "p": len(x.kernel[0]),
        "fft_s": cpu_time,
        "fft_peak_rss_mib": rss,
        "bath_s": bath,
        "fit_s": fit,
        "transform_s": transform,
        "fit_peak_mib": peak.peak / 2**20,
        "transform_peak_mib": local.peak / 2**20,
        "eri_max_ha": abs(ref - eri.get()).max(),
    }
    print(row)
    path = output / f"super-{atoms}.csv"
    save(path, [row])
    if gdf:
        start = now()
        gd = df.GDF(mf.cell)
        gd.auxbasis = "weigend"
        gd.max_memory = 4000
        gd.build()
        setup = now() - start
        start = now()
        g = gd.ao2mo(cpu.coeff[0].real, compact=False)
        elapsed = now() - start
        naux = gd.get_naoaux()
        row.update(
            gdf_build_s=setup,
            gdf_transform_s=elapsed,
            gdf_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            naux=naux,
            gdf_packed_mib=naux * mf.cell.nao * (mf.cell.nao + 1) * 4 / 2**20,
            gdf_fft_max_ha=abs(g.reshape(ref.shape) - ref).max(),
        )
        print(row)
        save(path, [row])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atoms", type=int, choices=SHAPES)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--gdf", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    with cupyx.errstate(linalg="raise"):
        run(args.atoms, args.output, gdf=args.gdf)
