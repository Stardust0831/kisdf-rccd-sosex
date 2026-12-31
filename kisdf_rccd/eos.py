"""Si diamond EXX + dRPA (+ SOSEX) on PBE orbitals, energies per cell."""

import argparse
import json

import numpy as np
from numpy.polynomial import Polynomial
from pyscf.pbc import tools
from scipy.constants import physical_constants

from .scan import correlation
from .systems import crystal

HA_A3_GPA = physical_constants["Hartree energy"][0] * 1e21


def infinite_mesh(nk, energies):
    """Intercept in 1/Nk for one or more per-cell energy columns."""
    nk = np.asarray(nk, dtype=float)
    if len(np.unique(nk)) < 2 or (nk <= 0).any():
        raise ValueError("At least two different positive k-point counts required")
    design = np.column_stack((np.ones_like(nk), 1 / nk))
    return np.linalg.lstsq(design, energies, rcond=None)[0][0]


def fit_eos(lattice, energy):
    """BM3 is a cubic in V^(-2/3). Return a0 [Angstrom], B0 [GPa] and residuals."""
    vol = np.asarray(lattice) ** 3 / 4
    x = vol ** (-2 / 3)
    if len(np.unique(x)) < 4:
        raise ValueError("Need at least four different volumes")
    curve = Polynomial.fit(x, energy, deg=3)
    candidates = [
        z.real
        for z in curve.deriv().roots()
        if np.isreal(z) and min(x) < z.real < max(x) and curve.deriv(2)(z.real) > 0
    ]
    if not candidates:
        raise ValueError("No minimum bracketed by the measured volumes")
    x0 = candidates[0]
    v0 = x0 ** (-1.5)
    bulk = (4 / 9) * x0 * x0 * curve.deriv(2)(x0) / v0
    return (4 * v0) ** (1 / 3), bulk * HA_A3_GPA, curve(x) - energy


def exact_exchange(mf, mesh, xp=np):
    """FFTDF occupied-pair exchange with PySCF's grid Ewald probe."""
    cell = mf.cell
    coords = cell.get_uniform_grids()
    ao = xp.asarray(np.asarray(cell.eval_gto("PBCGTOval", coords, kpts=mf.kpts)))
    no = cell.nelectron // 2
    o = ao @ xp.asarray(mf.mo_coeff)[:, :, :no]
    nk, ng = o.shape[:2]
    # At finite FFT cutoff different reciprocal images may disagree. Group
    # only identical k'-k, as in PySCF's FFTDF exchange builder.
    grid = np.indices(mesh).reshape(3, -1)
    diff = grid[:, None, :] - grid[:, :, None]
    total = 0.0
    step = max(1, (64 << 20) // (ng * no * no * o.itemsize))
    for delta in np.unique(diff.reshape(3, -1).T, axis=0):
        ki, ka = np.where((diff == delta[:, None, None]).all(axis=0))
        vec = mf.kpts[ka[0]] - mf.kpts[ki[0]]
        phase = xp.exp(-1j * xp.asarray(coords @ vec))
        coul = xp.asarray(tools.get_coulG(cell, vec, "ewald", mf.with_df, cell.mesh))
        for i in range(0, len(ki), step):
            rows = slice(i, i + step)
            prod = o[ki[rows], :, :, None].conj() * o[ka[rows], :, None, :]
            rho = prod.transpose(0, 2, 3, 1).reshape(-1, ng) * phase
            freq = xp.fft.fftn(rho.reshape(-1, *cell.mesh), axes=(1, 2, 3))
            total += (abs(freq.reshape(-1, ng)) ** 2).sum(axis=0) @ coul
    return -float(total) * cell.vol / (ng * nk) ** 2


def run(
    a,
    n,
    ratio,
    weighted,
    cut,
    grid,
    xp,
    *,
    weighted_fit=False,
    frozen=0,
    q0=False,
    step=1e-3,
):
    mf = crystal("Si", "dzvp", n, grid, lattice=a)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("PBE failed")
    ex = exact_exchange(mf, (n,) * 3, xp)
    ref = mf.e_tot - mf.scf_summary["exc"] + ex
    print("SCF", a, n, mf.e_tot, ex, ref, flush=True)
    data = correlation(
        mf,
        n,
        ratio,
        weighted,
        xp,
        (cut,),
        weighted_fit=weighted_fit,
        frozen=frozen,
        q0=q0,
        step=step,
    )
    if q0:
        ex += data["exx_shift"]
        ref += data["exx_shift"]
    padded = int(np.count_nonzero(~np.any(np.asarray(mf.mo_coeff), axis=1)))
    data.update(
        a=a,
        n=n,
        pbe=mf.e_tot,
        exx=ex,
        hf=ref,
        mode="eos",
        padded=padded,
        max_energy=float(np.max(mf.mo_energy)),
    )
    print("RESULT", json.dumps(data, allow_nan=False), flush=True)


if __name__ == "__main__":
    import cupy as cp
    import cupyx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=float)
    parser.add_argument("n", type=int)
    parser.add_argument("ratio", type=int)
    parser.add_argument("weighted", type=lambda value: bool(int(value)))
    parser.add_argument("cut", type=float)
    parser.add_argument("grid", type=int)
    parser.add_argument("--weighted-fit", action="store_true")
    parser.add_argument("--frozen", type=int, default=0)
    parser.add_argument("--q0", action="store_true")
    parser.add_argument("--step", type=float, default=1e-3)
    with cupyx.errstate(linalg="raise"):
        run(xp=cp, **vars(parser.parse_args()))
