"""Conditioning and actual guarded exchange on matched frozen-core fits."""

import argparse
from pathlib import Path

import cupyx

from kisdf_rccd import convolution, sosex
from kisdf_rccd.systems import orbitals

from .conditioning import build
from .cuda_galerkin import save
from .laplace import solve


def diagnose(mf, n, p, frozen, weighted):
    x, spectra = build(mf, (n,) * 3, p, weighted, 1e-12, frozen=frozen)
    taus = convolution.shared_taus(x, 2)
    z, drpa, _ = solve(x, taus)
    ex = sosex.prepare(x, z, taus, bounds="gram")
    shells = ex.shells().get()
    guard = sosex.prepare(x, z, taus, fft_precision="fp32")
    return {
        "n": n,
        "p": x.o.shape[1],
        "weighted_fit": weighted,
        "frozen": frozen,
        "active": x.o.shape[-1],
        "min_rank": min(s["fit_rank"] for s in spectra),
        "cond_kept": max(s["fit_cond_kept"] for s in spectra),
        "bound0_ha": float(ex.bounds()[0]),
        "shell0_ha": shells[0],
        "rest_ha": shells[1:].sum(),
        "sosex_ha": shells.sum(),
        "drpa_ha": drpa,
        "precision": guard.fft_precision,
        "guarded_delta_ha": float(guard.shells().sum()) - shells.sum(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material")
    parser.add_argument("n", type=int)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    args = parser.parse_args()
    name = args.material
    args.directory.mkdir(exist_ok=True, parents=True)
    mf = orbitals(name, "dzvp", args.n, args.directory)
    for weighted in (False, True):
        for frozen in (0, 4, 5) if name == "MgO" else (0, 1):
            path = args.directory / f"core-{name}-{args.n}-{int(weighted)}-{frozen}.csv"
            if path.exists():
                continue
            row = dict(material=name, **diagnose(mf, args.n, 104, frozen, weighted))
            print(row, flush=True)
            tmp = path.with_suffix(".part")
            save(tmp, [row])
            tmp.replace(path)


if __name__ == "__main__":
    with cupyx.errstate(linalg="raise"):
        main()
