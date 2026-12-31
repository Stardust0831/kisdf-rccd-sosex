"""Mesh scaling at fixed time grid and cutoff on a gapped two-band model."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np

from kisdf_rccd import convolution, sosex, sosex_local
from kisdf_rccd.isdf import Factors


def model(n):
    """Smooth Bloch eigenvectors with a discrete inverse-Laplacian interaction."""
    mesh = (n,) * 3
    k = 2 * np.pi * np.indices(mesh).reshape(3, -1).T / n
    f = np.cos(k).mean(axis=1)
    theta = 0.65 + 0.22 * f
    phase = np.exp(1j * (np.sin(k) @ np.array([0.20, 0.14, -0.10])))
    o = np.stack((np.cos(theta), np.sin(theta) * phase), axis=1)[:, :, None]
    v = np.stack((-np.sin(theta), np.cos(theta) * phase), axis=1)[:, :, None]
    eo = (-0.6 + 0.14 * f)[:, None]
    ev = (0.55 - 0.09 * f)[:, None]
    lap = 4 * (np.sin(k / 2) ** 2).sum(axis=1)
    pole = np.divide(0.30, lap, out=np.zeros_like(lap), where=lap > 0)
    kernel = (0.50 + 0.12 * f[:, None, None]) * np.eye(2) + pole[:, None, None]
    return Factors(mesh, eo, ev, o, v, kernel)


def timed(function, *args, **kwargs):
    """Median of three calls after one warmup."""
    times = []
    for _ in range(4):
        start = perf_counter()
        value = function(*args, **kwargs)
        times.append(perf_counter() - start)
    return value, median(times[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument(
        "--full", action="store_true", help="also sum all displacements"
    )
    parser.add_argument(
        "--local", action="store_true", help="also run the three-line cutoff"
    )
    args = parser.parse_args()
    taus = [0.0, 1.0]
    for n in args.sizes:
        x = model(n)
        cores, solve_s = timed(convolution.solve_cores, x, taus)
        ex, fft_s = timed(sosex.exchange, x, cores, taus, radius=args.radius)
        print(f"Nk={n**3} solve_s={solve_s:.5f} fft_s={fft_s:.5f} SOSEX_Ha={ex:.12f}")
        if args.full:
            full = sosex.exchange(x, cores, taus)
            print(f"  full_Ha={full:.12f} fft_error_Ha={ex - full:.3e}")
        if args.local:
            local, local_s = timed(
                sosex_local.exchange, x, cores, taus, radius=args.radius
            )
            print(f"  local_s={local_s:.5f} local_Ha={local:.12f}")


if __name__ == "__main__":
    main()
