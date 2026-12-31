"""Dense periodic GDF reference, independent of the ISDF factors."""

import argparse
import json
from time import perf_counter

import numpy as np
from pyscf.pbc import df
from pyscf.pbc.gw import krpa
from pyscf.pbc.lib.kpts_helper import get_kconserv
from pyscf.pbc.mp import kmp2

from .direct import casida, closed, energies, iterate, residual
from .isdf import active_occupied
from .systems import orbitals


def blocks(mf, *, frozen=0):
    """Pair (i,k -> a,k+q) with the time reverse of (j,l -> b,l+q)."""
    nk = len(mf.kpts)
    occ = active_occupied(mf, frozen)
    no = occ.stop - occ.start
    eps = np.asarray(mf.mo_energy)
    nv = eps.shape[1] - occ.stop
    plus = get_kconserv(mf.cell, mf.kpts)[:, 0]
    neg = np.argsort(plus, axis=1)[:, 0]
    mp = kmp2.KMP2(mf, frozen=occ.start)
    direct = kmp2._init_mp_df_eris(mp)
    # A second transform for (i,bar b), at k and -(l+q), preserves arbitrary
    # complex rotations in a degenerate virtual space at time-reversed points.
    mp.mo_coeff = np.array(mf.mo_coeff, copy=True)
    mp.mo_coeff[:, :, occ.stop :] = mp.mo_coeff[neg, :, occ.stop :].conj()
    cross = kmp2._init_mp_df_eris(mp)
    for a in plus:
        gap = (eps[a, None, occ.stop :] - eps[:, occ, None]).ravel()
        lov = np.hstack([direct[i, j].reshape(-1, no * nv) for i, j in enumerate(a)])
        b = (2 / nk) * (lov.conj().T @ lov)
        k = np.empty((nk, no, nv, nk, no, nv), dtype=b.dtype)
        for i, ai in enumerate(a):
            for j, bj in enumerate(a):
                k[i, :, :, j] = np.einsum(
                    "Lib,Lja->iajb",
                    cross[i, neg[bj]].conj(),
                    cross[j, neg[ai]],
                    optimize=True,
                )
        yield gap, b, k.reshape(b.shape) / nk


def benchmark(mf, auxbasis=None, *, frozen=0):
    start = perf_counter()
    mf.with_df = df.GDF(mf.cell, mf.kpts)
    mf.with_df.auxbasis = auxbasis
    mf.with_df.build()
    rows = []
    for d, b, k in blocks(mf, frozen=frozen):
        t = closed(d, b)
        e, x = energies(t, b, k)
        second = energies(-b / (d[:, None] + d), b, k)
        metrics = [
            residual(d, b, t),
            abs(e - casida(d, b)),
            abs(e - casida(d, b, raw=True)),
        ]
        if len(d) <= 160:
            metrics.append(abs(e - energies(iterate(d, b), b, k)[0]))
        rows.append([e, x, *second, *metrics])
        print("q", len(rows) - 1, *rows[-1])
    ref = np.mean(rows, axis=0)[:4]
    print("GDF s", perf_counter() - start)
    mp2 = kmp2.KMP2(mf, frozen=frozen)
    mp2.kernel(with_t2=False)
    rpa = krpa.KRPA(mf, frozen=frozen)
    rpa.fc = False
    u, w = np.polynomial.legendre.leggauss(64)
    r = krpa.get_rpa_ecorr(rpa, (1 + u) / (1 - u), 2 * w / (1 - u) ** 2)
    result = {
        "gdf": ref.tolist(),
        "maxima": np.max(rows, axis=0)[4:].tolist(),
        "krpa": r,
        "kmp2": [2 * mp2.e_corr_os, mp2.e_corr_ss - mp2.e_corr_os],
    }
    print("RESULT", json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("basis")
    parser.add_argument("n", type=int)
    parser.add_argument("path")
    parser.add_argument("aux", nargs="?")
    parser.add_argument("--frozen", type=int, default=0)
    args = parser.parse_args()
    print("case", args.name, args.basis, args.n, args.aux)
    benchmark(
        orbitals(args.name, args.basis, args.n, args.path), args.aux, frozen=args.frozen
    )
