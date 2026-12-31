"""V100 benchmark. Run all q, including time-reversed partners, on both paths."""

import json
import os
import sys
from time import perf_counter

import cupy as cp
import cupyx
import numpy as np

from .compressed import projected, woodbury
from .direct import closed, energies
from .isdf import Factors
from .systems import orbitals


class Peak(cp.cuda.memory_hook.MemoryHook):
    """High water mark of live CuPy pool allocations, including shared factors."""

    def __init__(self):
        self.peak = cp.get_default_memory_pool().used_bytes()

    def malloc_postprocess(self, **kwargs):
        self.peak = max(self.peak, cp.get_default_memory_pool().used_bytes())


def now():
    cp.cuda.get_current_stream().synchronize()
    return perf_counter()


def solve(x, q, method, nw):
    if method == "dense":
        d, u = x.transitions(q)
        b = u @ u.conj().T
        t = closed(d, b, cp)
        e = cp.vdot(b, t).real / 2
        t0 = now()
        k = x.dense_exchange(q)
        ex = -cp.vdot(k, t).real / 2
        return [float(e), float(ex)], now() - t0
    e, et, f = x.compressed(q, nw)
    t0 = now()
    ex = x.sosex(q, f)
    return [float(e), float(ex), float(et), f.shape[1]], now() - t0


def validate(x, nw):
    errors = []
    for q in range(len(x.o)):
        d, u = x.transitions(q)
        b = u @ u.conj().T
        k = x.dense_exchange(q)
        t = closed(d, b, cp)
        e, ex = energies(t, b, k, cp)
        log, f = woodbury(d, u, nw, cp)
        a = projected(d, u, cp)
        row = [abs(log - e)]
        for fact in (f, a):
            approx = -fact @ fact.conj().T
            de, dx = energies(approx, b, k, cp)
            row.extend([cp.linalg.norm(approx - t), de - e, dx - ex])
        row.append(abs(x.sosex(q, f) - energies(-f @ f.conj().T, b, k, cp)[1]))
        errors.append([float(z) for z in row])
    return {
        "avg": np.mean(errors, axis=0).tolist(),
        "worst": np.abs(errors).max(axis=0).tolist(),
    }


def benchmark(mf, n, ratio, nw, methods, *, frozen=0):
    start = now()
    with Peak() as build:
        x = Factors.build(mf, (n,) * 3, ratio * mf.cell.nao, cp, frozen=frozen)
    nk, p, no = x.o.shape
    result = {
        "nk": nk,
        "p": p,
        "nov": nk * no * x.ev.shape[1],
        "nw": nw,
        "grid": int(mf.cell.mesh[0]),
        "build_s": now() - start,
        "build_mb": build.peak / 2**20,
    }
    print("build", result)
    for method in methods:
        solve(x, 0, method, nw)  # warm up kernels and plans
        cp.get_default_memory_pool().free_all_blocks()
        start = now()
        with Peak() as mem:
            values, times = zip(*(solve(x, q, method, nw) for q in range(nk)))
        result[method] = {
            "seconds": now() - start,
            "exchange_s": sum(times),
            "mb": mem.peak / 2**20,
            "means": np.mean(values, axis=0).tolist(),
        }
        print(method, result[method])
    if n == 2:
        result.update(validate(x, nw))
    print("RESULT", json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    _, name, basis, n, path, ratios, nw, *methods = sys.argv
    print("case", name, basis, n)
    mf = orbitals(name, basis, int(n), path)
    if "GRID" in os.environ:
        mf.cell.mesh = [int(os.environ["GRID"])] * 3
    with cupyx.errstate(linalg="raise"):
        for ratio in ratios.split(","):
            benchmark(
                mf, int(n), int(ratio), int(nw), methods or ["compressed", "dense"]
            )
