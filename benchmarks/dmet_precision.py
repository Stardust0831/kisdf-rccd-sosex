"""V100 GEMM precision sweep on a real 4-Si-fragment Gamma embedding."""

import argparse
from pathlib import Path

import cupy as cp
import cupyx
import numpy as np
from cupy.cuda import device, runtime
from cupy_backends.cuda.libs import cublas

from kisdf_rccd import gpu_dmet as dmet
from kisdf_rccd.bench import now
from kisdf_rccd.isdf import Factors

from .dmet import MEV, save
from .dmet_supercell import GAMMA, supercell


def slices(a, count):
    residual = cp.ascontiguousarray(a, dtype=cp.float32)
    parts = []
    for i in range(count):
        hi = residual.astype(cp.float16)
        parts.append(hi)
        if i + 1 < count:
            residual = (residual - hi.astype(cp.float32)) * 2048
    return parts


def tensor_product(a, b, count):
    """Truncated product of two scaled half expansions, accumulated in FP32."""
    m, k = a.shape
    n = b.shape[1]
    out = cp.empty((m, n), dtype=cp.float32)
    handle = device.get_cublas_handle()
    left, right = slices(a, count), slices(b, count)
    for order in range(count):
        alpha = np.array(2048.0**-order, dtype=np.float32)
        beta = np.array(float(order > 0), dtype=np.float32)
        for i in range(order + 1):
            # B.T @ A.T in column-major layout.
            cublas.gemmEx(
                handle,
                cublas.CUBLAS_OP_N,
                cublas.CUBLAS_OP_N,
                n,
                m,
                k,
                alpha.ctypes.data,
                right[order - i].data.ptr,
                runtime.CUDA_R_16F,
                n,
                left[i].data.ptr,
                runtime.CUDA_R_16F,
                k,
                beta.ctypes.data,
                out.data.ptr,
                runtime.CUDA_R_32F,
                n,
                cublas.CUBLAS_COMPUTE_32F,
                cublas.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
    return out


def two_gemms(v, l, mode):
    if mode.startswith("tc"):
        count = int(mode[-1])
        return tensor_product(l.T, tensor_product(v, l, count), count)
    if mode == "fp32":
        v, l = v.astype(cp.float32), l.astype(cp.float32)
    return l.T @ (v @ l)


def run(points, output):
    mf = supercell(16)
    s, dm = mf.get_ovlp(), mf.make_rdm1()
    (bath,) = dmet.baths(dm, s, GAMMA, [np.arange(16)], cp)
    n = len(bath.density)
    if n * n < 1024:
        raise RuntimeError("Need a large embedded pair block")
    h = bath.project(mf.get_hcore(), cp)
    rows = []
    for p in points:
        x = Factors.build(mf, GAMMA, p, cp, all_pairs=True)
        vals = dmet.embedded_values(x, mf.mo_coeff, s, bath)
        l = cp.ascontiguousarray(dmet._real(dmet.pair_rows(x, vals)[0], cp))
        v = cp.ascontiguousarray(dmet._real(x.kernel[0], cp))
        if len(v) % 8:
            raise ValueError("Use an aligned point count")
        # Hold the environment fixed across all arithmetic modes at this P.
        exact = two_gemms(v, l, "fp64")
        env = dmet.fitted_veff(x, vals) - dmet.veff(
            exact.reshape((n,) * 4), bath.density, cp
        )
        for mode in ("fp64", "fp32", "tc1", "tc2", "tc3"):
            out = two_gemms(v, l, mode)
            times = []
            for _ in range(9):
                start = now()
                for _ in range(10):
                    out = two_gemms(v, l, mode)
                times.append((now() - start) / 10)
            seconds = float(np.median(times))
            error = float(abs(out - exact).max())
            symmetric = (out.astype(cp.float64) + out.T.astype(cp.float64)) * 0.5
            imp = dmet.Impurity(h, env, symmetric.reshape((n,) * 4), bath)
            result = dmet.solve(imp)
            if mode == "fp64":
                ref = result.energy
            row = {
                "p": len(v),
                "nemb": n,
                "mode": mode,
                "ms": seconds * 1000,
                "useful_tflops": 2 * len(v) * n**2 * (len(v) + n**2) / seconds / 1e12,
                "max_abs_ha": error,
                "ccsd_ha": result.energy,
                "ccsd_mev_atom": (result.energy - ref) * MEV / 4,
                "nelec": result.electrons,
            }
            print(row)
            rows.append(row)
            save(output / "precision.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    with cupyx.errstate(linalg="raise"):
        run(args.points, args.output)
