# Laplace–Galerkin drCCD and SOSEX on a Tesla V100

All GPU benchmarks below were measured on a single Tesla V100-SXM2 (16 GiB) on the [Open-SAI cluster](https://www.open-sai.com/?lang=en-US), using CUDA 12.4.1, Python 3.12, CuPy 13.6.0, PySCF 2.15.1, NumPy 2.5.5, and SciPy 1.18.1. Unless noted otherwise, periodic tests use diamond silicon (two-atom primitive cell, $`a = 5.431\text{ \AA}`$, PBE / GTH-PBE / GTH-DZVP, Gamma-centered ordered mesh, 4 occupied and 22 virtual bands, 21³ real-space grid, SCF tolerance `1e-9 Ha`). Energy conversions for primitive silicon use `1 Ha/cell = 27211.386 / 2 = 13605.693 meV/atom`.

---

## 1. Post-fit CPU vs. Tesla V100 baseline

On silicon with GTH-DZVP, 64 k points, 104 interpolation points, and two Laplace nodes, a full post-fit calculation took 167.10 s on 8 CPU threads and 7.05 s on the V100 (**23.71×**). Truncating the occupied line at radius 1 saved another 3.58 s on the GPU and changed SOSEX by −5.20e−4 Ha/cell (−7.07 meV/atom).

### Silicon

All rows use the same unweighted fit for both backends and the default `s_tol=1e-10`. Peak RSS refers to the CPU process; pool figures report live CuPy pool allocations on the GPU (MiB).

| Basis | Mesh | $`P`$ | Nodes | Radius | CPU (s) | GPU (s) | CPU/GPU | RSS | Pool | GPU sampled | Cutoff error (Ha/cell) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| SZV | 2³ | 32 | 4 | Full | 0.305 | 0.182 | 1.68× | 201 | 15.8 | 380 | 0 |
| DZVP | 3³ | 104 | 2 | Full | 35.397 | 1.517 | 23.34× | 948 | 145.3 | 598 | 0 |
| DZVP | 4³ | 104 | 2 | 1 | 73.604 | 3.466 | 21.24× | 1357 | 250.3 | 808 | −5.19931e−4 |
| DZVP | 4³ | 104 | 2 | Full | 167.099 | 7.048 | 23.71× | 1357 | 250.3 | 808 | 0 |
| DZVP | 5³ | 48 | 2 | 1 | 15.800 | 1.958 | 8.07× | 970 | 144.9 | 636 | +8.47882e−5 |
| DZVP | 5³ | 48 | 2 | Full | 65.233 | 5.193 | 12.56× | 970 | 144.9 | 636 | 0 |

### Two-band model

On the tiny two-point two-band model (`<= 4×4` projected blocks), kernel-launch overhead makes the CPU faster across all three meshes.

| $`k`$ points | Radius | CPU (s) | GPU (s) | CPU/GPU | RSS MiB | Pool MiB | GPU sampled MiB | Cutoff error (Ha/cell) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 0.0279 | 0.3431 | 0.081× | 117 | 0.57 | 358 | −3.008e−9 |
| 64 | Full | 0.0417 | 0.4392 | 0.095× | 117 | 0.57 | 358 | 0 |
| 216 | 1 | 0.0655 | 0.9645 | 0.068× | 118 | 0.67 | 358 | −2.717e−9 |
| 216 | Full | 0.1533 | 1.4588 | 0.105× | 118 | 0.67 | 358 | 0 |
| 512 | 1 | 0.1396 | 2.2307 | 0.063× | 120 | 0.85 | 360 | −2.740e−9 |
| 512 | Full | 0.3848 | 3.5109 | 0.110× | 120 | 0.85 | 360 | 0 |

### CPU/GPU numerical parity (default FP64)

Absolute CPU/GPU differences in Ha/cell (maxima over radii for shells and bounds):

| Mesh | dRPA | Full SOSEX | Shell | Bound (independent cores) | Bound (same GPU cores) |
|---|---:|---:|---:|---:|---:|
| 2³ | 0 | 6.89e−15 | 6.79e−13 | 4.10e−6 | 0 |
| 3³ | 2.05e−15 | 1.01e−15 | 2.08e−13 | 3.06e−6 | 0 |
| 4³ | 1.11e−16 | 6.94e−17 | 1.11e−14 | 3.62e−9 | 7.28e−12 |
| 5³ | 2.78e−17 | 1.39e−17 | 1.51e−15 | 1.07e−9 | 2.84e−14 |

---

## 2. ISDF fit convergence: inverse-gap weighted least squares (`weighted_fit=True`)

On 4³ Si/DZVP (21³ grid), the unweighted 104-to-208-point dRPA difference is 96.18 meV/atom. Diagnostics on exact 2³ FFTDF (reference **−0.283470 / +0.100381 Ha/cell**, dense amplitudes without frequency/shell truncation) show that:

- Real-space grid resolution is already converged (`17³` through `35³` FFTDF agree within `0.006 meV/atom`).
- Low-$`P`$ error is a **coverage deficit** (10.42% unweighted Frobenius residual at $`P=104`$), not ill-conditioned rank truncation (full rank persists through $`P=312`$, with truncation first appearing at $`P=416`$).
- Weighting the least-squares fit itself by the inverse gap, $`Z = (A W B^\dagger)(B W B^\dagger)^+`$ with $`W = \mathrm{diag}(1/\Delta)`$ (`weighted_fit=True`, default `False`), aligns the fit metric with the static independent-particle response and dramatically accelerates convergence:

### 2³ error vs. exact dense FFTDF (dRPA / SOSEX, meV/atom)

| $`P`$ | Unweighted | Weighted selection only | Weighted fit only (`weighted_fit=True`) | Both weighted |
|---:|---:|---:|---:|---:|
| 48 | +1395.26 / −384.19 | +1232.53 / −336.54 | +37.57 / +54.01 | −85.44 / +76.57 |
| 80 | +456.79 / −128.63 | +393.57 / −109.51 | −40.23 / +12.55 | −47.58 / +15.29 |
| 104 | +76.354 / −22.907 | +76.424 / −27.028 | **−6.063 / −1.010** | −6.698 / −1.898 |
| 156 | +1.355 / −0.972 | +1.438 / −0.651 | **−0.679 / −0.014** | **−0.139 / −0.067** |
| 208 | +0.188 / −0.195 | +0.076 / +0.011 | **−0.230 / −0.020** | **−0.053 / −0.006** |
| 260 | +0.111 / −0.113 | +0.059 / +0.003 | −0.168 / +0.027 | −0.074 / +0.047 |

### 3³ and 4³ successive difference $`E(104) - E(208)`$ (dRPA / SOSEX, meV/atom)

| Mesh / Grid | Unweighted | Weighted selection only | Weighted fit only | Both weighted |
|---|---:|---:|---:|---:|
| 3³ / 21³ | +97.481 / −24.213 | +78.242 / −21.605 | **−4.096 / −3.156** | −0.463 / −4.254 |
| 4³ / 21³ | +96.176 / −22.161 | +74.129 / −21.060 | **−1.799 / −5.532** | −4.234 / −5.288 |

**Amplitude convergence note**: Two Laplace–Galerkin nodes remain useful for fixed-work timing comparisons, but at $`P=208`$ two-node truncation still adds `+11.440 / −3.040 meV/atom` relative to dense amplitudes. Converge the Laplace node count separately from the ISDF point count for production accuracy.

---

## 3. Conditioning and Gram-contracted cutoff bounds (`bounds="gram"`)

The original `bounds=True` sums absolute core entries elementwise, losing cancellation and amplifying small perturbations in near-dependent basis directions. Opt-in `sosex.prepare(..., bounds="gram")` contracts one right transition line via $`M_0(q, \tau_u + \tau_v)`$ before taking norms (without changing amplitudes, ranks, or shell energies). Raising `s_tol` (e.g., to $`\sqrt{\varepsilon}`$ or $`\varepsilon^{1/3}`$) reduces drift at the cost of `2.6–3.3 meV/atom` dRPA bias on DZVP, so default `s_tol=1e-10` is preserved.

| Mesh / $`P`$ | Old bound (Ha/cell) | `bounds="gram"` (Ha/cell) | Old drift (indep. cores) | `gram` drift (indep. cores) | `gram` drift (shared cores) |
|---|---:|---:|---:|---:|---:|
| 2³ / 32 SZV (4 nodes) | 371.89 | **12.82** | 4.12e−6 | **4.01e−9** | 1.78e−15 |
| 2³ / 104 DZVP | 94,972 | **901.63** | 1.98e−7 | **7.25e−10** | 1.99e−11 |
| 3³ / 104 DZVP | 78,297 | **1,014** | 2.44e−6 | **7.93e−9** | 3.75e−12 |
| 4³ / 104 DZVP | 33,641 | **593.11** | 1.65e−8 | **8.19e−12** | 1.59e−12 |
| 4³ / 208 DZVP | 2.41e6 | **2,974** | 4.21e−4 | **1.28e−7** | 4.69e−10 |

---

## 4. Unweighted GPU `Factors.build` optimization ($`k`$-FFT cross-correlation)

Replacing the $`O(N_k^2)`$ per-$`q`$ unweighted GPU pair construction with chunked $`O(N_k\log N_k)`$ $`k`$-FFT cross-correlation (caching only time-reversal-independent transfers with an automatic 1/4-VRAM budget fallback) plus real-AO half-$`k`$ conjugate reuse accelerates unweighted GPU `Factors.build` while agreeing within `7.29e-12 Ha/cell` (dRPA) and `2.44e-12 Ha/cell` (SOSEX):

| Mesh / $`P`$ | Baseline build (s) | Optimized build (s) | Build speedup | Build pool peak: base → opt (MiB) | Full-shell SOSEX (s) |
|---|---:|---:|---:|---:|---:|
| 3³ / 104 | 0.370 | 0.252 | **1.47×** | 282.4 → 505.1 | 1.162 |
| 3³ / 208 | 0.520 | 0.334 | **1.56×** | 314.6 → 725.2 | 11.741 |
| 4³ / 104 | 0.995 | 0.462 | **2.15×** | 669.3 → 971.0 | 6.134 |
| 4³ / 208 | 1.545 | 0.597 | **2.59×** | 669.3 → 1534.4 | 57.893 |
| 5³ / 48 | 1.622 | 0.621 | **2.61×** | 1307.3 → 1308.5 | 4.110 |
| 5³ / 104 | 2.613 | 0.814 | **3.21×** | 1307.3 → 1604.4 | 47.101 |

**Trade-offs**: The FFT cache raises peak build VRAM, and non-separable `weighted_fit=True` continues to use chunked per-$`q`$ fitting (`0.825 s` at 4³/104, `1.181 s` at 4³/208, `2.019 s` at 5³/104). Full-shell SOSEX remains the dominant end-to-end stage on large meshes.

---

## 5. Mixed-precision and V100 FP16 Tensor Core evaluation

We empirically evaluated dynamically scaled FP16 Tensor Core GEMMs (`CUBLAS_COMPUTE_32F`, FP32 accumulation, row/column peak scaling, 8-multiple padding) in both single-slice (`TC1`, 4 real GEMMs per complex product) and two-slice (`TC2`, 12 real GEMMs) variants against FP64, FP32, and `complex64` inner SOSEX FFT (`fft_precision="fp32"`).

### Microbenchmark confirmation (SM 7.0 `HMMA.884.F32.F32`)

Runtime GPU traces and `cuobjdump -sass` disassembly confirmed Volta Tensor Core `HMMA.884.F32.F32` kernels (`cutlass_70_tensorop_s884gemm_f16_128x128_tn_align8` and `volta_s884gemm_fp16_{64x64,64x128}_ldg8_tn`). Including full FP64-interface scaling, padding, and unscaling:

- **Large dense complex square matrices** benefit strongly: `TC1` crosses over FP64 at `576×576`, reaching **7.35×** (`45.79 TFLOP/s`) at `2048×2048` and **9.41×** (`56.05 TFLOP/s`) at `4096×4096` (pre-packed ceiling `13.76×` / `83.55 TFLOP/s`); `TC2` crosses over at `640×640` and reaches **3.45×** (`20.53 TFLOP/s`) at `4096×4096`.
- **Actual SOSEX contraction shapes** (`B × M × 4 × P`) have output width $`N = N_{\mathrm{occ}} = 4`$ (~`2 FLOP/byte`, memory-bandwidth bound), where `TC1` runs at only **0.32×–0.63×** and `TC2` at **0.21×–0.43×** relative to FP64.

### End-to-end Si/DZVP V100 timings and errors (post-fit, full shells)

| Mesh / $`P`$ | FP64 (s) | FFT / GEMM share | `TC1` speedup / SOSEX Δ | `TC2` speedup / SOSEX Δ | **`FFT32` (`fft_precision="fp32"`)** | `FFT32` SOSEX Δ (meV/atom) |
|---|---:|---:|---:|---:|---:|---:|
| 3³ / 104 | 1.550 | 49.6% / 13.7% | 0.839× / 0.980 meV | 0.718× / 1.8e−4 meV | **1.306 s (1.187×)** | 7.77e−4 |
| 4³ / 104 | 7.192 | 55.2% / 16.6% | 0.797× / 0.321 meV | 0.674× / 8.5e−5 meV | **6.603 s (1.089×)** | 4.50e−4 |
| 4³ / 208 | 59.636 | 58.7% / 20.7% | 0.912× / **69.84 meV** | 0.773× / 0.072 meV | **50.102 s (1.190×)** | 1.46e−2 |
| 5³ / 48 | 5.257 | 61.5% / 9.8% | 0.909× / 0.257 meV | 0.803× / 3.3e−4 meV | **3.714 s (1.415×)** | 1.75e−4 |
| 5³ / 104 | 50.396 | **72.0%** / 12.7% | 0.934× / 0.102 meV | 0.818× / 7.0e−4 meV | **32.266 s (1.562×)** | 1.28e−5 |
| 3³ / 320 | 41.047 | 65.1% / 15.3% | failed (neg. gap) | failed (neg. gap) | **28.682 s (1.431×)** | 6.73e−2 |

### Design decision

1. **Keep FP64 as the default and omit FP16 Tensor Core wrappers from production code**: Even with zero GEMM cost, Amdahl's law caps speedup at `1.11×–1.26×` because inner 3D FFTs consume **49.6%–72.0%** of runtime. Worse, at high rank (`3³ / 320`, mean rank 608.74), low-precision `moments` (FP32, `TC1`, and `TC2`) all produce negative projected gaps (`−0.62`, `−2.34`, `−0.73 Ha` at $`q=0`$) after $`1/\sqrt{\lambda}`$ orthogonalization.
2. **Ship lightweight opt-in `fft_precision="fp32"` in `sosex.prepare` / `sosex.exchange`**: By keeping `moments`, `solve_cores`, and matrix contractions in FP64 while running only the inner 3D FFT work arrays in `complex64`, dRPA remains exact (`0` error), high-rank stability is preserved, and real V100 workloads gain **1.09×–1.56×** end-to-end speedup with `<= 0.0146 meV/atom` SOSEX deviation on the 3³–5³ primary suite.
