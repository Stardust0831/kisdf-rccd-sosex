# k-ISDF direct ring CCD and SOSEX

**English** | [中文](README_zh.md)

A research implementation of closed-shell direct ring coupled cluster doubles (drCCD) in Python. It pairs an exact dense solver with a compressed periodic solver for direct RPA (dRPA) and second-order screened exchange (SOSEX). Both can use the same fitted Coulomb interaction, so the error from approximating the amplitudes can be measured separately from the error in the fit.

On diamond Si with a 4³ mesh and 208 interpolation points, a 3% singular-value threshold reduced the SOSEX step from 16.69 to 6.83 seconds. The exchange correction changed by −0.028 meV/atom relative to the untruncated result. [See timing conditions](#v100-measurements) and the [five-volume equation of state](#diamond-silicon).

## Quick start

Use Python 3.10 or newer. From a checkout in a virtual environment, run

```bash
python -m pip install -e '.[test,plots]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -m "not slow and not gpu"
python -m pytest -q -rs
python benchmarks/plot.py
```

The first test command runs short CPU checks. The full suite adds periodic PySCF tests and CUDA comparisons, which skip when CuPy or a GPU device is unavailable. The plotting script reads only the [CSV files](benchmarks/), prints fitted parameters and regenerates all three figures. No SCF is needed for plotting.

To compare the two solvers on a small block with equal gaps, try

```python
import numpy as np
from kisdf_rccd.compressed import woodbury
from kisdf_rccd.direct import closed, residual

gap = np.ones(3)
u = np.array([[0.3], [0.1], [0.2]])
b = u @ u.T
t = closed(gap, b)
energy, f = woodbury(gap, u)
assert residual(gap, b, t) < 1e-13
np.testing.assert_allclose(t, -f @ f.T, atol=1e-13, rtol=0)
print(energy, np.vdot(b, t).real / 2)
```

## Method

### Dense closed form

For each momentum transfer $`q`$, label transitions by $`(i,k)\to(a,k+q)`$. Let $`D`$ be the positive diagonal gap matrix and $`B=2J/N_k`$ the spin-summed direct interaction. The exchange matrix $`K`$ includes $`1/N_k`$. We pair the second transition with its time reverse to work with Hermitian blocks. The stabilizing solution of the Riccati equation is

```math
\begin{aligned}
0 &= B+(D+B)T+T(D+B)+TBT,\\
W &= D^{1/2}(D+2B)D^{1/2},\qquad Z=D^{-1/2}W^{1/2}D^{-1/2},\\
T &= (I+Z)^{-1}(I-Z).
\end{aligned}
```

[The dense solver](kisdf_rccd/direct.py) evaluates the small difference $`L=W^{1/2}-D`$ through the Sylvester equation $`W^{1/2}L+LD=W-D^2`$ to limit cancellation. Exchange enters only in the final energy contraction. Average the following per-block energies over the full transfer mesh.

```math
E_{d,q}=\tfrac12\mathrm{Re}\,\mathrm{Tr}(B^\dagger T),
\qquad E_{x,q}=-\tfrac12\mathrm{Re}\,\mathrm{Tr}(K^\dagger T).
```

### Deterministic k-point ISDF

[Point selection](kisdf_rccd/isdf.py) uses every uniform real-space grid point. For occupied and virtual orbitals across **all** pairs of momenta, form the conceptual features

```math
A_{r,ikak'}=o_{ki}(r)^*v_{k'a}(r)\sqrt{w_{ikak'}},
\qquad w_{ikak'}=1\quad\text{or}\quad
(\epsilon_{k'a}-\epsilon_{ki})^{-1}.
```

Pivoted Cholesky picks the largest residual diagonal in $`\mathrm{Re}(AA^\dagger)`$ and generates one column at a time. The inverse-gap selection option (`weighted=True`) factors the band-pair weights by SVD. For each transfer, least-squares fitting and FFT Coulomb projection give $`V_q`$ on the selected points. With $`\rho_q`$ the sampled transition densities, $`B=(2/N_k)\rho_q^\dagger V_q\rho_q=UU^\dagger`$.

Two opt-in improvements accelerate accuracy and GPU setup while leaving the default unweighted behavior unchanged:

- **Inverse-gap weighted least-squares fit (`weighted_fit=True`)**: Solves $`Z = (A W B^\dagger)(B W B^\dagger)^+`$ with $`W = \mathrm{diag}(1/\Delta)`$, aligning the fitting metric with the $`1/\Delta`$ weight of the static independent-particle response. On diamond Si (GTH-DZVP, 4³ mesh), keeping 104 unweighted points and switching on `weighted_fit=True` shrinks the 104-to-208-point dRPA gap from **96.18 to 1.80 meV/atom** (SOSEX from 22.16 to 5.53 meV/atom), whereas weighting selection alone yields 74.13 / 21.06 meV/atom. Against exact 2³ FFTDF reference energies, `weighted_fit=True` reaches **−0.68 / −0.014 meV/atom** at 156 points (**−0.14 / −0.067** with both `weighted=True` and `weighted_fit=True`), and halving the five-volume Si EOS from 312 uniform to 156 weighted points preserves each finite-mesh curve shape within **0.742 meV/atom**.
- **k-FFT cross-correlation GPU build**: On the default unweighted GPU path, `Factors.build` evaluates the $`k`$-space cross-Gram for all time-reversal-independent transfers in $`O(N_k\log N_k)`$ via FFT cross-correlation (with an automatic 1/4-VRAM budget fallback to per-$`q`$ fitting) and exploits real-AO conjugate symmetry across $`(k,-k)`$ pairs, speeding up unweighted GPU `Factors.build` by **2.15×–3.21×** on 4³–5³ Si meshes.

![Successive changes in silicon dRPA and SOSEX as the point count increases](benchmarks/convergence.png)

At 312 to 416 points, unweighted dRPA and SOSEX change by 0.055 and 0.035 meV/atom in magnitude. These are successive differences. [Si and LiH sweep](benchmarks/convergence.csv).

### Imaginary-frequency Woodbury and Nyström amplitudes

With $`R_\omega=(D^2+\omega^2 I)^{-1}U`$ and $`\Pi_\omega=2U^\dagger D R_\omega`$, the matrix determinant lemma gives the direct energy. Applying the Woodbury identity to the square-root integral yields the second line.

```math
\begin{aligned}
E_{d,q} &= \frac{1}{2\pi}\int_0^\infty
  [\log\det(I+\Pi_\omega)-\mathrm{Tr}\,\Pi_\omega]\,d\omega,\\
H &= Z-I = \frac{4}{\pi}\int_0^\infty
  \omega^2 R_\omega (I+\Pi_\omega)^{-1} R_\omega^\dagger\,d\omega.
\end{aligned}
```

[The compressed solver](kisdf_rccd/compressed.py) uses mapped Gauss–Legendre quadrature and accumulates $`Y=HQ`$ for probes spanning the columns of $`U`$ by default. Substituting the Nyström approximation into the Cayley transform gives

```math
H\approx Y(Q^\dagger Y)^+Y^\dagger,\qquad
T\approx -Y(2Q^\dagger Y+Y^\dagger Y)^+Y^\dagger=-FF^\dagger.
```

The log determinant bypasses amplitude compression. The trace energy $`-\lVert U^\dagger F\rVert_F^2/2`$ is a separate diagnostic. Unequal gaps can introduce directions outside the default probe space even when the direct energy has converged.

### Single-FFT SOSEX

Diagonalize $`F^\dagger F=Q_f\mathrm{diag}(\sigma_j^2)Q_f^\dagger`$ and retain columns of $`FQ_f`$ with $`\sigma_j\ge\tau\sigma_1`$. The discarded amplitude has Frobenius norm $`(\sum_{\rm discarded}\sigma_j^4)^{1/2}`$. For each retained column $`f`$, define

```math
C_k(r,s)=\sum_{ia}o_{ki}(r)^* f_{kia} v_{k+q,a}(s).
```

On an $`n^3`$ mesh, use an unnormalized forward FFT over momentum. The exchange transfer $`-k-l-q`$ gives

```math
E_{x,q}=\frac{1}{2N_k^2}\mathrm{Re}
\sum_{f,g,r,s} e^{-2\pi i g\cdot q/n}
\widehat C_{-g}(r,s)^* \widehat V_g(r,s) \widehat C_g(s,r).
```

The kernel transform is cached. Each batch of columns needs one forward FFT and an opposite-frequency lookup. The two-FFT convolution and explicit dense exchange remain available for comparison.

### Laplace–Galerkin amplitudes and SOSEX on interpolation points

The [Laplace–Galerkin solver](kisdf_rccd/convolution.py) shares $`m`$ imaginary times across all transfers and runs natively on either NumPy or CuPy `Factors` (`xp = factors.xp`). Given a positive indirect gap, it stores the projected amplitude as `Z[q,t,I,u,J]` with **one momentum index**. Here $`D_q`$ is the diagonal gap and $`Z_q`$ denotes the amplitude core in this basis.

```math
\begin{aligned}
R^q_{kia,I} &= o_{ki}(I)\,v_{k+q,a}(I)^*, &
W_t^q &= e^{-\tau_t D_q}R^q,\\
M_j^q(s)&=R^{q\dagger} D_q^j e^{-sD_q}R^q, &
T_q &\approx W^q Z_q W^{q\dagger}.
\end{aligned}
```

For each time sum, FFT correlations of occupied and virtual propagators give $`M_0`$ and $`M_1`$ for all transfers. These are the overlap and gap blocks before Coulomb weighting. The solver orthogonalizes the weighted basis $`[e^{-\tau_t D_q}U_q]_t`$, drops small overlap eigenvalues, then solves the projected Riccati equation with `direct.closed`. Use `iter_solve(x, taus, diagnostics=True)` for per-transfer energies and full residual estimates from $`M_2`$. Average `block.energy` over $`q`$. Check convergence in both the time grid and the overlap threshold `s_tol`: across nine Si/DZVP combinations (`2³–4³`, `P=104–208`), **6 shared Laplace nodes** already bring the total energy within **0.041 meV/atom** of each fit's dense solution (vs. `11.27` at 2 nodes and `3.22` at 4 nodes).

```python
from pathlib import Path
from kisdf_rccd import convolution, sosex
from kisdf_rccd.isdf import Factors
from kisdf_rccd.systems import orbitals

mf = orbitals("Si", "szv", 2, Path("."))
x = Factors.build(mf, (2, 2, 2), 32, weighted_fit=True)
taus = convolution.shared_taus(x, 6)
cores = convolution.solve_cores(x, taus)  # (8, 6, 32, 6, 32)
print(sosex.exchange(x, cores, taus))  # Ha/cell (FP64 default)
print(sosex.prepare(x, cores, taus, bounds="gram").shells().cumsum())
```

To read a single amplitude from saved cores, pass the original factors and time grid to `convolution.core_element(x, cores, taus, q, left, right)`. Each transition is a `(k, i, a)` triple with a flat mesh index. This reads only the selected transfer, including when `cores` is a memory-mapped NumPy array.

[SOSEX](kisdf_rccd/sosex.py) already averages over $`q`$. Expanding one occupied propagator in lattice displacements separates the exchange transfer $`x=-k-l-q`$ and $`q`$ into two FFT sums per displacement. The default retains all displacements and reproduces the dense exchange contraction **for the supplied amplitudes**. A finite `radius` cuts off the wrapped maximum norm in lattice coordinates. Check the cumulative shell energies for convergence. Key options and runtime behavior on `prepare(...)`, `shells(...)`, and `exchange(...)`:

- **Tighter cutoff bounds (`bounds="gram"`)**: Contracts one right transition line via $`M_0(q, \tau_u + \tau_v)`$ before taking norms, avoiding cancellation loss in elementwise absolute-value bounds (`bounds=True`). Across 2³–4³ Si benchmarks, `bounds="gram"` tightens the conservative cutoff bound by **30×–2,800×** and reduces independent-core CPU/GPU drift on 2³ SZV from `4.12e-6` to `4.01e-9 Ha/cell` without altering amplitudes, ranks, or energies.
- **Batched displacement cuFFT & guarded symmetry (`workspace_bytes`)**: On CUDA, displacements are batched together (up to 4 at once, default workspace target at most 2 GiB, adjustable via `workspace_bytes`) with contiguous in-place cuFFT and single-pass `cuBLAS GEAM` transposes. Opposite displacements $`(R, -R)`$ are merged **only** when momentum-space tensors are verified strictly real or inversion-even—time reversal alone proves only $`C_R^* = C_R`$ and does **not** equate $`E_{-R}`$ with $`E_R`$ ([explicit proof & counterexample](REPORT.md)). In FP64, the first batch also monitors shell cancellation and preserves serial summation order when cancellation is severe.
- **Single-precision inner FFT (`fft_precision="fp32"`, with automatic cancellation guard)**: Keeps `moments`, `solve_cores`, and matrix contractions in FP64 while running only the inner 3D FFT workspace in `complex64` (default remains `"fp64"`). On Si, BN, and SiC this yields **1.15×–1.56×** speedup with sub-0.02 meV/atom SOSEX deviation. Before casting, a lightweight scale check (~0.5 ms median; zero overhead on FP64) estimates $`s = \varepsilon_{32}\sqrt{N_k}\,mP^2\,r(O)^2 r(A)^2 r(V) r(Z) / 4`$: when $`s > 10^{-4}`$—such as on MgO, where ISDF sample near-linear-dependence (`cond G ~ 7e11`) produces cancelling FP64 shells (`+131.785` and `−131.672 Ha/cell` summing to `+0.113 Ha/cell`)—`sosex` emits a `RuntimeWarning` and automatically falls back to FP64 (inspect `Exchange.fft_precision` for the effective precision; [conditioning & guard diagnostics](benchmarks/conditioning.md)).

| Stage after the ISDF fit | Mesh cost at fixed cell, point count and time grid |
|---|---|
| All cores with $`P`$ points | $`O(N_k\log N_k)`$ time and $`O(N_k m^2 P^2)`$ storage, including a solve of dimension at most $`mP`$ per transfer |
| One occupied line, $`L`$ displacements | $`O(L N_k\log N_k)`$, with $`L=N_k`$ for the full sum |
| [Three truncated lines](kisdf_rccd/sosex_local.py) | $`O(N_k)`$ for partial DFTs at fixed radius, plus $`L^3`$ displacement triples |

The required radius can depend on the material and target accuracy. The three-line approximation can have a larger error and prefactor. Run `python -m benchmarks.galerkin --full --local` to compare both cutoffs with the full sum on a [two-band model](benchmarks/galerkin.py). The [Si check](tests/test_sosex.py) separates projection and contraction errors at a fixed fit.

#### Tesla V100 CUDA benchmarks (`convolution` + `sosex`, post-fit)

Passing CuPy `Factors` (`xp=cupy`) keeps FFT moments, projected Riccati solves, and batched SOSEX contractions on the GPU. Same-GPU measurements on a single 16 GiB Tesla V100 (default `s_tol=1e-10`, full shells, primitive Si, PBE/GTH-PBE, 21³ grid, fixed unweighted ISDF fit; [current batched report & multi-material tables](REPORT.md), [earlier CPU/Tensor Core study](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md)):

| Basis | Mesh | $`P`$ | Nodes | CPU (s) | V100 FP64 (s) | Batch vs `421b333` | V100 `FFT32` (s) | `FFT32` batch vs `421b333` | FP64 max Δ (Ha/cell) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GTH-DZVP | 3³ | 104 | 2 | 35.397 | 1.452 | 1.08× | 1.275 | 1.04× | 1.39e−17 |
| GTH-DZVP | 4³ | 104 | 2 | 167.099 | 7.601 | 0.96× | 5.736 | **1.15×** | 5.55e−17 |
| GTH-DZVP | 4³ | 208 | 2 | — | 54.678 | 1.08× | 39.744 | **1.24×** | 1.11e−16 |
| GTH-DZVP | 5³ | 48 | 2 | 65.233 | 3.925 | **1.37×** | 3.104 | **1.25×** | 1.39e−17 |
| GTH-DZVP | 5³ | 104 | 2 | — | **28.400** | **1.74×** | **20.605** | **1.48×** | 0 |

- **Why FP16 Tensor Core GEMMs were benchmarked and intentionally omitted**: On the same Tesla V100 (confirmed `HMMA.884.F32.F32` via runtime trace and SASS disassembly), large dense complex square matrices reach **9.41×** (`56.1 TFLOP/s` at `4096×4096`), yet all five silicon SOSEX workloads **slowed down** (`0.80×–0.93×` single-slice, `0.67×–0.82×` two-slice) because inner 3D FFTs dominate **49.6%–72.0%** of runtime, SOSEX contractions have narrow output width $`N=N_{\mathrm{occ}}=4`$ (~`2 FLOP/byte`), and high-rank (`3³/320`) low-precision `moments` lose positive projected gaps during $`1/\sqrt{\lambda}`$ orthogonalization ([full evidence](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md)).
- **Precision & multi-material summary**: Under default FP64 settings, batched and reference GPU shells agree within `5.55e-15 Ha/cell` (bounds agree identically), and CPU/GPU parity is `<= 2.05e-15 Ha/cell` (dRPA) / `<= 6.89e-15 Ha/cell` (SOSEX). With `weighted_fit=True` (`2³`, `P=208`, `m=8`), total errors against full-grid FFTDF are `+0.001` (LiH), `+0.421` (BN), and `−0.125` (SiC) meV/atom; keep FP64 for MgO (`−6.75 meV/atom` in FP64 vs. severe cancellation blow-up in FP32). On the tiny 2-point two-band model (`<= 4×4` projected matrices), launch overhead favors CPU (`0.06×–0.11×`).

## Numerical checks

The following double-precision checks use [RHF/def2-SVP molecules](benchmarks/precision.csv) and [periodic GDF blocks](benchmarks/periodic.csv) on a 2³ mesh. Energies are in Hartree per molecule or primitive cell. Residuals are Frobenius norms of the Riccati equation. Differences are absolute dRPA energy deviations from the closed form. Periodic errors are maxima over transfers.

| System | dRPA | SOSEX | Residual | Casida | Iteration |
|---|---:|---:|---:|---:|---:|
| H₂O | −0.22829554 | 0.08029483 | 1.05e−14 | 7.77e−16 | 1.67e−16 |
| N₂ | −0.32395650 | 0.11156347 | 2.03e−14 | 2.22e−16 | 0 |
| LiH | −0.03719750 | 0.01843324 | 9.00e−16 | 2.71e−16 | 6.94e−18 |
| He | −0.04380152 | 0.02190076 | 1.45e−16 | 1.53e−16 | 6.25e−17 |
| H₂ | −0.04470591 | 0.02235295 | 6.13e−16 | 5.55e−17 | 2.08e−17 |
| LiH crystal, SZV | −0.00707612 | 0.00352992 | 2.82e−16 | 7.29e−17 | 3.99e−17 |
| Si crystal, SZV | −0.10558218 | 0.04454989 | 5.85e−16 | 5.00e−16 | 8.33e−17 |
| LiH crystal, DZVP | −0.10063615 | 0.04579133 | 4.08e−15 | 1.94e−15 | omitted |
| Si crystal, DZVP | −0.28343996 | 0.10035700 | 1.55e−14 | 4.88e−15 | omitted |

The first-order amplitude reproduces the MP2 direct and exchange terms $`2E_{\rm OS}`$ and $`E_{\rm SS}-E_{\rm OS}`$ on the same orbitals. Tests also compare individual complex exchange elements with PySCF FFTDF at non-self-inverse transfers. The near-machine-precision agreement above applies to the **dense algebra for fixed integrals**. ISDF, numerical integration, amplitude compression and finite meshes each introduce separate errors.

## V100 measurements

GPU measurements used one Tesla V100-SXM2 16 GiB on the [Open-SAI cluster](https://www.open-sai.com/?lang=en-US), with PySCF 2.15.1, NumPy 2.5.5, SciPy 1.18.1 and CuPy 13.6.0. Periodic runs used PBE orbitals, GTH-PBE pseudopotentials and a 21³ real-space grid unless specified otherwise. Timings are single synchronized runs after warm-up (median of 3 builds for `Factors.build` comparisons).

### Full solver

The [original scaling series](benchmarks/scaling.csv) predates deterministic full-grid selection and the single-FFT optimization. Both solvers used the same fitted interaction and all transfers, including time-reversed partners. The compressed path used 32 frequencies on the meshes below. Solve times include SOSEX. The last column adds the shared ISDF build time to both paths and excludes SCF.

| System | Mesh | Points | Transitions per transfer | Build (s) | Compressed (s) | Dense (s) | Solve speedup | With build |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LiH DZVP | 3³ | 76 | 918 | 3.106 | 2.180 | 1.142 | 0.52× | 0.80× |
| Si SZV | 3³ | 32 | 432 | 2.617 | 1.618 | 0.661 | 0.41× | 0.77× |
| Si SZV | 4³ | 32 | 1024 | 2.723 | 3.659 | 3.974 | 1.09× | 1.05× |
| Si DZVP | 3³ | 104 | 2376 | 2.907 | 2.656 | 6.757 | 2.54× | 1.74× |
| Si DZVP | 3³ | 208 | 2376 | 3.125 | 6.473 | 6.784 | 1.05× | 1.03× |
| Si DZVP | 4³ | 104 | 5632 | 3.563 | 6.574 | 138.357 | 21.05× | 14.00× |
| Si DZVP | 4³ | 208 | 5632 | 4.064 | 35.880 | 141.525 | 3.94× | 3.64× |

At 208 points on Si DZVP 4³, the compressed and dense solves peaked at 536.7 and 4465.8 MiB of live CuPy pool allocations. This excludes idle cache and allocations outside the pool. The SOSEX difference at fixed fit was +0.0893 meV/atom. Small blocks favor the dense solver, and the fastest 104-point fit is visibly unconverged.

### Exchange only

The [single-FFT series](benchmarks/sosex.csv) used deterministic unweighted points, Si DZVP, 208 points and 32 frequencies. Both paths exploit time reversal, computing 14 or 36 independent transfers on 3³ or 4³ meshes. The 4³ two-FFT reference took 16.694 s. Untruncated energies agreed to 1.39e−17 Ha. Errors below are signed differences from the untruncated single-FFT result on that mesh.

| Threshold | Mean rank | Change (meV/atom) | Seconds incl. SVD | Speedup vs two FFTs |
|---:|---:|---:|---:|---:|
| 0 | 208.00 | 0 | 10.517 | 1.59× |
| 1% | 187.44 | +0.001384 | 9.632 | 1.73× |
| 3% | 131.59 | −0.027832 | 6.829 | 2.44× |
| 5% | 99.30 | −0.255334 | 5.184 | 3.22× |
| 10% | 67.63 | −3.013955 | 3.598 | 4.64× |

For example, 16.694 / (6.700 + 0.129) = 2.44. The speedup covers exchange only. Thresholds of 0.3% and below retained all columns here. The plot shows the settings that reduced rank.

![SOSEX rank, energy error and speedup on two meshes](benchmarks/sosex.png)

## Diamond silicon

The [five-volume data](benchmarks/si_eos.csv) use lattice constants of 5.35, 5.395, 5.44, 5.53 and 5.62 Å. Each two-atom primitive cell has volume $`V=a^3/4`$. PBE orbitals were reconverged at each volume and mesh with GTH-DZVP, a 25³ grid and a 1e−9 Ha SCF tolerance. Correlation used 312 unweighted points, all active virtual bands, 32 frequencies and a 1% SOSEX threshold.

Exact exchange uses the PySCF FFTDF Ewald convention. The post-SCF reference replaces PBE exchange and correlation on the same orbitals.

```math
E_{\rm ref}=E_{\rm PBE}-E_{\rm xc}^{\rm PBE}+E_{\rm x}^{\rm exact}[\phi_{\rm PBE}],
\qquad E_{\rm RPA}=E_{\rm ref}+E_d,
\qquad E_{\rm RPA+SOSEX}=E_{\rm RPA}+E_x.
```

For each volume and energy component, fit a first-order intercept against $`1/N_k`$ with $`N_k=n^3`$. For two meshes with $`M>N`$ points this gives

```math
E_N=E_\infty+c/N+o(N^{-1}),\qquad
E_\infty^{(N,M)}=\frac{M E_M-N E_N}{M-N}.
```

A third-order Birch–Murnaghan fit (cubic in $`V^{-2/3}`$) gives the equilibrium lattice constant and bulk modulus. Each table entry reports **Å / GPa**. The plot shifts each curve to its own minimum. The CSV files give energies in Hartree per cell, so 1 Ha/cell = 27211.386 / 2 = 13605.693 meV/atom.

| Mesh or extrapolation | PBE | EXX + dRPA | EXX + dRPA + SOSEX |
|---|---:|---:|---:|
| 5³ | 5.51219 / 84.72 | 5.48635 / 90.63 | 5.46518 / 98.16 |
| 3³ and 4³ | 5.50100 / 85.72 | 5.47581 / 91.29 | 5.45519 / 98.93 |
| 4³ and 5³ | 5.50387 / 84.79 | 5.47892 / 90.61 | 5.45847 / 97.89 |

![Five-volume silicon energies and fitted minima before and after extrapolation](benchmarks/si_eos.png)

**Finite-size error remains measurable.** At 5.44 Å the 3³ and 4³ model predicts the measured 5³ total with an error of −16.39 meV/atom (EXX −17.37, remaining reference −11.27, dRPA +12.27, SOSEX −0.016). Repeating the full five-volume sweep with half as many inverse-gap weighted points (156 vs. 312, [`benchmarks/si_eos_weighted.csv`](benchmarks/si_eos_weighted.csv)) leaves this residual nearly unchanged (−16.35 meV/atom) while matching each finite-mesh curve shape within 0.742 meV/atom—confirming that the remaining discrepancy is genuine long-wavelength finite-size physics rather than ISDF fitting error. Small fit residuals describe the shape at the sampled volumes and do not establish sub-meV convergence of the total energy; basis, real-space grid, temperature and zero-point effects also remain to be assessed.

## Running periodic cases

Install a CuPy build matching your CUDA runtime. For CUDA 12, the optional extra is `python -m pip install -e '.[cuda12]'`. Run the following independently on suitable hardware. The first command uses CPU only. The directory holds reusable PBE orbitals for the fixed-geometry runs.

```bash
mkdir -p orbitals
python -m kisdf_rccd.reference LiH szv 2 orbitals
python -m kisdf_rccd.bench Si dzvp 3 orbitals 4,8 32 compressed dense
python -m kisdf_rccd.scan Si 4 orbitals 4,8,12,16 0 sweep
python -m kisdf_rccd.scan Si 4 orbitals 8 0 pareto
python -m kisdf_rccd.eos 5.44 5 12 0 0.01 25
```

The mesh argument is the number of points per axis. Ratios multiply the AO count to set the requested point count. The scan and EOS weight flag is 0 for uniform pair weights or 1 for inverse gaps (pass `--weighted-fit` to enable inverse-gap least-squares fitting). EOS takes the lattice constant, mesh size, ratio, weight flag, SVD threshold and grid size. The benchmark runs the current solver, so timings will differ from the earlier scaling series. The GDF reference uses internal [PySCF KMP2](https://pyscf.org/_modules/pyscf/pbc/mp/kmp2.html) routines, hence the narrow PySCF version range.

## Scope and open questions

- The periodic implementation assumes a gapped restricted determinant, time reversal and ordered Gamma-centered PySCF meshes. Spin-resolved open-shell blocks need independent checks.
- The correlation kernel drops the Coulomb zero mode. The empirical extrapolation also absorbs ordinary sampling errors. An analytic $`q\to0`$ head and wing correction should account separately for the exchange transfer.
- Can a smaller rational probe space or a different closed-form factorization capture the amplitude directions created by unequal gaps? [The tests](tests/test_rccd.py) include a small rational Krylov example. A useful comparison would hold the interaction fixed and measure both the amplitude norm and SOSEX error.

Licensed under [Apache-2.0](LICENSE).
