# k-ISDF direct ring CCD, SOSEX, and Quantum Embedding

**English** | [中文](README_zh.md)

A research implementation of direct ring coupled cluster doubles (drCCD), second-order screened exchange (SOSEX), and **k-ISDF quantum embedding** in Python, supporting both **closed-shell (RHF/RKS)** and **collinear spin-unrestricted (UHF/UKS)** references for molecules and periodic crystals. Built on a unified deterministic k-point ISDF factor backbone (`kisdf_rccd/isdf.py`), it pairs an exact dense solver with compressed Woodbury–Nyström and Laplace–Galerkin periodic solvers, and extends the same GPU factors to three quantum embedding workflows:

1. **WFT-in-dRPA(SOSEX)** (`kisdf_rccd/embedding*.py`): DMET / MP2-BNO / dRPA-BNO local clusters with double-counting-free `CCSD(T)` / `CCSD` / `FCI` corrections on top of dRPA or dRPA + SOSEX.
2. **Constrained RPA (`cRPA`)** (`kisdf_rccd/crpa.py`): $`O(P^3)`$ Cholesky frequency-dependent screened interactions $`W_r(i\omega)`$ without inverting $`V_q`$, supporting band windows, gauge-invariant degenerate-manifold projectors, and spin-resolved systems.
3. **GPU Periodic DMET** (`kisdf_rccd/gpu_dmet.py`): End-to-end CuPy bath construction, all-pair k-ISDF local integral transformation without k-triple tables, and global chemical-potential charge matching.

On diamond Si with a 4³ mesh and 208 interpolation points, a 3% singular-value threshold reduced the SOSEX step from 16.69 to 6.83 seconds (−0.028 meV/atom vs. untruncated), while the batched CUDA Laplace–Galerkin path runs full-shell 5³/104 Si SOSEX in **28.40 s** in FP64 (**20.61 s** with `fft_precision="fp32"`). On 5³ Si and BN periodic DMET, fitting and transforming both atomic fragments on V100 takes **0.445 s / 0.467 s** (**28.0× / 34.8×** faster than same-node CPU `FFTDF`). [See V100 measurements](#v100-measurements), [Quantum Embedding](#quantum-embedding), and the [five-volume equation of state](#diamond-silicon).

## Quick start

Use Python 3.10 or newer. From a checkout in a virtual environment, run

```bash
python -m pip install -e '.[test,plots]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -m "not slow and not gpu"
python -m pytest -q -rs
python benchmarks/plot.py
```

The first test command runs short CPU checks. The full suite (156 tests on CUDA) adds periodic PySCF tests, spin-resolved checks, frozen-core / optical-limit tests, quantum embedding / cRPA / GPU DMET regressions, and CUDA comparisons (which skip when CuPy or a GPU device is unavailable). The plotting script reads only the [CSV files](benchmarks/), prints fitted parameters and regenerates the core drCCD/SOSEX figures; embedding figures are generated from the corresponding `benchmarks/embedding_*.csv` and `benchmarks/dmet*.csv` tables.

To compare the two ring solvers on a small block with equal gaps, try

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

### Dense closed form (restricted and spin-unrestricted)

For each momentum transfer $`q`$, label transitions by $`(i,k)\to(a,k+q)`$ (or $`(\sigma,i,k)\to(\sigma,a,k+q)`$ in the collinear spin-unrestricted case, stacking $`\alpha`$ and $`\beta`$ channels with unequal $`N_{o,\alpha}, N_{o,\beta}`$ or empty channels allowed). Let $`D`$ be the positive diagonal gap matrix. In the restricted case $`B=2J/N_k`$ and $`K`$ includes $`1/N_k`$; in the spin-unrestricted case the direct block $`B`$ couples all spin channels through the spin-independent Coulomb kernel while the exchange matrix $`K=\mathrm{diag}(K_{\alpha\alpha}, K_{\beta\beta})/N_k`$ couples only same-spin transitions. Pairing the second transition with its time reverse yields Hermitian blocks, and the stabilizing solution of the Riccati equation is

```math
\begin{aligned}
0 &= B+(D+B)T+T(D+B)+TBT,\\
W &= D^{1/2}(D+2B)D^{1/2},\qquad Z=D^{-1/2}W^{1/2}D^{-1/2},\\
T &= (I+Z)^{-1}(I-Z).
\end{aligned}
```

[The dense solver](kisdf_rccd/direct.py) evaluates the small difference $`L=W^{1/2}-D`$ through the Sylvester equation $`W^{1/2}L+LD=W-D^2`$ to limit cancellation (optional `refine=True` applies one Newton step). Exchange enters only in the final energy contraction. Average the following per-block energies over the full transfer mesh:

```math
E_{d,q}=\tfrac12\mathrm{Re}\,\mathrm{Tr}(B^\dagger T),
\qquad E_{x,q}=-\tfrac12\mathrm{Re}\,\mathrm{Tr}(K^\dagger T).
```

For identical $`\alpha`$ and $`\beta`$ orbitals the unrestricted solver reduces to the restricted solver to `<= 1e-13 Ha`; for one-electron systems (`H`, `H₂⁺`), $`B=K`$ gives exact self-interaction cancellation ($`E_d+E_x = 0`$); and first-order amplitudes reproduce PySCF `UMP2` same-spin and opposite-spin energies within `1.12e-16 Ha`.

### Deterministic k-point ISDF, all-pair / local fitting, frozen core, and spin support

[Point selection and fitting](kisdf_rccd/isdf.py) uses every uniform real-space grid point. For occupied and virtual orbitals across **all** pairs of momenta (averaged over active spins for unrestricted references), form the conceptual features

```math
A_{r,ikak'}=o_{ki}(r)^*v_{k'a}(r)\sqrt{w_{ikak'}},
\qquad w_{ikak'}=1\quad\text{or}\quad
(\epsilon_{k'a}-\epsilon_{ki})^{-1}.
```

Pivoted Cholesky picks the largest residual diagonal in $`\mathrm{Re}(AA^\dagger)`$ and generates one column at a time. The inverse-gap selection option (`weighted=True`) factors the band-pair weights by SVD. For each transfer, least-squares fitting and FFT Coulomb projection give $`V_q`$ on the selected points.

Opt-in controls on `Factors.build(...)` leave the default full-valence unweighted OV behavior unchanged:

- **Inverse-gap weighted least-squares fit (`weighted_fit=True`)**: Solves $`Z = (A W B^\dagger)(B W B^\dagger)^+`$ with $`W = \mathrm{diag}(1/\Delta)`$, aligning the fitting metric with the $`1/\Delta`$ weight of the static independent-particle response. On diamond Si (GTH-DZVP, 4³ mesh), keeping 104 unweighted points and switching on `weighted_fit=True` shrinks the 104-to-208-point dRPA gap from **96.18 to 1.80 meV/atom** (SOSEX from 22.16 to 5.53 meV/atom). Against exact 2³ FFTDF reference energies, `weighted_fit=True` reaches **−0.68 / −0.014 meV/atom** at 156 points, and halving the five-volume Si EOS from 312 uniform to 156 weighted points preserves each finite-mesh curve shape within **0.742 meV/atom**.
- **All-pair & local-target fitting (`all_pairs=True`, `targets=...`)**: Extends the same k-ISDF selection and fitting engine to occupied–occupied, virtual–virtual, and local target orbital products so WFT-in-dRPA, cRPA, and GPU periodic DMET share one factor build (including bare-interaction limits when no OV transitions exist).
- **Frozen occupied bands (`frozen=f`)**: Excludes the lowest $`f`$ occupied bands at every $`k`$-point before selection and fitting (`frozen=0` or `None` retains the full determinant, matching `f018c4e` byte-for-byte; verified against PySCF FFTDF and KMP2/KRPA to `<= 1e-13 Ha`). Note that freezing Mg semicore bands in MgO (`frozen=4` or `5`) does not remove MgO's large ISDF shell cancellation (`131.78 → 207.52 Ha/cell`).
- **k-FFT cross-correlation GPU build**: On the default unweighted GPU path, `Factors.build` evaluates the $`k`$-space cross-Gram for all time-reversal-independent transfers in $`O(N_k\log N_k)`$ via FFT cross-correlation (with an automatic 1/4-VRAM budget fallback to per-$`q`$ fitting) and exploits real-AO conjugate symmetry across $`(k,-k)`$ pairs, speeding up unweighted GPU `Factors.build` by **2.15×–3.21×** on 4³–5³ Si meshes.

![Successive changes in silicon dRPA and SOSEX as the point count increases](benchmarks/convergence.png)

At 312 to 416 points, unweighted dRPA and SOSEX change by 0.055 and 0.035 meV/atom in magnitude. These are successive differences. [Si and LiH sweep](benchmarks/convergence.csv).

### Imaginary-frequency Woodbury, Nyström amplitudes, and optical $`q\to 0`$ diagnostic

With $`R_\omega=(D^2+\omega^2 I)^{-1}U`$ and $`\Pi_\omega=2U^\dagger D R_\omega`$ (summed over spins for unrestricted references), the matrix determinant lemma gives the direct energy. Applying the Woodbury identity to the square-root integral yields the second line:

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

The log determinant bypasses amplitude compression. The trace energy $`-\lVert U^\dagger F\rVert_F^2/2`$ is a separate diagnostic.

An optional **GTH-compatible $`q\to 0`$ optical head-and-wing diagnostic** ([`kisdf_rccd/long_wavelength.py`](kisdf_rccd/long_wavelength.py), `--q0` on `eos`/`scan`, default `False`) computes dipole-limit matrix elements via three-axis shifted occupied projector derivatives $`D_{ia}^{\hat e} = -\partial_{\hat e} P_{ia}`$ (including nonlocal GTH pseudopotential terms, matching the full augmented log determinant via Schur complement to `1.12e-16 Ha/cell`). Because replacing the entire coarse-mesh missing cell with the constant $`q\to 0`$ limit over-weights coarse meshes (widening the Si 312-point `3³,4³ → 5³` residual from `−16.39` to `−21.87 meV/atom`, while revealing a `+2.10 meV/atom` optical SOSEX contribution at `5³`), it is kept **off by default** as a diagnostic ([prior optical-limit report](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/6b68308569400257352b3a467a93dadbc585cb1e/REPORT.md)).

### Single-FFT SOSEX

Diagonalize $`F^\dagger F=Q_f\mathrm{diag}(\sigma_j^2)Q_f^\dagger`$ and retain columns of $`FQ_f`$ with $`\sigma_j\ge\tau\sigma_1`$. The discarded amplitude has Frobenius norm $`(\sum_{\rm discarded}\sigma_j^4)^{1/2}`$. For each retained column $`f`$ (per spin channel in unrestricted mode), define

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

The [Laplace–Galerkin solver](kisdf_rccd/convolution.py) shares $`m`$ imaginary times across all transfers and runs natively on either NumPy or CuPy `Factors` (`xp = factors.xp`), for both restricted and collinear spin-unrestricted references. Given positive same-spin indirect gaps, it stores a single shared projected amplitude core `Z[q,t,I,u,J]` with **one momentum index** from the spin-summed moments $`M_j(s) = \sum_\sigma R_\sigma^\dagger D_\sigma^j e^{-s D_\sigma} R_\sigma`$:

```math
\begin{aligned}
R^q_{kia,I} &= o_{ki}(I)\,v_{k+q,a}(I)^*, &
W_t^q &= e^{-\tau_t D_q}R^q,\\
M_j^q(s)&=R^{q\dagger} D_q^j e^{-sD_q}R^q, &
T_q &\approx W^q Z_q W^{q\dagger}.
\end{aligned}
```

For each time sum, FFT correlations of occupied and virtual propagators give $`M_0`$ and $`M_1`$ for all transfers. The solver orthogonalizes the weighted basis $`[e^{-\tau_t D_q}U_q]_t`$, drops small overlap eigenvalues, then solves the projected Riccati equation with `direct.closed`. Use `iter_solve(x, taus, diagnostics=True)` for per-transfer energies and full residual estimates from $`M_2`$. Check convergence in both the time grid and `s_tol`: across nine Si/DZVP combinations (`2³–4³`, `P=104–208`), **6 shared Laplace nodes** already bring the total energy within **0.041 meV/atom** of each fit's dense solution.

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

To read a single amplitude from saved cores, pass the original factors and time grid to `convolution.core_element(x, cores, taus, q, left, right)`.

[SOSEX](kisdf_rccd/sosex.py) averages over $`q`$ and contracts each spin channel separately against the shared kernel and core transforms. Expanding one occupied propagator in lattice displacements separates $`x=-k-l-q`$ and $`q`$ into two FFT sums per displacement. Key options and runtime behavior on `prepare(...)`, `shells(...)`, and `exchange(...)`:

- **Tighter cutoff bounds (`bounds="gram"`)**: Contracts one right transition line via $`M_0(q, \tau_u + \tau_v)`$ before taking norms, tightening conservative cutoff bounds by **30×–2,800×** on Si and lowering 2³ SZV independent-core drift from `4.12e-6` to `4.01e-9 Ha/cell` without altering energies.
- **Batched displacement cuFFT & guarded symmetry (`workspace_bytes`)**: On CUDA, displacements are batched (up to 4 at once, default workspace target at most 2 GiB, adjustable via `workspace_bytes`) with contiguous in-place cuFFT and single-pass `cuBLAS GEAM` transposes. Opposite displacements $`(R, -R)`$ are merged **only** when momentum-space tensors are verified strictly real or inversion-even—time reversal alone proves only $`C_R^* = C_R`$ and does **not** equate $`E_{-R}`$ with $`E_R`$.
- **Single-precision inner FFT (`fft_precision="fp32"`, with automatic cancellation guard)**: Keeps `moments`, `solve_cores`, and matrix contractions in FP64 while running only the inner 3D FFT workspace in `complex64` (default `"fp64"`). On Si, BN, and SiC this yields **1.15×–1.56×** speedup with sub-0.02 meV/atom SOSEX deviation. Before casting, a `~0.5 ms` scale check estimates $`s = \varepsilon_{32}\sqrt{N_k}\,mP^2\,r(O)^2 r(A)^2 r(V) r(Z) / 4`$ (summed over spins in unrestricted mode): when $`s > 10^{-4}`$ (such as on MgO or ill-conditioned low-$`P`$ LiH), `sosex` emits a `RuntimeWarning` and falls back to FP64 (`Exchange.fft_precision` reports the effective precision; [conditioning diagnostics](benchmarks/conditioning.md)).

| Stage after the ISDF fit | Mesh cost at fixed cell, point count and time grid |
|---|---|
| All cores with $`P`$ points | $`O(N_k\log N_k)`$ time and $`O(N_k m^2 P^2)`$ storage, including a solve of dimension at most $`mP`$ per transfer |
| One occupied line, $`L`$ displacements | $`O(L N_k\log N_k)`$, with $`L=N_k`$ for the full sum |
| [Three truncated lines](kisdf_rccd/sosex_local.py) | $`O(N_k)`$ for partial DFTs at fixed radius, plus $`L^3`$ displacement triples |

## Quantum embedding

All three embedding tracks build directly on the shared `Factors.build(..., all_pairs=True, targets=...)` k-ISDF backbone ([full unified V100 report](REPORT.md)).

### WFT-in-dRPA(SOSEX) (`kisdf_rccd/embedding*.py`)

[`embed(...)`](kisdf_rccd/embedding.py) builds spin-resolved Löwdin DMET Schmidt baths (with optional MP2-BNO or dRPA-BNO expansion), projects molecular or all-pair periodic k-ISDF integrals onto each cluster, and computes the double-counting-free subtractive correction

```math
E_{\mathrm{emb}}^{L}=E_{\mathrm{EXX}}+E_{\mathrm{corr,full}}^{L}
+\sum_F\left(E_{\mathrm{corr},F}^{\mathrm{WFT}}-E_{\mathrm{corr},F}^{L}\right),
\qquad L\in\{\mathrm{dRPA},\,\mathrm{dRPA+SOSEX}\},
```

with `WFT` in `{"CCSD", "CCSD(T)", "FCI"}` sharing the exact same active Fock operator and determinant (including inactive/filled spin sectors via transition-density FCI projection and spectator-frozen triples). Full-space exact-limit checks match PySCF molecular and periodic supercell references to **`<= 5.7e-14 Ha`** (subtraction residual `<= 1.22e-15 Ha/cell`).

- **Open-shell O₂ dissociation on PBE orbitals (`def2-SVP`)**: Pure `dRPA + SOSEX` underbinds by `−0.803 eV` vs. same-orbital full `CCSD(T)` (`4.716 eV`); embedding `CCSD(T)` in `dRPA + SOSEX` at MP2-BNO threshold `0.001` recovers **`4.745 eV` (`+0.029 eV` error)**.
- **Periodic crystals (2³ mesh, GTH-SZV, 96 all-pair points, vs. full `FFTDF KCCSD`)**: Across LiH, Si, BN, and SiC, minimal-bath MAE drops from **291.30 meV/atom** (cluster-only projected `CCSD(T)`) to **39.34 meV/atom** (`in dRPA`), and the first BNO expansion with `dRPA + SOSEX` reaches **7.88 meV/atom** while running **3×–11× faster** than full periodic `KCCSD`. (Larger baths reveal the `−35` to `−47 meV/atom` triples difference against `KCCSD` and `0.3–2.0 meV/atom` finite-rank fit shifts; see [REPORT.md](REPORT.md).)

![Molecular errors against full CCSD(T)](benchmarks/embedding_molecules.png)

![Periodic errors against full FFTDF KCCSD](benchmarks/embedding_periodic.png)

### Constrained RPA (`kisdf_rccd/crpa.py`)

[`LocalSpace.from_mf`](kisdf_rccd/crpa.py) and [`interactions`](kisdf_rccd/crpa.py) evaluate frequency-dependent bare and cRPA-screened local tensors $`W_r^{\mathcal A}(i\omega)`$ in $`O(P^3)`$ per transfer and frequency via Cholesky factorization of $`I + \Pi_r(q, i\omega)`$ without inverting $`V_q`$. Within degenerate Bloch manifolds, `_projector` diagonalizes $`BB^\dagger`$ per degenerate subspace and `interactions` averages forward ($`q`$) and reverse ($`-q`$) polarizations in the same Coulomb root basis before solving the Dyson equation, eliminating gauge drift (`<= 3.5e-18 Ha`) and restoring exact exchange symmetry ($`|W_{0011}-W_{1100}| \le 2.54\times 10^{-30}`$ eV on MgO).

- **Exact limits & FFTDF verification**: Empty and full windows match full dRPA (`0 Ha` diff) and bare $`V`$ (`0 Ha` diff) exactly. Across Si, BN, SiC, and MgO (2³ GTH-DZVP, local p-shell targets), weighted `k-ISDF cRPA` at `P=384` matches an independent full-grid `FFTDF cRPA` reference to **`<= 0.385 meV`** across all 81 four-index tensor entries.
- **Static screening & honest limitation**: On 4³ meshes, static cRPA reduces on-site $`U(0)`$ by **61.5%–69.2%** (Si `7.22 → 2.22 eV`, BN `14.78 → 5.68 eV`, SiC `12.12 → 4.03 eV`, MgO `17.94 → 6.91 eV`; triplet O₂ `31.21 → 21.20 eV`), recovering $`U_{\mathrm{bare}}`$ smoothly as $`\omega\to\infty`$. However, downfolding static $`W_r(0)`$ into a fixed-Fock molecular active FCI degrades mean singlet–triplet gap MAE across ten H₂/LiH tests from **474 to 623 meV**—highlighting why frequency-dependent self-energies or subtractive WFT-in-dRPA are preferable for predictive molecular energies.

### GPU Periodic DMET (`kisdf_rccd/gpu_dmet.py`)

[`gpu_dmet.kernel`](kisdf_rccd/gpu_dmet.py) executes Löwdin / meta-Löwdin localization, Schmidt bath construction (with primitive-cell tiling validation for charge matching), all-pair k-ISDF fitting, $`L_q^\dagger V_q L_q`$ local ERI contractions (no $`k`$-triple table), and HF environment projection on CuPy, handing only the small impurity Hamiltonians to PySCF (`RHF`/`MP2`/`CCSD`) with `brentq` global chemical-potential matching.

```python
import cupy as cp
import numpy as np
from kisdf_rccd import gpu_dmet

fragments = [np.arange(lo, hi) for lo, hi in mf.cell.aoslice_by_atom()[:, 2:]]
result = gpu_dmet.kernel(
    mf,
    mesh,
    fragments,
    24 * mf.cell.nao,
    cp,
    solver="CCSD",
    weighted_fit=True,
    target=mf.cell.nelectron,
)
```

| Cell | Mesh | CPU `FFTDF` (ms) | GPU Fit + Transform (ms) | Integral speedup | Peak host RSS vs. CuPy pool (MiB) | One-shot CCSD Δ incl. fitted HF (meV/atom) |
|---|---:|---:|---:|---:|---:|---:|
| Si | 3³ | 1,619 | 180 | 9.03× | 833 vs. 273 | — |
| Si | 4³ | 4,797 | 293 | 16.41× | 2,158 vs. 383 | — |
| Si | 5³ | 12,470 | **445** | **28.04×** | 6,812 vs. 532 | +0.333 |
| BN | 4³ | 6,759 | 333 | 20.32× | 2,164 vs. 383 | — |
| BN | 5³ | 16,255 | **467** | **34.78×** | 6,815 vs. 532 | +3.235 |

- At 24 points/AO on 2³–3³ meshes, fixed-HF CCSD errors stay within **`0.023 meV/atom`** (including fitted HF: `0.06–0.87 meV/atom`), and all 18 charge-matching solves converge within `4.1e-12` electrons. On an explicit 64-atom Γ-point Si supercell (`P=1024`), GPU fit + transform completes in `2.47 s` (`6.81 GiB` peak pool) vs. `243.5 s` for PySCF `GDF` (`0.84 s` for `FFTDF` on a single fragment).
- For large local contraction blocks (`32` embedded orbitals, `1,024` pair columns), running the two local GEMMs in **FP32** speeds them up by **1.50×–2.06×** with **`<= 0.0027 meV/atom`** CCSD shift, whereas 1-slice FP16 Tensor Core reaches **4.09×** (`19.57 TFLOP/s`) at `P=1024` but introduces `1.19–3.09 meV/atom` error at smaller `P`.

![Integral and energy convergence for Si, LiH and BN](benchmarks/dmet_convergence.png)

![Contraction time and absolute CCSD shift by precision](benchmarks/dmet_precision.png)

## Numerical checks and open-shell benchmarks

The double-precision restricted checks use [RHF/def2-SVP molecules](benchmarks/precision.csv) and [periodic GDF blocks](benchmarks/periodic.csv) on a 2³ mesh (Hartree per molecule or primitive cell):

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

For **open-shell molecules and reactions** ([`benchmarks/open_molecules.csv`](benchmarks/open_molecules.csv), [`benchmarks/open_reactions.csv`](benchmarks/open_reactions.csv), `def2-SVP`, PBE orbitals vs. `UCCSD(T)`):

- **Exact 1-electron cancellation**: `H` and `H₂⁺` cancel `dRPA + SOSEX` to `0` (`<= 1e-14 Ha`), reducing total-energy errors from `−13.03 / −22.05` to `+0.02 / +0.54 mHa` (remaining tiny difference is the PBE vs. HF one-electron orbital).
- **Reaction energies**: Across H₂O vertical ionization (`12.067 eV`), O₂ → 2 O (`4.718 eV`), and OH → O + H (`4.182 eV`), `EXX + dRPA` on PBE orbitals achieves **MAE = 0.135 eV** (vs. `0.805 eV` for PBE and `0.228 eV` for UMP2), while adding standard SOSEX increases MAE to **0.349 eV** because SOSEX weakens O₂ binding by `−0.595 eV` (cured by WFT-in-dRPA+SOSEX above).
- **Rare-gas solids** ([`benchmarks/rare_gas.csv`](benchmarks/rare_gas.csv), GTH-DZVP): dRPA provides clear van der Waals attraction (`+18.6` to `+57.2 meV/atom`), while compact DZVP basis and finite-size shifts (`93.4 meV/atom` between `2³` and `3³` on Ar) leave Ne at `6.58 meV/atom` (ref. `26`) and Ar unbound (`−29.13` vs. `88`).

## V100 measurements

GPU measurements used one Tesla V100-SXM2 16 GiB on the [Open-SAI cluster](https://www.open-sai.com/?lang=en-US), with PySCF 2.15.1, NumPy 2.x, SciPy 1.13–1.18 and CuPy 13.6.0. Periodic runs used PBE orbitals, GTH-PBE pseudopotentials and a 21³ real-space grid unless specified otherwise. Timings are single synchronized runs after warm-up (median of 3 builds for `Factors.build` comparisons).

#### Tesla V100 CUDA benchmarks (`convolution` + `sosex`, post-fit)

Passing CuPy `Factors` (`xp=cupy`) keeps FFT moments, projected Riccati solves, and batched SOSEX contractions on the GPU. Same-GPU measurements on a single 16 GiB Tesla V100 (default `s_tol=1e-10`, full shells, primitive Si, PBE/GTH-PBE, 21³ grid, fixed unweighted ISDF fit; [quantum embedding report](REPORT.md), [open-shell & optical-limit report](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/6b68308569400257352b3a467a93dadbc585cb1e/REPORT.md), [batched SOSEX & multi-material report](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/f018c4efc7d72d02cdb87bffee1598bfca308bfe/REPORT.md), [CPU & Tensor Core study](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md)):

| Basis | Mesh | $`P`$ | Nodes | CPU (s) | V100 FP64 (s) | Batch vs `421b333` | V100 `FFT32` (s) | `FFT32` batch vs `421b333` | FP64 max Δ (Ha/cell) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GTH-DZVP | 3³ | 104 | 2 | 35.397 | 1.452 | 1.08× | 1.275 | 1.04× | 1.39e−17 |
| GTH-DZVP | 4³ | 104 | 2 | 167.099 | 7.601 | 0.96× | 5.736 | **1.15×** | 5.55e−17 |
| GTH-DZVP | 4³ | 208 | 2 | — | 54.678 | 1.08× | 39.744 | **1.24×** | 1.11e−16 |
| GTH-DZVP | 5³ | 48 | 2 | 65.233 | 3.925 | **1.37×** | 3.104 | **1.25×** | 1.39e−17 |
| GTH-DZVP | 5³ | 104 | 2 | — | **28.400** | **1.74×** | **20.605** | **1.48×** | 0 |

- **Spin-polarized periodic `KUKS` on V100**: On a model triplet O₂ molecular crystal (`7α + 5β`, `2×2×1` mesh, `P=72`, `weighted_fit=True`), 6 Laplace nodes match the dense solution to **`5.27e-10 / 2.50e-8 Ha/cell`** (dRPA / SOSEX) in **0.34 s** (`211 MiB` pool), while a periodic `H₃` (`2α + 1β`) parity check agrees across dense CPU, Galerkin CPU, and Galerkin V100 within **`2e-15 Ha/cell`**.
- **Why FP16 Tensor Core GEMMs were benchmarked and intentionally omitted from SOSEX**: On the same Tesla V100 (`HMMA.884.F32.F32` confirmed), large dense complex square matrices reach **9.41×** (`56.1 TFLOP/s` at `4096×4096`), yet all five silicon SOSEX workloads slowed down (`0.80×–0.93×` single-slice, `0.67×–0.82×` two-slice) because inner 3D FFTs dominate **49.6%–72.0%** of runtime, SOSEX output width is $`N=N_{\mathrm{occ}}=4`$ (~`2 FLOP/byte`), and high-rank (`3³/320`) low-precision `moments` lose positive projected gaps ([full evidence](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md)).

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

**Finite-size error remains measurable.** At 5.44 Å the 3³ and 4³ model predicts the measured 5³ total with an error of −16.39 meV/atom (EXX −17.37, remaining reference −11.27, dRPA +12.27, SOSEX −0.016). Repeating the full five-volume sweep with half as many inverse-gap weighted points (156 vs. 312, [`benchmarks/si_eos_weighted.csv`](benchmarks/si_eos_weighted.csv)) leaves this residual nearly unchanged (−16.35 meV/atom) while matching each finite-mesh curve shape within 0.742 meV/atom. Appending the constant-limit optical `--q0` correction shifts the 312-point residual to −21.87 meV/atom (showing that radial integration inside the missing cell, rather than a point limit, is needed on coarse meshes). Basis, real-space grid, temperature and zero-point effects also remain to be assessed.

## Running periodic cases

Install a CuPy build matching your CUDA runtime. For CUDA 12, the optional extra is `python -m pip install -e '.[cuda12]'`. Run the following independently on suitable hardware. The first command uses CPU only. The directory holds reusable PBE orbitals for the fixed-geometry runs.

```bash
mkdir -p orbitals
python -m kisdf_rccd.reference LiH szv 2 orbitals
python -m kisdf_rccd.bench Si dzvp 3 orbitals 4,8 32 compressed dense
python -m kisdf_rccd.scan Si 4 orbitals 4,8,12,16 0 sweep
python -m kisdf_rccd.scan Si 4 orbitals 8 0 pareto
python -m kisdf_rccd.eos 5.44 5 6 0 0.01 25 --weighted-fit
```

The mesh argument is the number of points per axis. Ratios multiply the AO count to set the requested point count. The scan and EOS weight flag is 0 for uniform pair weights or 1 for inverse gaps; pass `--weighted-fit`, `--frozen <n>`, or `--q0` to enable inverse-gap least-squares fitting, frozen occupied bands, or the optical-limit diagnostic. EOS takes the lattice constant, mesh size, ratio, weight flag, SVD threshold and grid size. The GDF reference uses internal [PySCF KMP2](https://pyscf.org/_modules/pyscf/pbc/mp/kmp2.html) routines, hence the narrow PySCF version range.

## Scope and open questions

- The periodic implementation assumes gapped collinear determinants (restricted or spin-unrestricted with constant integer occupation per spin), time reversal for compressed transfer folding, and ordered Gamma-centered PySCF meshes. Metallic and non-collinear systems are not yet covered.
- On coarse 2³–5³ meshes, a constant $`q\to 0`$ optical limit does not systematically improve finite-size extrapolation; submesh or radial integration inside the missing $`q=0`$ cell remains an open improvement.
- Static cRPA downfolding into a fixed-Fock active space degrades molecular singlet–triplet gaps; dynamical self-energy / frequency-dependent impurity solvers or subtractive WFT-in-dRPA remain the recommended paths.
- Can a smaller rational probe space or a different closed-form factorization capture the amplitude directions created by unequal gaps? [The tests](tests/test_rccd.py) include a small rational Krylov example.

Licensed under [Apache-2.0](LICENSE).
