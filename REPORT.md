# Spin-resolved drCCD/SOSEX, frozen core, and long-wavelength optical diagnostics on a Tesla V100

All new GPU runs below used a single 16 GiB Tesla V100-SXM2 on the [Open-SAI cluster](https://www.open-sai.com/?lang=en-US) with CUDA 12.4.1, Python 3.12, CuPy 13.6.0, PySCF 2.15.1, NumPy 2.5.5, and SciPy 1.18.1. Earlier studies remain archived at [`f018c4e/REPORT.md`](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/f018c4efc7d72d02cdb87bffee1598bfca308bfe/REPORT.md) (batched SOSEX, displacement symmetry, Laplace convergence, four materials, and weighted Si EOS) and [`421b333/REPORT.md`](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md) (CPU vs. V100 baseline, `Factors.build` optimization, Gram bounds, and V100 FP16 Tensor Core evaluation).

---

## Part I. Spin-resolved (UHF/UKS) drCCD and SOSEX

For one-electron H and H₂⁺, SOSEX cancels direct ring correlation identically (`0.0 Ha`) across all four FP64 runs. On three open-shell molecular energy differences (PBE orbitals vs. UCCSD(T)/def2-SVP), adding standard SOSEX raises MAE from **0.135** to **0.349 eV** because SOSEX lowers O₂ binding by `−0.595 eV`.

### Formulation and compression

Collinear unrestricted references stack $`\alpha`$ and $`\beta`$ particle–hole rows $`p=(\sigma,k,i,a)`$ with positive same-spin gaps $`D_p=\epsilon^\sigma_{k+q,a}-\epsilon^\sigma_{k,i}`$ (supporting unequal spin occupations and empty channels). With $`R_{pI}=\phi^\sigma_{ki}(I)\phi^{\sigma *}_{k+q,a}(I)`$ and $`V_q=C_q C_q^\dagger`$:

```math
U = N^{-1/2}\begin{bmatrix}R_\alpha\\R_\beta\end{bmatrix}C_q,
\qquad B = UU^\dagger,
\qquad K = \frac{1}{N}\begin{bmatrix}K_{\alpha\alpha}&0\\0&K_{\beta\beta}\end{bmatrix}.
```

The dense stabilizing Riccati solution ([`kisdf_rccd/direct.py`](kisdf_rccd/direct.py)), Woodbury–Nyström solver ([`kisdf_rccd/compressed.py`](kisdf_rccd/compressed.py)), and Laplace–Galerkin core ([`kisdf_rccd/convolution.py`](kisdf_rccd/convolution.py)) solve one shared projected core from the spin-summed moments:

```math
M_j(t+u) = \sum_\sigma R_\sigma^\dagger D_\sigma^j e^{-(t+u)D_\sigma} R_\sigma,
```

while [`kisdf_rccd/sosex.py`](kisdf_rccd/sosex.py) contracts each spin $`W_\sigma G_q W_\sigma^\dagger`$ separately against shared kernel/core transforms, sums shell-tail bounds by the triangle inequality, and combines both spins' FP32 roundoff indicators for the automatic FP64 fallback guard.

### Verification (four machine-precision checks)

| Check | Result |
|---|---|
| Restricted limit (`H₂O`, `N₂`, `He` on HF/PBE; `Si`, `LiH` on PBE) | Every dRPA and SOSEX diff `<= 1e-13 Ha` |
| One-electron SIE cancellation (`H`, `H₂⁺`) | `dRPA + SOSEX = 0` in all 4 molecular runs |
| First-order amplitudes vs. PySCF `UMP2` (SS & OS) | Both SS and OS errors `<= 1.12e-16 Ha` |
| Dense Riccati residual / unrestricted Casida | Max residual `6.68e-15 Ha`; max Casida diff `7.22e-16 Ha` |
| Periodic `KUKS` (`H₃`, `2α+1β`, dense CPU vs. Galerkin CPU vs. V100) | Max pairwise diff `< 2e-15 Ha/cell` |

### Open-shell molecular totals and reactions (`def2-SVP`)

Totals from [`benchmarks/open_molecules.csv`](benchmarks/open_molecules.csv) (PBE orbitals vs. `UCCSD(T)` on UHF orbitals; CN has UHF spin contamination $`\langle S^2\rangle=1.176`$):

| Species | `UCCSD(T)` (Ha) | `EXX + dRPA` Δ (mHa) | With SOSEX Δ (mHa) |
|---|---:|---:|---:|
| H | −0.499278 | −13.03 | +0.02 |
| H₂⁺ | −0.599966 | −22.05 | +0.54 |
| O | −74.839096 | −73.53 | +15.56 |
| OH | −75.492057 | −82.74 | +20.81 |
| NH₂ | −55.685000 | −84.90 | +21.36 |
| CH₃ | −39.686865 | −85.79 | +17.28 |
| CN | −92.407101 | −112.10 | +57.29 |
| O₂ triplet | −149.851592 | −139.32 | +60.71 |
| NO | −129.482241 | −130.87 | +51.45 |
| H₂O | −76.176926 | −87.66 | +24.55 |
| H₂O⁺ | −75.733467 | −84.37 | +20.92 |

Energy differences from [`benchmarks/open_reactions.csv`](benchmarks/open_reactions.csv) (eV):

| Method | H₂O ionization | O₂ → 2 O | OH → O + H | MAE |
|---|---:|---:|---:|---:|
| `UCCSD(T)` | 12.067 | 4.718 | 4.182 | 0 |
| `UCCSD` | 12.043 | 4.499 | 4.157 | 0.090 |
| `UMP2` | 12.237 | 5.222 | 4.170 | 0.228 |
| PBE | 12.383 | 6.432 | 4.568 | 0.805 |
| `EXX + dRPA` on PBE | 12.157 | 4.508 | 4.078 | **0.135** |
| `EXX + dRPA + SOSEX` on PBE | 11.968 | 3.913 | 4.039 | 0.349 |
| `UHF + dRPA` | 11.946 | 3.951 | 3.779 | 0.431 |
| `UHF + dRPA + SOSEX` | 11.728 | 3.449 | 3.772 | 0.673 |

### Rare-gas crystals (`GTH-DZVP`, [`benchmarks/rare_gas.csv`](benchmarks/rare_gas.csv))

Positive values indicate binding (`meV/atom`, reference CCSD(T) from [Tran et al., Table III](https://arxiv.org/abs/1903.00284)):

| Solid | $`a`$ (Å) | $`g`$ | $`n`$ | PBE | EXX | dRPA Δ | `EXX + dRPA` | With SOSEX | Reference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ne | 4.30 | 41 | 2 | 52.41 | −19.24 | +23.94 | 4.70 | 0.06 | 26 |
| Ne | 4.30 | 41 | 3 | 46.32 | −8.79 | +18.57 | 9.78 | 6.58 | 26 |
| Ar | 5.25 | 29 | 2 | −85.66 | −170.57 | +51.82 | −118.75 | −122.57 | 88 |
| Ar | 5.25 | 29 | 3 | −1.12 | −83.07 | +57.22 | −25.85 | −29.13 | 88 |

Ring correlation is clearly attractive in both solids, while compact DZVP and large finite-size shifts (`93.4 meV/atom` on Ar from `2³` to `3³`) prevent quantitative cohesion in this basis.

### Spin-polarized periodic `KUKS` crystal (triplet O₂, [`benchmarks/open_crystal.csv`](benchmarks/open_crystal.csv))

Model insulating tetragonal cell (`3.8 × 3.8 × 4.9 Å`, `2×2×1` mesh, `7α + 5β`, `weighted_fit=True`, `bounds="gram"`, FP64; errors in Ha/cell vs. dense fit):

| $`P`$ | Nodes | dRPA error | SOSEX error | Galerkin (s) | Prepare + bound (s) | Shells (s) | Pool (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 2 | 2.63e−4 | 6.21e−4 | 0.083 | 0.054 | 0.009 | 50.5 |
| 48 | 4 | 2.50e−7 | 3.03e−6 | 0.094 | 0.039 | 0.015 | 57.3 |
| 48 | 6 | 1.45e−9 | 6.36e−8 | 2.209 | 0.087 | 0.031 | 69.4 |
| 72 | 2 | 6.39e−5 | 3.68e−5 | 0.056 | 0.018 | 0.014 | 148.7 |
| 72 | 4 | 5.89e−8 | 2.59e−6 | 0.105 | 0.045 | 0.038 | 175.4 |
| 72 | 6 | **5.27e−10** | **2.50e−8** | 0.178 | 0.078 | 0.081 | 211.2 |

---

## Part II. Frozen occupied bands and the long-wavelength optical limit

**Keep `frozen=0` and `q0=False` as defaults.** Freezing Mg semicore bands worsens MgO's shell cancellation, and replacing the coarse-mesh missing cell with a constant $`q\to 0`$ optical limit widens the Si 312-point `3³,4³ → 5³` prediction residual from `−16.39` to `−21.87 meV/atom` (with a `+2.10 meV/atom` SOSEX optical shift at `5³`).

### Frozen occupied bands (`Factors.build(..., frozen=f)`)

Excluding bands `0 .. f-1` at every $`k`$-point matches PySCF FFTDF and KMP2/KRPA to `<= 1e-13 Ha` (with `frozen=0` byte-for-byte identical to `f018c4e`). Selected `3³` `weighted_fit=True` results from [`benchmarks/frozen.csv`](benchmarks/frozen.csv) (21³ grid, 104 points, 2 nodes, Ha/cell):

| Material | Frozen | cond $`G`$ | `bound0` | Shell 0 | Other shells | SOSEX | Effective FFT |
|---|---:|---:|---:|---:|---:|---:|---|
| MgO | 0 | 1.91e10 | 7.08e10 | 131.7847 | −131.6718 | 0.112855 | FP64 (guard) |
| MgO | 4 | 3.41e10 | 1.55e11 | 143.0047 | −142.9002 | 0.104584 | FP64 (guard) |
| MgO | 5 | 5.45e10 | 6.23e11 | 207.5185 | −207.4461 | 0.072466 | FP64 (guard) |
| LiH | 0 | 3.25e10 | 3.94e7 | 1.2816 | −1.2367 | 0.044878 | FP64 (guard) |
| LiH | 1 | 2.06e10 | 5.01e7 | 1.4876 | −1.4572 | 0.030348 | FP64 (guard) |
| Si | 0 | 2.47e5 | 1193 | 0.14582 | −0.05088 | 0.094946 | FP32 |
| Si | 1 | 8.20e4 | 726 | 0.08488 | −0.02186 | 0.063026 | FP32 |

Across all 66 frozen-band runs (`2³–4³`), the FP32 guard fell back to FP64 on `18/18` MgO and `12/12` LiH cases (`0.0` error) and kept FP32 on all `36/36` Si/BN/SiC cases (max diff `0.00338 meV/atom`).

### GTH-compatible optical $`q\to 0`$ head & wing diagnostic ([`kisdf_rccd/long_wavelength.py`](kisdf_rccd/long_wavelength.py))

Calling PySCF `get_bands` at $`\mathbf{k}\pm h\hat{\mathbf{e}}`$ with the converged PBE density includes GTH nonlocal pseudopotential derivatives automatically. Differentiating the occupied projector $`P_{ia}(\mathbf{q})=\sum_{j\in\mathrm{occ}} W_{ij}(\mathbf{q}) W_{aj}(\mathbf{q})^*`$ avoids gauge/degeneracy tracking:

```math
D_{ia}^{\hat{\mathbf{e}}} = -\partial_{\hat{\mathbf{e}}} P_{ia}
= \frac{P_{ia}(-h\hat{\mathbf{e}})-P_{ia}(h\hat{\mathbf{e}})}{2h} + O(h^2),
\qquad H_{kia}^{\hat{\mathbf{e}}} = \sqrt{\frac{8\pi}{N\Omega}}\,(D_{ia}^{\hat{\mathbf{e}}})^* .
```

Appending $`H`$ to $`U_0`$ gives the Schur-complement dRPA increment $`\log(1 + a - b^\dagger(I+C)^{-1}b) - a`$ (matching the full augmented log determinant to `1.12e-16 Ha/cell` across all 6 step checks in [`benchmarks/q0_steps.csv`](benchmarks/q0_steps.csv)), paired with the non-monopole EXX curvature shift $`\delta E_x`$ (leaving the Ewald monopole intact) and the $`\delta T + \delta K`$ SOSEX optical terms.

Si `a = 5.44 Å` (`312` uniform points, [`benchmarks/q0.csv`](benchmarks/q0.csv), [`benchmarks/q0_predictions.csv`](benchmarks/q0_predictions.csv), meV/atom):

| Mesh | EXX shift | dRPA shift | SOSEX $`\delta T`$ | SOSEX $`\delta K`$ |
|---|---:|---:|---:|---:|
| 2³ | +2797.79 | −2136.99 | −2.835 | +75.285 |
| 3³ | +504.20 | −352.00 | +0.423 | +9.776 |
| 4³ | +158.16 | −102.93 | +0.582 | +3.355 |
| 5³ | +67.51 | −41.71 | +0.450 | +1.653 |

`3³,4³ → 5³` held-out prediction errors at `5.44 Å` (meV/atom):

| Fit | Added terms | EXX | Rest | dRPA | SOSEX | Total |
|---|---|---:|---:|---:|---:|---:|
| 312 | None | −17.369 | −11.273 | +12.267 | −0.016 | **−16.391** |
| 312 | dRPA only | −17.369 | −11.273 | +39.752 | −0.016 | +11.094 |
| 312 | EXX + dRPA | −49.935 | −11.273 | +39.752 | −0.016 | −21.472 |
| 312 | All (EXX + dRPA + SOSEX) | −49.935 | −11.273 | +39.752 | −0.412 | **−21.868** |
| 156 | None | −17.369 | −11.273 | +12.132 | +0.159 | −16.351 |
| 156 | All (EXX + dRPA + SOSEX) | −49.935 | −11.273 | +39.617 | −0.214 | −21.805 |

On coarse meshes (`Si 2³` dielectric constant `49.75` vs. `17.03` on `5³`), holding the optical limit constant over the entire $`1/N_k`$ cell over-weights coarse grids (five-volume EOS fits in [`benchmarks/q0_eos.csv`](benchmarks/q0_eos.csv), and four-crystal `2³,3³ → 4³` checks in [`benchmarks/q0.csv`](benchmarks/q0.csv) show LiH/MgO adjacent-mesh changes shrink while Si/BN/SiC grow). True finite-size removal requires radial/submesh integration inside the missing cell rather than a single constant optical point.

## Reproduction

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
ruff check
ruff format --check
python -m pytest -qs
python -m benchmarks.open_molecules
python -m benchmarks.open_crystal
python -m kisdf_rccd.eos 5.44 5 6 0 0.01 25 --weighted-fit --q0
```
