# Quantum Embedding on Unified k-ISDF Factors (Tesla V100 Report)

This report documents the unified integration and Tesla V100 validation of three quantum embedding methods built on top of the repository's shared k-ISDF factor engine ([`kisdf_rccd/isdf.py`](kisdf_rccd/isdf.py)):

1. **Part I — WFT-in-dRPA(SOSEX)** ([`embedding.py`](kisdf_rccd/embedding.py), [`embedding_integrals.py`](kisdf_rccd/embedding_integrals.py), [`embedding_solvers.py`](kisdf_rccd/embedding_solvers.py)): Spin-resolved DMET and MP2/dRPA bath natural orbital (BNO) local wavefunction corrections on top of dRPA or dRPA + SOSEX.
2. **Part II — Constrained RPA (`cRPA`)** ([`crpa.py`](kisdf_rccd/crpa.py)): $`O(P^3)`$ Cholesky frequency-dependent screened local interactions $`W_r(i\omega)`$ without inverting $`V_q`$, using gauge-invariant degenerate-band projectors and frequency-even Dyson solves.
3. **Part III — GPU Periodic DMET** ([`gpu_dmet.py`](kisdf_rccd/gpu_dmet.py)): End-to-end CuPy localization, Schmidt bath construction, all-pair k-ISDF integral contraction without $`k`$-triple tables, and global chemical-potential charge matching.

All three tracks share a single `Factors.build(..., all_pairs=True, targets=...)` fitting engine, leaving all 16 baseline `RHF/UHF/KRHF/KUHF` NumPy/CuPy default and weighted paths elementwise unchanged. The complete V100 suite passes **156 tests (0 failures, 0 skips)** in `192.82 s` on a single 16 GiB Tesla V100-SXM2 at the [Open-SAI cluster](https://www.open-sai.com/?lang=en-US), with both `ruff check` and `ruff format --check` clean.

Prior baseline reports remain archived at their commits:
- [Open-shell (UHF/UKS/KUHF/KUKS), frozen core, and $`q\to 0`$ optical-limit study (`6b68308`)](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/6b68308569400257352b3a467a93dadbc585cb1e/REPORT.md)
- [Batched cuFFT SOSEX, multi-material sweep, and MgO conditioning guard (`f018c4e`)](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/f018c4efc7d72d02cdb87bffee1598bfca308bfe/REPORT.md)
- [Inverse-gap fitting, Gram bounds, k-FFT GPU build, and V100 FP16 Tensor Core study (`421b333`)](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md)

---

## Part I. WFT-in-dRPA(SOSEX) (`embedding*.py`)

### Formulation and edge-case verification

[`Fragment`](kisdf_rccd/embedding.py) takes zero-based symmetric Löwdin AO indices and builds the minimal spin-resolved Schmidt space $`\mathcal C_\sigma = \mathrm{span}\{D_\sigma F, (I-D_\sigma)F\}`$ in the real Born–von Kármán supercell (cutoff $`10^{-10}`$), optionally expanded with MP2-BNOs or quasiboson dRPA-BNOs. Local integrals use molecular AO-to-MO transforms or all-pair periodic k-ISDF (`all_pairs=True`), and the embedded Hamiltonian subtracts active Hartree and exchange once from the full reference EXX Fock operator so both WFT and ring solvers share the exact same determinant and active two-body tensor:

```math
E_{\mathrm{emb}}^{L}=E_{\mathrm{EXX}}+E_{\mathrm{corr,full}}^{L}
+\sum_F\left(E_{\mathrm{corr},F}^{\mathrm{WFT}}-E_{\mathrm{corr},F}^{L}\right),
\qquad L\in\{\mathrm{dRPA},\,\mathrm{dRPA+SOSEX}\}.
```

Projected FCI extracts singles and full doubles directly via reference-to-CI transition densities (`trans_rdm12s`), and `CCSD(T)` counts spin-allowed excitations before invoking `(T)` (freezing filled spectator spins in the Fock operator when another spin carries $`\ge 3`$ excitations). On `HeH` (1 Å, STO-3G, UHF `(2, 1)` with zero $`\alpha`$ virtuals), all six combinations of `CCSD`, `CCSD(T)`, and `FCI` (projected and unprojected) match PySCF FCI to `0 Ha`; a `(6, 3)` filled-spin triples test matches `GCCSD(T)` accurately.

### Molecular dissociation benchmarks

Across all 84 molecular points ([`benchmarks/embedding_molecules.csv`](benchmarks/embedding_molecules.csv), [`benchmarks/embedding_oxygen.csv`](benchmarks/embedding_oxygen.csv)), full-space total energies agree with PySCF references to **`<= 5.69e-14 Ha`**. For neutral O₂ dissociation on PBE/`def2-SVP` orbitals (full same-orbital `CCSD(T)` reference: `4.71608 eV` vs. `4.71847 eV` with HF orbitals; fragment = four Löwdin functions on the first oxygen):

| PBE orbitals (`def2-SVP`) | dRPA (eV) | dRPA + SOSEX (eV) | CCSD(T) in dRPA (eV) | CCSD(T) in dRPA + SOSEX (eV) |
|---|---:|---:|---:|---:|
| Minimal DMET | 4.50787 | 3.91308 | 5.11477 | 3.95633 |
| BNO 0.01 | 4.50787 | 3.91308 | 4.24869 | 4.60704 |
| BNO 0.001 | 4.50787 | 3.91308 | 4.35617 | **4.74503** |
| BNO 0.0001 | 4.50787 | 3.91308 | 4.72988 | 4.70440 |
| Full space | 4.50787 | 3.91308 | 4.71608 | 4.71608 |

Pure `dRPA + SOSEX` underbinds O₂ by `−0.80300 eV` (SOSEX shifts binding by `−0.59479 eV`); embedding `CCSD(T)` at BNO threshold `0.001` reduces the error to **`+0.02894 eV`**. On stretched H₆ (`RHF/STO-3G`, `1.80 Å`), full `CCSD(T)` itself falls `53.91 mHa` below FCI, illustrating solver-level multireference error that bath expansion cannot remove.

![Molecular errors against full CCSD(T)](benchmarks/embedding_molecules.png)

### Periodic solid benchmarks (2³ and 3³)

[All 32 periodic points](benchmarks/embedding_periodic.csv) use two-atom primitive cells, GTH-PBE/GTH-SZV, KRHF/FFTDF (`exxdiv=None`), and 96 all-pair interpolation points (`17³` grid for LiH, `21³` for Si, `27³` for BN and SiC). Signed errors below are in **meV/atom** relative to independent full-periodic `FFTDF KCCSD` ([`benchmarks/embedding_reference.py`](benchmarks/embedding_reference.py)); wall times exclude the shared SCF:

| Solid | Bath | Occ / Virt | Cluster only | In dRPA | In dRPA + SOSEX | Embedded (s) | KCCSD (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| LiH | DMET | 3 / 3 | +10.75 | −14.22 | −1.91 | 3.07 | 22.72 |
| LiH | 0.0003 | 5 / 6 | +5.46 | −5.05 | +0.02 | 3.10 | 22.72 |
| Si | DMET | 8 / 8 | +347.63 | −49.15 | +75.49 | 1.95 | 27.05 |
| Si | 0.002 | 23 / 21 | +50.28 | −30.37 | −8.82 | 6.88 | 27.05 |
| BN | DMET | 8 / 8 | +402.60 | −42.74 | +82.85 | 4.36 | 58.90 |
| BN | 0.002 | 16 / 17 | +150.36 | −43.13 | +9.71 | 5.40 | 58.90 |
| SiC | DMET | 8 / 8 | +404.24 | −51.24 | +78.60 | 6.07 | 51.39 |
| SiC | 0.002 | 19 / 19 | +75.87 | −42.36 | −12.98 | 8.28 | 51.39 |

Across the four crystals, minimal-bath MAE drops from **291.30 meV/atom** (cluster-only projected `CCSD(T)`) to **39.34 meV/atom** (`in dRPA`) and **59.71 meV/atom** (`in dRPA + SOSEX`), while the first BNO expansion brings `in dRPA + SOSEX` down to **7.88 meV/atom** (**3×–11× faster** than `KCCSD`). At wider baths the apparent MAE against `KCCSD` rebounds (`27.19 meV/atom`) because full-space controls ([`benchmarks/embedding_limits.csv`](benchmarks/embedding_limits.csv)) confirm a `−35.7` to `−47.1 meV/atom` `(T)` contribution on top of `CCSD` (`+0.28` to `−1.95 meV/atom` finite-rank fit shift; subtraction residual `<= 1.22e-15 Ha/cell`).

![Periodic errors against full FFTDF KCCSD](benchmarks/embedding_periodic.png)

---

## Part II. Constrained RPA on k-ISDF Factors (`crpa.py`)

### Gauge-invariant degenerate projection and reciprocal Dyson solve

[`LocalSpace.from_mf`](kisdf_rccd/crpa.py) symmetrically orthonormalizes local AO trial orbitals per $`k`$-point and builds band populations from $`B_{kn,p} = \langle \psi_{kn} | L_{kp}\rangle`$. Within each degenerate manifold (identical occupation and adjacent energy gap $`\le 10^{-9}`$ Ha), `_projector` diagonalizes $`BB^\dagger`$ and rotates the degenerate orbital samples into the projector eigenbasis (`BandWeights`). In [`interactions`](kisdf_rccd/crpa.py), forward ($`q`$) and reverse ($`-q`$) polarizations are averaged in the same Coulomb root basis before solving the Cholesky Dyson system $`(I + \Pi_r^{\mathrm{even}})^{-1}`$:

```math
V_q = C_q C_q^\dagger, \qquad
B B^\dagger = I + \Pi_r^{\mathrm{even}}(q, i\omega), \qquad
Y = B^{-1} C_q^\dagger, \qquad
W_r(q, i\omega) = Y^\dagger Y.
```

Each transfer and frequency costs $`O(P^3)`$ and never inverts $`V_q`$. When no OV transitions exist (e.g., `He/STO-3G` with local targets), `Factors.build(..., targets=...)` preserves the bare interaction limit (`W - V = 0 Ha`). On a 3-point mesh rotating a degenerate virtual pair at $`-k`$, the explicit and separable (`separate=True`) gauge errors are `0 Ha` and `3.47e-18 Ha` respectively; on 2³ MgO (`256` weighted points), $`|W_{0011}-W_{1100}|`$ is `2.54e-30 eV` (maximum swap residual across all 81 tensor components: `2.59e-14 eV`).

### Exact limits and full-grid FFTDF comparison

On 2³ Si (`P=128`, [`benchmarks/crpa_limits.csv`](benchmarks/crpa_limits.csv)), empty-window cRPA matches full dRPA (`0 Ha` diff) and full-window cRPA returns bare $`V`$ (`0 Ha` diff); an independent unsymmetrized solve of $`(I+V\chi)W=V`$ agrees to `8.49e-15` relative Frobenius norm.

Against an independent transition-space full-grid `FFTDF cRPA` reference on 2³ Si, BN, SiC, and MgO (GTH-DZVP, 21³ grid, local p-shell on the second atom; [`benchmarks/crpa_convergence.csv`](benchmarks/crpa_convergence.csv), [`benchmarks/crpa_tensors.csv`](benchmarks/crpa_tensors.csv)), maximum absolute errors across all four solids in **meV** are:

| Points | U plain | U weighted | J plain | J weighted | Max W plain | Max W weighted |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2437.30 | 2370.57 | 262.05 | 260.30 | 2502.83 | 2440.03 |
| 128 | 702.92 | 459.55 | 22.33 | 19.88 | 715.15 | 475.27 |
| 192 | 134.53 | 59.57 | 11.77 | 13.25 | 135.69 | 60.17 |
| 256 | 2.241 | 0.862 | 0.391 | 0.214 | 2.714 | 1.199 |
| 384 | 0.528 | 0.325 | 0.022 | 0.031 | 0.655 | **0.385** |

### Frequency dispersion and static downfolding limitation

Static and imaginary-frequency screening across 2³–4³ crystals (`P=256`, weighted) and isolated triplet O₂ (`UHF/def2-SVP`, `P=259`; [`benchmarks/crpa_spectra.csv`](benchmarks/crpa_spectra.csv)) in **eV**:

| Target | Mesh | Bare $`U`$ | Full RPA $`U(0)`$ | cRPA $`U(0)`$ | $`J(0)`$ | Reduction | $`U(i0.5)`$ | $`U(i2)`$ | $`U(i10)`$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Si 3p | 4³ | 7.220 | 2.125 | 2.224 | 0.386 | 69.2% | 4.309 | 6.733 | 7.198 |
| BN N 2p | 4³ | 14.783 | 5.555 | 5.677 | 0.782 | 61.6% | 7.160 | 12.034 | 14.594 |
| SiC C 2p | 4³ | 12.120 | 3.936 | 4.030 | 0.611 | 66.8% | 6.118 | 10.530 | 12.030 |
| MgO O 2p | 4³ | 17.938 | 6.798 | 6.910 | 0.904 | 61.5% | 9.362 | 14.902 | 17.698 |
| O₂ 2p (UHF) | mol | 31.214 | 20.927 | 21.196 | 1.491 | 32.1% | 21.868 | 25.647 | 30.633 |

However, substituting static $`W_r(0)`$ into a normal-ordered fixed-Fock active-space FCI across ten H₂/LiH bond lengths and active spaces (`RHF/6-31G`; [`benchmarks/crpa_embedding.csv`](benchmarks/crpa_embedding.csv)) increases ground-state MAE vs. full `CCSD(T)` from **450.8 to 528.2 meV** and singlet–triplet gap MAE vs. spin-flip `EOM-CCSD` from **473.9 to 622.5 meV**. Static screening without a dynamical self-energy weakens active correlation; use this module for frequency-dependent model interactions rather than static fixed-Fock molecular FCI.

---

## Part III. GPU Periodic DMET (`gpu_dmet.py`)

### Integral contraction without k-triple tables

[`gpu_dmet`](kisdf_rccd/gpu_dmet.py) executes Löwdin / meta-Löwdin localization, Schmidt baths (validating complete non-overlapping primitive-cell tilings whenever `target` charge matching is requested), all-pair k-ISDF fitting, and local contractions on CuPy:

```math
L_{q,I,pr}=\frac{1}{\sqrt{N_k}}\sum_k A_{k,Ip}^* A_{k+q,Ir},
\qquad
(pr|st)=\sum_q \left[L_q^\dagger V_q L_q\right]_{rp,st}.
```

The small impurity Hamiltonians run in PySCF (`RHF`/`MP2`/`CCSD`) with `brentq` global chemical-potential matching.

### Accuracy, charge matching, dense meshes, and supercell scaling

At 24 points/AO on 2³–3³ meshes (`GTH-SZV`, `13³` integral grid; [`benchmarks/dmet.csv`](benchmarks/dmet.csv)), uniform / weighted errors are:

| Cell | Mesh | Max ERI (µHa) | MP2 (meV/atom) | CCSD (meV/atom) | CCSD incl. fitted HF (meV/atom) |
|---|---:|---:|---:|---:|---:|
| Si | 2³ | 2.35 / 4.82 | +0.0078 / +0.0019 | +0.0047 / −0.0009 | −0.032 / −0.075 |
| Si | 3³ | 10.9 / 20.4 | +0.0115 / −0.0009 | −0.0009 / −0.0231 | −0.464 / −0.869 |
| LiH | 2³ | 39.6 / 39.6 | −0.0013 / +0.0002 | −0.0013 / +0.0002 | −0.260 / −0.275 |
| LiH | 3³ | 27.1 / 34.1 | −0.0201 / −0.0042 | −0.0160 / −0.0033 | +0.462 / +0.563 |
| BN | 2³ | 8.20 / 9.37 | +0.0031 / +0.0033 | +0.0057 / +0.0059 | +0.074 / +0.064 |
| BN | 3³ | 23.9 / 31.8 | −0.0120 / −0.0074 | +0.0009 / +0.0127 | +0.141 / +0.385 |

All 18 charge-matching solves ([`benchmarks/dmet_charge.csv`](benchmarks/dmet_charge.csv)) converge within `4.1e-12` electrons (fixed-HF CCSD shifts `0.0004–0.0060 meV/atom`; fitted-HF shifts `−0.005` to `−0.306 meV/atom`).

![Integral and energy convergence for Si, LiH and BN](benchmarks/dmet_convergence.png)

On dense meshes (`P=128` uniform, both atomic fragments, wall time in **ms** on one node with 4 CPU threads and 1 Tesla V100):

| Cell | Mesh | CPU `FFTDF` | GPU Fit | GPU Transform | GPU HF | CPU CCSD | `FFTDF` / (Fit + Transform) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Si | 2³ | 360 | 148 | 4.23 | 5.89 | 136 | 2.37× |
| Si | 3³ | 1,619 | 175 | 4.70 | 5.98 | 133 | 9.03× |
| Si | 4³ | 4,797 | 287 | 5.78 | 6.29 | 141 | 16.41× |
| Si | 5³ | 12,470 | 436 | 8.33 | 9.03 | 130 | **28.04×** |
| BN | 4³ | 6,759 | 326 | 6.62 | 6.06 | 124 | 20.32× |
| BN | 5³ | 16,255 | 459 | 8.50 | 8.28 | 143 | **34.78×** |

On explicit Γ-point Si supercells up to 64 atoms ([`benchmarks/dmet_gamma.csv`](benchmarks/dmet_gamma.csv), `P=4×N_AO`), GPU fit + transform completes in `2.47 s` at 64 atoms (`6.81 GiB` peak CuPy pool) vs. `243.5 s` for PySCF `GDF` (`4.30 GiB` RSS, no OOM) and `0.842 s` for single-fragment `FFTDF`.

### Mixed-precision local contraction GEMMs

For a 4-Si fragment in a 16-atom Γ cell (`32` embedded orbitals, `1,024` pair columns; [`benchmarks/dmet_precision.csv`](benchmarks/dmet_precision.csv)), varying precision only on the two local GEMMs ($`V L`$ and $`L^\dagger (V L)`$):

| Points | FP64 (ms) | FP32 (ms) | FP16 1 / 2 / 3 slices (ms) | FP32 CCSD Δ (meV/atom) | FP16 1 / 2 / 3 Δ (meV/atom) |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.156 | 0.104 | 0.192 / 0.546 / 0.986 | −0.00267 | −3.090 / +0.070 / +0.070 |
| 512 | 0.325 | 0.174 | 0.189 / 0.575 / 0.936 | −0.00021 | −1.191 / +0.155 / +0.155 |
| 1024 | 0.897 | 0.436 | 0.220 / 0.666 / 1.196 | +0.00017 | +0.058 / +0.276 / +0.276 |

FP32 delivers **1.50×–2.06×** speedup with **`<= 0.0027 meV/atom`** shift across all three sizes, whereas 1-slice FP16 Tensor Core reaches **4.09×** (`19.57 TFLOP/s`) at `P=1024` at the cost of `1.19–3.09 meV/atom` shifts at smaller `P`.

![Contraction time and absolute CCSD shift by precision](benchmarks/dmet_precision.png)

---

## Reproduction

All V100 benchmarks and the unified 156-test regression ran on a single 16 GiB Tesla V100-SXM2 on the [Open-SAI cluster](https://www.open-sai.com/?lang=en-US) with CUDA 12.4, CuPy 13.6.0, and PySCF 2.15.1.

```bash
python -m pip install -e '.[test,cuda12,plots]'
OMP_NUM_THREADS=4 python -m pytest -q -rs --tb=short
ruff check
ruff format --check

# Part I: WFT-in-dRPA(SOSEX)
python -m benchmarks.embedding_collect results

# Part II: k-ISDF cRPA
python -m benchmarks.crpa limits
python -m benchmarks.crpa convergence
python -m benchmarks.crpa spectra
python -m benchmarks.crpa embedding

# Part III: GPU Periodic DMET
python -m benchmarks.dmet Si 2
python -m benchmarks.dmet_supercell 16 --gdf
python -m benchmarks.dmet_precision
python -m benchmarks.dmet_plots --collect results
```
