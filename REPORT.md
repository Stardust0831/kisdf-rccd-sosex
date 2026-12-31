# Batched SOSEX and physical convergence on a Tesla V100

On Si 5³/104, batching cuts the FP64 post-fit time from 49.30 to 28.40 s (1.736×). On 4³/104 the FP64 total increases by 4.2%. **Time reversal alone cannot halve the displacement sum.** Exact pairing requires a stronger verified condition. Use FP64 for MgO, where opposing shells are hundreds of times larger than their sum. For Si, halving the fit to 156 weighted points preserves the shape of each finite-mesh EOS within 0.742 meV/atom but leaves the 5³ prediction error near −16.4 meV/atom.

The [original study at 421b333](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md) covers CPU comparisons, point selection, Gram bounds and Tensor Core experiments. The new runs used one 16 GiB Tesla V100-SXM2 per case with CUDA 12.4.1, Python 3.12, CuPy 13.6.0, PySCF 2.15.1, NumPy 2.5.5 and SciPy 1.18.1. Only the unweighted 312-point EOS series comes from the archived data. Every primitive cell contains two atoms, so $1$ Ha/cell gives $27211.386/2 = 13605.693$ meV/atom.

## Which displacements can be paired?

Let $N$ be the number of k points. The [exchange contraction](kisdf_rccd/sosex.py) expands only the first occupied propagator, with $O_t(k)=\sum_R e^{ik\cdot R}\widehat O_t(R)$ and $\widehat O_t(R)=N^{-1}\sum_h e^{-ih\cdot R}O_t(h)$. Wave vectors include the reciprocal lattice factor. Define

$$
F(h,k,l,q) =
\sum_{t,u,I,J,P,S}
 O_t(h)_{IP} A_t(k+q)_{SI}
 O_u(l)_{SJ} A_u(l+q)_{JP}
 V(-k-l-q)_{PS}^{*} Z(q)_{tI,uJ},
$$

where $V=2\,\mathrm{kernel}/N$. The complex term and the reported energy are

$$
C_R=-\frac{1}{4N^2}\sum_{h,k,l,q}e^{i(k-h)\cdot R}F(h,k,l,q),
\qquad E_R=\Re C_R .
$$

The Fourier phase gives three distinct cases.

* **Real tensors at each momentum.** $F^*=F$, hence $C_{-R}=C_R^*$. Real orbitals alone leave the kernel and core conditions to check.
* **Even tensors.** Reversing all four momenta gives $F(-h,-k,-l,-q)=F(h,k,l,q)$ and thus $C_{-R}=C_R$. The same proof works with a common permutation of all point labels provided it maps every tensor to its inverted partner. The implementation checks the identity permutation.
* **Time reversal.** Here $F(-h,-k,-l,-q)=F(h,k,l,q)^*$. Reversing all momenta in $C_R^*$ restores the original phase, proving $C_R^*=C_R$ separately for each $R$. No equality between opposite displacements follows. Hermiticity can exchange the two occupied lines, moving the Fourier restriction to the other line.

[Explicit DFT tests](tests/test_sosex.py) use a five-point chain, seed 456, three points, two occupied and three virtual orbitals and shared times 0 and 0.65. The time-reversal case conjugates both orbital sets and the kernel on negative momenta, sets the origin real and solves for the cores. The cores obey time reversal to within $10^{-13}$. These are individual signed energies in Ha/cell.

| Input | $E_{+1}$ | $E_{-1}$ | Pair |
|---|---:|---:|---|
| Independent complex | 0.000749543684411 | 0.000766306520581 | No |
| Time reversal | 0.000094126922515 | 0.000091411428841 | No |
| All real | 0.000275922415512 | 0.000275922415512 | Yes |
| Even in momentum | 0.000574227397297 | 0.000574227397297 | Yes |

The time-reversal counterexample differs by $2.7155\times10^{-6}$ Ha/cell. The code checks the actual propagators, scaled kernel and cores with exact comparisons before casting or transforming them. It combines partners of the same wrapped maximum-norm radius. For mesh lengths $n_j$, $s=\prod_j\gcd(n_j,2)$ displacements are self-inverse. They carry weight one and all other representatives carry weight two, giving $(N+s)/2$ evaluations. This gives 14, 36 and 63 representatives on eligible 3³, 4³ and 5³ meshes. Both cutoff bounds still use the complete occupied spectrum. The crystal benchmarks use all displacements.

## CUDA implementation and timing

The earlier implementation rolls two grids per displacement and repeatedly performs short strided FFTs. The new path gathers shifts for up to four displacements and batches the point blocks with them. On meshes of at most 27 k points an interleaved transform writes GEMM input directly. Larger transforms use contiguous trailing mesh dimensions and in-place cuFFT. cuBLAS GEAM writes the transposed layout once. The narrow occupied projection uses FP64 in both modes. Reducing contiguous point and orbital axes before momentum avoids a general tensor contraction for each pair of times.

The default workspace target is the smaller of 2 GiB and a third of available device memory, including reusable CuPy pool blocks and respecting the pool limit. Set `workspace_bytes` on `shells` or `exchange` to lower the target. The estimate includes both shifted lines and scratch storage, with a minimum of one displacement and one point. Inputs, allocator overhead and cached plans are additional. CPU workers retain their original point blocking. In FP64 the first batch also estimates rounding sensitivity from $P\epsilon\sum_R |E_R|$ over that batch. Above $10^{-13}$ Ha the calculation retains the serial sum order within the available point budget. This heuristic protects highly cancelling shells such as MgO. It does not certify roundoff or alter the truncation bounds.

Each [pair](benchmarks/paired.py) shares a frozen fit, process, GPU, two time nodes, `s_tol=1e-10`, `bounds="gram"` and full shells. The pristine `421b333` package supplies the old exchange code. The Galerkin solver is unchanged. Total seconds include one synchronized solve, preparation, bounds and all shell energies after warm-up, with plan caches cleared for each version. SCF and fitting are excluded. A second run brackets inner FFT and matrix multiply calls with CUDA events and records maximum live CuPy pool allocations, including factors and plan workspace. GEAM, elementwise products and reductions contribute to total time. Timings are single runs, so small differences near unity should be interpreted cautiously.

### Silicon

Each cell shows old → new. The last two columns give absolute SOSEX differences at the **same FFT precision**. Point selection and fitting are unweighted. Speedup is old total divided by new total.

| Mesh / P | FFT bits | Total s | FFT s | GEMM s | Live MiB | Speedup | Δ Ha/cell | Δ meV/atom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3³ / 104 | 64 | 1.564 → 1.452 | 0.792 → 0.715 | 0.212 → 0.193 | 145.3 → 634.7 | 1.077× | 1.39e-17 | 1.89e-13 |
| 3³ / 104 | 32 | 1.320 → 1.275 | 0.450 → 0.443 | 0.359 → 0.337 | 106.4 → 1249.3 | 1.036× | 0 | 0 |
| 4³ / 104 | 64 | 7.293 → 7.601 | 4.081 → 3.233 | 1.197 → 1.067 | 250.3 → 1161.1 | 0.959× | 5.55e-17 | 7.55e-13 |
| 4³ / 104 | 32 | 6.584 → 5.736 | 2.858 → 1.629 | 2.042 → 1.900 | 214.2 → 1323.7 | 1.148× | 2.78e-17 | 3.78e-13 |
| 4³ / 208 | 64 | 58.854 → 54.678 | 34.907 → 25.919 | 12.305 → 8.484 | 851.2 → 1541.6 | 1.076× | 1.11e-16 | 1.51e-12 |
| 4³ / 208 | 32 | 49.404 → 39.744 | 22.017 → 13.031 | 19.359 → 15.159 | 851.2 → 1515.2 | 1.243× | 1.39e-17 | 1.89e-13 |
| 5³ / 48 | 64 | 5.356 → 3.925 | 3.220 → 1.321 | 0.517 → 0.425 | 144.9 → 1046.3 | 1.365× | 1.39e-17 | 1.89e-13 |
| 5³ / 48 | 32 | 3.863 → 3.104 | 1.482 → 0.652 | 0.845 → 0.741 | 107.3 → 1225.5 | 1.245× | 2.78e-17 | 3.78e-13 |
| 5³ / 104 | 64 | 49.303 → 28.400 | 36.048 → 13.408 | 6.433 → 4.017 | 418.2 → 1240.6 | 1.736× | 0 | 0 |
| 5³ / 104 | 32 | 30.413 → 20.605 | 16.693 → 6.566 | 9.808 → 7.172 | 418.2 → 1402.5 | 1.476× | 1.39e-17 | 1.89e-13 |

Across all 13 FP64 pairs, the maximum differences were 4e-15 Ha/cell for total SOSEX and 5.55e-15 Ha/cell for any shell. The Gram and triangle bounds agreed exactly. The [26 paired rows](benchmarks/displacement_pairs.csv) give the two shell vectors, per-stage timings, FFT call counts and the separate change from using FP32.

The largest gain is at 5³/104 FP64. Inner FFT time falls by 22.64 s and the live pool grows by 822.4 MiB. At 4³/104 FP64 the FFT and GEMM savings total 0.98 s, while the remaining time grows by about 1.29 s. This includes shifting, transposition, reduction, allocation and host overhead. Only the two instrumented components can be assigned individually. The larger workspace and the changed data layout therefore pay off unevenly.

## Shared Laplace nodes in silicon

These diamond Si calculations use $a=5.431$ Å, GTH-DZVP on PBE/GTH-PBE orbitals, four occupied and 22 virtual bands, a 21³ real-space grid, SCF tolerance $10^{-9}$ Ha, uniform point selection and `weighted_fit=True`. The [node scan](benchmarks/laplace.py) uses the default shared grid (zero plus a geometric sequence from $2/\Delta_{\max}$ to $4/\Delta_{\min}$), FP64, `bounds="gram"` and all shells. Each time includes the same post-fit stages as above. Different node counts use the same overlap threshold. The grids are not nested.

The [dense references](benchmarks/dense_references.csv) come from [direct transition-space solves](benchmarks/fft_reference.py). At 2³, $P=0$ denotes full-grid FFTDF with no point fit or node projection. Direct and exchanged pair densities use every grid point, with the virtual orbital conjugated for the crossed pair. Every momentum is self-inverse here. The Si reference is −0.283469545216 dRPA and +0.100381087950 SOSEX in Ha/cell. At 3³ and 4³ the common comparator is the dense **weighted 208-point fit** on that mesh. Those errors describe convergence within the chosen basis of point products. Full-grid accuracy on the larger meshes remains unknown.

Each entry gives signed error in $E_{\rm dRPA}+E_{\rm SOSEX}$ in meV/atom followed by elapsed seconds. Bold entries are Pareto-optimal within the mesh by absolute total error and time. The [36-row CSV](benchmarks/laplace_convergence.csv) also compares each row against its **own** dense fit to isolate node and rank errors. It separates dRPA and SOSEX, mean rank, solve, preparation with bounds and shell time.

| Mesh / P | m = 2 | m = 4 | m = 6 | m = 8 |
|---|---:|---:|---:|---:|
| 2³ / 104 | **+4.19356 / 0.24** | -8.22270 / 0.53 | -7.07178 / 0.95 | -7.07271 / 1.52 |
| 2³ / 156 | +9.54000 / 0.50 | **-1.30716 / 1.28** | **-0.68856 / 2.52** | -0.69247 / 4.14 |
| 2³ / 208 | +8.14922 / 0.89 | **-0.51682 / 2.59** | **-0.24788 / 5.27** | -0.25027 / 9.00 |
| 3³ / 104 | **-11.95050 / 1.48** | -10.71622 / 4.50 | -7.71264 / 8.55 | -7.67726 / 14.26 |
| 3³ / 156 | **-5.48143 / 4.09** | -3.54508 / 13.00 | **-0.89761 / 26.78** | **-0.86794 / 45.33** |
| 3³ / 208 | **-3.15386 / 8.98** | -2.09327 / 29.85 | **-0.02210 / 65.05** | **-0.00008 / 109.03** |
| 4³ / 104 | **-14.09488 / 7.62** | -9.39186 / 23.75 | **-6.20979 / 49.23** | -6.16963 / 84.45 |
| 4³ / 156 | **-8.80366 / 23.42** | **-3.68623 / 76.46** | **-0.81732 / 160.37** | **-0.78381 / 275.93** |
| 4³ / 208 | -6.55532 / 54.59 | -2.38948 / 180.65 | **-0.02567 / 380.55** | **-0.00014 / 654.31** |

Maximum absolute deviations from each fit's own dense solution across all nine Si combinations (meV/atom)

| Nodes | dRPA | SOSEX | Total |
|---:|---:|---:|---:|
| 2 | 22.887394 | 20.010668 | 11.266542 |
| 4 | 2.146044 | 5.368464 | 3.222420 |
| 6 | 0.003777 | 0.044125 | 0.040348 |
| 8 | 0.000152 | 0.000531 | 0.000416 |

Six nodes bring the total within 0.041 meV/atom of the dense solution for each fitted interaction. At 4³/208, going to eight nodes costs another 273.76 s to reduce that absolute difference from 0.02567 to 0.00014 meV/atom. The 2³/208 FFTDF discrepancy stays close to 0.25 meV/atom even with eight nodes. Point fitting then limits accuracy. At 2³/104 the apparently better two-node total comes from cancellation between errors, so a Pareto entry alone cannot establish convergence.

## Four materials

GTH-PBE pseudopotentials, GTH-DZVP orbitals, restricted PBE, a 21³ real-space grid and a Γ-centered mesh are common to all cases. The two-atom fcc cells use conventional lattice parameters of 4.083 Å for rocksalt LiH, 3.615 Å for zincblende BN, 4.360 Å for 3C SiC and 4.212 Å for rocksalt MgO. These are fixed test geometries. The fits use uniform point selection, `weighted_fit=True` and full shells with Gram bounds.

The [96 accuracy measurements](benchmarks/materials_accuracy.csv) span both precisions, three point counts and four node counts on 2³. The table gives signed errors relative to full-grid FFTDF in meV/atom at P = 208 and m = 8.

| Crystal | dRPA | SOSEX FP64 | SOSEX FP32 | Total FP64 | Total FP32 |
|---|---:|---:|---:|---:|---:|
| LiH | +0.00147 | -0.00029 | -0.00055 | +0.00119 | +0.00092 |
| BN | +0.42843 | -0.00713 | -0.00711 | +0.42130 | +0.42132 |
| SiC | -0.13378 | +0.00873 | +0.00876 | -0.12505 | -0.12502 |
| MgO | -0.94232 | -5.80647 | -402.62025 | -6.74879 | -403.56257 |

Same-GPU timings below use P = 104 and m = 2. The last column isolates the precision change in the new implementation. Both speedup columns compare to the baseline at equal precision.

| Crystal | Mesh | FP64 old → new s | Speedup | FP32 old → new s | Speedup | FP32 − FP64 meV/atom |
|---|---:|---:|---:|---:|---:|---:|
| LiH | 3³ | 1.554 → 1.459 | 1.065× | 1.311 → 1.253 | 1.046× | +0.97041 |
| LiH | 4³ | 7.132 → 7.524 | 0.948× | 6.486 → 5.628 | 1.152× | -0.070975 |
| BN | 3³ | 1.595 → 1.460 | 1.092× | 1.335 → 1.288 | 1.037× | +0.00060121 |
| BN | 4³ | 7.255 → 7.608 | 0.954× | 6.593 → 5.726 | 1.151× | -0.001393 |
| SiC | 3³ | 1.585 → 1.455 | 1.089× | 1.348 → 1.281 | 1.052× | +0.00075735 |
| SiC | 4³ | 7.215 → 7.579 | 0.952× | 6.575 → 5.710 | 1.152× | -0.00072326 |
| MgO | 3³ | 1.582 → 1.777 | 0.890× | 1.339 → 1.285 | 1.042× | +8508.4 |
| MgO | 4³ | 7.351 → 7.768 | 0.946× | 6.702 → 5.779 | 1.160× | +74907 |

**Precision limit.** At 3³/104, FP64 MgO has +131.785 and −131.672 Ha/cell in its first two shells, leaving +0.112855 Ha/cell. Both versions give about +0.738207 Ha/cell in FP32. The disagreement with FP64 is present in the baseline. FP64 uses the conservative reduction path here, which also explains the extra cost of its initial batch. On 2³/156 with two nodes the MgO FP32 error even exceeds 500,000 meV/atom. Keep FP64 for this material and converge the fit further. LiH also needs an explicit precision check at low point counts. A Gram bound only covers the error from omitting displacements.

## Finite size and silicon EOS

This comparison uses the [original five volumes](benchmarks/si_eos.csv), $a=$ 5.350, 5.395, 5.440, 5.530 and 5.620 Å. Each of the [20 weighted calculations](benchmarks/si_eos_weighted.csv) reconverges PBE on a 25³ real-space grid. Both series use the 32-frequency compressed solver with the 1% singular-value threshold, independent of the Laplace timings. The point count changes from 312 unweighted to 156 with inverse-gap fitting. The shared reference $E_{\rm ref}=E_{\rm PBE}-E_{\rm xc}^{\rm PBE}+E_{\rm EXX}$ agrees within $7.2\times10^{-15}$ Ha/cell across series. Exchange includes the grid Ewald probe.

At 5.44 Å, let $x_n=1/n^3$ and predict the 5³ value from the 3³ and 4³ values by

$$
\widehat E_5 = E_3 + (E_4-E_3)(x_5-x_3)/(x_4-x_3).
$$

The [component data](benchmarks/si_finite_size.csv) include 2³ for context. Errors below are $(\widehat E_5-E_5)\times13605.693$ in meV/atom. The reference subtotal already includes EXX.

| Fit | EXX | Remaining reference | Reference subtotal | dRPA | SOSEX | Total |
|---|---:|---:|---:|---:|---:|---:|
| 312 uniform | −17.36874 | −11.27330 | −28.64204 | +12.26732 | −0.01607 | −16.39080 |
| 156 weighted | −17.36874 | −11.27330 | −28.64204 | +12.13221 | +0.15905 | −16.35078 |

**Long-wavelength terms.** The residual changes by just 0.040 meV/atom between fits. Eliminating the dRPA residual alone would leave −28.658 meV/atom for the 312-point fit. Eliminating only the bare EXX residual would leave +0.978 meV/atom through cancellation of two much larger errors. A 1 meV/atom target in this held-out prediction requires a net change of +15.391 to +17.391 meV/atom. This test compares finite meshes. No infinite-mesh energy was measured.

In a gapped solid the independent-particle response head scales as $q^2$ and its wings as $q$, giving finite, direction-dependent terms after Coulomb symmetrization. A constant missing-cell correction $c/N_k$ cancels exactly in the predictor above. It can shift any individual mesh energy but cannot change this residual. A quantitative correction study would need direction-resolved small-$q$ matrix elements, integration over the actual missing cell, a separate exchange and orbital-convergence check, and validation on a finer mesh. These total energies alone cannot identify head and wing contributions. The 12.267 meV/atom dRPA discrepancy warrants such a test, while the 0.016 meV/atom SOSEX discrepancy is already small on this criterion.

The [Birch–Murnaghan fits](benchmarks/si_eos_fits.csv) use a cubic in $V^{-2/3}$ with $V=a^3/4$. For the last two rows we extrapolate each volume in $1/N_k$ before fitting. Energy errors are maximum absolute differences over the five volumes in meV/atom. Shape error also subtracts each series' value at 5.44 Å.

| Mesh | $a_0$ uniform → weighted (Å) | $B_0$ uniform → weighted (GPa) | Absolute | Shape |
|---|---:|---:|---:|---:|
| 2³ | 5.58312 → 5.58343 | 91.929 → 91.598 | 1.153 | 0.349 |
| 3³ | 5.49314 → 5.49326 | 97.938 → 97.488 | 0.372 | 0.512 |
| 4³ | 5.47146 → 5.47071 | 98.410 → 98.421 | 0.640 | 0.382 |
| 5³ | 5.46518 → 5.46296 | 98.159 → 98.572 | 1.017 | 0.741 |
| 3³, 4³, 5³ | 5.45659 → 5.45435 | 98.479 → 100.092 | 1.245 | 0.855 |
| 4³, 5³ | 5.45847 → 5.45473 | 97.893 → 99.562 | 1.578 | 1.119 |

The half-sized fit reproduces the finite-mesh energy curves to 0.742 meV/atom after alignment. The three-mesh extrapolation changes $a_0$ by −0.00224 Å and $B_0$ by +1.61 GPa. Use the smaller fit for surveying the minimum and retain a point-convergence check for curvature.

## Reproduction

Run from the repository root with the CUDA and test extras. Use separate output directories for different revisions. The first two commands create a disposable baseline package in an empty directory. Timings vary with the device and load.

```sh
mkdir baseline
git archive 421b333 kisdf_rccd | tar -x -C baseline
python -m benchmarks.paired Si 4 104
python -m benchmarks.paired MgO 3 104 --weighted-fit
python -m benchmarks.fft_reference Si 2 0
python -m benchmarks.fft_reference Si 4 208
python -m benchmarks.laplace Si 4 208 2 4 6 8
python -m benchmarks.laplace BN 2 208 2 4 6 8 --precision fp32
python -m kisdf_rccd.eos 5.44 5 6 0 0.01 25 --weighted-fit
python -m pytest -q -ra
ruff check
ruff format --check
```

All 59 CPU and CUDA tests passed on the V100 with zero skips. Both Ruff checks passed. Tests include complex orbitals, exact real and even cases, the time-reversal counterexample, half-period weights, full and partial shells, both cutoff bounds, both precisions, several workspace budgets and FP64 cancellation.
