# Frozen occupied bands and the long-wavelength limit

**Keep the full-valence, Ewald-only defaults for these meshes.** Freezing the Mg semicore worsens cancellation in the 3³ weighted fit. Adding the optical limit of dRPA, the matching finite EXX term and both SOSEX contributions changes the Si 312-point prediction error from −16.39 to −21.87 meV/atom. The optical contribution to SOSEX alone is **+2.10 meV/atom** on 5³. The small uncorrected SOSEX prediction error (−0.016 meV/atom) measures a different quantity.

These are matched V100 calculations with restricted PBE, GTH-PBE, GTH-DZVP, a Γ-centered mesh and two atoms per primitive cell. All correlation energies use the same PBE bands as their reference. The conversion is $1\ \mathrm{Ha/cell}=27211.386/2=13605.693\ \mathrm{meV/atom}$. The [preceding study](#batched-sosex-and-physical-convergence-on-a-tesla-v100) remains below.

## Frozen bands

`Factors.build(..., frozen=f)` excludes bands $0,\ldots,f-1$ at every k before point selection, gap weighting and fitting. The virtual bands still start at the full occupied count. The integer must leave an occupied band. `None` and `0` use the entire determinant. The density, PBE reference and EXX always use every occupied band. In MgO the pseudopotentials leave 10 Mg and 6 O electrons, giving eight occupied bands. On 3³ the first four bands have mean Mg Mulliken populations of 0.987 to 1.015, and the fifth has O s population 0.893 (unit-normalized orbitals). Freezing 4 removes mainly Mg 2s/2p and freezing 5 also excludes the O 2s band. LiH retains Li 1s explicitly. Removing the lowest Si, BN or SiC band is a valence-space sensitivity test.

The [66 measurements](benchmarks/frozen.csv) use a 21³ real-space grid, 104 points, ordinary selection, ordinary or inverse-gap fitting, two shared Laplace times, the full displacement sum and Gram bounds. Here are the **3³ inverse-gap fits**. The condition number is the largest ratio of maximum to minimum **retained** sample-Gram eigenvalues across q at the native relative threshold $10^{-12}$. All energies and bounds below are Ha/cell. `bound0` bounds the omitted shells at radius zero, with no claim about floating-point error.

| Material | Frozen | cond(G) | bound0 | Shell 0 | Other shells | SOSEX | Effective FFT |
|---|---:|---:|---:|---:|---:|---:|---|
| MgO | 0 | 1.91e10 | 7.08e10 | 131.7847 | −131.6718 | 0.112855 | FP64 |
| MgO | 4 | 3.41e10 | 1.55e11 | 143.0047 | −142.9002 | 0.104584 | FP64 |
| MgO | 5 | 5.45e10 | 6.23e11 | 207.5185 | −207.4461 | 0.072466 | FP64 |
| LiH | 0 | 3.25e10 | 3.94e7 | 1.2816 | −1.2367 | 0.044878 | FP64 |
| LiH | 1 | 2.06e10 | 5.01e7 | 1.4876 | −1.4572 | 0.030348 | FP64 |
| Si | 0 | 2.47e5 | 1193 | 0.14582 | −0.05088 | 0.094946 | FP32 |
| Si | 1 | 8.20e4 | 726 | 0.08488 | −0.02186 | 0.063026 | FP32 |
| BN | 0 | 3.72e5 | 1401 | 0.12049 | −0.00631 | 0.11419 | FP32 |
| BN | 1 | 4.61e5 | 1450 | 0.07236 | 0.00601 | 0.078373 | FP32 |
| SiC | 0 | 3.05e5 | 448 | 0.10909 | −0.00390 | 0.10519 | FP32 |
| SiC | 1 | 5.22e5 | 1407 | 0.08792 | −0.01699 | 0.070929 | FP32 |

Across 2³ through 4³ the existing `fft_precision="fp32"` guard fell back to FP64 for 18/18 MgO and 12/12 LiH cases, all matching FP64 exactly. It retained FP32 for all 36 Si, BN and SiC cases, with a maximum absolute change of 0.00338 meV/atom. Freezing reduces the largest shell for some systems while changing the physical correlation energy. For MgO the ratio of the origin shell to total exchange grows from about 1,168 to 2,864 in the table.

## Optical matrix elements

For $N=n^3$ k points and cell volume $\Omega$, the [optical calculation](kisdf_rccd/long_wavelength.py) calls PySCF `get_bands` at $\mathbf k\pm h\hat e$ with the original PBE density. The Bloch Hamiltonian includes the GTH nonlocal projectors, whose derivatives a bare momentum matrix element would miss. The Fourier AO overlap at $G=0$ includes the phase $e^{-i\mathbf q\cdot\mathbf r}$. A real-space image range covering the AO support keeps the phases of noncommensurate displacements. Define

$$
W_{mj}(\mathbf k,\mathbf q)=\langle u_{m\mathbf k}\mid u_{j,\mathbf k+\mathbf q}\rangle,\qquad
P_{ia}(\mathbf q)=\sum_{j\ {\rm occ}}W_{ij}(\mathbf q)W_{aj}(\mathbf q)^* .
$$

Only the left index $i$ is restricted to active occupied bands. Differentiating the occupied projector avoids phase tracking and arbitrary rotations of degenerate shifted orbitals. Orthogonality gives

$$
D_{ia}^{\hat e}=\langle u_i\mid\partial_{\hat e}u_a\rangle
=-\partial_{\hat e}P_{ia}
=\frac{P_{ia}(-h\hat e)-P_{ia}(h\hat e)}{2h}+O(h^2),\qquad
H_{kia}^{\hat e}=\sqrt{\frac{8\pi}{N\Omega}}\,(D_{ia}^{\hat e})^* .
$$

For each direction append **one** column $H$ to the ordinary $G\ne0$ Coulomb factor $U$ at zero transfer. Write $A=[U,H]$, $\Delta=\epsilon_a-\epsilon_i$ and $R_\omega=2\Delta/(\Delta^2+\omega^2)$. Then

$$
\Pi=A^\dagger R_\omega A=
\begin{pmatrix} C & b \\ b^\dagger & a \end{pmatrix}\succeq0,\qquad
E_{\rm dRPA}=\frac{1}{2\pi N}\sum_q\int_0^\infty
\left[\log\det(I+\Pi_q)-{\rm Tr}\,\Pi_q\right]\,d\omega .
$$

Here $\Pi$ is the negative Coulomb-symmetrized independent-particle response. For $q\ne0$ use the original $U_q$. At $q=0$ the **increment** of the integrand is $\log(1+a-b^\dagger(I+C)^{-1}b)-a$. Dropping $b$ loses the wings. The Schur complement inside the logarithm at zero frequency also gives the static macroscopic dielectric response. The code averages the energies for the Cartesian axes, equivalent to the six signed directions because reversing the column preserves the spectrum. This is a leading spherical quadrature for a cubic missing cell of weight $1/N$. Its equal-volume sphere has radius $(6\pi^2/(N\Omega))^{1/3}$. Only the degree-zero limit is retained throughout that volume. The step $h$ probes the derivative and is independent of the cell radius. Coarse meshes can have strong radial variation.

### Exchange and SOSEX

The baseline is $E_{\rm PBE}-E_{\rm xc}^{\rm PBE}+E_{\rm EXX}^{\rm Ewald}$, with PySCF FFTDF's Ewald treatment of the occupied monopole. For $S(\mathbf q)=N^{-1}\sum_{kij\ {\rm occ}}|W_{ij}(\mathbf k,\mathbf q)|^2$, that monopole corresponds to $S(0)=n_{\rm occ}$. After subtracting it, the remaining finite term is

$$
\delta E_x=\frac{4\pi}{N\Omega}
\left\langle \frac{2S(0)-S(h\hat e)-S(-h\hat e)}{2h^2} \right\rangle_{\hat e}.
$$

The code computes the central overlap with the same Fourier integrals. It adds this **positive curvature term only once** and leaves the Ewald probe intact. Adding a second Madelung shift would count the monopole twice. The occupied overlap includes leakage outside the finite virtual basis, so replacing its curvature by a truncated virtual sum would change the approximation. With frozen bands this reference still uses all occupied pairs.

For $T_q=-F_qF_q^\dagger$, SOSEX is $\sum_q {\rm Tr}(F_q^\dagger K_q F_q)/(2N)$. Recomputing $F_0$ with the optical column changes the amplitude contribution. The exchanged momentum $-k-l-q$ also vanishes for $l=-k-q$ at **every** direct transfer. Let $X$ denote $H$ transformed to time-reversed virtuals using the AO overlap, allowing complex, independently rotated bands at $k$ and $-k$. In this convention

$$
\delta K_{kia,ljb}(q)=\frac12\,\delta_{l,-k-q}
\left\langle X_{kib}^{\hat e} (X_{lja}^{\hat e})^* \right\rangle_{\hat e}.
$$

The half removes the direct spin factor. The implementation contracts the paired blocks without materializing a dense exchange matrix. At simultaneous zero transfers it averages the two directions independently. The reported $\delta T$ column holds the change at fixed bare $K$, and $\delta K$ uses the updated amplitudes. The sum includes their mixed term. This local quadrature and the compressed amplitudes are approximations.

## Direction and step checks

The [step sweep](benchmarks/q0_steps.csv) recomputes both the head-only integral and the Schur complement for the 156-point fit, with 32 frequencies. At $h=10^{-3}\ {\rm bohr}^{-1}$ the table gives the indirect gap on that mesh, $\epsilon_M(0)$, and energy increments in meV/atom. The final column is the absolute dRPA change upon halving $h$. The body diagonal uses the linear combination $(H_x+H_y+H_z)/\sqrt 3$.

| Material | Mesh | Gap (eV) | Dielectric | Head only | With wings | [111] minus axes | Step change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Si | 2³ | 0.656 | 49.75 | −2126.52 | −2137.00 | +0.0060 | 0.178 |
| Si | 5³ | 0.636 | 17.03 | −41.08 | −41.71 | +0.0003 | 0.0024 |
| LiH | 3³ | 6.028 | 3.18 | −25.66 | −28.70 | +0.0001 | 0.0003 |
| BN | 3³ | 5.605 | 5.82 | −127.14 | −132.08 | −0.0006 | 0.0013 |
| SiC | 3³ | 2.466 | 11.24 | −198.69 | −202.51 | +0.0051 | 0.0046 |
| MgO | 3³ | 4.223 | 3.95 | −49.65 | −53.72 | +0.0811 | 0.0006 |

The Schur-complement increments agree with the full augmented log determinant to within 1.12e−16 Ha/cell across these six cases. From 0.002 to 0.001 to 0.0005 inverse bohr the dRPA changes shrink by a factor of about four. On 5³ Si the two successive EXX changes are 0.0081 and 0.0021 meV/atom. The large Si 2³ dielectric response and its variation with k sampling survive step refinement. A stable derivative can still be a poor estimate of the average over a large reciprocal-space cell.

## Si energy convergence

All [52 full-mesh energies](benchmarks/q0.csv) use 32 frequencies and a 1% singular-value threshold on the compressed SOSEX factors. The Si series use 25³ real-space grids, 156 points with inverse-gap fitting or 312 ordinary points, and no frozen bands. Both fits share the same newly converged reference at each volume and mesh. Here and below the uncorrected reference includes Ewald EXX. In the CSV, `rest_ha` is the PBE energy minus PBE exchange-correlation. The four `delta_` columns are additive in Ha/cell.

At $a=5.44$ Å, the 312-point shifts in meV/atom are as follows. The last two columns are the signed distances from **each series' own** 4³,5³ intercept in $1/N$. These are extrapolation diagnostics. No infinite-mesh energy was measured.

| Mesh | EXX | dRPA | SOSEX from T | SOSEX from K | Bare distance | Full distance |
|---|---:|---:|---:|---:|---:|---:|
| 2³ | +2797.79 | −2136.99 | −2.835 | +75.285 | +1014.08 | +1752.25 |
| 3³ | +504.20 | −352.00 | +0.423 | +9.776 | +247.87 | +415.18 |
| 4³ | +158.16 | −102.93 | +0.582 | +3.355 | +85.15 | +149.25 |
| 5³ | +67.51 | −41.71 | +0.450 | +1.653 | +43.60 | +76.41 |

The 4³,5³ intercept changes from −7.791757 to −7.792118 Ha/cell. Using 3³,4³,5³ instead gives −7.793167 and −7.794000. The measured 4³ to 5³ change grows from −41.55 to −72.83 meV/atom. At 5³ the 156-point SOSEX shift is +2.082 meV/atom. Even the amplitude change alone exceeds 0.1 meV/atom.

The [prediction table](benchmarks/q0_predictions.csv) uses $x_n=1/n^3$ and $\widehat E_5=E_4+(E_4-E_3)(x_5-x_4)/(x_4-x_3)$. Each entry is prediction minus measurement in meV/atom. A mesh-independent coefficient times $1/N$ cancels exactly. Here the occupied curvature and the screened response themselves change with the mesh.

| Fit | Added terms | EXX | Rest | dRPA | SOSEX | Total |
|---|---|---:|---:|---:|---:|---:|
| 312 | None | −17.369 | −11.273 | +12.267 | −0.016 | **−16.391** |
| 312 | dRPA | −17.369 | −11.273 | +39.752 | −0.016 | +11.094 |
| 312 | EXX, dRPA | −49.935 | −11.273 | +39.752 | −0.016 | −21.472 |
| 312 | All | −49.935 | −11.273 | +39.752 | −0.412 | **−21.868** |
| 156 | None | −17.369 | −11.273 | +12.132 | +0.159 | −16.351 |
| 156 | dRPA | −17.369 | −11.273 | +39.617 | +0.159 | +11.134 |
| 156 | EXX, dRPA | −49.935 | −11.273 | +39.617 | +0.159 | −21.432 |
| 156 | All | −49.935 | −11.273 | +39.617 | −0.214 | −21.805 |

Adding just dRPA reduces the magnitude of the total error here through cancellation, while the dRPA component gets worse. The change in the SOSEX residual for 312 points is −0.396 meV/atom. The magnitude of both the correction and its prediction error rules out the proposed 0.1 meV/atom threshold in this model.

### Five-volume EOS

[Third-order Birch–Murnaghan fits](benchmarks/q0_eos.csv) use $a=5.350,5.395,5.440,5.530,5.620$ Å and $V=a^3/4$. Extrapolations fit the intercept of the energy at each volume before fitting the EOS. Entries are uncorrected → all three terms, with lattice constants in Å and bulk moduli in GPa.

| Mesh | 156 a₀ | 312 a₀ | 156 B₀ | 312 B₀ |
|---|---:|---:|---:|---:|
| 3³ | 5.49326 → 5.49729 | 5.49314 → 5.49700 | 97.488 → 100.159 | 97.938 → 100.604 |
| 4³ | 5.47071 → 5.47325 | 5.47146 → 5.47395 | 98.421 → 98.691 | 98.410 → 98.741 |
| 5³ | 5.46296 → 5.46431 | 5.46518 → 5.46652 | 98.572 → 98.527 | 98.159 → 98.203 |
| 3³,4³,5³ | 5.45435 → 5.45477 | 5.45659 → 5.45705 | 100.092 → 99.432 | 98.479 → 97.807 |
| 4³,5³ | 5.45473 → 5.45475 | 5.45847 → 5.45851 | 99.562 → 99.358 | 97.893 → 97.668 |

The 312-point 4³ to 5³ lattice change grows in magnitude from 0.00628 to 0.00743 Å and the bulk-modulus change from 0.251 to 0.537 GPa. For 156 points the extrapolated lattice constants from the two mesh windows agree more closely after correction, but the 5³ lattice remains about 0.0096 Å above the corrected two-mesh intercept. The dRPA-only 2³ series decreases throughout the sampled interval for both fits. Empty fields with `bracketed=False` mark the absence of a fitted minimum there.

### Other crystals

On the same four structures as the [material study](#four-materials) below, the 156-point inverse-gap fits use 21³ grids. Here $2^3,3^3$ predict $4^3$ and the last columns show the directly measured $E_4-E_3$, all in meV/atom.

| Crystal | Bare error | dRPA only | EXX and dRPA | All | Bare change | Full change |
|---|---:|---:|---:|---:|---:|---:|
| LiH | −110.15 | +48.87 | −165.49 | −185.69 | +66.75 | +30.31 |
| BN | −107.74 | −40.65 | −137.61 | −138.73 | −82.52 | −195.82 |
| SiC | −63.70 | +46.40 | −94.41 | −97.40 | −131.08 | −239.01 |
| MgO | −108.76 | −69.04 | −131.61 | −134.08 | +90.30 | +7.47 |

For LiH and MgO the adjacent-mesh difference shrinks even as the prediction error grows. The tests do not support a universal improvement. The coarse Γ-centered k quadrature, regular part of the reference, finite basis, fit and approximate SOSEX remain sources of error. Retain the correction as an opt-in diagnostic.

## Verification and reproduction

The V100 run passed **73 tests with zero skips** and both Ruff checks. [Independent tests](tests/test_long_wavelength.py) compare a frozen LiH GTH-SZV two-k mesh with one active occupied and one virtual per k directly to PySCF FFTDF four-index integrals. Both CPU and CUDA satisfy an absolute tolerance of $10^{-13}$ Ha for direct, compressed, convolution and SOSEX energies at fixed integrals. This small space is fully spanned. Large ISDF, Nyström, Galerkin and rank-truncated results retain their respective approximation errors. A separate GDF test uses PySCF KMP2 and KRPA with the same frozen bands. Tests also cover the Fourier overlap at zero shift, step convergence, cubic symmetry, Hermitian positive semidefinite response, dense exchange at complex momenta and simultaneous freezing and optical correction.

The [baseline comparison](benchmarks/compatibility.py) imports a separate archive of `f018c4e`. On Si 2³ GTH-DZVP, both ordinary and inverse-gap fits matched byte for byte on NumPy and CuPy separately for orbital factors, kernels, convolution cores, shells and per-q compressed energy outputs with `frozen=0, q0=False`. The run used 32 points for arrays and 104 points for the energy scan. To repeat, extract `git archive --prefix=baseline/ f018c4e kisdf_rccd` into a separate directory on `PYTHONPATH` and run `python -m benchmarks.compatibility`.

Use `python -m kisdf_rccd.eos 5.44 5 6 0 0.01 25 --weighted-fit --q0` for a corrected 156-point Si calculation. Add `--frozen 1` for a different active space. The [scan](kisdf_rccd/scan.py) returns the EXX shift separately for callers that assemble their own reference. The [optical benchmark](benchmarks/long_wavelength.py) stores one matched PBE reference per case. Use a fresh data directory when changing physical settings. With a GPU allocation, run the following from the repository root.

```sh
for case_id in $(seq 0 19)
do
    python -m benchmarks.long_wavelength "$case_id" --points 156 312
done
for case_id in $(seq 20 31)
do
    python -m benchmarks.long_wavelength "$case_id" --points 156
done
for case_id in 0 15 24 25 26 27
do
    python -m benchmarks.long_wavelength "$case_id" --steps 0.001 0.002 0.0005 --diagnose
done
for material in Si MgO BN SiC LiH
do
    for n in 2 3 4
    do
        python -m benchmarks.frozen "$material" "$n"
    done
done
python -m benchmarks.collect_limits data
```

---

# Batched SOSEX and physical convergence on a Tesla V100

On Si 5³/104, batching cuts the FP64 post-fit time from 49.30 to 28.40 s (**1.736×**). On 4³/104 the FP64 total increases by 4.2%. **Time reversal alone cannot halve the displacement sum.** Exact pairing requires a stronger verified condition. **Keep FP64 for MgO**, where opposing shells (`+131.785` and `−131.672 Ha/cell`) are three orders of magnitude larger than their sum (`+0.113 Ha/cell`), causing `complex64` FFT roundoff to blow up. For Si, halving the fit to 156 weighted points preserves the shape of each finite-mesh EOS within 0.742 meV/atom while leaving the 5³ prediction error near −16.4 meV/atom.

The [earlier study at `421b333`](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md) covers CPU comparisons, point selection, Gram bounds, `Factors.build` optimization, and V100 FP16 Tensor Core experiments. All new runs below used one 16 GiB Tesla V100-SXM2 on the [Open-SAI cluster](https://www.open-sai.com/?lang=en-US) with CUDA 12.4.1, Python 3.12, CuPy 13.6.0, PySCF 2.15.1, NumPy 2.5.5, and SciPy 1.18.1. Only the unweighted 312-point EOS series comes from the archived data. Every primitive cell contains two atoms, so `1 Ha/cell = 27211.386 / 2 = 13605.693 meV/atom`.

## Which displacements can be paired?

Let $`N`$ be the number of k points. The [exchange contraction](kisdf_rccd/sosex.py) expands only the first occupied propagator, with $`O_t(k)=\sum_R e^{ik\cdot R}\widehat O_t(R)`$ and $`\widehat O_t(R)=N^{-1}\sum_h e^{-ih\cdot R}O_t(h)`$. Wave vectors include the reciprocal lattice factor. Define

```math
F(h,k,l,q) =
\sum_{t,u,I,J,P,S}
 O_t(h)_{IP} A_t(k+q)_{SI}
 O_u(l)_{SJ} A_u(l+q)_{JP}
 V(-k-l-q)_{PS}^{*} Z(q)_{tI,uJ},
```

where $`V=2\,\mathrm{kernel}/N`$. The complex term and the reported energy are

```math
C_R=-\frac{1}{4N^2}\sum_{h,k,l,q}e^{i(k-h)\cdot R}F(h,k,l,q),
\qquad E_R=\mathrm{Re}\, C_R .
```

The Fourier phase gives three distinct cases:

* **Real tensors at each momentum.** $`F^*=F`$, hence $`C_{-R}=C_R^*`$. Real orbitals alone leave the kernel and core conditions to check.
* **Even tensors.** Reversing all four momenta gives $`F(-h,-k,-l,-q)=F(h,k,l,q)`$ and thus $`C_{-R}=C_R`$. The same proof works with a common permutation of all point labels provided it maps every tensor to its inverted partner. The implementation checks the identity permutation.
* **Time reversal.** Here $`F(-h,-k,-l,-q)=F(h,k,l,q)^*`$. Reversing all momenta in $`C_R^*`$ restores the original phase, proving $`C_R^*=C_R`$ separately for each $`R`$. No equality between opposite displacements follows. Hermiticity can exchange the two occupied lines, moving the Fourier restriction to the other line.

[Explicit DFT tests](tests/test_sosex.py) use a five-point chain, seed 456, three points, two occupied and three virtual orbitals, and shared times 0 and 0.65. The time-reversal case conjugates both orbital sets and the kernel on negative momenta, sets the origin real, and solves for the cores (which obey time reversal to within `1e-13`). Individual signed energies in Ha/cell:

| Input | $`E_{+1}`$ | $`E_{-1}`$ | Pair |
|---|---:|---:|---|
| Independent complex | 0.000749543684411 | 0.000766306520581 | No |
| Time reversal | 0.000094126922515 | 0.000091411428841 | No |
| All real | 0.000275922415512 | 0.000275922415512 | Yes |
| Even in momentum | 0.000574227397297 | 0.000574227397297 | Yes |

The time-reversal counterexample differs by `2.7155e-6 Ha/cell`. The code checks the actual propagators, scaled kernel, and cores with exact comparisons before casting or transforming them. It combines partners of the same wrapped maximum-norm radius. For mesh lengths $`n_j`$, $`s=\prod_j\gcd(n_j,2)`$ displacements are self-inverse (weight 1) and all other representatives carry weight 2, giving $`(N+s)/2`$ evaluations (14, 36, and 63 representatives on eligible 3³, 4³, and 5³ meshes). Both cutoff bounds still use the complete occupied spectrum. The crystal benchmarks use all displacements.

## CUDA implementation and timing

The earlier implementation rolls two grids per displacement and repeatedly performs short strided FFTs. The new path gathers shifts for up to four displacements and batches the point blocks with them. On meshes of at most 27 k points an interleaved transform writes GEMM input directly. Larger transforms use contiguous trailing mesh dimensions and in-place cuFFT, with `cuBLAS GEAM` writing the transposed layout once. The narrow occupied projection uses FP64 in both modes. Reducing contiguous point and orbital axes before momentum avoids a general tensor contraction for each pair of times.

The default workspace target is the smaller of 2 GiB and a third of available device memory, including reusable CuPy pool blocks and respecting the pool limit. Set `workspace_bytes` on `shells` or `exchange` to lower the target. The estimate includes both shifted lines and scratch storage, with a minimum of one displacement and one point; inputs, allocator overhead, and cached plans are additional. CPU workers retain their original point blocking. In FP64 the first batch also estimates rounding sensitivity from $`P\varepsilon\sum_R |E_R|`$ over that batch; above `1e-13 Ha` the calculation retains serial sum order within the available point budget, protecting strongly cancelling shells such as MgO without altering truncation bounds.

Each [pair](benchmarks/paired.py) shares a frozen fit, process, GPU, two time nodes, `s_tol=1e-10`, `bounds="gram"`, and full shells. The pristine `421b333` package supplies the old exchange code; the Galerkin solver is unchanged. Total seconds include one synchronized solve, preparation, bounds, and all shell energies after warm-up, with plan caches cleared for each version. SCF and fitting are excluded. A second run brackets inner FFT and matrix multiply calls with CUDA events and records maximum live CuPy pool allocations, including factors and plan workspace. Timings are single runs, so small differences near unity should be interpreted cautiously.

### Silicon

Each cell shows `old → new`. The last two columns give absolute SOSEX differences at the **same FFT precision**. Point selection and fitting are unweighted. Speedup is old total divided by new total.

| Mesh / $`P`$ | FFT bits | Total s | FFT s | GEMM s | Live MiB | Speedup | Δ Ha/cell | Δ meV/atom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3³ / 104 | 64 | 1.564 → 1.452 | 0.792 → 0.715 | 0.212 → 0.193 | 145.3 → 634.7 | 1.077× | 1.39e−17 | 1.89e−13 |
| 3³ / 104 | 32 | 1.320 → 1.275 | 0.450 → 0.443 | 0.359 → 0.337 | 106.4 → 1249.3 | 1.036× | 0 | 0 |
| 4³ / 104 | 64 | 7.293 → 7.601 | 4.081 → 3.233 | 1.197 → 1.067 | 250.3 → 1161.1 | 0.959× | 5.55e−17 | 7.55e−13 |
| 4³ / 104 | 32 | 6.584 → 5.736 | 2.858 → 1.629 | 2.042 → 1.900 | 214.2 → 1323.7 | **1.148×** | 2.78e−17 | 3.78e−13 |
| 4³ / 208 | 64 | 58.854 → 54.678 | 34.907 → 25.919 | 12.305 → 8.484 | 851.2 → 1541.6 | 1.076× | 1.11e−16 | 1.51e−12 |
| 4³ / 208 | 32 | 49.404 → 39.744 | 22.017 → 13.031 | 19.359 → 15.159 | 851.2 → 1515.2 | **1.243×** | 1.39e−17 | 1.89e−13 |
| 5³ / 48 | 64 | 5.356 → 3.925 | 3.220 → 1.321 | 0.517 → 0.425 | 144.9 → 1046.3 | **1.365×** | 1.39e−17 | 1.89e−13 |
| 5³ / 48 | 32 | 3.863 → 3.104 | 1.482 → 0.652 | 0.845 → 0.741 | 107.3 → 1225.5 | **1.245×** | 2.78e−17 | 3.78e−13 |
| 5³ / 104 | 64 | 49.303 → 28.400 | 36.048 → 13.408 | 6.433 → 4.017 | 418.2 → 1240.6 | **1.736×** | 0 | 0 |
| 5³ / 104 | 32 | 30.413 → 20.605 | 16.693 → 6.566 | 9.808 → 7.172 | 418.2 → 1402.5 | **1.476×** | 1.39e−17 | 1.89e−13 |

Across all 13 FP64 pairs, the maximum differences were `4e-15 Ha/cell` for total SOSEX and `5.55e-15 Ha/cell` for any shell. The Gram and triangle bounds agreed identically. The [26 paired rows](benchmarks/displacement_pairs.csv) give the two shell vectors, per-stage timings, FFT call counts, and the separate change from using FP32.

The largest gain is at 5³/104 FP64, where inner FFT time falls by 22.64 s while the live pool grows by 822.4 MiB. At 4³/104 FP64 the FFT and GEMM savings total 0.98 s, while remaining time (shifting, transposition, reduction, allocation, and host overhead) grows by about 1.29 s.

## Shared Laplace nodes in silicon

These diamond Si calculations use `a = 5.431 Å`, GTH-DZVP on PBE/GTH-PBE orbitals, 4 occupied and 22 virtual bands, a 21³ real-space grid, SCF tolerance `1e-9 Ha`, uniform point selection, and `weighted_fit=True`. The [node scan](benchmarks/laplace.py) uses the default shared grid (zero plus a geometric sequence from $`2/\Delta_{\max}`$ to $`4/\Delta_{\min}`$), FP64, `bounds="gram"`, and all shells.

The [dense references](benchmarks/dense_references.csv) come from [direct transition-space solves](benchmarks/fft_reference.py). At 2³, `P = 0` denotes full-grid FFTDF with no point fit or node projection (`−0.283469545216` dRPA and `+0.100381087950` SOSEX in Ha/cell). At 3³ and 4³ the common comparator is the dense **weighted 208-point fit** on that mesh.

Each entry gives signed error in $`E_{\rm dRPA}+E_{\rm SOSEX}`$ (meV/atom) followed by elapsed seconds. Bold entries are Pareto-optimal within the mesh by absolute total error and time. The [36-row CSV](benchmarks/laplace_convergence.csv) also compares each row against its **own** dense fit to isolate node and rank errors.

| Mesh / $`P`$ | $`m = 2`$ | $`m = 4`$ | $`m = 6`$ | $`m = 8`$ |
|---|---:|---:|---:|---:|
| 2³ / 104 | **+4.19356 / 0.24** | −8.22270 / 0.53 | −7.07178 / 0.95 | −7.07271 / 1.52 |
| 2³ / 156 | +9.54000 / 0.50 | **−1.30716 / 1.28** | **−0.68856 / 2.52** | −0.69247 / 4.14 |
| 2³ / 208 | +8.14922 / 0.89 | **−0.51682 / 2.59** | **−0.24788 / 5.27** | −0.25027 / 9.00 |
| 3³ / 104 | **−11.95050 / 1.48** | −10.71622 / 4.50 | −7.71264 / 8.55 | −7.67726 / 14.26 |
| 3³ / 156 | **−5.48143 / 4.09** | −3.54508 / 13.00 | **−0.89761 / 26.78** | **−0.86794 / 45.33** |
| 3³ / 208 | **−3.15386 / 8.98** | −2.09327 / 29.85 | **−0.02210 / 65.05** | **−0.00008 / 109.03** |
| 4³ / 104 | **−14.09488 / 7.62** | −9.39186 / 23.75 | **−6.20979 / 49.23** | −6.16963 / 84.45 |
| 4³ / 156 | **−8.80366 / 23.42** | **−3.68623 / 76.46** | **−0.81732 / 160.37** | **−0.78381 / 275.93** |
| 4³ / 208 | −6.55532 / 54.59 | −2.38948 / 180.65 | **−0.02567 / 380.55** | **−0.00014 / 654.31** |

Maximum absolute deviations from each fit's own dense solution across all nine Si combinations (meV/atom):

| Nodes | dRPA | SOSEX | Total |
|---:|---:|---:|---:|
| 2 | 22.887394 | 20.010668 | 11.266542 |
| 4 | 2.146044 | 5.368464 | 3.222420 |
| **6** | **0.003777** | **0.044125** | **0.040348** |
| 8 | 0.000152 | 0.000531 | 0.000416 |

Six nodes bring the total within 0.041 meV/atom of the dense solution for each fitted interaction. At 4³/208, going to eight nodes costs another 273.76 s to reduce that difference from 0.02567 to 0.00014 meV/atom. The 2³/208 FFTDF discrepancy stays close to 0.25 meV/atom even with eight nodes, where point fitting limits accuracy.

## Four materials

GTH-PBE pseudopotentials, GTH-DZVP orbitals, restricted PBE, a 21³ real-space grid, and a Γ-centered mesh are common to all cases. The two-atom fcc cells use conventional lattice parameters of 4.083 Å (rocksalt LiH), 3.615 Å (zincblende BN), 4.360 Å (3C SiC), and 4.212 Å (rocksalt MgO), with uniform point selection, `weighted_fit=True`, and full shells with Gram bounds.

The [96 accuracy measurements](benchmarks/materials_accuracy.csv) span both precisions, three point counts, and four node counts on 2³. Signed errors relative to full-grid FFTDF in meV/atom at `P = 208` and `m = 8`:

| Crystal | dRPA | SOSEX FP64 | SOSEX FP32 | Total FP64 | Total FP32 |
|---|---:|---:|---:|---:|---:|
| LiH | +0.00147 | −0.00029 | −0.00055 | +0.00119 | +0.00092 |
| BN | +0.42843 | −0.00713 | −0.00711 | +0.42130 | +0.42132 |
| SiC | −0.13378 | +0.00873 | +0.00876 | −0.12505 | −0.12502 |
| MgO | −0.94232 | −5.80647 | **−402.62025** | −6.74879 | **−403.56257** |

Same-GPU timings below use `P = 104` and `m = 2`. The last column isolates the precision change in the new implementation. Both speedup columns compare to the `421b333` baseline at equal precision.

| Crystal | Mesh | FP64 old → new (s) | Speedup | FP32 old → new (s) | Speedup | FP32 − FP64 (meV/atom) |
|---|---:|---:|---:|---:|---:|---:|
| LiH | 3³ | 1.554 → 1.459 | 1.065× | 1.311 → 1.253 | 1.046× | +0.97041 |
| LiH | 4³ | 7.132 → 7.524 | 0.948× | 6.486 → 5.628 | 1.152× | −0.070975 |
| BN | 3³ | 1.595 → 1.460 | 1.092× | 1.335 → 1.288 | 1.037× | +0.00060121 |
| BN | 4³ | 7.255 → 7.608 | 0.954× | 6.593 → 5.726 | 1.151× | −0.001393 |
| SiC | 3³ | 1.585 → 1.455 | 1.089× | 1.348 → 1.281 | 1.052× | +0.00075735 |
| SiC | 4³ | 7.215 → 7.579 | 0.952× | 6.575 → 5.710 | 1.152× | −0.00072326 |
| MgO | 3³ | 1.582 → 1.777 | 0.890× | 1.339 → 1.285 | 1.042× | **+8508.4** |
| MgO | 4³ | 7.351 → 7.768 | 0.946× | 6.702 → 5.779 | 1.160× | **+74907** |

**Precision limit & automatic FP32 guard.** At 3³/104, FP64 MgO has `+131.785` and `−131.672 Ha/cell` in its first two shells, leaving `+0.112855 Ha/cell`. [Spectral diagnostics](benchmarks/conditioning.md) trace this cancellation primarily to near-linear-dependence in the ISDF sample Gram (`cond G ~ 7e11`), where cutting the weak directions (`fit_tol = 1e-6`) collapses the origin shell from `5499.65` to `0.536 Ha/cell` at the unacceptable cost of `+126.90 meV/atom` dRPA error. The default FP64 thresholds and shells are therefore left bit-for-bit unchanged (zero diff across all 32 five-material FP64 checks), while `fft_precision="fp32"` now runs a `0.51 ms` pre-cast scale guard (`RuntimeWarning` + automatic fallback to FP64 when $`s > 10^{-4}`$, catching all 17 MgO cases and 2 ill-conditioned low-$`P`$ LiH cases with `0.0 Ha/cell` error while preserving full FP32 speed on Si, BN, and SiC). A Gram bound covers only the error from omitting displacements.

## Finite size and silicon EOS

This comparison uses the [original five volumes](benchmarks/si_eos.csv), `a = 5.350, 5.395, 5.440, 5.530, 5.620 Å`. Each of the [20 weighted calculations](benchmarks/si_eos_weighted.csv) reconverges PBE on a 25³ real-space grid. Both series use the 32-frequency compressed solver with the 1% singular-value threshold, independent of the Laplace timings. The point count drops from 312 unweighted to 156 with inverse-gap fitting; the shared reference $`E_{\rm ref}=E_{\rm PBE}-E_{\rm xc}^{\rm PBE}+E_{\rm EXX}`$ agrees within `7.2e-15 Ha/cell` across series.

At 5.44 Å, let $`x_n=1/n^3`$ and predict the 5³ value from the 3³ and 4³ values by

```math
\widehat E_5 = E_3 + (E_4-E_3)(x_5-x_3)/(x_4-x_3).
```

The [component data](benchmarks/si_finite_size.csv) include 2³ for context. Errors below are $`(\widehat E_5-E_5)\times 13605.693`$ in meV/atom (the reference subtotal already includes EXX):

| Fit | EXX | Remaining reference | Reference subtotal | dRPA | SOSEX | Total |
|---|---:|---:|---:|---:|---:|---:|
| 312 uniform | −17.36874 | −11.27330 | −28.64204 | +12.26732 | −0.01607 | −16.39080 |
| 156 weighted | −17.36874 | −11.27330 | −28.64204 | +12.13221 | +0.15905 | −16.35078 |

**Long-wavelength terms.** The original residual changes by just 0.040 meV/atom between fits. A constant missing-cell correction proportional to the inverse k-point count cancels identically in this predictor. The [new directional study](#si-energy-convergence) above tests how the coefficient varies across meshes, including both exchange channels.

The [Birch–Murnaghan fits](benchmarks/si_eos_fits.csv) use a cubic in $`V^{-2/3}`$ with $`V=a^3/4`$. For the last two rows we extrapolate each volume in $`1/N_k`$ before fitting. Energy errors are maximum absolute differences over the five volumes in meV/atom; shape error subtracts each series' value at 5.44 Å.

| Mesh | $`a_0`$ uniform → weighted (Å) | $`B_0`$ uniform → weighted (GPa) | Absolute | Shape |
|---|---:|---:|---:|---:|
| 2³ | 5.58312 → 5.58343 | 91.929 → 91.598 | 1.153 | 0.349 |
| 3³ | 5.49314 → 5.49326 | 97.938 → 97.488 | 0.372 | 0.512 |
| 4³ | 5.47146 → 5.47071 | 98.410 → 98.421 | 0.640 | 0.382 |
| 5³ | 5.46518 → 5.46296 | 98.159 → 98.572 | 1.017 | 0.741 |
| 3³, 4³, 5³ | 5.45659 → 5.45435 | 98.479 → 100.092 | 1.245 | 0.855 |
| 4³, 5³ | 5.45847 → 5.45473 | 97.893 → 99.562 | 1.578 | 1.119 |

The half-sized fit reproduces the finite-mesh energy curves to 0.742 meV/atom after alignment. The three-mesh extrapolation shifts $`a_0`$ by −0.00224 Å and $`B_0`$ by +1.61 GPa. Use the smaller fit for surveying the minimum and retain a point-convergence check for curvature.

## Reproduction

Run from the repository root with the CUDA and test extras. Use separate output directories for different revisions.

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

All 61 CPU and CUDA tests passed on the V100 with zero skips, and both Ruff checks passed. Tests cover complex orbitals, exact real and inversion-even cases, the time-reversal counterexample, half-period weights, full and partial shells, both cutoff bounds, both precisions, several workspace budgets, FP64 cancellation protection, and the pre-cast FP32 precision guard.
