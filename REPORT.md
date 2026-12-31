# Spin-resolved drCCD and SOSEX on a Tesla V100

For H and H₂⁺, SOSEX cancels direct ring correlation exactly in all four FP64 calculations. For three molecular energy differences, adding SOSEX on PBE orbitals increases the mean absolute error against UCCSD(T) from 0.135 to 0.349 eV. The periodic results distinguish numerical agreement at fixed interaction from errors in the fit, basis and finite crystal.

The [previous report](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/f018c4efc7d72d02cdb87bffee1598bfca308bfe/REPORT.md) documents the restricted algorithm, displacement symmetries, precision tests and Si equation of state.

## Spin and normalization

The model uses collinear orbitals, integer occupations and positive excitation gaps. Molecular integrals assume real orbitals. In a periodic cell each spin has a constant occupied count across the ordered Γ-centered mesh. At transfer $q$ a row $p=(\sigma,k,i,a)$ has gap $D_p=\epsilon^\sigma_{k+q,a}-\epsilon^\sigma_{k,i}$. Stack rows in α, β order. An empty occupied or virtual space contributes zero rows.

On points $I$, write $R_{pI}=\phi^\sigma_{ki}(I)\phi^{\sigma *}_{k+q,a}(I)$. With $N$ k points and $V_q=C_q C_q^\dagger$ the projected Coulomb matrix, the interaction is

```math
U=N^{-1/2}\begin{bmatrix}R_\alpha\\R_\beta\end{bmatrix}C_q,
\qquad B=UU^\dagger,\qquad
K=\frac{1}{N}\begin{bmatrix}K_{\alpha\alpha}&0\\0&K_{\beta\beta}\end{bmatrix}.
```

Each density preserves spin. The direct integral couples the two densities independently. Crossing the virtual lines adds the spin overlaps $\langle\sigma|\tau\rangle\langle\tau|\sigma\rangle=\delta_{\sigma\tau}$. For molecules $B_{ia,jb}=(ia|jb)$ and $K_{\sigma\sigma,ia,jb}=(ib|ja)$. For Bloch orbitals the partner of $(l,j)\to(l+q,b)$ is time reversed, so the crossed pair carries transfer $-k-l-q$.

Writing $D$ for the diagonal gap matrix gives the stabilizing solution

```math
\begin{aligned}
0 &= DT+TD+(I+T)B(I+T),\\
W &= D^{1/2}(D+2B)D^{1/2},\quad Z=D^{-1/2}W^{1/2}D^{-1/2},\\
T &= (I+Z)^{-1}(I-Z),\\
E_{\rm dRPA} &= \frac{1}{2N}\sum_q {\rm Re}\,{\rm Tr}(B_q^\dagger T_q),\\
E_{\rm SOSEX} &= -\frac{1}{2N}\sum_q {\rm Re}\,{\rm Tr}(K_q^\dagger T_q).
\end{aligned}
```

Multiplying the first equation on both sides by $(I+T)^{-1}$ gives $ZDZ=D+2B$ with $Z=(I-T)(I+T)^{-1}$. The positive square root selects the branch continuous from $T=0$ at zero coupling. [The dense solver](kisdf_rccd/direct.py) evaluates $Z-I$ through a Sylvester identity. Optional `refine=True` takes one Newton step using the same eigenvectors. Independent Casida frequencies are singular values of $D^{1/2}\mathrm{chol}(D+2B)$. The energy is half the sum of frequencies minus half the trace of $D+B$, evaluated in a cancellation-resistant form.

* **Restricted limit.** Identical spin orbitals rotate into symmetric and antisymmetric combinations. Only the symmetric combination sees $2RVR^\dagger/N$ for a single spatial block $R$. Its amplitude equals the restricted amplitude. Both diagonal spin blocks carry half that amplitude, giving the original exchange trace.
* **One electron.** With one occupied spin orbital, interchanging $a,b$ leaves the real molecular Coulomb integral unchanged. Thus $B=K$ and the two traces cancel for any common amplitude. A PBE orbital can still differ from the one-electron HF minimizer.
* **Second order.** The linear term is $T^{(1)}_{pr}=-B_{pr}/(D_p+D_r)$. For canonical molecular UHF, SS is the sum over spins of $\frac12\mathrm{Re}\langle B_{\sigma\sigma}-K_{\sigma\sigma},T^{(1)}_{\sigma\sigma}\rangle_F$. OS is $\mathrm{Re}\langle B_{\alpha\beta},T^{(1)}_{\alpha\beta}\rangle_F$. The two conjugate OS blocks remove the factor of one half, giving the PySCF UMP2 partition.

## Compression

[Factors.build](kisdf_rccd/isdf.py) selects shared points from the mean of the active spin Grams. For a transfer the cross-Gram is proportional to $\sum_\sigma A_\sigma w_\sigma A_\sigma[I,:]^\dagger$, where $A_\sigma$ contains occupied-conjugate times virtual products. The same scale cancels in the point pseudoinverse. `weighted=True` and `weighted_fit=True` independently choose $w=1/D$ for selection and fitting. For explicit-spin pair tables up to 64 MiB, direct SVD of the sampled products with the requested weights avoids squaring the condition number. The relative singular cutoff of $10^{-6}$ corresponds to the Gram eigenvalue cutoff of $10^{-12}$.

[Woodbury](kisdf_rccd/compressed.py) uses stacked $U$ or a sum of spin responses, $\Pi=U^\dagger[2D/(D^2+\omega^2)]U$. The Nyström factor $T\simeq-FF^\dagger$ splits by rows for exchange. For [Laplace–Galerkin](kisdf_rccd/convolution.py), $W_t=e^{-tD}R$ and the time-pair moments are

```math
M_j(t+u)=\sum_\sigma R_\sigma^\dagger D_\sigma^j
e^{-(t+u)D_\sigma}R_\sigma .
```

One projected Riccati solve gives a shared core $G_q$ with $T_q\simeq W G_q W^\dagger$. The [displacement FFT](kisdf_rccd/sosex.py) contracts each $W_\sigma G_q W_\sigma^\dagger$ separately. Its internal kernel $2V/N$ times the outer factor $-1/(4N)$ gives $-V/(2N^2)$ per explicit spin. Kernel and core transforms are shared. Absolute shell-tail bounds add by the triangle inequality. `bounds="gram"` uses each spin's right-line Gram. The sum of FP32 roundoff indicators controls a common fallback to FP64. This heuristic covers a different error source from the spatial bound.

## Molecular benchmarks

[All totals and diagnostics](benchmarks/open_molecules.csv) use fixed geometries from [the driver](benchmarks/open_molecules.py), all-electron def2-SVP, unrestricted HF and unrestricted PBE. PySCF supplies UMP2, UCCSD and perturbative triples on UHF orbitals. For one electron all pair-correlation reference terms vanish analytically. The V100 solves the dense ring equation in FP64 with one refinement step. EXX on PBE orbitals is the HF energy functional evaluated on the PBE density matrix, including nuclear repulsion. The two ring columns use PBE gaps. The CSV also includes the UHF-orbital series.

| Species | UCCSD(T) total, Ha | EXX + dRPA error, mHa | With SOSEX, mHa |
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

CN has substantial UHF spin contamination, $\langle S^2\rangle=1.176$ versus 0.750 for a pure doublet. Its UHF-based coupled-cluster reference warrants caution. The smaller absolute total-energy errors after SOSEX do not carry over to these reactions.

[Energy differences](benchmarks/open_reactions.csv) use products minus reactants, multiplied by 27.211386 eV/Ha. Water ionization is vertical with a free electron of zero energy. Dissociation energies use a triplet O atom, with no thermal or zero-point terms.

| Method | H₂O ionization, eV | O₂ → 2 O, eV | OH → O + H, eV | MAE, eV |
|---|---:|---:|---:|---:|
| UCCSD(T) | 12.067 | 4.718 | 4.182 | 0 |
| UCCSD | 12.043 | 4.499 | 4.157 | 0.090 |
| UMP2 | 12.237 | 5.222 | 4.170 | 0.228 |
| PBE | 12.383 | 6.432 | 4.568 | 0.805 |
| EXX + dRPA on PBE | 12.157 | 4.508 | 4.078 | 0.135 |
| EXX + dRPA + SOSEX on PBE | 11.968 | 3.913 | 4.039 | 0.349 |
| UHF + dRPA | 11.946 | 3.951 | 3.779 | 0.431 |
| UHF + dRPA + SOSEX | 11.728 | 3.449 | 3.772 | 0.673 |

For O₂, the SOSEX increment to the dissociation energy is $(2\times0.089087-0.200034)\times27.211386=-0.595$ eV. It lowers an already underestimated energy.

## Rare-gas crystals

[Full-grid V100 FFTDF results](benchmarks/rare_gas.csv) use one atom per primitive fcc cell, GTH-DZVP, GTH-PBE pseudopotentials and frozen PBE orbitals. The [driver](benchmarks/rare_gas.py) uses Ewald-corrected EXX and dense direct and crossed integrals with the FFTDF zero-mode convention. The reference lattice constants and cohesive energies are from [Tran et al., Table III](https://arxiv.org/abs/1903.00284), CCSD(T) including two-, three- and four-body terms without zero-point motion.

Each bulk mesh of $n^3$ k points and $g^3$ grid points is paired with a single atom in an $n$-fold linear expansion at Γ on $(ng)^3$ points. This preserves real-grid spacing and reciprocal sampling of the supercell. The atomic reference retains periodic images. No ghost-basis correction was applied. Positive values indicate binding, $E_{\rm coh}=(E_{\rm dilute}-E_{\rm bulk})\times27211.386$ meV/atom.

| Solid | $a$, Å | $g$ | $n$ | PBE | EXX | dRPA increment | EXX + dRPA | With SOSEX | Reference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ne | 4.30 | 41 | 2 | 52.41 | −19.24 | 23.94 | 4.70 | 0.06 | 26 |
| Ne | 4.30 | 41 | 3 | 46.32 | −8.79 | 18.57 | 9.78 | 6.58 | 26 |
| Ar | 5.25 | 29 | 2 | −85.66 | −170.57 | 51.82 | −118.75 | −122.57 | 88 |
| Ar | 5.25 | 29 | 3 | −1.12 | −83.07 | 57.22 | −25.85 | −29.13 | 88 |

At $n=3$, refining Ne from $g=35$ to 41 changes the corrected energy by 0.26 meV/atom. For Ar, $g=25$ to 29 changes it by less than 0.001 meV/atom. Changing $n$ shifts the fine-grid Ar result by 93.44 meV/atom. Both the k mesh and reference image separation vary in that comparison. Ring correlation gives an attractive contribution in both solids. SOSEX weakens it by about 3.2 meV/atom. Ar remains unbound, and the finite-size and basis errors preclude a quantitative claim of better cohesion.

## Spin-polarized periodic crystal

[The O₂ driver](benchmarks/open_crystal.py) models one triplet molecule aligned along $z$ in a tetragonal 3.8 × 3.8 × 4.9 Å cell with a 1.2075 Å bond. Periodic replicas have parallel spin. This is a model insulating crystal, with no claim about the magnetic ground state of solid oxygen. KUKS/PBE converged at a $10^{-10}$ Ha energy tolerance with GTH-DZVP, GTH-PBE, a 19 × 19 × 25 real-space grid and a 2 × 2 × 1 k mesh. There are seven α and five β occupied bands, 952 transitions per transfer and positive same-spin indirect gaps of 0.377871 and 0.280640 Ha.

[Measurements](benchmarks/open_crystal.csv) use `weighted_fit=True`, unweighted point selection, `shared_taus`, `s_tol=1e-10`, `bounds="gram"`, FP64 and every displacement. Each error is absolute in Ha/cell relative to a dense solution with the same fitted interaction. Timings are individual synchronized runs. Pool MiB counts CuPy reserved blocks including reusable memory at the end of the calculation. It excludes allocations outside the pool. Plan caches and free blocks were cleared before each run.

| Points | Nodes | dRPA error | SOSEX error | Galerkin s | Prepare and bound s | Shells s | Pool MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 2 | 2.63e−4 | 6.21e−4 | 0.083 | 0.054 | 0.009 | 50.5 |
| 48 | 4 | 2.50e−7 | 3.03e−6 | 0.094 | 0.039 | 0.015 | 57.3 |
| 48 | 6 | 1.45e−9 | 6.36e−8 | 2.209 | 0.087 | 0.031 | 69.4 |
| 72 | 2 | 6.39e−5 | 3.68e−5 | 0.056 | 0.018 | 0.014 | 148.7 |
| 72 | 4 | 5.89e−8 | 2.59e−6 | 0.105 | 0.045 | 0.038 | 175.4 |
| 72 | 6 | 5.27e−10 | 2.50e−8 | 0.178 | 0.078 | 0.081 | 211.2 |

Fitting took 0.271 s for 48 points and 0.105 s for 72, including first-use overhead. The 48-point six-node solve is a timing outlier. Dense dRPA + SOSEX changes from −0.290845 to −0.307442 Ha/cell between the two fits, a shift of 16.60 mHa/cell. This dominates the remaining time-basis error. For 72 points and six nodes, omitting nonlocal shells would change SOSEX by $7.78\times 10^{-7}$ Ha/cell while the Gram bound is 45.04 Ha/cell. This loose bound gives no useful cutoff here.

## Verification and reproduction

One Tesla V100-SXM2 with 16 GiB, CUDA 12.4.1, Python 3.12, NumPy 2.5.5, SciPy 1.18.1, PySCF 2.15.1 and CuPy 13.6.0 ran the full suite. All 84 tests passed with zero skips. Ruff lint and format checks passed. [Explicit-spin tests](tests/test_spin.py) include both NumPy and CuPy, an empty β space, independent complex orbitals, FP32 fallback, and a comparison of crossed FFTDF matrix elements against PySCF at non-self-inverse transfers.

| Check | Result |
|---|---|
| Identical restricted and explicit-spin orbitals | Each dRPA and SOSEX difference ≤ 1e−13 Ha for H₂O, N₂ and He on HF and PBE orbitals, and ≤ 1e−13 Ha/cell for Si and LiH on PBE orbitals |
| H and H₂⁺ | dRPA + SOSEX = 0 in all four molecular runs |
| First-order amplitudes vs PySCF UMP2 | Both SS and OS errors ≤ 1.12e−16 Ha across the molecular set |
| Dense residual and Casida | Maximum Frobenius residual 6.68e−15 Ha and maximum energy difference 7.22e−16 Ha across the two orbital series |
| Periodic KUKS | Maximum pairwise energy difference below 2e−15 Ha/cell in the run below |

The periodic precision test uses three H atoms with two occupied α bands and one β band, GTH-SZV, two k points, six weighted points, a weighted fit and two shared time nodes. Both devices build the factors independently from the same converged KUKS orbitals. Eight transitions per transfer allow the Galerkin span to recover the dense answer for this fitted interaction. The larger O₂ calculation above measures truncation separately.

| Method | dRPA, Ha/cell | SOSEX, Ha/cell |
|---|---:|---:|
| Dense CPU | −0.02950757304294411 | 0.01497075567716881 |
| Galerkin CPU | −0.02950757304294416 | 0.01497075567716883 |
| Galerkin V100 | −0.02950757304294608 | 0.01497075567716910 |

Run from the repository root with the test and CUDA 12 dependencies installed. The molecular driver resumes completed species from `open_molecules.csv` in the current directory. Each rare-gas invocation writes one row, combined in the [published table](benchmarks/rare_gas.csv).

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
ruff check
ruff format --check
python -m pytest -qs
python -m benchmarks.open_molecules
python -m benchmarks.open_crystal
for n in 2 3
do
    python -m benchmarks.rare_gas Ne 35 --n "$n"
    python -m benchmarks.rare_gas Ne 41 --n "$n"
    python -m benchmarks.rare_gas Ar 25 --n "$n"
    python -m benchmarks.rare_gas Ar 29 --n "$n"
done
```
