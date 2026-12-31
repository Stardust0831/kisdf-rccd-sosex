# MgO conditioning and the SOSEX precision guard

**The large shell cancellation originates in the fitted point basis.** The time expansion amplifies the core norm and the triangle/Gram estimates. It is unnecessary for the cancellation to occur. None of the tested rank cuts removed it while preserving FP64. The original rank criteria and the FP64 contraction are unchanged.

All results use a Tesla V100, PySCF 2.15.1, CuPy 13.6.0, GTH-DZVP/PBE, the 21³ grid and the two-atom cells in [systems.py](../kisdf_rccd/systems.py). Each pair uses the same frozen orbitals. Point selection is uniform. Weighting refers to inverse-gap least squares. The baseline is `024dced`. Absolute differences from a previous SCF run can be large in unguarded FP32, so this study always compares implementations on identical inputs.

## Spectra

Let $R_{kia,I}=o_{kIi}v^*_{k+q,Ia}$. The sampled Gram is $G=R^\dagger D R$ with $D=1$ or $\mathrm{diag}(1/\Delta)$. Interpolation uses $G^+$, and the projected interaction enters exchange as $V=2\,\mathrm{kernel}/N_k$. The weighted time overlap in the solve is $M_0=U^\dagger U$ for $U=[e^{-\tau_t\Delta}RC]_t$ and $CC^\dagger=V$. In the code this matrix is `gram(0)`, distinct from the unweighted FFT moments. $Z$ is the point-by-time amplitude core after the solve.

[All 86 MgO momentum rows](mgo_spectra.csv) include both raw and retained spectra, ranks, extrema and Frobenius norms. Below, two nodes are used. Condition numbers and norms are maxima over transfers, the retained minimum is the minimum over transfers, and every fit retained all $P$ points. The different columns can attain their extremes at different transfers.

| Mesh / P | Fit | cond G | max abs V | norm V | cond retained M0 | min retained M0 | max abs Z | norm Z |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2³ / 156 | uniform | 4.76e11 | 8.50e5 | 3.08e6 | 3.47e6 | 5.55e-7 | 4.79e6 | 2.64e7 |
| 2³ / 156 | weighted | 7.08e11 | 3.16e6 | 1.02e7 | 1.52e6 | 1.26e-6 | 1.45e7 | 7.03e7 |
| 3³ / 104 | uniform | 2.05e10 | 1.55e4 | 1.90e5 | 1.54e7 | 1.25e-7 | 1.42e5 | 2.36e6 |
| 3³ / 104 | weighted | 1.91e10 | 2.95e4 | 2.71e5 | 6.08e6 | 3.17e-7 | 2.36e5 | 3.16e6 |
| 2³ / 208 | uniform | 5.81e11 | 2.79e5 | 1.41e6 | 9.04e6 | 2.13e-7 | 2.08e6 | 1.90e7 |
| 2³ / 208 | weighted | 9.01e11 | 3.84e5 | 2.46e6 | 7.38e6 | 2.61e-7 | 2.84e6 | 2.23e7 |

[Subspace diagnostics](mgo_subspace.csv) use a direct SVD of $W=[e^{-\tau_t\Delta}R]_t$ with rank tolerance $\epsilon_{64}\max(\mathrm{shape}(W))\sigma_1$. All transfers have full column rank, including 312, 208 and 416 columns in the three two-node cases. There is no numerical nullspace to project out at this tolerance. Write $D^{1/2}R=L\Sigma H^\dagger$. The `strong_ratio` columns are the Frobenius norms of the cores restricted on both sides to columns of $H$ with $\sigma_j^2>10^{-8}\sigma_1^2$, divided by the corresponding original norms. The restriction repeats on each time block for $Z$.

For weighted 2³/156, the 35–37 weak directions account for almost all of the coefficient scale. Restriction leaves at most 1.52% of the norm of $V$ and 2.24% of the norm of $Z$. A full-rank change of coordinates $B=\Sigma H^\dagger$ yields $\|BVB^\dagger\|_F\le1.60$ and the analogous time-block norm of $Z$ is at most 75.23. This moves the large factors into the inverse basis change. The transformed columns mix different sample products. Returning to the separable point contraction recovers the same coefficients. In particular, independently projecting one occupied line onto a shell breaks the cancellations between products that hold for a complete transition. Absolute norms in the bounds lose those cancellations too.

## Interventions

On 2³/156, a **single** time node already gives $+5159.65$ and $-5159.54$ Ha/cell and a radius-zero Gram bound of $3.43\times10^{11}$. Adding the second node increases the largest core norm from $2.03\times10^6$ to $7.03\times10^7$ and the bound to $2.19\times10^{12}$. On 3³/104 the first shell actually decreases from 294.57 to 131.78 Ha/cell as the norm grows. The overlap amplification alone cannot explain the shells.

[One-parameter scans](conditioning.csv) use fit cutoff $10^{-12}$ and overlap cutoff $10^{-10}$ by default. In all three weighted cases raising the latter through $10^{-7}$ leaves the results unchanged because the existing noise floor dominates. The table shows the two-node first shell and Gram bound in Ha/cell. Energy changes in meV/atom compare to the default fit on the same mesh, using $27211.386/2=13605.693$ meV/atom per Ha/cell.

| Mesh / P | Change | Shell 0 | Bound 0 | dRPA change | SOSEX change |
|---|---|---:|---:|---:|---:|
| 2³ / 156 | default | 5499.652 | 2.192e12 | 0 | 0 |
| | fit 1e-6 | 0.536 | 4.814e6 | +126.90 | -6.99 |
| | overlap 1e-6 | 5482.976 | 2.182e12 | +0.141 | -0.122 |
| 3³ / 104 | default | 131.785 | 7.081e10 | 0 | 0 |
| | fit 1e-6 | 1.870 | 8.651e6 | +4.587 | -0.520 |
| | overlap 1e-6 | 142.665 | 5.792e10 | +3.797 | -2.147 |
| 2³ / 208 | default | 438.578 | 3.196e11 | 0 | 0 |
| | fit 1e-6 | 0.177 | 4.826e5 | +7.170 | -3.161 |
| | overlap 1e-6 | 432.099 | 2.977e11 | +2.825 | -2.207 |

At Si 4³/208, overlap cutoff $10^{-6}$ changed dRPA by +1.782 and SOSEX by -4.285 meV/atom for the uniform fit, and +1.794 and -4.311 for the weighted fit. The unweighted total change was -2.503 meV/atom. The default weighted Si retained overlap condition number reaches $1.88\times10^9$ while shell zero is just 0.07750 Ha/cell.

## FP32 requests

The [guard](../kisdf_rccd/sosex.py) estimates a scale in Ha/cell before any cast. For $r(X)=\|X\|_F/\sqrt{\mathrm{size}(X)}$ it uses
$$
s=\epsilon_{32}\sqrt{N_k}\,mP^2\,r(O)^2r(A)^2r(V)r(Z)/4 .
$$
This assumes incoherent summation and uses the normalizations of the two inner transforms. It is a heuristic. It cannot certify an error tolerance. Nonfinite $s$ or $s>10^{-4}$ generates a RuntimeWarning and keeps the full calculation in FP64. Read `Exchange.fft_precision` for the effective choice. The FP64 path has no extra reductions. For FP32 requests, the four norm reductions and host check took a median of 0.51 ms across cases, measured over 20 calls per case.

In [32 same-input comparisons](fp32_guard.csv), FP64 dRPA, $Z$, full SOSEX, every shell and both bounds matched the baseline exactly for Si, LiH, BN, SiC and MgO. All 17 MgO and two LiH requests fell back, matching FP64 exactly. The 13 other requests retained their original FP32 output. Their largest deviation from FP64 was 0.2483 meV/atom on Si 2³/208 with two nodes. The large **FP64** shells and bounds remain. The guard prevents the observed FP32 failure without changing the fit or projected problem.

To repeat the spectral scans, use the [diagnostic driver](conditioning.py) in a fresh process. Omit `--weighted-fit` for the uniform comparison.

```sh
python -m benchmarks.conditioning MgO 2 156 --weighted-fit --fit-tol 1e-12 1e-10 1e-9 1e-8 1e-7 1e-6 --s-tol 1e-10 1e-9 1e-8 1e-7 1e-6
python -m benchmarks.conditioning MgO 3 104 --weighted-fit
python -m benchmarks.conditioning MgO 2 208 --weighted-fit
```
