# MgO conditioning and the SOSEX precision guard

**The large shell cancellation originates in the fitted point basis.** The time expansion amplifies the core norm and the triangle/Gram estimates, though it is not required for the cancellation to occur. None of the tested rank cuts removed the cancellation while preserving FP64 accuracy, so the original rank criteria and FP64 contraction are left unchanged.

All results use a Tesla V100 on [Open-SAI](https://www.open-sai.com/?lang=en-US), PySCF 2.15.1, CuPy 13.6.0, GTH-DZVP/PBE, a 21³ grid, and the two-atom cells in [systems.py](../kisdf_rccd/systems.py). Each pair uses the same frozen orbitals with uniform point selection; weighting refers to inverse-gap least squares (`weighted_fit=True`).

## Spectra

Let $`R_{kia,I}=o_{kIi}v^*_{k+q,Ia}`$. The sampled Gram is $`G=R^\dagger D R`$ with $`D=1`$ or $`\mathrm{diag}(1/\Delta)`$. Interpolation uses $`G^+`$, and the projected interaction enters exchange as $`V=2\,\mathrm{kernel}/N_k`$. The weighted time overlap in the solve is $`M_0=U^\dagger U`$ for $`U=[e^{-\tau_t\Delta}RC]_t`$ and $`CC^\dagger=V`$, while $`Z`$ is the point-by-time amplitude core after the solve.

[All 86 MgO momentum rows](mgo_spectra.csv) record both raw and retained spectra, ranks, extrema, and Frobenius norms. Below, two nodes are used; condition numbers and norms are maxima over transfers, the retained minimum is the minimum over transfers, and every fit retained all $`P`$ points.

| Mesh / $`P`$ | Fit | cond $`G`$ | max abs $`V`$ | norm $`V`$ | cond retained $`M_0`$ | min retained $`M_0`$ | max abs $`Z`$ | norm $`Z`$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2³ / 156 | uniform | 4.76e11 | 8.50e5 | 3.08e6 | 3.47e6 | 5.55e−7 | 4.79e6 | 2.64e7 |
| 2³ / 156 | weighted | 7.08e11 | 3.16e6 | 1.02e7 | 1.52e6 | 1.26e−6 | 1.45e7 | 7.03e7 |
| 3³ / 104 | uniform | 2.05e10 | 1.55e4 | 1.90e5 | 1.54e7 | 1.25e−7 | 1.42e5 | 2.36e6 |
| 3³ / 104 | weighted | 1.91e10 | 2.95e4 | 2.71e5 | 6.08e6 | 3.17e−7 | 2.36e5 | 3.16e6 |
| 2³ / 208 | uniform | 5.81e11 | 2.79e5 | 1.41e6 | 9.04e6 | 2.13e−7 | 2.08e6 | 1.90e7 |
| 2³ / 208 | weighted | 9.01e11 | 3.84e5 | 2.46e6 | 7.38e6 | 2.61e−7 | 2.84e6 | 2.23e7 |

[Subspace diagnostics](mgo_subspace.csv) use a direct SVD of $`W=[e^{-\tau_t\Delta}R]_t`$ with rank tolerance $`\varepsilon_{64}\max(\mathrm{shape}(W))\sigma_1`$. All transfers have full column rank (312, 208, and 416 columns in the three two-node cases), leaving no exact numerical nullspace to project out. Writing $`D^{1/2}R=L\Sigma H^\dagger`$, restricting $`V`$ and $`Z`$ to strong directions ($`\sigma_j^2>10^{-8}\sigma_1^2`$) leaves at most 1.52% of the norm of $`V`$ and 2.24% of the norm of $`Z`$ on weighted 2³/156: the 35–37 weak directions carry almost all coefficient scale. A full-rank basis change $`B=\Sigma H^\dagger`$ gives $`\|BVB^\dagger\|_F\le 1.60`$ and time-block norm of $`Z`$ at most `75.23`, but returning to the separable point-by-point contraction restores the large coefficients; projecting a single occupied line onto a shell breaks the cancellations that hold across a complete transition.

## Interventions

On 2³/156, a **single** time node already produces `+5159.65` and `−5159.54 Ha/cell` shells and a radius-zero Gram bound of `3.43e11`. Adding the second node raises the largest core norm from `2.03e6` to `7.03e7` and the bound to `2.19e12`.

[One-parameter scans](conditioning.csv) use fit cutoff `1e-12` and overlap cutoff `1e-10` by default. Raising the fit cutoff eliminates the large shells only at prohibitive dRPA cost, while raising the overlap cutoff hurts Si (`4³/208`: `+1.79` dRPA / `−4.31` SOSEX meV/atom at `1e-6`) without curing MgO:

| Mesh / $`P`$ | Change | Shell 0 (Ha/cell) | Bound 0 (Ha/cell) | dRPA Δ (meV/atom) | SOSEX Δ (meV/atom) |
|---|---|---:|---:|---:|---:|
| 2³ / 156 | default | 5499.652 | 2.192e12 | 0 | 0 |
| | fit `1e-6` | 0.536 | 4.814e6 | **+126.90** | −6.99 |
| | overlap `1e-6` | 5482.976 | 2.182e12 | +0.141 | −0.122 |
| 3³ / 104 | default | 131.785 | 7.081e10 | 0 | 0 |
| | fit `1e-6` | 1.870 | 8.651e6 | +4.587 | −0.520 |
| | overlap `1e-6` | 142.665 | 5.792e10 | +3.797 | −2.147 |
| 2³ / 208 | default | 438.578 | 3.196e11 | 0 | 0 |
| | fit `1e-6` | 0.177 | 4.826e5 | +7.170 | −3.161 |
| | overlap `1e-6` | 432.099 | 2.977e11 | +2.825 | −2.207 |

## Pre-cast FP32 guard

The [guard](../kisdf_rccd/sosex.py) estimates the expected single-precision FFT roundoff scale in Ha/cell before any cast. With $`r(X)=\|X\|_F/\sqrt{\mathrm{size}(X)}`$,

```math
s = \varepsilon_{32}\sqrt{N_k}\,mP^2\,r(O)^2 r(A)^2 r(V) r(Z) / 4 .
```

If $`s`$ is nonfinite or $`s > 10^{-4}`$, `sosex` emits a `RuntimeWarning` and executes the full calculation in FP64 (`Exchange.fft_precision` reports the effective precision). The default FP64 path incurs zero extra reductions; for FP32 requests, the four norm reductions and host check take a median of **0.51 ms** across cases.

In [32 same-input comparisons](fp32_guard.csv) across Si, LiH, BN, SiC, and MgO, FP64 dRPA, $`Z`$, full SOSEX, every shell, and both bounds matched bit-for-bit (`0.0` diff). All **17 MgO** requests and **2 ill-conditioned low-$`P`$ LiH** requests fell back automatically to FP64 (`0.0` error), while all **13 well-conditioned requests** retained their original FP32 speedup (max deviation `0.248 meV/atom` on 2-node Si `2³/208`).

```sh
python -m benchmarks.conditioning MgO 2 156 --weighted-fit --fit-tol 1e-12 1e-10 1e-9 1e-8 1e-7 1e-6 --s-tol 1e-10 1e-9 1e-8 1e-7 1e-6
python -m benchmarks.conditioning MgO 3 104 --weighted-fit
python -m benchmarks.conditioning MgO 2 208 --weighted-fit
```
