# Laplace–Galerkin drCCD and SOSEX on a Tesla V100

On silicon with GTH-DZVP, 64 k points, 104 interpolation points and two
Laplace nodes, a full calculation after fitting took 167.10 s on the CPU
and 7.05 s on the V100. The measured speedup was 23.71×. Cutting the
occupied line at radius one saved another 3.58 s on the GPU and changed
SOSEX by −5.20e-4 Ha/cell. The conversion for silicon is
−0.000519931 × 27,211.386 / 2 = −7.07 meV/atom.

## Silicon

All rows use the same unweighted fit for both backends and the default
`s_tol=1e-10`. Peak RSS refers to the CPU process. Pool figures describe
live allocations on the GPU. Memory columns are in MiB.

| Basis | Mesh | P | Nodes | Radius | CPU s | GPU s | CPU/GPU | RSS | Pool | GPU sampled | Cutoff error, Ha/cell |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| SZV | 2³ | 32 | 4 | Full | 0.305 | 0.182 | 1.68× | 201 | 15.8 | 380 | 0 |
| DZVP | 3³ | 104 | 2 | Full | 35.397 | 1.517 | 23.34× | 948 | 145.3 | 598 | 0 |
| DZVP | 4³ | 104 | 2 | 1 | 73.604 | 3.466 | 21.24× | 1357 | 250.3 | 808 | −5.19931e-4 |
| DZVP | 4³ | 104 | 2 | Full | 167.099 | 7.048 | 23.71× | 1357 | 250.3 | 808 | 0 |
| DZVP | 5³ | 48 | 2 | 1 | 15.800 | 1.958 | 8.07× | 970 | 144.9 | 636 | +8.47882e-5 |
| DZVP | 5³ | 48 | 2 | Full | 65.233 | 5.193 | 12.56× | 970 | 144.9 | 636 | 0 |

At fixed P = 104 the live pool grew from 145.3 to 250.3 MiB between 27
and 64 k points. At 125 k points we reduced P to 48 to limit the cost of
the full CPU reference. The automatic point block was 7, 3 and 7 for
the three DZVP meshes. The shell contraction alone sped up by 163.883 / 6.195 =
26.46× on the V100 at 4³. The post-fit ratio includes the solve,
where the CPU to GPU time ratio was only 3.110 / 0.850 = 3.66.

## Two-band model

The CPU wins for all three meshes. The projected matrices have at most
four rows, and the GPU still launches separate operations for every
transfer and displacement. At 512 k points the GPU solve alone took more
time than the whole CPU calculation. The radius-one sum keeps 27
displacements on all three meshes.

| k points | Radius | CPU s | GPU s | CPU/GPU | RSS MiB | Pool MiB | GPU sampled MiB | Cutoff error, Ha/cell |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 0.0279 | 0.3431 | 0.081× | 117 | 0.57 | 358 | −3.008e-9 |
| 64 | Full | 0.0417 | 0.4392 | 0.095× | 117 | 0.57 | 358 | 0 |
| 216 | 1 | 0.0655 | 0.9645 | 0.068× | 118 | 0.67 | 358 | −2.717e-9 |
| 216 | Full | 0.1533 | 1.4588 | 0.105× | 118 | 0.67 | 358 | 0 |
| 512 | 1 | 0.1396 | 2.2307 | 0.063× | 120 | 0.85 | 360 | −2.740e-9 |
| 512 | Full | 0.3848 | 3.5109 | 0.110× | 120 | 0.85 | 360 | 0 |

## Numerical accuracy

The entries below are absolute CPU/GPU differences in Ha/cell. The shell
and bound entries give maxima over radii. Each backend solves for its own
cores using the same inputs. The last column repeats the bound calculation
with the GPU cores supplied to both backends.

| Mesh | dRPA | Full SOSEX | Shell | Bound, independent cores | Bound, same GPU cores |
|---|---:|---:|---:|---:|---:|
| 2³ | 0 | 6.89e-15 | 6.79e-13 | 4.10e-6 | 0 |
| 3³ | 2.05e-15 | 1.01e-15 | 2.08e-13 | 3.06e-6 | 0 |
| 4³ | 1.11e-16 | 6.94e-17 | 1.11e-14 | 3.62e-9 | 7.28e-12 |
| 5³ | 2.78e-17 | 1.39e-17 | 1.51e-15 | 1.07e-9 | 2.84e-14 |

**The default independent-core bounds exceed the 1e-11 absolute target.**
The energy and shell tests pass it. The bound uses sums of absolute core
entries, so large coefficients that cancel in an amplitude still contribute
to the bound. On SZV, both backends kept an average of 103.875 directions.
The largest difference in a core entry was 0.01473 even though mean dRPA
agreed to the printed precision. Raising `s_tol` to 1e-4 reduced the mean
rank to 55.5 and the bound difference to 1.53e-12, while changing dRPA
by 2.87e-6 Ha/cell. This tradeoff is why the default was left unchanged.

Even at fixed cores, the target of 1e-12 is smaller than one float64 step
at some of these bounds. At 3³ the radius-zero bound was about 78,297
Ha/cell. Repeating the comparison with the CPU cores gave a one-step
difference of 1.46e-11. At 4³ the GPU-core difference of 7.28e-12 is also
one step. The bound is conservative and covers only truncation at fixed
cores. The measured signed cutoff errors in the table above are much more
informative for these meshes.

## Fixed-fit checks

The [additional comparisons](benchmarks/cuda_parity.csv) use the same fit
on both backends within each row. We selected these settings after inspecting
the sensitivity scan. They test reproducibility across backends. They do
not establish convergence of the fit or of the projected amplitudes.

| Mesh | P | Nodes | Weighting | `s_tol` | dRPA | SOSEX | Max shell | Max bound | Max bound, same CPU cores |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 2³ | 32 | 4 | Uniform | 1e-4 | 2.78e-17 | 1.39e-17 | 7.98e-17 | 1.53e-12 | 0 |
| 3³ | 104 | 2 | Inverse gap | 1e-2 | 8.88e-16 | 1.25e-16 | 9.71e-17 | 3.18e-12 | 0 |
| 4³ | 104 | 2 | Inverse gap | 1e-2 | 1.11e-16 | 1.39e-17 | 3.64e-17 | 9.09e-13 | 9.09e-13 |
| 5³ | 48 | 1 | Uniform | 1e-10 | 5.55e-17 | 5.55e-17 | 2.08e-16 | 2.42e-12 | 5.68e-14 |

All differences are absolute in Ha/cell. These four comparisons meet
1e-11 with independently computed cores and 1e-12 for the bound with
identical cores. The timing tables use the original default parameters.

For 104 points we used the existing inverse-gap weighting for point selection.
At the same weighted fit, raising the threshold from 1e-10 to 0.01 changed
dRPA by +0.008523 Ha/cell at 3³ and +0.008356 Ha/cell at 4³. The independent
bound differences fell from 2.92e-8 to 3.18e-12 and from 9.82e-8 to 9.09e-13
Ha/cell, respectively. The 5³ check uses only the time-zero node, which
changes dRPA by +0.013869 Ha/cell relative to the two-node timing case.
The 2³ check uses the four-node grid and `s_tol=1e-4`.

## Measurement protocol

Each timing pair ran sequentially on the same Open-SAI 16V100 node, in
separate Python processes. The allocation provided eight logical CPUs on an
AMD Ryzen Threadripper PRO 5995WX, 15 GiB of RAM and one Tesla V100-SXM2
with 16,384 MiB. The CPU used eight displacement workers, one BLAS thread
per worker and the default single-threaded SciPy FFT. The GPU used one CUDA
stream. Both paths used complex128 orbitals and float64 energies.

The environment had Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, PySCF 2.15.1,
CuPy 13.6.0, CUDA toolkit 12.4.1, driver 550.163.01 and CUDA runtime API
version 12090 as reported by CuPy. The test runner was pytest 9.2.0.

The [individual measurements](benchmarks/cuda_galerkin.csv) use seconds and
Ha per primitive cell. The reported time after fitting adds `solve_cores`,
`prepare(bounds=True)`, `bounds()` and one call to `shells` at the specified
radius. Speedup divides CPU seconds by GPU seconds. The two radii share the
first three timings. SCF, fitting, input transfers, warm-up and cross-checks
are excluded. Both ends of every GPU interval synchronize the current stream.
The model uses the median of three calls per stage and silicon uses one timed
call per stage after warm-up. The dRPA value averages `Block.energy` over all
transfers in the warm-up solve.

Host memory is the Linux process high-water RSS through the timed runs.
Device memory follows the repository's `Peak` hook and counts live CuPy pool
allocations, including inputs, during a separate warm-up solve, preparation,
bound and one displacement. Each GPU displacement reuses the same workspace
shapes. Cached free blocks, CUDA context and external allocations are excluded.
These figures describe a case, shared by its two radius rows. The default
point block targets 32 MiB per FFT work array, with a minimum of one point.
The [sampled GPU peaks](benchmarks/cuda_memory.csv) include context and
cache. A separate pass through the GPU command with one repeat sampled
`nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits --loop-ms=50`.
Only samples matching the benchmark process ID were included. Short peaks
between samples can be missed.

Silicon uses a two-atom primitive cell at 5.431 angstrom, PBE with GTH-PBE
pseudopotentials, a 21³ real-space grid and an SCF threshold of 1e-9 Ha.
All four SCFs converged. Each comparison reuses the same saved ISDF fit,
computed once by `Factors.build` on the GPU. The time nodes come from
`shared_taus`. The two-band model uses [the original generator](benchmarks/galerkin.py)
and nodes 0 and 1. All transfers are included. The cutoff error subtracts
the full SOSEX on the same mesh, fit, time grid and backend from the truncated
value. A radius of one covers the entire 2³ or 3³ mesh. Changing the point
count across meshes prevents a direct inference about k-point convergence.

## Reproduction

Install the project with `python -m pip install -e '.[cuda12,test]'` in a
CUDA 12 environment. Run the following from the checkout in a GPU allocation.
Use a fresh output directory for a new geometry or orbital calculation.

```bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OMP_NUM_THREADS=4 python -m pytest -q -rs --tb=short
ruff check
ruff format --check
for n in 4 6 8; do
    for backend in cpu gpu; do
        python -m benchmarks.cuda_galerkin "$backend" model "$n" 2 --repeat 3 --directory runs
    done
done

for n in 2 3 4 5; do
    basis=dzvp
    p=104
    m=2
    if [ "$n" = 2 ]; then
        basis=szv
        p=32
        m=4
    fi
    if [ "$n" = 5 ]; then
        p=48
    fi
    for backend in fit gpu cpu scan; do
        python -m benchmarks.cuda_galerkin "$backend" "$basis" "$n" "$p" --nodes "$m" --directory runs
    done
    if [ "$n" != 2 ]; then
        python -m benchmarks.cuda_galerkin scan "$basis" "$n" "$p" --nodes 1 --directory runs
    fi
done

for n in 3 4; do
    python -m benchmarks.cuda_galerkin fit dzvp "$n" 104 --weighted --directory runs
    python -m benchmarks.cuda_galerkin scan dzvp "$n" 104 --weighted --tolerances 1e-10 1e-4 1e-3 1e-2 --directory runs
    python -m benchmarks.cuda_galerkin fit dzvp "$n" 52 --directory runs
    python -m benchmarks.cuda_galerkin scan dzvp "$n" 52 --tolerances 1e-10 1e-4 1e-3 1e-2 --directory runs
done

python -m benchmarks.cuda_galerkin scan szv 2 32 --nodes 4 --tolerances 1e-4 --check-shells --directory runs
for n in 3 4; do
    python -m benchmarks.cuda_galerkin scan dzvp "$n" 104 --weighted --tolerances 1e-2 --check-shells --directory runs
done
python -m benchmarks.cuda_galerkin scan dzvp 5 48 --nodes 1 --tolerances 1e-10 --check-shells --directory runs
```

The [benchmark program](benchmarks/cuda_galerkin.py) writes two rows per
timing file. The shell and bound columns list values in increasing radius
order, separated by spaces. The [sensitivity scan](benchmarks/cuda_sensitivity.csv)
records one row per mesh, point count, weighting, node count and overlap
threshold. The combined scan and parity CSVs include a `weighted` column
from the input fit (0 for uniform, 1 for inverse gaps). A fit can vary
with changes in SCF orbitals or pivot order. Keep the saved fit identical
across a CPU/GPU pair.

## Verification

The full test run used the same GPU allocation size and four OpenMP
threads. The four CUDA tests ran alongside all CPU tests, including the
periodic PySCF cases.

```text
....................................                                     [100%]
36 passed in 37.60s
```
