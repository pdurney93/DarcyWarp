# Hāwea vertical line relaxation

A cold Warp CPU run took **292.82 s**, down from **334.93 s** on the same vCPU.
All 1,807 accepted states and signed stream exchanges were bitwise identical.
The speedup came from cheaper work per V-cycle. Both revisions performed
77,252 Krylov iterations.

## What changed

[The Rust line smoother](../../../../rust/dw-core/src/linear.rs) reuses Thomas
factors, groups columns by horizontal colour and restricts only the remaining
red residual. Warp already did those three things. The useful detail from Rust
was the use of the opposite colour for horizontal reads. The
[Warp column kernels](../../../../DARCY_WARP_PACKAGE/solvers/npf662_columns.py)
take that approach and exploit another property of this model. All three layers
have exactly the same 10,812 free positions. A single horizontal map serves an
entire column on each of the six multigrid levels.

* The CPU cache stores four adjacent columns and one row ID. Each missing face
  reads a zero-weight entry from the opposite colour. With only one colour
  the sweep omits horizontal reads. The first red solve has no black input.
  The Krylov output no longer needs to be cleared in this path.
* The top inverse already exists after diagonal assembly. One pass validates
  and factors the other two pivots and packs all 12 horizontal weights and
  seven Thomas coefficients. The serial Warp executor batches assembly in
  loops. The device and development executors keep independent lanes.
* A column's three corrections stay together through the forward and reverse
  sweeps, restriction and prolongation. One final write restores the original
  free-cell ordering. The cache needs 196 bytes per column, within the existing
  216-byte allowance. The measured hierarchy before packing the separate
  Jacobian used 9,208,876 bytes, down from 9,564,112.
* The GPU layout reads the existing direction-major arrays. One thread owns
  the entire column and keeps forward values local until back substitution.
  Both layouts call the same three-row solve. No extra GPU cache or global
  synchronization inside a sweep is needed.
* Eligibility uses the full free mask, including prescribed heads. Different
  masks, split layers and other heights keep the existing line algorithms.
  The low-memory CPU path retains its existing smoother. Neither the Rust engine, the public
  layout defaults nor the numerical tolerances changed.

## Paired cold runs

[Baseline](https://github.com/pdurney93/DarcyWarp/commit/73d237189adbf8fd2f8a00d192ad9cb2d1d0a70e)
and [optimized](https://github.com/pdurney93/DarcyWarp/commit/4a6250c4be103e8299cc56058476b01256db734d)
used Warp 1.17.0, FP64, automatic packed selection and a single pinned CPU thread.
Every run started with `model.initial`, solved the original steady period,
advanced 258 seven-step transient periods and included all 419 prescribed-stage
stream reaches. Compiling kernels in a separate process warmed only the code
cache. Timings include inputs, acceptance checks and output writes inside the
driver. Each machine ran its simulations sequentially.

| AMD EPYC 9V74, vCPU 3 | [Baseline](results/baseline/steps.csv.gz) | [Optimized](results/after/steps.csv.gz) | Reduction |
| --- | ---: | ---: | ---: |
| Wall time, s | 334.93 | 292.82 | 12.6% |
| Process CPU time, s | 334.68 | 292.51 | 12.6% |
| Transient FGMRES graph CPU time, s | 146.20 | 105.09 | 28.1% |
| Graph CPU time per transient Krylov iteration, ms | 1.900 | 1.366 | 28.1% |
| Newton iterations | 5,035 | 5,035 | 0% |
| V-cycle applications | 77,252 | 77,252 | 0% |

The [paired summary](results/summary.json) shows lower graph CPU time on
1,755 of 1,806 transient steps and lower wall time on 1,514. Graph replay
accounted for 41.11 s of the 42.17 CPU seconds saved. The process spent
187.42 CPU seconds outside transient graph replay after the change.

### Contention

We sampled Linux per-vCPU counters every second and recorded scheduler wait
at every timestep. The trace covers the whole process including startup.
The driver clock starts later. No time has been subtracted from the reported
measurements. Guest CPU accounting can include hypervisor interference.

| Trace | Process wall, s | Steal, s | Steal fraction | Scheduler wait through last step, s |
| --- | ---: | ---: | ---: | ---: |
| [Baseline](results/baseline/vcpu.csv) | 336.96 | 31.25 | 9.27% | 0.252 |
| [Optimized](results/after/vcpu.csv) | 295.07 | 29.79 | 10.10% | 0.305 |

A fixed FP64 addition probe took a median [288 ms](results/pre.json) and
[285 ms](results/post-before.json) around the first run, then
[281 ms](results/pre-after.json) and [319 ms](results/post.json) around
the second. This variation limits precision on the shared host.

### Reverse order on a second server

[GitHub Actions run 50565368559](https://github.com/pdurney93/DarcyWarp/actions/runs/50565368559)
ran the optimized Warp version first, followed by the baseline and a clean
one-worker native Rust release on vCPU 3 of an Intel Xeon 6975P-C. The
[build record](control/build.txt) and the [Rust driver](control/rust/run.json)
agree on the extension digest. The benchmark pins the native reference
to `e0e1bd1` and the workflow checks that its Rust source matches this branch.

| Execution order | Wall time, s | Graph CPU time, s | vCPU steal, s |
| --- | ---: | ---: | ---: |
| [Optimized Warp](control/after/steps.csv.gz) | 214.60 | 84.40 | [0.00](control/after/vcpu.csv) |
| [Baseline Warp](control/baseline/steps.csv.gz) | 237.81 | 105.73 | [0.00](control/baseline/vcpu.csv) |
| [Native Rust](control/rust/steps.csv.gz) | 126.02 | n/a | [0.00](control/rust/vcpu.csv) |

The [control](control/summary.json) reduced wall time by **9.8%** and graph
CPU time by **20.2%**. Graph time fell on every transient step. The FP64 probe
medians were 262 ms before the first run, 263 ms between the two Warp runs
and 262 ms after Rust. Zero reported steal cannot exclude all interference.

Each host had lower total step times in **all six** consecutive groups of 43
transient periods. The reduction ranged from 9.5% to 15.5% on AMD and 8.3%
to 12.4% on Intel. Each group uses part of the same run.
The sizes of the gains differ across processors. Use the paired measurements
on each machine. Updated Warp still took **1.70 times** the native Rust wall
time on the Intel runner. Rust used 74,587 Krylov iterations. The two backend
drivers also differ in their diagnostic and output work, so the ratio describes
the complete jobs.

## Which work got faster

The [isolated test](micro.py) captures the first transient operator after a
fresh steady solve. It uses the same deterministic test vectors for both
revisions. Eight blocks per version alternate order, with the same thread
and no concurrent simulations. The [per-block observations](results/micro.json)
include steal and scheduler wait. The factors, black corrections and five
V-cycle outputs had identical FP64 digests.

| Median time per operation | Baseline, µs | Optimized, µs | Reduction |
| --- | ---: | ---: | ---: |
| One black sweep of the fine grid | 132.98 | 53.85 | 59.5% |
| Normalization, complete V-cycle and output | 1,033.81 | 527.13 | 49.0% |
| Current-operator refresh | 3,870.67 | 2,848.71 | 26.4% |

Separate profiles measured the same first 140 transient steps, 389 Newton
iterations and 6,055 Krylov iterations. The steady step was solved first and
excluded from the sample window. Sample counts are approximate.

| Graph samples | [Baseline](results/profile-baseline/profile/samples.csv) | [Optimized](results/profile-after/profile/samples.csv) |
| --- | ---: | ---: |
| Vertical sweeps | 926 | 439 |
| Restriction | 255 | 68 |
| Prolongation | 111 | 49 |
| Export to Krylov order | 0 | 65 |
| Grouped projection | 532 | 465 |
| Packed Jacobian action | 409 | 382 |
| All graph samples | 2,830 | 2,020 |

Grouped projection now accounts for 23.0% of graph samples, vertical sweeps
21.7% and the packed Jacobian action 18.9%. The changes only affect the packed
solver. Physical evaluation and stream routing still run at every required step.

## Numerical checks

The [verifier](verify_results.py) checks the schedule, convergence, solver
path, numerical controls and diagnostics for every step. It compares the
hashes of all **58,611,852 active heads** and **757,133 signed reach rates**
with the [archived states](../arnoldi/results/after/trajectory.json). Local
runs also compare every FP64 bit against the decoded archive before releasing
temporary copies. The retained archive reconstructs every step without solving.

The largest reported relative imbalance was 1.998986e-6, below the unchanged
2e-6 limit. The largest head residual was 9.949294e-7 m, below 1e-6 m. The
largest ratio of true residual to linear target was 0.999930. All 5,021
transient linear solves used graph replay. There were no missed linear targets,
graph failures or sparse solves.

A separate [independent run](results/checked/steps.csv.gz) checked groundwater
and stream balances on the host at each step. All 1,807 passed with a peak
independent imbalance of 1.998986e-6. This run took 405.27 s with
[8.80% steal](results/checked/vcpu.csv) and reproduced every saved head and
signed reach rate. It is excluded from the performance comparison.

### GPU-layout coverage

The [direction-major test](planes.py) ran all 1,807 steps on Warp CPU using
the uncached, one-lane-per-column kernel intended for the GPU. The test
[recorded the launches](results/planes/submissions.json) and rejected
any other smoother. Graph recordings are counted once, independent of
how many times they replayed. The [full trace](results/planes/steps.csv.gz)
and [trajectory hashes](results/planes/hashes.json) match all steps.
This was a correctness check. See the [CPU timing](results/planes/warp.json) and
[contention trace](results/planes/vcpu.csv).

At source level, each three-row column with a nonzero horizontal term
now needs four neighbour indices instead of twelve. It writes three
corrections instead of five, eliminating both forward-value reloads.
These counts describe the algorithm. Caching and compilation affect
actual memory traffic.

The [CUDA build](validation/cuda.txt) compiled all four modules to SM80 PTX.
The [CUDA assembler report](validation/ptxas.txt) shows no stack frame or
spill traffic for either solve when compiling that PTX for three targets.

| Target | General segment registers per thread | Three-layer registers per thread |
| --- | ---: | ---: |
| SM80 | 39 | 32 |
| SM90 | 40 | 32 |
| SM100 | 40 | 32 |

This host has no NVIDIA device. Hardware performance, concurrent execution,
GPU rounding and CUDA graph replay still require a device test.

The byte-identical trajectory retains the [original MF6 6.6.2 comparison](../arnoldi/results/after/trajectory.json)
and the [expanded reference](../arnoldi/extra/README.md). The original 259
vectors contain 8,400,924 head values. The larger set includes period ends and
counts the single initial steady state twice to match the archive.

| MF6 reference | RMS head difference, mm | Maximum, mm | Wet/dry mismatches |
| --- | ---: | ---: | ---: |
| Original 259 vectors | 0.376374 | 5.660318 | 0 |
| All 518 archived vectors | 0.375901 | 8.078636 | 0 |

The larger maximum is the existing difference at zero-based period 157,
step 6. That period end was absent from the original output schedule.

## Reproduce

Use the [pinned Hāwea model](https://github.com/Lincoln-Environmental/DarcyWarp/blob/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea/model.dw)
as `INPUT_DIRECTORY/model.dw`. The driver verifies SHA-256
`3f0cb887954db9fb0db93f15d4919f05b473d8e4ef0e81123028abd412adba2e`.
Use Linux, an available CPU number, GCC, the [recorded Python environment](results/environment.txt),
both pinned solver commits and a full checkout of the archived data.

```bash
study=benchmark_results/hawea_cpu/warp_cold/vertical_lines
bash "$study/run.sh" INPUT_DIRECTORY FRESH_DIRECTORY 3
python "$study/verify_results.py" "$study/results"
python "$study/verify_results.py" "$study/control"
python "$study/../arnoldi/trajectory.py" after
python "$study/../arnoldi/extra_heads.py"
```

Only the first command starts fresh Hāwea simulations. The other commands
verify the saved evidence offline. The hosted control uses the `vertical` option
in the [Hāwea CPU workflow](../../../../.github/workflows/hawea-cpu.yml).

## Implementation checks

All four [GitHub checks](https://github.com/pdurney93/DarcyWarp/commit/ed0a82eacef52aa1a310b4a66d2d49438406811d)
passed on the solver push. These included the [numerical regression suite](https://github.com/pdurney93/DarcyWarp/actions/runs/50565368620),
[Rust CPU regression suite](https://github.com/pdurney93/DarcyWarp/actions/runs/50565368589),
[native transport wheel](https://github.com/pdurney93/DarcyWarp/actions/runs/50565368521)
and [Hāwea comparison](https://github.com/pdurney93/DarcyWarp/actions/runs/50565368559).

| Local scope | Result |
| --- | --- |
| [Packed solver, derivatives, streams and defaults](validation/packed.txt) | 69 tests and 85 subtests passed, 4 CUDA skips |
| [Groundwater, imports, storage, transport and adjoint guards](validation/integration.txt) | 35 tests and 137 subtests passed, 7 CUDA skips |
| [Four-worker Rust development kernels](validation/rust-dev.txt) | 20 passed, 1 CUDA skip |
| Rust type checks in [FP32](validation/kernels-float32.txt) and [FP64](validation/kernels-float64.txt) | 500 kernels in each mode |
| [Original](validation/trajectory.txt) and [expanded](validation/mf6.txt) MF6 comparisons | Saved reference data verified offline |

The [column tests](../../../../tests/test_npf_packed.py) compare both layouts
with the original Thomas sweep on irregular horizontal footprints, disconnected
columns, prescribed heads and single-colour grids. They check zero norms,
uninitialized output buffers, repeated coefficient updates, split layers and
recovery after a nonpositive second or third pivot.

Run the [test script](test.sh) separately from any timed work with the
matching Rust wheel importable, Rust available and MF6 6.6.2 on `PATH`.
The optional assembler step uses `PTXAS` pointing to CUDA 12.9.86 `ptxas`
(from `nvidia-cuda-nvcc-cu12==12.9.86` in this study).

```bash
PTXAS=/path/to/ptxas bash "$study/test.sh" FRESH_LOG_DIRECTORY
```
