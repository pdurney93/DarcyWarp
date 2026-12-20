# Hāwea on the packed Warp CPU V-cycle

The [cached Jacobian study](warp_cold/jacobian/README.md) compares the
current Warp solver with its predecessor. It includes both run orders
on two CPUs, per-second contention traces, a one-worker Rust reference,
the full 1,807-step independent check and tests on other grids.

Earlier studies cover [Arnoldi projection](warp_cold/projection/README.md)
and [vertical line relaxation](warp_cold/vertical_lines/README.md). The
[packed FGMRES comparison](warp_cold/arnoldi/README.md) reduced the total
Krylov iteration count from 94,740 to 77,252. The line, projection and
Jacobian changes retained that count and the same FP64 trajectory.
[Check the saved results](warp_cold/arnoldi/README.md#reuse-the-saved-runs)
for all active heads and signed reach exchanges.

The [earlier CPU comparison](warp_cold/column_sweeps/README.md) pairs the
earlier and updated Warp solvers, checks the native Rust timing on two
revisions and measures CPU contention on separate servers.

The [previous Warp CPU solver](warp_cold/packed_cpu/README.md) completed
all 1,807 steps in **527.55 seconds** from the initial heads in `model.dw`.
The [previous measurements](warp_cold/README.md) took 1,041.06 and
635.08 seconds. [Read the stored results](warp_cold/REPRODUCE.md)
to inspect any step or check the MODFLOW comparison without running the solvers.
The current runner also accepts `--device cuda:0 --profile packed` for GPU tests.

## Historical measurements

[Three-page performance report](Hawea-CPU-report.pdf) · [All 13 full runs and their source records](timings.csv)

The [independent audit](../rust_cpu/hawea/audit/README.md) compares fresh
full runs on both Rust branches with MODFLOW and the two Warp CPU paths.
It distinguishes the historical benchmark controls from the defaults.

For a layered Hāwea CPU run, the **native Rust solver** was fastest.
With other local simulations and tests finished, native acceptance
and the published solver controls completed 1,807 steps in **249.58 s**
on one requested worker.
The earlier 284.23 s figure covered only the first 1,541 steps of a
different run that took 328.75 s overall.

| Full run, one worker | Elapsed (s) | Process CPU (s) | Time / MF6 |
| --- | ---: | ---: | ---: |
| Rust native acceptance, repeat | 249.58 | 248.67 | 0.39× |
| Rust native acceptance, concurrent work | 328.75 | 292.73 | 0.52× |
| Rust with independent checks | 507.48 | 496.87 | 0.80× |
| MODFLOW 6.6.2 | 637.46 | 611.69 | 1.00× |
| Packed Warp CPU | 1,079.01 | 1,020.98 | 1.69× |
| Packed Warp CPU with independent checks | 1,226.06 | 1,166.92 | 1.92× |
| Original Warp CPU with SuperLU | 1,666.74 | 1,651.47 | 2.61× |

The [native Rust runner](https://github.com/pdurney93/DarcyWarp/tree/feature/rust-cpu/benchmark_results/rust_cpu/hawea)
calls the compiled solver directly. The Warp path separately implements
the vertical line V-cycle in Warp kernels. Native Rust took 142,170 FGMRES
iterations and Warp took 94,465. In the separate Warp profile the V-cycle
accounted for 6.22 of 24.75 process CPU seconds. The projection and reduction
kernels used 5.88 s and the Jacobian action took 3.81 s.

The packed Warp CPU solver completed all 1,807 steps in **1,079.01 s** with
device checks, or **1,226.06 s** with independent groundwater and stream
checks at every step. Both runs retained the original 419 prescribed-stage
reaches. Neither used a sparse solve. Their step diagnostics and all 518
saved head vectors matched exactly.

[Summary](results/comparison.json) · [Step log](results/steps.csv) · [Head comparisons](results/weekly.csv) · [Lossless head vectors](results/heads) · [Native Rust results](https://github.com/pdurney93/DarcyWarp/tree/313c1961457836801b7606974d51bee84d66415d/benchmark_results/rust_cpu/hawea)

## What changed

At [914a829](https://github.com/pdurney93/DarcyWarp/commit/914a829beedd9c8c0a279a6e37cc6d5a6f90288f)
automatic selection excluded streams. Forcing the old packed path took
[501, 1,852 and 1,390 FGMRES iterations](previous_packed_steps.csv) on the first
three steps. The runner blocked a direct recovery request at period 1,
step 2 after 25.87 s. That partial run has no full-model timing.

The [updated Warp solver](https://github.com/pdurney93/DarcyWarp/commit/f3cded5221f5b8ac6e0f3ddd0cbd2bd3fa268f21)
used 25, 96 and 60 iterations for those three steps, then 50 for the step
that had failed. The [packed hierarchy](../../NPF_PACKED.md) uses current
coefficients, boundary and storage derivatives, horizontal coarsening and
vertical line relaxation. FGMRES tightens the estimated stopping threshold
if the true residual misses the target. The actual convergence test stays
fixed. The [native Rust solver](https://github.com/pdurney93/DarcyWarp/blob/313c1961457836801b7606974d51bee84d66415d/rust/dw-core/src/flow.rs)
and Warp implement these ideas separately.

The full Warp runs used a warm kernel cache, one CPU worker and automatic
layout selection on the fast FP64 NPF path. Timing starts after reading
the model and steady guess and includes forcing updates, setup and snapshots.
The runs overlapped each other and other CPU activity on a shared four-core
quota. The total process CPU times were 1,020.98 and 1,166.92 s.
The independently checked run spent 128.17 s in the audit.

## Numerical checks

Across 8,400,924 active heads at 259 MODFLOW output times the RMS difference
from MF6 was 0.3764 mm, with a maximum of 5.6607 mm and zero wet/dry
disagreements. The RMS difference between Warp and Rust at these times
was 0.00757 mm. The largest difference at true period ends was 11.6307 mm
in week 47. MF6 saved the fifth of seven steps each week, so those period
ends form a separate Warp versus Rust check.

The benchmark starts from the published steady guess and uses the same
relative cell-imbalance limit of 2e-6 as the Rust runs. The maximum
independently measured imbalance was 1.99939e-6. The maximum head-equivalent
RMS residual was 9.94934e-7 m against a 1e-6 m limit.

A separate import from the raw initial heads hit a numerical limit at
1.29462e-7 relative imbalance against the import profile's stricter 1e-7
limit. The largest residuals occurred at general-head boundaries with
conductance 1e10. Corrections there were about 2.84e-14 m, less than half
the FP64 spacing of 5.68e-14 m at those heads. Direct recovery was blocked.
The raw start passed the first four solves with the benchmark's explicit
2e-6 setting. The import profile's acceptance limit is unchanged.

## Reproducing the historical measurement

Use the [historical checkout](https://github.com/pdurney93/DarcyWarp/tree/cd0588fb1115bea7fb35b7b4d889ca9cb901f759)
for the following commands. Its driver used the published steady head as
the initial guess. The current driver always starts from the original model.

Use a CPU installation with the [recorded versions and input hashes](https://github.com/Lincoln-Environmental/DarcyWarp/blob/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea/results/rust_cpu/environment.json).
Set `DW` to the root of this checkout. Run from the [Hāwea data folder](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea)
with `model.dw`, `steady_seed.npz` and `results/rust_cpu/heads` present.
Unpack `hawea-mf6.zip` into a fresh model directory and run the pinned
MODFLOW 6.6.2 executable there. Point `MODEL` to the directory containing
`hawea.hds` and `hawea.bud.csv`. Use fresh output paths.

```bash
export PYTHONPATH="$DW" DARCYWARP_CPU_BACKEND=warp DARCYWARP_CPU_THREADS=1
export DARCY_FLOAT=float64 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
B="$DW/benchmark_results/hawea_cpu"
python "$B/run_warp_v.py" --out dw_output/device
python "$B/run_warp_v.py" --out dw_output/checked --independent
python "$B/compare_warp.py" --default dw_output/device --audited dw_output/checked \
  --model-dir "$MODEL" --out dw_output/comparison --pack
python "$B/profile_warp.py" --out dw_output/profile
```

The [profile](kernel_seconds.csv) covers a separate 36-step run after warm-up.
`PackedHierarchy.apply` includes its child kernels. Adding it to the other
rows would double count its time. The [instrumented timing](profile_timing.json)
includes measurement overhead. The published full-run measurements use the
uninstrumented driver.

Each [archive](results/heads) holds an `active` mask, `pNNN` vectors at MF6
times and `endNNN` vectors for the last step of each period. Indices start
at zero. Assign the selected vector to `grid[active]` in a NumPy array
of the same shape. Check the archives against [SHA256SUMS](results/heads/SHA256SUMS).

## Data credit

Hāwea model 3d_v1d © 2023 Otago Regional Council. [Original data](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/tree/1e76483203312c3666c8fc54b441df96a1f33a8d)
adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The baseline converts the MODFLOW-NWT inputs to MF6 and DarcyWarp with
SIMPLE stream exchanges and Newton NPF. These runs supply new timings,
heads and comparisons. See the [original licence](ORC-LICENSE.txt).
