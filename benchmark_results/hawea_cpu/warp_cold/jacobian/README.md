# Warp cached Jacobian on CPU and CUDA

The full cold Hāwea simulation took **3.7% less time** on the Intel Xeon
Platinum 8573C, from 253.62 to 244.18 seconds on average. That host
recorded zero vCPU steal in both run orders. Graph CPU time fell 6.2%.
All 1,807 steps matched the previous FP64 heads and signed exchanges.

[Native Rust](control/rust/run.json) took 152.06 seconds on the same
Intel vCPU. Updated Warp took 1.61 times as long. Rust ran its defaults
with one worker and accepted all steps. This is a separate full-run
reference, with its own numerical trajectory and driver.

## Complete Warp runs

Graph and steal columns show baseline → updated, regardless of run order.

| Host and order | Baseline, s | Updated, s | Time saved | Graph CPU, s | CPU steal, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [AMD, baseline first](results/summary.json) | 274.32 | 248.58 | 9.4% | 88.64 → 79.42 | 30.03 → 17.62 |
| [AMD, updated first](results/repeat/summary.json) | 248.76 | 246.28 | 1.0% | 79.13 → 77.72 | 13.53 → 14.19 |
| [Intel, updated first](control/summary.json) | 253.54 | 246.62 | 2.7% | 85.86 → 81.08 | 0.00 → 0.00 |
| [Intel, baseline first](control/repeat/summary.json) | 253.70 | 241.74 | 4.7% | 85.92 → 80.10 | 0.00 → 0.00 |

![Full cold solves in execution order, with per-second vCPU steal](contention.svg)

AMD EPYC 9V74 mean time fell 5.4%, from 261.54 to 247.43 seconds.
Steal fell by 12.41 seconds in the first pair. With similar contention
in the reverse pair, the difference narrowed to 1.0%. The two Intel
pairs give a clearer estimate of the end-to-end gain. The previous
[projection study](../projection/) ran on a different Intel processor,
the Xeon 6975P-C. Compare revisions within each host.

## Time in the Jacobian

[Fixed-work trials](bench.py) alternate the two revisions eight times per
stage. Each row shows median wall microseconds per call, baseline → updated.
The action multiplies a compact vector by the cached Jacobian. Refresh
gathers the current coefficients and checks for impossible rows. The
Hāwea operator comes from its first transient linearization. The other
four grids use generated asymmetric slopes, with fixed heads and, on
the deeper grids, irregular active masks and long vertical links.

| Host | Grid | Free rows | Action, µs | Time saved | Refresh, µs | Time saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AMD | Single layer | 6,432 | 43.7 → 31.7 | 27.4% | 228.2 → 123.7 | 45.8% |
| AMD | Two layers | 31,375 | 218.3 → 156.0 | 28.5% | 1,017.8 → 478.9 | 52.9% |
| AMD | Five layers with gaps | 34,405 | 264.8 → 175.7 | 33.7% | 1,658.4 → 547.8 | 67.0% |
| AMD | Eleven layers with gaps | 115,995 | 916.0 → 818.3 | 10.7% | 5,654.0 → 2,251.1 | 60.2% |
| AMD | Hāwea | 32,436 | 237.0 → 168.1 | 29.1% | 1,293.1 → 560.7 | 56.6% |
| Intel | Single layer | 6,432 | 54.6 → 36.8 | 32.7% | 215.9 → 130.3 | 39.6% |
| Intel | Two layers | 31,375 | 270.4 → 197.8 | 26.8% | 987.6 → 518.3 | 47.5% |
| Intel | Five layers with gaps | 34,405 | 297.5 → 217.2 | 27.0% | 1,538.8 → 570.7 | 62.9% |
| Intel | Eleven layers with gaps | 115,995 | 1,015.3 → 748.6 | 26.3% | 5,252.1 → 1,811.6 | 65.5% |
| Intel | Hāwea | 32,436 | 280.0 → 203.5 | 27.3% | 1,091.8 → 576.5 | 47.2% |

[AMD samples](results/jacobian.json) · [Intel samples](control/jacobian.json)

Each replay had to match the uncached operator and the previous revision
bit for bit. These isolated calls access the same arrays repeatedly. The
full solver also traverses grids, orthogonalizes Krylov vectors, evaluates
hydraulic physics and checks convergence.

The [baseline](results/profile-baseline/profile/samples.csv) and
[updated](results/profile-after/profile/samples.csv) AMD profiles cover
the same 140 transient steps, 389 Newton iterations and 6,055 Krylov
iterations. The refresh fell from 184 to 93 samples and the repeated
action from 411 to 307. Recorded steal was 14.47% and 6.71% respectively.
The column sweep remained the most sampled graph kernel at 399 samples.
The profiles locate work. Only the full simulations above measure the
end-to-end improvement.

## Other models

[Public API comparisons](models.py) checked the complete
[Freyberg setup](../../../freyberg/results/freyberg.dw) and four
transient models with variable transmissivity, a convertible upper layer,
fixed and general head boundaries, and changing step lengths. Each solve
used independent acceptance. All 37 steps matched the previous FP64
head hashes, solver selection and Krylov counts with no sparse solves.
All 25 Freyberg net stream budgets matched as well.

| Model | Grid | Steps | Cached before | Cached after |
| --- | --- | ---: | --- | --- |
| Freyberg | 3 × 40 × 20 | 25 | No | No |
| Single layer | 1 × 83 × 109 | 3 | No | Yes |
| Shallow | 2 × 53 × 71 | 3 | No | Yes |
| Layered | 5 × 45 × 63 | 3 | No | Yes |
| Broad active area | 7 × 43 × 59 | 3 | No | No |

The two grids that retained the uncached action did not have enough
estimated memory savings for the cache. The [baseline](validation/models-baseline.json)
and [updated](validation/models-after.json) records include CPU counters
for these correctness checks. Their short timings include setup.

## What changed

[Rust's threaded face gather](../../../../rust/dw-core/src/flow.rs) keeps
the grid connectivity separate from the derivatives that change in each
linearization. Its single-worker solver can add one face flux to both
endpoints. That scatter would need synchronization on a GPU and would
change the order of floating-point operations in Warp.

The [Warp implementation](../../../../DARCY_WARP_PACKAGE/solvers/npf662_packed.py)
keeps one writer per row.

* `_jacobian_links` maps the full physical links once per hierarchy,
  including pass-throughs. An absent face uses the sign bit of the
  row index. A fixed neighbour uses the same row index with that bit
  clear. Both read the local correction with zero off-diagonal weight.
  A fixed head still contributes the derivative of the free cell.
* `_pack_jacobian` no longer rewrites six indices or looks up six free
  slots per row on every solve. Each refresh gathers the current signed
  derivatives, tangent and scale for the selected Newton, Picard or
  saturated direction. It retains the zero-row check with nonzero RHS.
* Index masking also lets Warp avoid handling negative Python indices on
  every vector read. Warp CPU loops over contiguous rows in one kernel
  invocation. CUDA uses the same encoding with a separate lane per row
  and contiguous reads across lanes. The CUDA Jacobian and first dot
  product remain fused. Both paths keep the original sequence of FP64
  additions and the final division.
* The cache no longer depends on the vertical line smoother. Any packed
  forward FGMRES solve can use it when the estimated memory saving covers
  the existing 136 bytes per free row. Dense layouts, PCG, adjoints, true
  residuals and physical acceptance retain their usual operators. No
  layer count, region, stream network or head pattern selects the new code.

## Measurement

The [baseline](https://github.com/pdurney93/DarcyWarp/commit/86822fbb74c221c612c79cff4589ccceedafd70d)
and [updated solver](https://github.com/pdurney93/DarcyWarp/commit/355cbb6c046bff403f2a319a3802cc21e26e7f8f)
ran in fresh processes with precompiled kernels. Both start from
`model.initial`, solve the steady period and advance through all 1,806
transient steps. They use the same FP64 Warp CPU profile, NumPy preparation,
one pinned worker, original limits and device acceptance. The driver saves
every step and [blocks sparse direct solves](../../run_warp_v.py). No
previously solved heads initialize a simulation.

Each host ran four complete simulations sequentially with opposite orders
in each pair. Timings are raw wall seconds. Every run records vCPU counters
about once per second, process time and scheduler wait. The steal column
covers the process lifetime, including loading and shutdown. Graph CPU
time can also include hypervisor delay. Two pairs on one host give limited
evidence about small timing differences.

## Numerical checks

All timed Warp runs matched the [archived trajectory](../arnoldi/results/after/trajectory.json)
bit for bit across 58,611,852 active heads and 757,133 signed reach
exchanges. The local check also decoded the archive to compare the FP64
arrays directly. Each run kept the same 5,035 Newton iterations, 77,252
Krylov iterations and 5,021 transient graph solves. There were no direct
solves, graph failures or missed linear targets. The largest true linear
residual was 0.999930 of its target.

The [separate independent run](results/checked/steps.csv.gz) accepted all
1,807 steps. It checked groundwater balance and the full stream network
at each step. Peak relative imbalance was 1.998986 × 10⁻⁶ with the same
2 × 10⁻⁶ limit. The largest head residual was 9.949294 × 10⁻⁷ m. This
run took 344.37 s with 5.21% CPU steal and is excluded from the performance
comparison.

### MODFLOW 6.6.2

These comparisons use the archived MODFLOW heads. The original schedule
also contains [108,521 reach exchange values](validation/trajectory.txt).
The RMS exchange difference was 0.006814 m³/day and the maximum was
0.161654 m³/day.

| MF6 reference | Head values | RMS difference, mm | Maximum, mm | Wet/dry disagreements |
| --- | ---: | ---: | ---: | ---: |
| Original 259 vectors | 8,400,924 | 0.376374 | 5.660318 | 0 |
| All 518 vectors | 16,801,848 | 0.375901 | 8.078636 | 0 |

The [additional period ends](../arnoldi/extra/README.md) include the
existing peak at zero-based period 157, step 6. The 518-vector comparison
counts the steady state twice. In the [verification output](validation/mf6.txt),
`unrefined` is the matching production trajectory. The separate `refined`
entry belongs to a [previous experiment](../arnoldi/validation/refinement/README.md).

## Test coverage

The [packed tests](../../../../tests/test_npf_packed.py) check row-major and
direction-major layouts on single cells, disconnected regions, fixed heads,
unequal layer masks and pass-through links spanning up to nine inactive
layers. They replay changing Newton, Picard and saturated operators against
the original compact action. The tests count one topology build and seven
refreshes on each grid. They also check impossible rows and allocation size.

Public API checks include one- and four-layer solves with and without the
cache. Mixed boundary solves on two, three, five and nine layers compare
independent acceptance, graph replay, eager and dense results. They cover
prescribed and routed streams, wells, recharge, drains, river, GHB, CHD,
evapotranspiration, storage and barriers.

The local suites recorded 173 passes and 27 CUDA skips across
[packed flow and adjoints](validation/packed.txt),
[integration](validation/integration.txt),
[projection](validation/projection.txt) and
[Rust development kernels](validation/rust-dev.txt). The Rust kernel
generator type-checked 507 specializations for [FP32](validation/kernels-float32.txt)
and [FP64](validation/kernels-float64.txt). [Offline CUDA compilation](validation/cuda.txt)
and [assembly](validation/ptxas.txt) succeeded for SM80, SM90 and SM100.
The mapping, refresh, action and fused product kernels had zero spills.
No GPU was available for runtime accuracy or speed tests.

GitHub Actions for [the benchmark revision](https://github.com/pdurney93/DarcyWarp/commit/409979fbef0ae34647af4519825bfb483eb5ca28)

| Workflow | Result |
| --- | --- |
| [Numerical regressions](https://github.com/pdurney93/DarcyWarp/actions/runs/50581993173) | 284 passed, 38 skipped, 5 deselected, 744 subtests passed |
| [Rust CPU](https://github.com/pdurney93/DarcyWarp/actions/runs/50581993137) | Rust workspace passed. 226 extension tests passed. Each development backend run passed 292 tests and 746 subtests. |
| [Native transport wheel](https://github.com/pdurney93/DarcyWarp/actions/runs/50581993182) | 22 passed, 2 skipped, 52 subtests passed |
| [Hāwea CPU comparison](https://github.com/pdurney93/DarcyWarp/actions/runs/50581993136) | Two run orders, one-worker Rust and kernel timings |

## Recheck saved results

Run from a full checkout. The scripts recompute the summaries from the
per-step records, hashes, counter traces and kernel samples. The two
trajectory checks read the [archived FP64 states](../arnoldi/README.md#reuse-the-saved-runs)
and saved MODFLOW outputs.

```bash
study=benchmark_results/hawea_cpu/warp_cold/jacobian
for host in results control; do
    python "$study/audit.py" "$study/$host"
    python "$study/audit.py" "$study/$host/repeat"
done
python "$study/compare_runs.py"
python "$study/models.py" --check "$study/validation"
python "$study/../arnoldi/trajectory.py" after
python "$study/../arnoldi/extra_heads.py"
```

## Reproduce the runs

Use Linux with the [recorded dependencies](results/environment.txt), GCC
and both pinned revisions available to Git. Put the [original model.dw](https://github.com/Lincoln-Environmental/DarcyWarp/blob/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea/model.dw)
in the input directory. The checked SHA-256 is
`3f0cb887954db9fb0db93f15d4919f05b473d8e4ef0e81123028abd412adba2e`.
Choose an available vCPU in place of 3 as needed. Run validation separately
with the matching Rust extension importable, Rust and MODFLOW 6.6.2 on
the path. Set `PTXAS` for optional offline CUDA assembly.

```bash
study=benchmark_results/hawea_cpu/warp_cold/jacobian
bash "$study/run.sh" INPUT_DIRECTORY FRESH_WORK_DIRECTORY 3
bash "$study/repeat.sh" INPUT_DIRECTORY FRESH_WORK_DIRECTORY 3
taskset -c 3 python "$study/models.py" FRESH_WORK_DIRECTORY
PTXAS=/path/to/ptxas bash "$study/test.sh" FRESH_LOG_DIRECTORY
```

For a separate runner, select `jacobian` in the
[Hāwea CPU comparison workflow](../../../../.github/workflows/hawea-cpu.yml).
It times both Warp run orders and one release build of native Rust.
