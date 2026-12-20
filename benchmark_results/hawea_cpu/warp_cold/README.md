# Hāwea from the original heads on Warp CPU

The [cached Jacobian study](jacobian/README.md) compares the current
Warp solver in both run orders on two CPUs. It records contention and
independent acceptance, with separate checks on different grids.

The [Arnoldi projection study](projection/README.md) and the
[vertical line study](vertical_lines/README.md) cover the preceding
optimizations. The [earlier FGMRES comparison](arnoldi/README.md)
reduced Krylov iterations from 94,740 to 77,252. All three subsequent
changes preserve the accepted heads, signed stream exchanges and
iteration counts.

The [previous Warp and Rust comparison](column_sweeps/README.md) measures
short vertical sweeps and the effect of CPU contention. Its saved checks
can be repeated without a new simulation.

The [preceding packed CPU solver](packed_cpu/README.md) completed the full
run in **527.55 seconds**, 16.9% less time than the 635.08 s result below.
The [verification script](packed_cpu/run.sh) checks the new measurement
against these same saved states.

## Earlier cold CPU measurements

Warp CPU took **635.08 seconds** for all 1,807 steps and all 419 stream
reaches. The previous code took **1,041.06 seconds** on the same workload.
This is **39.0% less time** or **1.64× the throughput**. The independent
run accepted every step and reproduced the final run's head and stream
exchange arrays bit for bit.

[Warp and Rust CPU profile](cpu_profile/README.md) · [Read saved results](REPRODUCE.md) · [Full comparison](results/result.json) · [Archive index](results/states/index.json) · [Per-step differences](results/differences.csv.gz)

## Use the results without solving again

From the repository root, run the following command with Python 3.12
and NumPy. It verifies every head and signed reach exchange and checks
the recorded errors against MODFLOW. Only this benchmark uses the archive.
Regular simulations and solver tests do not read it.

```bash
bash benchmark_results/hawea_cpu/warp_cold/run.sh
```

[Load a single step, restore the arrays or request fresh measurements](REPRODUCE.md).
The archive holds the original Warp run, two stages of optimization, the
independent rerun and the actual MODFLOW observations. Identical trajectories
share storage. Reconstructing the previous solver's results also preserves
the last-bit numerical differences.

## Full sequential measurements

| Solver | Seconds in driver | Whole process (s) | Krylov readbacks | Steps checked independently | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| [Previous code](https://github.com/pdurney93/DarcyWarp/commit/cd0588fb1115bea7fb35b7b4d889ca9cb901f759) | 1,041.06 | 1,043.65 | 104,827 | 0 | [Steps](results/before.csv.gz) · [Log](results/before.log.gz) |
| [Conditional replay, trial reuse and reduced vector work](https://github.com/pdurney93/DarcyWarp/commit/1d4c48638c5529106c8f1fb624e8350219ec8865) | 713.63 | 716.00 | 5,357 | 0 | [Steps](results/replay.csv.gz) · [Log](results/replay.log.gz) |
| [Final code](https://github.com/pdurney93/DarcyWarp/commit/7dca1338a76b0b3d48ec1ec3b559b3a386df3cbb) with independent checks | 751.66 | 754.08 | 5,357 | 1,807 | [Steps](results/checked.csv.gz) · [Log](results/checked.log.gz) |
| Final code with device checks | 635.08 | 637.42 | 5,357 | 0 | [Steps](results/after.csv.gz) · [Log](results/after.log.gz) |

Each run used Warp FP64 on one CPU thread and began with the initial
heads in [the upstream model](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea).
There was no steady head file in the input directory. No timing includes
another timed benchmark. Each process used 0.998 to 1.000 cores on an
AMD EPYC 9V74 host with a four-core quota, Python 3.12.14 and Warp 1.17.0.
Warp kernels had already been compiled. The driver includes construction,
forcing updates, checks and writing every step. The whole process adds
startup, imports and model loading. Each configuration was measured once.
The separate short profiles are excluded. Short correctness tests and
compilation also took place on the host during the first two runs.

The earlier [MODFLOW 6.6.2 process](../../rust_cpu/hawea/audit/results/mf6.time.json)
on this host took 635.39 s. At 637.42 s the updated Warp process was
within 0.4% of that time. These single measurements with different output
schedules support no speed advantage over MODFLOW. The earlier
[one-worker native Rust process](../../rust_cpu/hawea/defaults/README.md)
took 143.08 s and remains the fastest CPU result.

## Where the redundant work was

* The [old profile](results/profile-base.csv) recorded 326 physical evaluations
  and 326 stream routing calls over the steady solve and the following five
  periods. The [new profile](results/profile-cache.csv) recorded 165 of each.
  The solver keeps the accepted trial's flows and derivatives. A parallel
  stream trial still receives an ordered endpoint check.
* With a reused packed hierarchy, conditional Warp graphs execute the Arnoldi
  columns and restart loop. There were 5,026 graph solves and no failed
  captures. A solve reports once to Python. A readback on the CPU counts a
  host inspection of Warp state. This count does not measure GPU transfers.
* The [line V-cycle](../../../DARCY_WARP_PACKAGE/solvers/npf662_packed.py)
  gathers the horizontal residual contributions of red children and skips
  black corrections that the next sweep would overwrite. It writes the
  result directly to the basis vector. The [FGMRES implementation](../../../DARCY_WARP_PACKAGE/solvers/npf662_fgmres.py)
  combines the basis update in one pass and fuses residual formation with
  norm partials. It keeps both orthogonalization passes.
* Following the [Rust face representation](../../../rust/dw-core/src/flow.rs),
  the forward solver packs exact signed face slopes once per linear solve.
  The memory estimator reserves 120 bytes per free row before enabling
  this optimization. The true residual still uses the original Jacobian
  action. This change saved a further 78.55 seconds with identical results
  at all 1,807 steps.

All four runs took 5,040 Newton steps and 94,740 FGMRES iterations. The
final run recorded 99,787 Jacobian products, seven restarts and no missed
linear targets. The [runner](../run_warp_v.py) blocks SciPy sparse direct
solves, SuperLU and sparse recovery. No sparse recovery was recorded.

## Accuracy

The explicit Hāwea relative imbalance limit was **2e-6** throughout. This
is a benchmark choice. The [stricter import setting](../README.md) remains
unchanged. Inner forcing stayed at 1e-5 for steady flow and 1e-8 for
transient flow. Maximum independently measured imbalance was 1.999424e-6.
The largest head-equivalent RMS residual was 9.94933e-7 m.

| Comparison | Head values | Head RMS (m) | Maximum absolute head difference (m) | Wet/dry disagreements |
| --- | ---: | ---: | ---: | ---: |
| Final vs previous Warp, all steps | 58,611,852 | 2.391e-15 | 1.137e-12 | 0 |
| Final vs previous Warp, 518 archived vectors | 16,801,848 | 2.331e-15 | 5.684e-13 | 0 |
| Final vs independently checked, all steps | 58,611,852 | 0 | 0 | 0 |
| Final vs MODFLOW, 259 saved times | 8,400,924 | 0.000376374 | 0.005660318 | 0 |

All 757,133 signed reach exchanges matched the independent run bit for
bit. The largest change from previous Warp was 2.163e-10 m³/day.
At the 108,521 corresponding MODFLOW observations the RMS exchange
difference was 0.006814 m³/day, the maximum was 0.161654 m³/day and the
largest absolute difference in total exchange was 1.35665 m³/day.

## GPU scope and checks

The explicit CUDA packed path uses the same Warp kernels, with
direction-major storage. CUDA automatic layout selection is unchanged.
[Compilation to SM 80 PTX](results/cuda-compile.log) succeeded for
packed multigrid, FGMRES and the groundwater kernels. No CUDA device was
available. CUDA runtime accuracy, memory use and speed are unverified.

The targeted CPU tests passed 29 tests and 85 subtests. Four CUDA tests
were skipped. The implementation passed GitHub's [numerical](https://github.com/pdurney93/DarcyWarp/actions/runs/50529823861),
[Rust CPU](https://github.com/pdurney93/DarcyWarp/actions/runs/50529823812)
and [transport](https://github.com/pdurney93/DarcyWarp/actions/runs/50529823810)
workflows at [11dce31](https://github.com/pdurney93/DarcyWarp/commit/11dce313640a54f2dd45cb96cb0df42ea7949ebe).

Hāwea model 3d_v1d © 2023 Otago Regional Council. These derived head
and stream results use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [data credit and model adaptations](../README.md#data-credit)
and [original licence](../ORC-LICENSE.txt).
