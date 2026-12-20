# Hāwea · Arnoldi projection in Warp

**Mean wall time fell from 222.20 s to 206.65 s on the Intel runner,
a 7.0% reduction.** Both orders were faster. The isolated selective
projection took 37.8% less time there. All 1,807 steps matched the saved
Warp heads and signed stream exchanges bit for bit. The iteration count
and acceptance limits stayed fixed.

The comparison starts from [the preceding dev revision](https://github.com/pdurney93/DarcyWarp/commit/f4aeebbda24ee47efdc36bd21c04a937d83e1186)
and uses [the projection revision](https://github.com/pdurney93/DarcyWarp/commit/27304f8ff7693b35050922d17d1af2e67e166076).
Each host ran two complete pairs on vCPU 3. The graph and steal columns
below show the baseline followed by the updated value regardless of run order.

| CPU and run order | Baseline, s | Updated, s | Wall time saved | Graph CPU, s | Steal, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [AMD, baseline first](results/summary.json) | 286.16 | 247.48 | 13.5% | 104.48 → 79.26 | 29.98 → 14.17 |
| [AMD, updated first](results/repeat/summary.json) | 266.83 | 252.14 | 5.5% | 95.68 → 81.28 | 18.11 → 16.84 |
| [Intel, updated first](control/summary.json) | 221.25 | 208.41 | 5.8% | 86.37 → 73.30 | 0.00 → 0.00 |
| [Intel, baseline first](control/repeat/summary.json) | 223.15 | 204.88 | 8.2% | 86.71 → 73.19 | 0.00 → 0.00 |

![Execution order, full simulation wall times and one-second vCPU steal traces](contention.svg)

* **Intel Xeon 6975P-C.** The [hosted runner](control/environment.txt)
  reported zero steal throughout. Mean graph CPU time fell 15.4%, from
  86.54 to 73.25 s. It dropped on all 1,806 transient steps in each pair.
  The median duration of the fixed-work probes ranged from 262 to 278 ms.
* **AMD EPYC 9V74.** Mean wall time fell from 276.49 to 249.81 s
  (9.7%). Steal fell from 10.39% to 5.68% in the first pair. The reverse
  pair had similar steal (6.73% baseline, 6.63% updated). It showed
  5.5% less wall time and 15.0% less graph CPU time. One of its six
  43-period sections was slower overall. For periods 87–129, total
  step time rose from 42.30 to 42.68 s while graph time fell from
  15.09 to 13.61 s.
* **Single-worker native Rust.** On the same Intel runner the
  [cold Rust reference](control/rust/run.json) took **126.26 s** with no
  overrides or forbidden calls. The updated Warp runs averaged 1.64 times
  that wall time. The drivers do different diagnostic and output work.
  This ratio compares complete jobs. The [build](control/build.txt) and
  [loaded extension](control/rust/run.json) agree on the binary digest.

Use the within-host pairs. The larger raw improvement in the first AMD
pair coincided with a drop in CPU steal. The Intel runs and alternating
projection measurements provide separate evidence of a speedup.

## Where the gain came from

[Isolated projections](project.py) use 16 directions and deterministic
32,436-entry FP64 vectors. Five deliberately near-dependent columns
trigger reorthogonalization in the selective case. Each version ran eight
batches of 64 captured replays in alternating order. The timed graph includes
copying each compact input, the first dot, projections, norms and any
second passes. The basis is prepared outside the timer. The full runs
include its preparation. Separate untimed captures verified every projected
vector and Hessenberg column against the baseline.

| CPU and pass rule | Baseline, ms | Updated, ms | Time saved |
| --- | ---: | ---: | ---: |
| AMD, selective | 4.929 | 2.815 | 42.9% |
| AMD, two passes | 7.022 | 3.888 | 44.6% |
| Intel, selective | 4.470 | 2.781 | 37.8% |
| Intel, two passes | 6.324 | 3.830 | 39.4% |

On the local CPU, steal during the selective batches was 2.76% for the
baseline and 2.77% for the update. The [local](results/projection.json)
and [hosted](control/projection.json) samples include per-batch wall time,
scheduler wait and steal.

The separate sample profiles followed the same 140 transient steps after
a fresh steady solve, with 389 Newton iterations and 6,055 Krylov iterations.
Graph time fell from 8.365 s to 6.615 s. Profile-process steal was 9.21%
and 6.67% respectively. Counts below are samples, so they are approximate.

| Graph work | [Baseline](results/profile-baseline/profile/samples.csv) | [Updated](results/profile-after/profile/samples.csv) |
| --- | ---: | ---: |
| Projection and following product | 515 | 251 |
| First dot of a pass | 61 | 47 |
| Normalization and scale staging | 234 | 123 |
| Vertical sweeps | 438 | 410 |
| Cached Jacobian | 374 | 392 |
| All graph samples | 2,076 | 1,663 |

Projection fell from 24.8% to 15.1% of graph samples. The largest remaining
graph costs were vertical sweeps (24.7%) and the cached Jacobian (23.6%).
The full model also spends time outside the graph evaluating physical
equations, updating streams and preparing each step.

## What changed in Arnoldi

[Rust](../../../../rust/dw-core/src/linear.rs) fuses a modified Gram–Schmidt
update with the next dot product and keeps four independent sums. Warp
already fused the update and dot. Its FP64 reference adds products in
order inside each 256-row block. Summing every fourth product as Rust does
would change which values are added together.

[The Warp CPU implementation](../../../../DARCY_WARP_PACKAGE/solvers/npf662_fgmres.py)
keeps eight such blocks in flight. For each group of 2,048 rows the first
dot transposes the Jacobian result so that a single vector holds rows
`i, i+256, …, i+1792`. Each lane sums the original 256 products, in order.
A short final group uses the original compact layout. The conditional
second pass reads the updated vector and accumulates into the same
Hessenberg column. The first two columns and restarts retain both passes.

* Only cached forward CPU graphs with at least 2,048 free rows use this
  representation. Existing arrays provide the vector views. At most seven
  extra zeros per padded vector lie outside the physical operator.
* Each restart stages the current scale in the unused Jacobian scratch
  vector. The residual buffer holds successive Jacobian results until the
  true residual check. [Normalization](../../../../DARCY_WARP_PACKAGE/solvers/npf662_packed.py)
  writes the basis and compact multigrid right-hand side together. The
  correction basis, true residual, physical checks and stream routing stay
  in their existing order.
* Compact CUDA projections have one row per thread and zero products on
  unused lanes of the last tile. Cached forward graphs take the scale
  from the final direction-major stencil column. They form the first dot
  partials while writing the Jacobian result, eliminating a separate
  vector read and one launch for each such column. The scalar reduction
  and conditional reorthogonalization stay on the device.
* The Rust solver, Warp backend selection, linear and physical thresholds,
  and restart controls are unchanged. This is automatic for the relevant
  Warp paths. No solver option selects the test harness.

## What the timings include

Every complete job uses a fresh process pinned to one logical CPU with
single-threaded BLAS. The Warp runs use FP64, the packed V-cycle, all 419
reaches and the unmodified initial heads. Separate warmups populate the
compiler cache. Each measured run solves the steady step again before
the 1,806 transient steps. The [driver](../../run_warp_v.py) rejects direct
solves and saves every step. The [workflow](../../../../.github/workflows/hawea-cpu.yml)
builds the native reference in release mode and checks that its Rust source
still matches the reference revision.

Wall time comes from each driver. Graph time is CPU time inside FGMRES
replays. The one-second Linux `/proc/stat` samples span the full process,
including startup. The measurements include scheduler wait, vCPU steal and
separate fixed-work FP64 probes. Steal is a hypervisor counter. Zero
reported steal cannot rule out shared cache, frequency or other host
effects. No timings have been corrected by subtracting steal.

## Numerical checks

Every Warp run reproduced the same [full trajectory](../arnoldi/results/after/trajectory.json)
of **58,611,852 active heads and 757,133 signed reach exchange rates**.
The local driver decoded the saved FP64 arrays and compared all bits before
discarding duplicate output. The hosted driver compared both complete
digests. Each trace retains all 1,807 steps and matches the reference
iteration counts, diagnostics and exchanges.

Both versions took 5,035 Newton iterations and 77,252 Krylov iterations.
They skipped 47,060 second passes and used graph replay on all 5,021
transient linear solves. There were no sparse solves, graph failures or
missed linear targets. The largest ratio of true residual to linear target
was 0.999930. Peak relative imbalance was 1.998986 × 10⁻⁶ against a
2 × 10⁻⁶ limit. The largest head residual was 9.949294 × 10⁻⁷ m.

The [independent run](results/checked/steps.csv.gz) checked groundwater
balance and the stream network separately on every step and reproduced
the [same digests](results/checked/hashes.json). All 1,807 checks passed.
It took 373.22 s with [6.70% steal](results/checked/vcpu.csv). This time
is excluded from the production comparison.

### MODFLOW 6.6.2

The archived MF6 outputs were checked offline. The [original observations](validation/trajectory.txt)
include 108,521 corresponding reach values. The exchange RMS difference
was 0.006814 m³/day and the maximum was 0.161654 m³/day. The
[expanded comparison](validation/mf6.txt) calls the production trajectory
`unrefined`. The `refined` entry belongs to an [earlier rejected experiment](../arnoldi/validation/refinement/README.md).

| MF6 reference | Head values | RMS difference, mm | Maximum, mm | Wet/dry disagreements |
| --- | ---: | ---: | ---: | ---: |
| Original 259 vectors | 8,400,924 | 0.376374 | 5.660318 | 0 |
| All 518 archived vectors | 16,801,848 | 0.375901 | 8.078636 | 0 |

The [expanded schedule](../arnoldi/extra/README.md) includes the period
ends and counts the steady state twice. It captures the existing peak at
zero-based period 157, step 6, outside the original observations.

## Test coverage and limits

[The projection tests](../../../../tests/test_npf_arnoldi_projection.py)
compare the updated residuals, basis entries, right-hand sides, all partial
sums and Hessenberg coefficients bit for bit. Cases cover the threshold
at 2,048 rows, padding, a short last tile, dependent directions, replay
with different scales, forced reorthogonalization and restarts.

| Local checks | Passed | CUDA skips |
| --- | ---: | ---: |
| [New projections](validation/projection.txt) | 15 | 1 |
| [Packed solver, derivatives, streams and defaults](validation/packed.txt) | 69 plus 85 subtests | 4 |
| [Groundwater, imports, storage, transport and adjoint guards](validation/integration.txt) | 35 plus 137 subtests | 7 |
| [Rust development kernels, four workers](validation/rust-dev.txt) | 20 | 1 |

The Rust emitter checked 506 specializations in both [FP32](validation/kernels-float32.txt)
and [FP64](validation/kernels-float64.txt). The [offline CUDA build](validation/cuda.txt)
compiled four modules. [CUDA 12.9.86 assembly](validation/ptxas.txt) reported
no stack frame or spills for the projection and action kernels on SM80,
SM90 and SM100. The compact projection used 40 registers per thread on all
three targets. The fused action used 36 on SM80 and 32 on SM90 and SM100.

The CPU test exercises the direction-major action, compact scaling and
per-row projection with Warp's single-lane CPU tiles. The CUDA test also
compares complete tile reductions against the separate kernels. No GPU
was available to run it. GPU accuracy, graph replay and throughput still
need hardware measurements.

All four workflows passed on [the solver and benchmark push](https://github.com/pdurney93/DarcyWarp/commit/e6811415cc335775f117481e021fe7cab71c5ab6).
The [numerical suite](https://github.com/pdurney93/DarcyWarp/actions/runs/50574058693)
passed 267 tests and 744 subtests. The [Rust regression suite](https://github.com/pdurney93/DarcyWarp/actions/runs/50574058661)
covered both serial and multi-worker development kernels. The
[native transport wheel](https://github.com/pdurney93/DarcyWarp/actions/runs/50574058709)
and [Hāwea comparison](https://github.com/pdurney93/DarcyWarp/actions/runs/50574058663)
also passed. The hosted evidence came from artifact `17345157271`, verified
against SHA-256 `1c0c319cc3696d337e116bb862cd97ac747c81f96e4b01172ec1a8d7231503ed`.

## Verify from saved files

From the repository root, the following commands read the existing logs
and reference arrays. No simulation is needed.

```bash
study=benchmark_results/hawea_cpu/warp_cold/projection
for host in results control; do
    python "$study/audit.py" "$study/$host"
    python "$study/audit.py" "$study/$host/repeat"
done
python "$study/compare_runs.py"
python "$study/../arnoldi/trajectory.py" after
python "$study/../arnoldi/extra_heads.py"
```

The [paired verifier](audit.py) checks the source and driver digests, CPU,
convergence, iterations, timing arithmetic and full trajectory hashes.
The [comparison script](compare_runs.py) rechecks the summaries and renders
the contention chart. Use [the saved states](../arnoldi/README.md#reuse-the-saved-runs)
to retrieve individual heads and exchange rates.

## Reproduce new runs

Use Linux, the [recorded Python environment](results/environment.txt), GCC
and both pinned commits. Place the [original model.dw](https://github.com/Lincoln-Environmental/DarcyWarp/blob/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea/model.dw)
in the input directory. The runner checks the input digest
`3f0cb887954db9fb0db93f15d4919f05b473d8e4ef0e81123028abd412adba2e`.
The example uses vCPU 3. Use a fresh work directory and a full checkout
with the archived data. Run the tests separately with the matching
Rust wheel importable, Rust available and MODFLOW 6.6.2 on the path.

```bash
study=benchmark_results/hawea_cpu/warp_cold/projection
bash "$study/run.sh" INPUT_DIRECTORY FRESH_WORK_DIRECTORY 3
bash "$study/repeat.sh" INPUT_DIRECTORY FRESH_WORK_DIRECTORY 3
PTXAS=/path/to/ptxas bash "$study/test.sh" FRESH_LOG_DIRECTORY
```

The local scripts run both versions in sequence, with separate profiles,
an independent full check and an isolated projection comparison. The
optional assembler pass uses CUDA 12.9.86. For the hosted comparison,
select `projection` in the Hāwea CPU workflow. It runs both orders and
the one-worker Rust reference sequentially on one runner.
