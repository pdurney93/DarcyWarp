# Hāwea Warp FGMRES and Krylov work

[Solver revision](https://github.com/pdurney93/DarcyWarp/commit/ffe8f5a72c31dd6d25e40bfcfcd15285da482290) compared with [previous dev](https://github.com/pdurney93/DarcyWarp/commit/27bc57bb2ba38c266f6507398c89b99e334f7689). Both ran all 1,807 steps and 419 prescribed-stage reaches from the original heads, with the existing supply limits and automatic packed Warp CPU selection. Each solve used a single thread. The initial steady solve took 300 Krylov iterations in both versions.

**The new solver used fewer Krylov iterations at every transient step.** The reduction ranged from 3 to 28 columns per step. The four transient restart blocks beyond the first block of each solve disappeared. The original three steady restarts remained.

## Why the cost fell

* **Fewer V-cycles.** In the transient vertical-line hierarchy the horizontal spacing doubles with each 2 × 2 coarsening. Halving the summed horizontal face conductances at each level and using unit coarse gain better balances horizontal flow against storage and vertical coupling. The vertical and local terms retain their full sums. This changes the preconditioner only. The actual Jacobian, boundary derivatives and physical checks are unchanged. The steady hierarchy retains its original gain and weights.
* **Less basis work.** The packed forward graph now estimates loss of norm using the projections and norm already computed by the first modified Gram-Schmidt pass. It repeats the pass on the first two columns, when at most a quarter of the input norm survives, on nonfinite estimates and on every restart. This skipped 47,060 of 76,952 transient second passes (61.2%). The decision and counter remain on the device. Every block must still pass a fresh true-residual test. There is one scalar report per transient linear solve.
* **No reuse of stale operators.** The solver keeps the packed row topology but invalidates captured factor and restart graphs when switching between steady and transient coefficients. Dense, single-layer, point-smoothed and native Rust solves retain their previous algorithms. CUDA uses the same packed implementation when that layout and conditional graphs are enabled. Only the Warp CPU path was timed. The three Warp modules passed offline CUDA compilation.

## Primary cloud measurement

Both driver clocks include the steady solve, forcing, physical checks and all snapshot writes. FGMRES graph CPU time covers transient restart replay, including the V-cycle, Arnoldi, correction and true residual. It excludes graph recording and the separate coefficient refresh. The first solve is eager.

| Complete cold run | [Previous](results/before/steps.csv.gz) | [Updated](results/after/steps.csv.gz) | Reduction |
| --- | ---: | ---: | ---: |
| Wall seconds | 425.36 | 344.55 | 19.0% |
| Process CPU seconds | 424.98 | 344.23 | 19.0% |
| FGMRES graph CPU seconds | 221.29 | 150.18 | 32.1% |
| Graph CPU milliseconds per transient column | 2.343 | 1.952 | 16.7% |
| Krylov iterations and V-cycle applications | 94,740 | 77,252 | 18.5% |
| Newton iterations | 5,040 | 5,035 | 0.1% |
| Transient graph solves | 5,026 | 5,021 | 0.1% |
| Extra transient restarts | 4 | 0 | 100% |

The graph accounted for 71.11 of the 80.75 process CPU seconds saved. Cost per column includes the effect of shorter Krylov bases. Later Arnoldi columns require more dot products than early ones. The [short experiments](validation/README.md) include a comparison at a fixed 1,772 columns.

The [summary](results/summary.json) pairs the same 258 transient periods. All 258 improved on graph CPU time and 246 improved on total step time. At step resolution, graph CPU time fell in 1,770 of 1,806 steps. Wall time fell in 1,646. The iteration count is the most direct evidence of the algorithmic improvement under variable load.

### Contention

The primary VM reported an AMD EPYC 9V74. Each simulation used vCPU 3 sequentially. The per-second Linux counters include time taken by the hypervisor. The process clocks tracked wall time closely here even when the guest recorded significant steal.

| Trace | Process elapsed including startup (s) | vCPU steal (s) | Steal fraction | Scheduler wait through final step (s) |
| --- | ---: | ---: | ---: | ---: |
| [Previous](results/before/vcpu.csv) | 427.82 | 53.78 | 12.57% | 0.385 |
| [Updated](results/after/vcpu.csv) | 346.79 | 35.56 | 10.25% | 0.313 |

CPU steal was lower during the updated run. This can amplify the apparent timing gain. The [before](results/pre.json) and [after](results/post.json) probes provide a fixed-work reference. Comparisons below use the same machine within each pair.

## Reverse order on a second host

The [GitHub-hosted comparison](https://github.com/pdurney93/DarcyWarp/actions/runs/50558990658) used vCPU 3 on an [Intel Xeon 6975P-C](control/environment.txt). The Linux steal counters did not advance during any of the three processes. Both Warp head and reach hashes matched the corresponding primary measurements exactly. See the [hosted summary](control/summary.json), [BLAS selection](control/blas.json) and [offline verification](control.py).

| Execution order | Wall seconds | Graph CPU seconds | Krylov iterations | CPU trace |
| --- | ---: | ---: | ---: | --- |
| [Updated Warp](control/after/steps.csv.gz) | 249.25 | 108.59 | 77,252 | [after](control/after/vcpu.csv) |
| [Previous Warp](control/before/steps.csv.gz) | 288.86 | 151.04 | 94,740 | [before](control/before/vcpu.csv) |
| [Native Rust, one worker](control/rust/steps.csv.gz) | 128.51 | n/a | 74,587 | [Rust](control/rust/vcpu.csv) |

**This pair reduced graph CPU time by 28.1% and total wall time by 13.7%.** Graph CPU time fell at every transient step, including in reverse execution order. A transient column averaged 1.411 ms after the change versus 1.599 ms before. Zero reported steal cannot establish exclusive access to every shared hardware resource.

The updated Warp driver still took 1.94 times the Rust driver time on this host. The [Rust reference](control/rust/run.json) used a fresh release wheel, the unmodified native solver at `e0e1bd1`, the public defaults and one worker. It recorded 1,807 native calls and zero forbidden calls. The Rust code was unchanged between revisions. The comparison includes different solver defaults and output traffic. Warp requests 1e-8 transient inner forcing and writes every head and exchange to disk. Rust uses 1e-5, hashes every step and writes selected snapshots. The ratio measures these workflows. The two Warp timings use identical instrumentation, forcing and output.

## Remaining graph cost

The separate [previous](results/profile-before/profile/profile.json) and [updated](results/profile-after/profile/profile.json) profiles start with the original steady problem and sample the following 140 transient steps. Every profile matched its own full-run work, imbalances and state digests. The 140 steps used 7,490 and 6,055 columns, respectively. The graph timer fell from 15.20 to 11.72 CPU seconds. Steal over the profile processes was 9.22% and 10.54%, respectively.

| Warp kernel | [Earlier graph samples](results/profile-before/profile/samples.csv) | [Updated graph samples](results/profile-after/profile/samples.csv) |
| --- | ---: | ---: |
| Short vertical line solves | 1,178 (31.1%) | 981 (33.6%) |
| Grouped projection | 1,032 (27.2%) | 541 (18.5%) |
| Packed Jacobian row action | 494 (13.0%) | 436 (14.9%) |
| Normalization and right-hand side | 291 (7.7%) | 259 (8.9%) |
| Short-line restriction | 285 (7.5%) | 243 (8.3%) |
| All graph samples | 3,793 | 2,923 |

The short-line sweep is the largest remaining graph kernel. Sampling gives approximate shares. Separately, 194.05 of the updated full driver’s 344.23 CPU seconds fell outside graph replay, including setup, physics, nonlinear control and output. Optimizing only Arnoldi cannot close the remaining gap to the native workflow.

## Acceptance and numerical differences

Both production runs met every linear target, with zero graph capture failures, direct solves and sparse recoveries. The updated path replayed 5,021 transient linear solves with one report each. Relative imbalance stayed at or below 1.998986e-6 and head-equivalent RMS at or below 9.949334e-7 m. The limits remained 2e-6 and 1e-6 m. The steady and transient linear forcing remained 1e-5 and 1e-8.

The [separate independent run](results/checked/steps.csv.gz) took 447.36 seconds, with [8.95% steal](results/checked/vcpu.csv). It passed groundwater and stream verification at all 1,807 steps, matched all 58,611,852 active head values and 757,133 signed reach exchange values bit for bit, and passed the same true-residual checks. All 518 saved head vectors matched their intended step states.

| Original MF6 6.6.2 observations | [Previous](results/before/trajectory.json) | [Updated](results/after/trajectory.json) |
| --- | ---: | ---: |
| Active heads at 259 output times | 8,400,924 | 8,400,924 |
| Head RMS error (mm) | 0.376373900 | 0.376374244 |
| Maximum head error (mm) | 5.660317680 | 5.660317667 |
| Wet/dry disagreements | 0 | 0 |
| Signed exchange RMS error over 108,521 values (m³/day) | 0.006813834 | 0.006813511 |
| Maximum reach error (m³/day) | 0.161654079 | 0.161654093 |

**Extended MF6 check.** Saving additional heads in a separate complete MODFLOW run reproduced the original observations and both budget file digests exactly. Across [all 518 archived vectors](extra/README.md) the updated solver had 0.375901 mm RMS, an 8.078636 mm maximum and no wet/dry disagreements. The earlier solver also had an 8.079 mm peak at period 157, step 6. That period end was absent from the original 259 observations.

The production versions follow slightly different trajectories. Both had identical wet/dry classifications across every step. Five steps passed acceptance one Newton iteration earlier in the updated version. Only period 240, step 4 (zero-based) had head changes above 1 mm. Thirty cells exceeded that difference, including twenty wet cells. The maximum difference between Warp versions there was 5.1394 mm. It declined to 0.1713 mm on the next step and 0.1507 mm at period end. The maximum **against MF6 at this particular step** rose from 0.932 to 5.070 mm even though the overall peak stayed at period 3. This local difference matters when assessing a particular well or cell.

An additional test tried one more Newton correction when the two normalized residuals jointly approached their limits. It reduced the local discrepancy but introduced a wet/dry disagreement. The shipped solver keeps the original acceptance and refinement rules. The [follow-up measurements and rejected change](validation/refinement/README.md) are available for inspection.

## Reuse the saved runs

The production benchmark, earlier solver and independent rerun all start at the original `model.initial`. There is no steady seed or step-to-step restart from disk. Only the test scripts use the archive. The public solver reads no saved test results.

The [offline check](check.py) needs NumPy and this repository's existing [reference states](../results). It validates every step, the exact trajectory digests, profile prefixes, CPU affinity records and the independently repeated result. From the repository root run

```bash
suite=benchmark_results/hawea_cpu/warp_cold/arnoldi
OPENBLAS_NUM_THREADS=1 python "$suite/check.py"
python "$suite/control.py"
python "$suite/extra_heads.py"
PYTHONPATH="$suite" python - <<'PY'
from trajectory import load_step
active, head, reach_exchange = load_step(258, 6)
print(active.sum(), head.shape, reach_exchange.shape)
PY
```

The [trajectory reader](trajectory.py) reconstructs the exact FP64 bit patterns for each of the 32,436 active heads and 419 signed reach exchanges. Each stored chunk contains byte-shuffled unsigned differences from the [earlier reference](../archive.py). A null checksum means that chunk matched exactly. The independent trajectory shares the production data only after comparing every bit, including its signed exchange values.

## Reproduce the experiment

Use the original [Hāwea input](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea) with SHA-256 `3f0cb887954db9fb0db93f15d4919f05b473d8e4ef0e81123028abd412adba2e`. The [launcher](run.sh) takes the directory containing `model.dw`, a fresh output directory and an allowed Linux CPU number. It requires both Git revisions, the [Python dependencies](results/environment.txt), GCC, GNU binutils, taskset and Linux procfs. Allow 3 GiB for an uncompressed run directory.

```bash
suite=benchmark_results/hawea_cpu/warp_cold/arnoldi
bash "$suite/run.sh" "$INPUTS" "$NEW_DIRECTORY" 3
python "$suite/check.py" --results "$NEW_DIRECTORY/results"
```

For the reverse-order control, pass the extracted native Rust wheel directory as a fourth argument to `run.sh`. It must contain the original wheel as well as the extracted module. See the [workflow](../../../../.github/workflows/hawea-cpu.yml) for the locked build. Compare the fresh control with `python "$suite/control.py" --control "$CONTROL_DIRECTORY/results" --primary "$NEW_DIRECTORY/results"`.

The [driver](../../run_warp_v.py) blocks sparse direct solvers, requires packed Warp FGMRES with the current-coefficient V-cycle, and checks all true linear residuals during measurement. Both sources use the same instrumented driver. Each measured run starts a new Python process with a warm JIT cache. A separate 140-step profile for each source checks the exact heads, exchanges, iteration counts and imbalance against that revision's full run. The profiles run after all timing runs, in reverse order. CPU timings cover solver work, checks and identical per-step snapshot writes. The process-level contention trace also includes interpreter startup and exit. No times have been adjusted for steal.

The GitHub artifact was verified against SHA-256 `ee705a6e5a1c61b83ead9dc5612fd29f749cced1eafdd95b935e23d4b12608d1`. The independent [build log](control/build.txt) gives the binary digest checked against the loaded wheel.

See [validation and candidate selection](validation/README.md) for local checks, offline CUDA compilation and short experiments.
