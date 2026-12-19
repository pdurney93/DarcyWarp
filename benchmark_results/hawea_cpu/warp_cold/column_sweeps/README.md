# Hāwea CPU timings across servers

**Updated Warp cut full simulation time by 27.2% and 26.4% on two GitHub runners.** It still took 2.28–2.49 times as long as native Rust. The reported 56.8% Rust regression disappeared in paired runs. The old and current Rust revisions differed by 0.3% and 2.0% on the two runners, with an unchanged native engine.

The original cloud VM and the first GitHub runner reported the same AMD EPYC 9V74 processor model. The VM lost 20–37% of vCPU time during the pinned Rust runs. The GitHub runner reported zero steal and substantially steadier timing. The second GitHub runner used a different CPU model. It was faster again. **Use a fresh pair on the same runner when judging a code change.**

## Hosted comparisons

The [first GitHub run](https://github.com/pdurney93/DarcyWarp/actions/runs/50546736820) used one Ubuntu runner. Every process ran on vCPU 3, one simulation at a time. All timings below include the cold steady solve, all 1,807 steps and all 419 stream reaches. The driver clock excludes interpreter start-up. The total process clock includes imports and exit.

| Execution order | Driver (s) | Process (s) | vCPU steal (s) |
| --- | ---: | ---: | ---: |
| [Rust 54d3866](runner/rust-before-1/run.json) | 120.72 | 122.92 | 0.00 |
| [Rust e0e1bd1](runner/rust-after-1/run.json) | 121.11 | 123.02 | 0.00 |
| [Warp 0d361d0](runner/warp-before/warp.json) | 414.98 | 416.63 | 0.00 |
| [Warp e0e1bd1](runner/warp-after/warp.json) | 302.16 | 304.09 | 0.00 |

Warp saved **112.82 seconds (27.2%)** on this runner and took 2.49 times as long as the one-worker Rust default. The Rust timings differed by 0.32%. All four processes used about one CPU core. The [reported steal counters](runner/summary.json) stayed at zero. Some hypervisors provide little visibility into contention. As a second check, seven repeats of the same FP64 addition loop took a median [266 ms before](runner/before.json) and [260 ms after](runner/after.json).

The [hosted build](runner/environment.txt) used Python 3.12.16 and an independently built release (`7aae4244…`). The first VM used Python 3.12.14 and the exact library from the earlier default benchmark. The release hash was fixed within each comparison. Both platforms used Warp 1.17.0, NumPy 2.3.5, SciPy 1.17.0 and FP64. Use the pairs on each machine to compare code changes. The absolute times across machines also depend on the cloud scheduler, CPU frequency and build environment.

### Reverse order on another CPU

[Four more full runs](runner-reverse/summary.json) used vCPU 3 on a new [AMD EPYC 9V45 runner](runner-reverse/environment.txt). The updated solver went first in each pair. The FP64 probe median was [170 ms before](runner-reverse/before.json) and [170 ms after](runner-reverse/after.json). The native release hash matched the first GitHub build. The 9V45 completed all four simulations faster than the 9V74. These jobs cannot isolate processor architecture from the other differences between hosts.

| Execution order | Driver (s) | Process (s) | vCPU steal (s) |
| --- | ---: | ---: | ---: |
| [Rust e0e1bd1](runner-reverse/rust-after-1/run.json) | 91.16 | 92.66 | 0.00 |
| [Rust 54d3866](runner-reverse/rust-before-1/run.json) | 89.40 | 90.86 | 0.00 |
| [Warp e0e1bd1](runner-reverse/warp-after/warp.json) | 207.55 | 208.85 | 0.00 |
| [Warp 0d361d0](runner-reverse/warp-before/warp.json) | 282.06 | 283.38 | 0.00 |

Warp saved **74.51 seconds (26.4%)** even when measured first. Updated Warp took 2.28 times the current Rust time. Rust took 2.0% longer than the old revision on this comparison. One pair per CPU cannot resolve changes of that size. We found no evidence of the 56.8% code regression suggested by comparing different sessions.

As a consistency check, the [verifier](pinned.py) sums the per-step times for six groups of 43 complete transient periods (301 steps each). These groups describe variation within one run. All full-run totals include the initial steady solve.

| Warp reduction in step time | Periods 1–43 | 44–86 | 87–129 | 130–172 | 173–215 | 216–258 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [9V74, earlier first](runner/warp-before/steps.csv.gz) | 26.7% | 27.4% | 26.2% | 29.2% | 27.2% | 26.9% |
| [9V45, updated first](runner-reverse/warp-after/steps.csv.gz) | 24.4% | 24.4% | 25.4% | 27.1% | 28.8% | 29.1% |

The [reverse-order job](https://github.com/pdurney93/DarcyWarp/actions/runs/50548793072) passed its full comparison step and uploaded the results. Its subsequent profiling step stopped on an exact imbalance mismatch. An optional Rust input preparation routine had been available to Warp in the profiler. We reproduced the discrepancy and selected the same NumPy preparation as in the full Warp measurements.

A [separate profile run](https://github.com/pdurney93/DarcyWarp/actions/runs/50550188557) on an EPYC 7763 failed the same strict check with a different value. On the original VM, changing the OpenBLAS kernel alone reproduced that value. The first 17-by-17 projected FGMRES matrix and right-hand side were identical. The weights differed by at most 3.55e-15. Both steady solutions met physical tolerances, but their head digests differed. [Logs and the diagnostic script](validation/README.md#blas-kernel-selection) document this portability limit. We retained the failed checks and used no timings from those profiles. The full runs on the 9V74 and 9V45 runners passed the exact trajectory comparison.

## How much the first server varied

The [archived native default](../../../rust_cpu/hawea/defaults/dev_defaults_cold_0/result.json) took 140.76 s. The [first run after the restart](results/rust/run.json) took 220.68 s, an increase of **56.8%**. The native calls themselves rose from 133.40 to 210.46 s. Both runs mapped the same release binary (`e25c6eb5…`), used one worker by default, ran 74,587 Krylov iterations and returned identical results. `DARCY_FLOAT=float64` and `WARP_DEVICE=cpu` were explicit after the restart and unset in the archive. Both solves used FP64 on CPU.

`git diff 54d3866 e0e1bd1 -- rust/ DARCY_WARP_PACKAGE/solvers/rust_cpu.py` is empty. We tested both Python source revisions to include changes outside the native implementation. Before and after the restart the VM reported AMD EPYC 9V74. The physical host, frequency and original steal counters are unknown. There is no basis to attribute an exact number of seconds to a CPU model change.

### Fixed affinity on the first server

The [full traces](pinned/summary.json) cover process creation through exit, including imports. All observed threads were pinned to virtual CPU 0. Rust uses a caller and one worker on that CPU. The Rust order was old, new, new, old. These runs were followed by Warp before and after. On each server the benchmarks ran one at a time.

| In execution order | Driver (s) | Whole process (s) | Steal (s) | Steal share |
| --- | ---: | ---: | ---: | ---: |
| [Rust old 1](pinned/rust-before-1/vcpu.csv) | 274.03 | 279.48 | 102.76 | 36.8% |
| [Rust new 1](pinned/rust-after-1/vcpu.csv) | 254.16 | 257.53 | 84.69 | 32.9% |
| [Rust new 2](pinned/rust-after-2/vcpu.csv) | 190.93 | 193.51 | 39.63 | 20.5% |
| [Rust old 2](pinned/rust-before-2/vcpu.csv) | 198.38 | 201.41 | 40.91 | 20.3% |
| [Warp old](pinned/warp-before/vcpu.csv) | 647.56 | 650.09 | 130.89 | 20.1% |
| [Warp new](pinned/warp-after/vcpu.csv) | 484.45 | 487.11 | 94.63 | 19.4% |

With similar steal shares, Warp took **25.2% less time**. It was faster in all six transient groups. A [post-run CPU probe](pinned/after.json) on this [VM](pinned/environment.txt) had a median of 412 ms, with individual samples ranging from 368 to 540 ms. This measures a separate repeatable workload. It does not calibrate the solver times.

Linux reports time denied to a virtual CPU by the host in the `steal` field of `/proc/stat`. Each share is the change in the counter divided by the tick rate and the full process wall time. The counter covers that vCPU, including any other work scheduled there. The `process_wall_less_steal_s` field is a scheduling diagnostic. No timing in the tables is adjusted for steal.

Rust averaged 236.21 s on the old revision and 222.54 s on the new revision. The same current code varied by **63.23 seconds** between neighbouring runs. The two means reflect different amounts of host contention, so the apparent gain does not establish a Rust speedup. Neither pair showed a large Rust regression.

### Unpinned runs on the first server

[These full measurements](results/comparison.json) preceded the fixed-affinity runs. The new Warp code took **5.6% longer** on this pass. The process CPU counters suggested nearly one core throughout, even with large changes in how often the host scheduled a virtual CPU.

| In execution order | Driver (s) | Process (s) | Process CPU / wall |
| --- | ---: | ---: | ---: |
| [Earlier Warp](results/before/after.time.json) | 578.61 | 581.01 | 0.999 |
| [Native Rust](results/rust/rust.time.json) | 220.68 | 224.10 | 0.997 |
| [Updated Warp](results/after/after.time.json) | 610.90 | 614.86 | 0.999 |

A [partial trace](results/after/late-vcpu.csv) of 514 one-second intervals late in the updated Warp run recorded 165.18 s of steal on the last observed CPUs, about 32.1% of sampled ticks. The task changed vCPU between 17 observations. There is no corresponding trace for the earlier unpinned Warp run. The trace cannot quantify the effect of host load on the pair. The [historical 527.55 s Warp](../packed_cpu/results/result.json) and 140.76 s Rust figures came from an earlier session.

## What changed in Warp

[The solver patch](https://github.com/pdurney93/DarcyWarp/commit/e0e1bd104983b64e9ba52a61ecca1e5c3b9a67c1) targets the cost of a Newton and Krylov iteration. It preserves the order of scalar FP64 sums within each projection block, the physical residual checks, the stopping tolerances and the initial conditions. [Implementation details](../../../../NPF_PACKED.md) and [validation logs](validation/README.md) are available separately.

* On CPU, two- and three-layer grids can cache short vertical segments in sweep order. Their forward and backward solves keep intermediates local. CPU projection interleaves two independent 256-row reductions. Both use strict floating-point arithmetic.
* Warp gathers the current hydraulic and boundary derivatives and the diagonal together. It can replay coarse assembly and factorisation using buffers owned by the hierarchy. Inactive packages skip work and local checks can visit only active rows. The true residual still uses the original operator.
* A proof based on always-connected faces allows reuse of the wet-cell partition where it cannot change. Changing face data or cell types invalidates the proof. Other grids retain dynamic connectivity. These changes also apply to the CUDA path. CUDA compilation succeeded for SM80, but the tests used CPUs.

### Why the CPU gap remains

Warp compiles numerical kernels to native code. On the first VM, [instruction samples](results/after/samples.csv) put **76.8%** of the new profile in compiled Warp kernels and **97.5%** of the conditional FGMRES replay there. The largest costs inside replay are still vector projection, vertical sweeps and the packed Jacobian action. Together they account for about 21 of the 29 seconds in replay. The rest of the simulation also includes residual and physical checks, preparation of model data and Python dispatch. CPython accounted for 7.3% of all samples, excluding work in libraries called by Python.

| Complete simulation | Warp before and after | Native Rust |
| --- | ---: | ---: |
| Newton iterations | 5,040 | 5,038 |
| FGMRES iterations | 94,740 | 74,587 |
| Relative imbalance limit | 2e-6 | 2e-6 |
| Head-equivalent RMS limit | 1e-6 m | 1e-6 m |

Warp performs **27.0% more Krylov iterations**. The two engines have different scaling and linear stopping rules. Warp uses inner forcing of 1e-5 for the initial steady solve and 1e-8 for transients with prescribed-stage streams. Rust uses a linear tolerance of 1e-5. Equal physical limits do not imply equal linear work. The remaining speed difference includes the cost of each iteration. The full Warp driver also writes every head and flow array, while Rust hashes all states and saves selected snapshots. Use within-backend comparisons for code changes.

### Profile on a separate runner

The [successful profile-only job](https://github.com/pdurney93/DarcyWarp/actions/runs/50550490364) used an [Intel Xeon 6975P-C](profile-runner/environment.txt) with [OpenBLAS 0.3.30 using SkylakeX](profile-runner/blas.json). Its FP64 probe took a median 263 ms both before and after. Both Warp versions and Rust reproduced their respective archived 141-step hashes, iteration counts and imbalances. The measured interval excludes the cold steady solve and covers the next 140 steps. The full timings above came from separate, complete runs.

| CPU seconds | [Earlier Warp](profile-runner/profiles/before/profile.json) | [Updated Warp](profile-runner/profiles/after/profile.json) |
| --- | ---: | ---: |
| Conditional FGMRES replay | 15.49 | 12.16 |
| Physical evaluations | 4.97 | 2.87 |
| Hierarchy including factor replay | 2.20 | 1.69 |
| Solve outside named phases | 5.90 | 3.62 |
| All phases including unlisted work | 31.57 | 22.88 |

[Rust](profile-runner/profiles/rust/profile.json) took 10.38 CPU seconds, including 9.91 s in the native engine. Warp replay alone exceeded that total. [Sampling](profile-runner/profiles/after/samples.csv) attributed 98.2% of the replay to compiled Warp kernels. Estimated projection time was 3.75 s, vertical relaxation 3.55 s and the packed Jacobian action 1.88 s. These three estimates are part of the 12.16 s replay timer. The earlier [sweep estimate](profile-runner/profiles/before/samples.csv) was 5.75 s. The results point to reducing the work per Krylov iteration and the number of iterations as the next targets.

### Comparison with profiling on the original VM

Each [profile](../cpu_profile/README.md) solves the steady problem from the original model first, then measures 140 transient steps without the full-run snapshot writes. All 141 steps reproduced the respective archived iteration counts and imbalances. These profiles diagnose costs on the more variable VM.

| Process CPU seconds after the restart | [Earlier Warp](results/before/profile.json) | [Updated Warp](results/after/profile.json) |
| --- | ---: | ---: |
| Conditional FGMRES replay | 32.61 | 28.87 |
| Physical evaluations | 11.92 | 7.43 |
| Hierarchy including factor replay | 4.92 | 4.27 |
| Solve outside named phases | 10.21 | 7.01 |
| All phases including unlisted work | 65.48 | 52.67 |

The two Warp profiles both took 390 Newton and 7,490 FGMRES iterations. [Rust](results/rust/profile.json) took 22.24 CPU seconds for 389 Newton and 5,925 FGMRES iterations. Its identical binary took [11.21 seconds](pre_restart/rust/profile.json) before the cloud restart. The [earlier Warp](pre_restart/before/profile.json) and an [intermediate prototype](pre_restart/prototype/profile.json) took 36.90 and 27.84 seconds there. The prototype preceded the final active-row and guard changes. These observations are sensitive to the host load and do not establish a fixed speedup.

## Numerical checks

All runs use the [original Hāwea model](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea) with 32,436 active cells, 419 stream reaches and 259 periods. The benchmark checks the input digest. Every full run includes the initial steady state from `model.initial` and continues for all transient steps. Warp compiles in a separate process with its own output directory. No head or stream state is passed from that process to the timed solve.

[Before](results/before/result.json) and [after](results/after/result.json), the two original unpinned Warp runs matched the [independently verified trajectory](../results/states/index.json) bit for bit. The comparison covers 58,611,852 active heads, 757,133 signed reach exchanges and 518 saved head vectors. The replay check uses the archived MODFLOW 6.6.2 observations at 259 output times, comprising 8,400,924 matching heads. MODFLOW was not rerun for this optimisation.

| Warp check | Result |
| --- | ---: |
| Accepted steps | 1,807 / 1,807 |
| Maximum relative imbalance | 1.999424e-6 |
| Maximum head-equivalent RMS | 9.949333e-7 m |
| Linear misses, sparse direct solves | 0, 0 |
| Head RMS difference from MODFLOW | 0.376374 mm |
| Maximum absolute head difference | 5.660318 mm |
| Wet/dry disagreements | 0 |
| Reach exchange RMS difference | 0.006814 m³/day |
| Peak absolute reach exchange difference | 0.161654 m³/day |

[Pinned checks](pinned.py) verify the full trajectories by digest and compare every non-timing field of every step with the corresponding solver's archive. The [Rust driver](../../../rust_cpu/hawea/audit/native.py) checks the loaded file in `/proc/self/maps`, the wheel contents, source paths, default worker selection, 1,807 native calls and zero guarded direct or fallback calls. It uses native acceptance. The [Warp driver](../../run_warp_v.py) guards direct solves and uses device acceptance. The independent physical checks are from the prior verified archive. No solver reads the benchmark archive to initialise a run.

## Reproduce

The archived checks require Python 3.12 and NumPy. From the root of the personal fork, use these commands to verify the saved runs without launching a solver. The checks validate physical limits, iteration counts, hashes and timings. The first also recomputes differences against the archived MODFLOW values.

```bash
suite=benchmark_results/hawea_cpu/warp_cold/column_sweeps
bash "$suite/run.sh"
bash "$suite/pinned.sh"
```

For a fresh run use Linux, Git with history through `54d3866`, Python 3.12, Rust, `maturin`, GCC and `taskset`. Use [the workflow](../../../../.github/workflows/hawea-cpu.yml) for package versions and the checksum of the original `model.dw`. Only that file is needed in `INPUTS`. Keep the wheel beside its extracted files. The native driver independently verifies the mapped library against the wheel in every process. An independently compiled release can have a different library hash. The two compared revisions must use the same library and reproduce the archived numerical data exactly. On a new CPU, check the selected BLAS kernel if the archived numbers differ in the last digits.

```bash
set -euo pipefail
suite="$PWD/benchmark_results/hawea_cpu/warp_cold/column_sweeps"
work=$(mktemp -d)
mkdir "$work/wheel"
export CARGO_TARGET_DIR="$work/target"
(cd rust/dw-python && maturin build --release --locked --out "$work/wheel")
python -m zipfile -e "$work"/wheel/*.whl "$work/wheel"
export WARP_CACHE_PATH="$work/cache"
cpu=$(python -c 'import os; print(max(os.sched_getaffinity(0)))')
taskset -c "$cpu" python "$suite/probe.py" > "$work/before.json"
bash "$suite/pinned.sh" --measure-pair "$INPUTS" "$work/wheel" "$work/comparison" "$cpu"
taskset -c "$cpu" python "$suite/probe.py" > "$work/after.json"
```

`--measure-pair` runs Rust before and after followed by Warp before and after. `--measure-reverse` measures the updated revision first within each pair. Use `--measure` on `pinned.sh` for the four-run Rust control in old, new, new, old order followed by the same Warp pair. The harness retains sparse source worktrees under the new output directory, per-step CSVs, compressed logs and the Linux counters. On the hosted runner, the [workflow](https://github.com/pdurney93/DarcyWarp/actions/runs/50546736820) uploads the results without any model inputs or solver binaries.

The unpinned run and sampling profiles can be repeated separately with `bash "$suite/run.sh" --measure "$INPUTS" "$work/wheel" "$work/unpinned"`. The [spot monitor](observe.py) used during the original unpinned run accepts a Linux PID and a new CSV path. Only the benchmark scripts read the [saved states](../REPRODUCE.md). They share one copy of bit-identical outputs for this test.

Hāwea 3d_v1d © 2023 Otago Regional Council, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [model provenance and conversion](../README.md).
