# Packed Warp CPU solver on Hāwea

See the [subsequent Warp and Rust measurements](../column_sweeps/README.md)
for the short-column optimisation and the checks on a separate runner.

[Solver revision 150d071](https://github.com/pdurney93/DarcyWarp/commit/150d071b9f853e1f944ac4382fe5864064d744d3)
completed all 1,807 steps with 419 stream reaches in **527.55 s**,
**16.9% less driver time** than the [635.08 s run](../README.md).
Every active head and signed stream exchange was identical to the
previous independently checked simulation at every step.

| Unseeded, one CPU core | [Earlier Warp](../results/result.json) | [Updated Warp](results/result.json) | [Native Rust](../../../rust_cpu/hawea/defaults/dev_defaults_cold_0/result.json) |
| --- | ---: | ---: | ---: |
| Driver wall time | 635.08 s | 527.55 s | 140.76 s |
| Whole process | 637.42 s | 529.87 s | 143.08 s |
| Newton iterations | 5,040 | 5,040 | 5,038 |
| FGMRES iterations | 94,740 | 94,740 | 74,587 |
| RMS head difference from MF6 | 0.376374 mm | 0.376374 mm | 0.376339 mm |
| Maximum head difference | 5.660318 mm | 5.660318 mm | 5.659932 mm |
| Wet/dry disagreements | 0 | 0 | 0 |

The new Warp measurement used the [same driver](../../run_warp_v.py),
input SHA-256 and output schedule as the earlier Warp measurement.
Each ran once, sequentially with other benchmarks, on an AMD EPYC 9V74
with Python 3.12.14 and Warp 1.17.0. The [new process](results/after.time.json)
averaged 0.999 CPU cores. The process timer includes imports and model
loading. The [driver timer](results/warp.json) includes solver construction,
forcing updates, physical checks and writing every state. The new Warp
run had compiled kernels in its cache and no Rust extension on its import
path. The Rust timing uses a different output schedule. Timing varies
with host load.

## What changed

* [Compact FGMRES](../../../../DARCY_WARP_PACKAGE/solvers/npf662_fgmres.py#L298)
  groups four doubles at a time and preserves scalar addition order within
  each 256-row partial sum. Scalar views expose exactly the valid cells to
  the operator. Tests cover short vectors and lengths on both sides of a
  block boundary. Mixed or unaligned correction rows use scalar accumulation.
* [Vertical sweeps](../../../../DARCY_WARP_PACKAGE/solvers/npf662_packed.py#L225)
  reuse the ordered row indices for each colour. A coefficient refresh
  computes the backward factors once. Warp CPU traverses each colour in
  two loops. CUDA processes vertical segments in parallel with the same
  ordering and factors. Fixed and inactive cells separate segments.
* The [packed forward Jacobian](../../../../DARCY_WARP_PACKAGE/solvers/npf662_packed.py#L27)
  includes the tangent and scale in each stencil, eliminating two repeated
  grid lookups. CPU row views share the original storage. CUDA retains
  direction-major access. The memory estimate reserves 136 bytes per free
  row for this optional cache. The true residual still uses the full operator.

### Measured CPU costs

The [new profile](results/profile.json) starts timing after the original
steady step. It covers the same 140 transient steps as the [original
profile](../cpu_profile/README.md). Both reproduced all 141 archived states
including the initial solve. Both used 390 transient Newton iterations
and 7,490 FGMRES iterations.

| CPU seconds | Earlier Warp | Updated Warp |
| --- | ---: | ---: |
| Whole profile | 50.33 | 41.25 |
| Graph replay, timed | 29.95 | 20.36 |
| Projection, sampled | 12.88 | 5.13 |
| Line sweeps, sampled | 7.62 | 6.83 |
| Packed Jacobian action, sampled | 3.59 | 3.09 |

The [sample counts](results/samples.csv) estimate time in the compiled
functions within the graph. Do not add these figures to the graph timer.
The two kernel hashes were the same in the profile and the timed run.
An earlier [per-segment CPU profile](trials/segments/profile.json)
used 41.56 s, including about 8.02 s in the line kernel. The
[isolated sweep trial](trials/line_micro.json) used synthetic coefficients
and the actual Hāwea mask. Ordered CPU traversal took 647 µs per four
sweeps versus 826 µs for individual segments. An additional copy of all
line coefficients took 586 µs per four sweeps but would add storage and
refresh work. The solver uses shared views. A [repeat](trials/line_repeat.json) took
607 µs with shared row views and 773 µs for separate segments.

### Why keep the transient inner target

In a separate [141-state trial](forcing_trial/result.json), Warp used
`1e-5` for the transient inner target, the numerical value selected by
Rust for a differently scaled calculation. Independent checks passed,
but the trial took 436 Newton iterations instead of 404, despite reducing
Krylov iterations from 7,790 to 5,341. Heads changed by up to 1.4294 mm
relative to the saved Warp solution. This trial includes the steady step
and gives no full-run timing. Production keeps `1e-5` at steady state and
`1e-8` on transient steps. No convergence settings changed.

## Numerical checks

The full run started from `model.initial`. The Hāwea runner explicitly sets
the relative imbalance limit to `2e-6` and retains the `1e-6` m head RMS
limit. The [step ledger](results/steps.csv.gz) and [log](results/run.log.gz)
record zero missed linear targets, sparse solves or graph failures.
Every untimed field in the ledger matched the earlier device run.
The maximum relative imbalance was 1.999424e-06 and the largest head-equivalent
RMS residual was 9.949333e-07 m.

The verifier compared all 58,611,852 active head values and 757,133
signed reach exchanges bit for bit against the existing [lossless
archive](../results/states/index.json) before reusing it. It also checked
all 518 period snapshots and recomputed head and stream differences at
259 MODFLOW output times, including all 8,400,924 head comparisons.
The [earlier independent checks](../results/checked.csv.gz) cover the
same heads and exchanges, confirmed by SHA-256. The new timed process
used device acceptance. Independent host checks were not rerun inside it.

[Local checks](trials/checks.txt) include packed and masked systems, holes,
changing tangents and scales, adjoints, transient SFR history and four-worker
Rust kernel execution. Both precisions passed the Rust development kernel
inventory. [CUDA PTX compilation](trials/cuda-compile.log) passed for SM 80.
GPU runtime, precision and performance still need hardware validation.
GitHub checks at the solver commit cover [numerical regression](https://github.com/pdurney93/DarcyWarp/actions/runs/50537375344),
[native transport](https://github.com/pdurney93/DarcyWarp/actions/runs/50537375240)
and [Rust CPU](https://github.com/pdurney93/DarcyWarp/actions/runs/50537375188).

## Reproduce

Run these commands at the repository root to check the saved full trajectory
and the separate inner target trial with Python 3.12 and NumPy. They do
not load a solver.

```bash
B=benchmark_results/hawea_cpu/warp_cold/packed_cpu
bash "$B/run.sh"
python "$B/forcing.py"
```

To measure again, use Linux x86-64 with GCC, GNU binutils, the
[pinned environment](../../../rust_cpu/hawea/audit/REPRODUCE.md) and
`INPUTS` pointing to the [original model directory](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea).
These tests need only `model.dw` from that directory. The full command
uses a fresh output directory and runs the separate profile outside timing.

```bash
scratch=$(mktemp -d)
bash "$B/run.sh" --measure "$INPUTS" "$scratch/full"
export PYTHONPATH="$PWD" WARP_DEVICE=cpu DARCY_FLOAT=float64 DARCYWARP_CPU_BACKEND=warp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$B/forcing.py" --measure "$INPUTS" --source "$scratch/trial" --results "$scratch/forcing"
python "$B/lines_micro.py" --out "$scratch/lines.json"
```

The [forcing trial](forcing_trial/steps.csv.gz) keeps the exact changed
values in a [compressed array](forcing_trial/delta.npz) of bit differences.
The reader in [forcing.py](forcing.py) restores them without a numerical
rounding step. The full result reuses the original arrays by checksum.

The verifier requires exact agreement with the archived CPU trajectory.
Compiler, CPU or dependency changes can affect last-bit results. Repeated
runs never read saved heads as initial conditions.

Hāwea model 3d_v1d © 2023 Otago Regional Council. Derived simulation data
are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [model credits](../../README.md#data-credit) and
[original licence](../../ORC-LICENSE.txt).
