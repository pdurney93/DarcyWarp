# Rust CPU performance audit

This compares the previous Rust CPU implementation at `f3e6229` with
`e27cd1c` on the same machine. Each timed evaluation updates conductivity,
solves for heads, verifies independent acceptance and returns an objective
and gradients. All runs used FP64 and the same independent acceptance criteria.

## Time per evaluation

| Case | Free cells | Threads | Before (ms) | After (ms) | Paired speedup | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Confined strip | 62,754 | 1 | 205.3 | 143.5 | 1.43× | 1.41–1.47 |
| Convertible top layer | 10,536 | 1 | 80.4 | 60.1 | 1.33× | 1.29–1.36 |
| Regional strip | 725,375 | 2 | 3,645.7 | 2,779.7 | 1.31× | 1.27–1.38 |
| 12-step history | 1,518 | 1 | 76.3 | 64.4 | 1.19× | 1.16–1.24 |

All 52 paired evaluations agreed on the numerical checks, including the
four warm-ups. The [raw pairs](audited.json) include each phase in seconds,
the first evaluation, iteration counts, extension hashes and a shared
result digest for each pair. The table uses 12 warm pairs per case. Speedups are medians of
baseline time divided by candidate time within each pair, so they can
differ slightly from the ratio of the two columns.

| Median time in ms, before → after | K update | Native forward | Audit | Reverse or history |
| --- | ---: | ---: | ---: | ---: |
| Confined strip | 6.0 → 5.7 | 52.6 → 40.7 | 102.6 → 72.3 | 40.9 → 23.6 |
| Convertible top layer | 1.0 → 1.0 | 39.0 → 31.2 | 19.3 → 14.2 | 21.2 → 13.3 |
| Regional strip | 92.8 → 95.3 | 1,421.3 → 1,095.3 | 1,119.2 → 874.7 | 986.2 → 650.2 |
| 12-step history | 0.2 → 0.2 | 2.1 → 1.8 | 7.1 → 5.8 | 67.1 → 56.4 |

The native forward column covers the Rust call. The audit includes Python
forcing construction and evaluation of the independent water balance. The
steady reverse time includes binding the operator, weighting head errors,
and returning conductivity, source and GHB conductance gradients. The
history row measures a complete 12-step objective, replay and reverse
pass after one independently checked transient template. Its internal steps
use native checks. Conductivity updates and Python setup also contribute to
the total. Phase medians need not add to the overall median.

## One model on multiple CPU threads

| Case | Threads | One thread (ms) | Multiple threads (ms) | Paired speedup | 95% interval | Native forward | Adjoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Confined strip | 2 | 166.5 | 171.8 | 1.01× | 0.83–1.09 | 0.99× | 0.95× |
| Confined strip | 4 | 157.2 | 152.8 | 1.02× | 0.97–1.13 | 1.03× | 1.11× |
| Regional strip | 2 | 3,622.3 | 2,544.8 | 1.44× | 1.32–1.45 | 1.59× | 1.75× |
| Regional strip | 4 | 3,368.1 | 2,324.5 | 1.43× | 1.41–1.60 | 1.66× | 1.71× |

Each comparison uses the revised code on both sides. The
[two-thread pairs](scaling-2.json) and [four-thread pairs](scaling-4.json)
each have their own one-thread baseline. All 36 pairs, including the first
evaluation of each case, also matched the corresponding output digest
from the revision comparison. The order alternates within each run.
Absolute times from different runs can drift.

Start with **one thread** for small models and **two** for a single
regional model on this machine. Four threads showed a similar paired gain
over one. These separate runs cannot establish an advantage of four over
two. For calibration ensembles, a useful next measurement on a four-core
budget is throughput with two models at two threads each against four
models at one thread each. The single-model tests do not measure that.

The solver uses Rayon for dot products at 65,536 entries and
for smoothing and matrix products at 32,768 entries per colour. Large
vector updates and multigrid transfers use a threshold of 131,072 entries
in the relevant vector. The smaller confined case sits below those
thresholds. Setup, face and gradient assembly and the independent
reference remain largely serial. The regional audit alone still takes
about 0.8 s with two or four solver threads.

## What changed

* **Confined flow.** In the baseline profile the regional forward solve
  rebuilt an unchanged hierarchy three times for two corrections. Preparation
  took about 0.20 s out of 1.23 s per native forward solve. Confined PCG
  prepares once per solve. Each trial still computes face fluxes, storage,
  the physical residual and head tests. New solves, including changes in
  conductivity, prepare afresh. Nonlinear models still refresh their Jacobian.
* **Multigrid and Krylov methods.** V-cycles accounted for about 67% of
  regional PCG time across the forward and adjoint solves. The finest level
  borrows its input and returns a borrowed correction. Large vector updates,
  restriction stencils and coarse corrections use the model's Rayon pool.
  Restriction keeps its original sum order. The parallel path uses one
  temporary FP64 value per red row on participating levels. FGMRES grows
  its basis on demand and reads packed face derivatives and row indices.
* **Gradients and replay.** Field-name lookups moved outside cell and face
  loops. Unrequested outputs no longer trigger whole-grid passes. Replay
  shares immutable geometry, step data, conductivities and the thread pool,
  and uses the last state of each block directly. It still replays every
  step and has its own multigrid scratch space.
* **Independent reference.** The Python reference builds its own graph
  of current positive conductances. Its grounding and component restraint
  tests now reuse those labels within one evaluation. Scaled `math.fsum`
  receives FP64 buffer values in the original order. The reference retains
  the dry-face, local balance, nullspace and finite-value checks.

The profile above used temporary native timers on three warm regional
evaluations with two threads. The paired timings use uninstrumented
release builds.

## Numerical checks

* The Rust API could restore a checkpoint after conductivity changed
  if its heads still passed the residual test. In a three-cell example,
  doubling conductivity leaves heads unchanged but reduces sensitivity
  to the central source from 0.5 to 0.25. The core
  now rejects unrelated and stale snapshots while allowing an unchanged
  replay workspace. The Python wrapper already checked ownership.
  See the [regression](../../rust/dw-core/tests/flow.rs).
* Every pair, including warm-up, must match on full head and budget
  arrays, the objective, all returned gradients, physical metrics,
  independent reports, forward iteration counts and adjoint iterations or
  replay counts. For histories this checks the template heads and budget,
  simulated observations and the complete history gradient. Array hashes
  include precision, shape and every byte. A separate Rust test compares
  serial and parallel PCG solution bits, true residual and iteration count
  across a partial final block.
* Against MODFLOW 6.6.2, two 20-week histories at 5 × 32 × 32 had
  maximum head differences of 5.47e−9 m (confined) and 1.04e−12 m
  (convertible). The native schedule matched every independently checked
  head. On the Freyberg inverse, maximum head difference from Warp CPU
  was 5.10e−11 m and relative gradient error was 5.42e−10. The largest
  relative centred finite-difference error was 6.09e−9 or less.
* The broader CPU suite passed 181 tests and 745 subtests after the
  independent reference changes. It skipped 30 device-dependent tests and
  excluded five regional parity tests. The final parallel code was then
  checked separately with [the Rust suite](../../rust/check.sh), both live
  history comparisons and the Freyberg gradient check. The release checks
  passed formatting, Clippy, 13 Rust tests, the example, 79 Python tests
  and 116 subtests. Three CUDA tests were skipped. The two Python suites
  overlap.

## Remaining limits

* The independent check still costs roughly half of the confined strip
  evaluation and almost a third of the regional run. A future optimisation
  could reuse validated static geometry across changes in conductivity.
  It must rebuild conductances, wet connectivity and current stress terms
  from the independent inputs on every solve.
* Regional PCG is the next native target. Profile bandwidth and thread
  scaling of the smoother and transfer operations on the intended host.
  The K update itself showed no clear regional gain.
* For transient calibration, replay still costs one extra forward trajectory.
  Measure storing more states against replaying smaller windows for long
  histories. Keep comparisons of gradients and peak memory per worker.

These generated grids use the same connected strip geometry at 35%
nominal occupancy. The regional case has 725,375 free equations. Results
are specific to this host, its memory bandwidth and its four-core quota.
CUDA was unavailable. The audit establishes CPU performance on these
workloads and makes no claim about GPU parity or recharge uncertainty.

## Reproduction

The host was an AMD EPYC 9V74 with five logical CPUs in the affinity mask,
a four-core quota and 16 GiB of memory. Both revisions used Rust 1.100.1,
Cargo release with thin LTO, FP64, Python 3.12.14, NumPy 2.3.1, SciPy
1.17.0 and one OpenBLAS thread. The paired driver keeps two processes alive
and times one at a time, alternating their order. For each pair it
multiplies K by `1 + 0.01 sin(i)` relative to the original field. The
harness excludes model construction, digest calculation and budget export
from the timer. The first evaluation warms the model. Intervals use 10,000
percentile bootstrap resamples of paired ratios, seed 732. They describe
short-run variability on one machine.

With the [test environment](../../docs/rust_cpu.md) active, run from the
revised checkout. Use empty installation directories for each build.

```bash
scratch=$(mktemp -d)
git worktree add --detach "$scratch/base" f3e6229e2ff1efd9eac473a967e580b1ca933bd4
python -m pip install --no-deps --target "$scratch/old" "$scratch/base/rust/dw-python"
python -m pip install --no-deps --target "$scratch/new" ./rust/dw-python
python working_tests/benchmark_rust_revision.py --repeats 12 \
    --baseline-root "$scratch/base" --baseline-extension "$scratch/old" \
    --candidate-extension "$scratch/new" --output "$scratch/audited.json"
for n in 2 4
do
    python working_tests/benchmark_rust_revision.py --repeats 8 \
        --cases strip regional --threads 1 "$n" --baseline-root . \
        --baseline-extension "$scratch/new" --candidate-extension "$scratch/new" \
        --output "$scratch/scaling-$n.json"
done
```
