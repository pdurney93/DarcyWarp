# Why Warp CPU takes longer than native Rust on Hāwea

This is the pre-optimisation profile. The [production qualification](../packed_cpu/README.md)
records the follow-up changes and the full unseeded result.

**The largest measured difference is inside compiled numerical code.**
Warp CPU generates C++ and uses LLVM to compile kernels for the host.
In the first transient profile, 79.1% of Warp's CPU samples landed in
compiled DarcyWarp kernels. The single largest kernel updates a vector
and computes the next dot product. It used about 12.9 CPU seconds.
The entire Rust workload took 11.2 CPU seconds.

## Complete runs from the saved results

| Original start, 1,807 steps and 419 reaches | [Warp CPU](../results/result.json) | [Native Rust, one worker](../../../rust_cpu/hawea/defaults/dev_defaults_cold_0/result.json) |
| --- | ---: | ---: |
| Driver wall time | 635.08 s | 140.76 s |
| Whole process wall time | 637.42 s | 143.08 s |
| Newton iterations | 5,040 | 5,038 |
| FGMRES iterations | 94,740 | 74,587 |
| RMS head difference from MF6 | 0.376374 mm | 0.376339 mm |
| Maximum absolute head difference | 5.660318 mm | 5.659932 mm |
| Wet/dry disagreements | 0 | 0 |

The **4.51×** driver ratio includes **1.27×** as many Krylov iterations.
Dividing each entire driver time by its iteration count leaves a ratio
of **3.55×**. This normalization includes work outside the linear solver.
Each iteration has a different cost. For another check, only six of the
1,806 transient steps had exactly matching Newton and FGMRES counts.
Their recorded step times total 1.535 s in Warp and 0.365 s in Rust.
The small, selected subset limits what can be inferred.

The [Warp](../results/after.csv.gz) and
[Rust](../../../rust_cpu/hawea/defaults/dev_defaults_cold_0/steps.csv.gz)
runs wrote different amounts of data. Both solved from `model.initial`.
The fresh profiles below removed trajectory file writes from both paths.
They reproduced a 4.48× CPU gap on the same 140 steps.

### Why the iteration counts differ

Warp requests `inner_forcing=1e-8` on these transient steps and `1e-5`
at steady state. The
[Warp solver](../../../../DARCY_WARP_PACKAGE/solvers/npf662_newton.py#L2481)
uses a scaled equation and a target derived from the scaled residual.
The [native prescribed-stage profile](../../../../DARCY_WARP_PACKAGE/solvers/rust_cpu.py)
uses `linear_tolerance=1e-5`. [Rust FGMRES](../../../../rust/dw-core/src/linear.rs#L706)
uses an unscaled Arnoldi estimate and verifies the true scaled residual.
These controls are not interchangeable. The comparison cannot attribute
all the extra iterations to that one parameter.

Both tests kept the Hāwea final limits of `2e-6` relative imbalance
and `1e-6` m head-equivalent RMS. The Warp benchmark supplies the first
limit explicitly. Neither limit was changed for profiling. Both full runs
compared 8,400,924 heads against the 259 MF6 output times.

## What the CPUs were doing

The [driver](profile_cpu.py) solved the original steady step independently
for each process, then measured the next 20 periods (140 steps). All
steps converged, including the steady solve. Every step reproduced its
own archived Newton count, FGMRES count and relative imbalance exactly.
Both used FP64, packed FGMRES and the original 419 reaches. Each used
about one CPU core. Rust had a caller and a single worker. Its release
extension matched the saved binary SHA-256. The runs were sequential.

| CPU profile | Process CPU | Wall | Newton | FGMRES | Samples |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Warp](results/warp20/profile.json) | 50.335 s | 50.369 s | 390 | 7,490 | [12,549](results/warp20/samples.csv) |
| [Rust](results/rust20/profile.json) | 11.245 s | 11.272 s | 389 | 5,925 | [2,792](results/rust20/samples.csv) |
| [Warp with grouped projection](results/vector20/profile.json) | 47.047 s | 47.081 s | 390 | 7,490 | [11,745](results/vector20/samples.csv) |
| [Warp repeat](results/repeat20/profile.json) | 54.655 s | 54.687 s | 390 | 7,490 | [13,580](results/repeat20/samples.csv) |

Warp spent **29.95 s** in 390 conditional graph replays. Of 7,472
samples there, 7,358 (98.5%) were in DarcyWarp kernels. Outside replay,
timed physical evaluations took 7.62 s and multigrid hierarchy work took
2.90 s. Across the entire profile 6.1% of samples landed in the CPython
executable and 7.7% in NumPy's main array library. Those percentages
describe instruction locations. Calls from Python into libraries and
work performed inside the libraries cannot be separated by those counts.

| Main kernel or function | Warp estimated CPU | Rust estimated CPU |
| --- | ---: | ---: |
| Modified Gram–Schmidt projection and dot | 12.88 s (25.6%) | 2.04 s (18.1%) |
| Vertical line sweeps | 7.62 s (15.1%) | 2.50 s (22.2%) |

These are sampled estimates from the first pair of profiles. Both Warp
kernels are inside the graph time above. The two operations together
account for roughly 41% of the CPU time difference, including the effect
of different iteration counts. Function boundaries and compiler inlining
also differ. The estimates and the phase timers overlap.

* **Projection.** [Warp](../../../../DARCY_WARP_PACKAGE/solvers/npf662_fgmres.py#L265)
  uses runtime strides, lane count and mask, norm and accumulation options.
  The packed CPU path uses one lane and an empty mask. [Rust](../../../../rust/dw-core/src/linear.rs#L37)
  works on contiguous slices with four accumulators. The [machine code](results/codegen.json)
  includes packed double operations (`mulpd`, `addpd`, `subpd`) in Rust
  and scalar double arithmetic in the Warp kernel. Both implementations
  perform two passes. A restart block with `k` iterations requires
  `k(k+1)` projections, so longer blocks disproportionately increase work.
* **Vertical lines.** [Warp](https://github.com/pdurney93/DarcyWarp/blob/31c23acc6b5b30880b16eb716a1478cc617660e2/DARCY_WARP_PACKAGE/solvers/npf662_packed.py#L218)
  follows neighbour indices down each line and back up, multiplying the
  backward coefficient during each sweep. [Rust](../../../../rust/dw-core/src/linear.rs#L252)
  traverses preordered rows by colour and reuses the prepared backward
  factor. These are candidates for the next Warp experiment.
* **Jacobian action.** Warp's [packed action](https://github.com/pdurney93/DarcyWarp/blob/31c23acc6b5b30880b16eb716a1478cc617660e2/DARCY_WARP_PACKAGE/solvers/npf662_packed.py#L62)
  accounted for another 3.59 s. It gathers six neighbours per row.
  [Rust's single-worker path](../../../../rust/dw-core/src/flow.rs#L934)
  traverses a face list. A parallel GPU version needs safe handling of
  faces sharing a cell, so copying the serial scatter would need care.

## Changing just the projection in the benchmark

The [experiment](grouped.py) grouped four adjacent FP64 values per loop
iteration using Warp's `vec4d` type. It kept all 256-row block boundaries
and added the products in their original scalar order. It only handles
this model's aligned, contiguous, unmasked 32,436-row CPU arrays. It is
installed inside the profiling process after the steady step. No production
code, convergence checks or device selection were changed.

| [Isolated projection](results/micro.json) | Median CPU time |
| --- | ---: |
| Current Warp kernel dispatched from Python | 113.15 µs |
| Current Warp kernel inside a graph | 83.31 µs |
| Compact scalar Warp loop inside a graph | 79.20 µs |
| Grouped Warp loop inside a graph | 30.05 µs |
| Contiguous [C loop](projection.c) | 30.35 µs |

The [microbenchmark](projection.py) uses synthetic vectors with the same
length as Hāwea and one projection followed by a partial dot. It excludes
the final combination of partial sums. After warm-up it runs 11 rounds
in randomized order, each with 256 repetitions per method. Every batch
produced identical bits for the updated vector, coefficient and partial
sums. The compiled grouped Warp loop still used scalar FP64 arithmetic.
The speedup is consistent with less address calculation and loop control
per value. This test does not isolate individual instruction costs.

In the actual 140-step run the sampled projection time dropped from
**12.88–13.75 s to 5.80 s**. Total CPU time fell by **6.5–13.9%** relative
to the two stock runs. This range shows the effect of timing variation
in these observations. It is not a confidence interval. All 141 arrays
of active heads and signed reach exchanges, including the steady state,
matched the archived Warp trajectory bit for bit. This experiment covers
only the profiled interval. A production change would need tail handling
for other lengths, alignment and mask checks, a complete cold Hāwea run
and separate GPU testing. No CUDA timings were taken.

[Exploratory results](results/pilots/) preserve the first isolated test,
the first grouped loop without the norm and accumulation modes, and a
profile that included one-time compilation of the experimental kernel.
The tables above use the final experiment with its modules already compiled.

## Verify the saved evidence

From the repository root with Python 3.12 and NumPy, run the following.
It reads the saved timings, checks sample counts and trajectory digests
and recomputes the comparisons. No solver or compiler is required.

```bash
bash benchmark_results/hawea_cpu/warp_cold/cpu_profile/measure.sh
```

For the historical comparison, use a checkout of
[31c23ac](https://github.com/pdurney93/DarcyWarp/commit/31c23acc6b5b30880b16eb716a1478cc617660e2).
Its test setup includes the original scalar CPU solver and the experimental
replacement. The later implementation already groups vectors, so running
the substitution on it would not measure the earlier algorithm. Use
[the new runner](../packed_cpu/README.md#reproduce) for the current solver.

For a fresh historical profile use Linux x86-64 with glibc, GCC, GNU binutils,
the [pinned dependencies](../../../rust_cpu/hawea/audit/REPRODUCE.md)
and an unstripped release build. Set `INPUTS` to the directory containing
the original [model.dw](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea).
Use a separate environment without a globally installed Rust extension.

```bash
B="$PWD/benchmark_results/hawea_cpu/warp_cold/cpu_profile"
scratch=$(mktemp -d)
(cd rust/dw-python && maturin build --release --locked --out "$scratch/wheels")
python -m zipfile -e "$scratch"/wheels/*.whl "$scratch/extension"
bash "$B/measure.sh" "$INPUTS" "$scratch/extension" "$scratch/profile"
```

The fresh command writes results to a new directory. It checks for the
expected solver, guards sparse direct solves and Rust fallbacks, and
rejects trajectory discrepancies. The archived measurements used
[dev at 9622362](https://github.com/pdurney93/DarcyWarp/commit/962236282d08b5f29491a471eb958bfb0331cee8),
AMD EPYC 9V74, Python 3.12.14 and Warp 1.17.0. The Rust core and extension
source matched the release at `54d3866`. A rebuild can have a different
hash. Other machines may also produce different floating-point results.
The exact comparisons deliberately report such differences.

[Phase timers](native_samples.py) measure exclusive process CPU time.
The [sampler](sample.c) targets each thread present after steady state
with a Linux per-thread CPU clock. The requested interval was 1.013 ms,
with about one delivered sample per 4 ms here. Use a dedicated process
without another `SIGPROF` user. The resolver translates the release
library's executable mapping and checks Warp's JIT addresses against
the matching object files. [Instruction counts](codegen.py) describe
the compiled symbols statically. Actual execution counts vary with input.
Sampling, scheduler effects, inlining and graph setup limit precision.

The benchmark uses Otago Regional Council's Hāwea model and the
[Lincoln Environmental conversion](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea).
See the [source licence](../../ORC-LICENSE.txt) and
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
