# Rust CPU efficiency audit

The comparison uses the personal fork's `feature/rust-cpu` at `6361c08` and
the solver changes through `63c640a`. Both used FP64, the same tolerances,
the same inputs and the same solver choices. The [paired results](paired.json)
include individual wall times, peak resident memory for the layered executable,
iteration counts, output fingerprints and the exact binary hashes.

On the one-million-cell mixed transient case, four workers reduced the
median native forward time from **15.05 to 9.43 s** across three periods.
The final-state adjoint went from **2.85 to 2.06 s**. The forward solve
still needed 296 linear iterations. Peak process memory fell by about
94 MiB on this case and 179 MiB on the steady confined case.

## Native solves

The layered benchmark uses four 10 m layers, square 25 m cells, prescribed
heads on opposite sides and a pumping well. Horizontal K varies by a factor
of 30 with directional anisotropy. The mixed case has a convertible top layer.
Transient rows include all three steps of 1, 7 and 30 days. The reported
adjoint differentiates the final accepted state with respect to log K.
A full transient history gradient also incurs replay and earlier reverse solves.

| Case | Side | Workers | Pairs | Iterations | Setup (ms) | K update (ms) | Forward (s) | Speedup | Adjoint (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady confined | 256 | 1 | 9 | 67 | 50.6 → 35.9 | 29.4 → 21.9 | 0.674 → 0.623 | 1.08× | 0.304 → 0.293 | 190.4 → 143.5 |
| Transient confined | 256 | 1 | 3 | 190 | 46.6 → 35.6 | 28.2 → 21.9 | 1.935 → 1.865 | 1.04× | 0.301 → 0.285 | 248.0 → 201.0 |
| Transient mixed | 256 | 1 | 3 | 259 | 46.7 → 37.0 | 27.7 → 25.6 | 4.544 → 4.246 | 1.07× | 0.716 → 0.766 | 400.1 → 356.2 |
| Steady confined | 256 | 4 | 9 | 67 | 48.4 → 27.3 | 28.8 → 12.7 | 0.397 → 0.318 | 1.25× | 0.172 → 0.141 | 190.8 → 144.5 |
| Transient confined | 256 | 4 | 3 | 190 | 47.8 → 29.3 | 29.0 → 23.9 | 1.217 → 0.995 | 1.22× | 0.186 → 0.131 | 247.9 → 202.0 |
| Transient mixed | 256 | 4 | 3 | 259 | 49.6 → 27.6 | 27.2 → 13.6 | 4.179 → 2.271 | 1.84× | 0.650 → 0.344 | 400.1 → 363.2 |
| Steady confined | 500 | 4 | 3 | 74 | 198.1 → 99.9 | 123.3 → 47.6 | 1.790 → 1.450 | 1.23× | 0.658 → 0.610 | 720.3 → 541.3 |
| Transient confined | 500 | 4 | 3 | 213 | 181.4 → 107.2 | 110.6 → 46.7 | 4.786 → 3.933 | 1.22× | 0.591 → 0.564 | 926.3 → 770.0 |
| Transient mixed | 500 | 4 | 3 | 296 | 196.7 → 111.0 | 110.2 → 51.1 | 15.053 → 9.430 | 1.60× | 2.849 → 2.055 | 1470.2 → 1376.5 |

The standalone 2D benchmark uses the seeded `ugly_t` field, seed 42, and the
production V-FCG default. Times come from `dw`'s `solve_s` field. Loading
the NPZ and independently reconstructing the water ledger are outside the
timed region.

| Case | Side | Workers | Pairs | Cycles | Forward (s) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady confined | 512 | 1 | 9 | 30 | 0.461 → 0.386 | 1.19× |
| Transient confined | 512 | 1 | 3 | 74 | 1.279 → 1.025 | 1.25× |
| Transient convertible | 512 | 1 | 3 | 56 | 1.013 → 0.869 | 1.17× |
| Steady confined | 512 | 4 | 9 | 30 | 0.203 → 0.170 | 1.20× |
| Transient confined | 512 | 4 | 3 | 74 | 0.611 → 0.509 | 1.20× |
| Transient convertible | 512 | 4 | 3 | 56 | 0.439 → 0.399 | 1.10× |
| Steady confined | 1000 | 4 | 9 | 30 | 0.715 → 0.706 | 1.01× |
| Transient convertible | 1000 | 4 | 3 | 54 | 1.648 → 1.541 | 1.07× |

Arrows show baseline and candidate medians, with a fresh process for
each solve or three-step sequence. Execution order alternated within
pairs. We used three pairs, extending the shorter steady cases to nine
pairs after seeing variation on this host. Every timing, including those
initial pairs, is included. Speedup is baseline median divided by candidate
median. The system was a shared Linux VM with AMD EPYC 9V74, five visible
logical CPUs and a four-CPU quota. Use small differences cautiously.

The clearest gain was in mixed layered flow on four workers. At 262,144
cells all three pairs improved, with forward speedups of 1.65–1.95×.
The one-worker forward solve was about 7% faster, while the
final adjoint took about 7% longer. On four workers that adjoint fell from
0.650 to 0.344 s. For a single calibration run on a machine with four
available cores, this favours using the full team for this problem. These
timings do not measure throughput of concurrent independent calibrations.

At one million cells the 2D steady solve was effectively flat. The
0.010 s median difference is well inside the observed variation. The
three-step convertible problem improved by about 6% in elapsed time.
Peak memory in the layered cases is less sensitive to VM timing noise.

## What changed

An instrumented intermediate four-worker build (before the parallel face
operator) spent about 0.85 s in V-cycles, 0.79 s in orthogonalisation and
0.79 s applying the Jacobian or its transpose during a 3.02 s mixed forward
and adjoint run at 262,144 cells. These are diagnostic timings. Both release
binaries used in the tables were built without instrumentation.

* The layered solver writes directly to packed red and black stencils. It
  retains fully saturated conductances across Newton iterations and periods,
  recomputes the diagonal when storage, boundary or stress derivatives change,
  and invalidates the hierarchy after a successful K replacement. Physical
  wet connectivity is checked separately. An ungrounded component still fails.
* Connectivity and face coefficients are stored separately. Workspaces share
  immutable topology. Large K replacements use the model's Rayon team and
  commit only after every face and derivative has passed validation.
* The nonsymmetric operator uses a per-row list for threaded solves with at
  least 65,536 unknowns and face IDs that fit in 32 bits. It costs 24 bytes
  per unknown, allocated on demand and shared by replays. Reading incoming
  then outgoing faces in physical order avoids concurrent writes to adjacent
  cells. The transpose follows the same ordering. Serial and small solves
  keep the scatter loop.
* FGMRES swaps correction buffers and fuses each projection with the next
  dot product. Both modified Gram-Schmidt passes, the fixed reduction blocks
  and the fresh residual at restart remain. PCG can stop scanning a partial
  sum once it exceeds the rejection threshold. A successful solve still
  requires the full independently recomputed linear residual.
* The 2D cycle evaluates the first sweep of a zero correction directly.
  Flexible CG computes the step numerator and curvature in one pass.
  Fixed cells, signed storage, convergence tests and the K-cycle option remain.
* The CPU heat and solute preconditioner packs directly into reusable CSR
  buffers sized to actual links. It recaptures the graph if a larger stencil
  needs new addresses. Sorted columns permit a triangular first sweep
  without reading old scratch. The full residual uses every link.
* The demand routine skips the allocation pass out of season and leaves
  zero requests out of priority groups. The old interface returned infinite
  demand and NaN well allocation for a nonfinite area or an overflowed
  application volume. The revised interface rejects those inputs, including
  overflow while summing a priority group.

For an 8 × 96 × 128 asymmetric nearest-neighbour problem, allocated
transport hierarchy buffers fell from 18.00 to 10.72 MiB
(40.5% less). The measured build time was 22.54 → 20.64 ms and
one warmed application took 3.99 → 3.59 ms. This isolates the
preconditioner, excluding transport assembly and the Krylov solve.
For 250,000 demand cells and four wells, calls through the Python interface
took 9.18 → 6.35 ms out of season and 9.84 → 9.94 ms in season.
These auxiliary checks used two paired processes pinned to one logical CPU
with repeated calls within each process. Output arrays matched exactly.

## Numerical checks

All 81 baseline/candidate pairs agreed on iteration counts and recorded
numerical outputs. All layered step fingerprints matched for heads, face
fluxes and storage. The final log-K gradients matched, including across
worker counts where both were run. The largest layered head-equivalent
RMS was 7.96e-15 m. The 2D final and intermediate head arrays had identical
SHA-256 digests. Across the standalone runs the worst independently rebuilt
water budget discrepancy was 1.45e-07% and the largest equivalent
cell head residual was 7.82e-10 m.

The standalone 2D unconfined test used `rust.bench_cpu.make_case` at odd
and even extents. Across the old single-worker executable and the new one-
and four-worker executables, every head array matched exactly within a
given solver choice. At 127 × 127 and 256 × 256 the cycle counts were
104 and 116 for V-FCG, 164 and 168 for V, 165 and 165 for K-FCG, and 265
and 275 for K.

A separate four-worker test used a 4 × 131 × 133 transient grid with a
convertible top layer, two horizontal barriers, nonuniform cell widths,
anisotropic conductivity and a distributed source. For a seeded random
direction in log K, the reverse derivative was −0.04169781706035. Centred
differences agreed to 2.72 × 10⁻⁷, 8.18 × 10⁻⁹ and 7.33 × 10⁻⁹ relative
error at perturbations of 10⁻³, 10⁻⁴ and 10⁻⁵. Both builds produced the same
head and gradient digest. All forward evaluations passed independent acceptance.

### MF6 6.6.2

The [2D comparisons](mf6-2d.json) use 128 × 128 cells. The [layered
comparisons](mf6-3d.json) use a masked 4 × 48 × 64 grid with 7,688 free
cells. Native means SIMPLE closure with iteration caps extended to 200
outer and 2,000 inner iterations. The mixed layered case uses BiCGSTAB.
Strict runs use outer/inner head closure and STRICT residual thresholds
of 10⁻⁶ / 10⁻⁸ / 10⁻⁷ in 2D and 10⁻¹⁰ / 10⁻¹¹ / 10⁻¹⁰ in 3D. Values are
maxima over the accepted steps. The reference checks run separately from
the timing trials.

| Case | Native max head difference (m) | Strict max head difference (m) | Strict flow relative L2 | Strict storage relative L2 |
| --- | ---: | ---: | ---: | ---: |
| 2D steady confined | 6.46e-5 | 4.62e-10 | 1.77e-10 | — |
| 2D transient confined | 2.31e-4 | 3.95e-10 | 1.92e-10 | 6.56e-10 |
| 2D transient convertible | 4.43e-5 | 1.03e-7 | 7.57e-8 | 6.40e-7 |
| Layered steady confined | 5.51e-4 | 1.01e-10 | 3.84e-10 | — |
| Layered transient confined | 3.18e-3 | 2.13e-10 | 5.27e-10 | 1.07e-8 |
| Layered transient mixed | 2.33e-3 | 2.81e-10 | 3.55e-10 | 5.59e-9 |

MF6 reported convergence on all three layered native cases. None met the
separate independent balance criterion at native closure. All three strict
runs met it. Rust and Warp passed the independent layered checks, with a
maximum head difference of 1.45e-12 m between them.

### Limitations and follow-up

* Raising all elevations and heads by 30 m on the 256-wide steady case
  preserved the physical head differences but exposed a roundoff limit.
  Both builds rejected the solve at physical RMS 1.0309e-12 and relative
  imbalance 1.2816e-10. The defaults are 1e-12 absolute or 1e-10 relative,
  plus the head test. Timings use the lower datum for both builds. Investigate
  storing heads relative to a local reference before considering any tolerance
  change.
* The NumPy adapter takes owned copies before releasing the GIL. The
  standalone paths avoid that cost. The trajectory driver stores all returned
  heads, and checkpointed history gradients still replay every period.
  The public checkpoint and failed-solve rollback contracts remain in place.
* FGMRES still retains two vectors per reached Krylov column. Large restart
  windows and simultaneous calibration workspaces can dominate memory.
  Grounding checks, nonlinear residual assembly, adjoint parameter accumulation,
  routing dependencies and the separate Python reference audit still have
  serial work. The measured native times exclude Python orchestration.
* The packed transport sweep remains serial. Large changes in connectivity
  can require graph recapture. CPU results do not establish GPU performance.
* No GPU was present. The five long regional replay tests were excluded.
  The million-cell checks here are synthetic and do not establish field-scale
  calibration performance.

## Reproduction

Use stable Rust (measured with 1.100.1). Build each revision in a separate
Cargo target directory. Copy the [benchmark example](../../../rust/dw-core/examples/bench_layered.rs)
into the baseline's `rust/dw-core/examples/` as well. From each checkout run

```bash
cd rust
cargo build --release --locked --workspace
cargo build --release --locked -p dw-core --example bench_layered
target/release/examples/bench_layered 256 4 mixed
target/release/examples/bench_layered 500 4 confined
# Expected rejection at the higher datum
target/release/examples/bench_layered 256 4 steady 30
```

The example prints case, side, workers, setup seconds, K update seconds,
forward seconds, adjoint seconds, Krylov and outer counts, loss, gradient
fingerprint, then head, flux and storage fingerprints plus relative balance
and head RMS per step. It requires no Python runtime. On Linux, collect
maximum resident set size per process with `wait4` or GNU time.

For 2D use [bench_storage.py](../../../rust/bench_storage.py) with
`case(n, name)` and `standalone(case, workers)` from the repository root.
Set its `DW` path to the matching release binary when using a separate
target directory. Reconstruct intercell flow and storage with
[check_storage.py](../../../rust/check_storage.py) and run
[check_layered_storage.py](../../../rust/check_layered_storage.py)
with `--output` and MF6 6.6.2 on PATH.

Formatting and Clippy with warnings denied passed. All 41 Cargo tests
passed in debug and release builds. The extension and selected integration
checks passed 177 tests with 3 skips. The Warp CPU suite passed 213 tests.
The Rust backend suite includes three additional Rust-specific modules.
It passed 251 with one worker and again with four. All three backend runs
passed 746 subtests, skipped 29 hardware-dependent checks and deselected
5 regional cases. Counts overlap. Rust type-checked 478 specializations
each in FP32 and FP64. The packed transport suite passed all 14 tests,
including stale scratch, transpose and buffer resizing.
