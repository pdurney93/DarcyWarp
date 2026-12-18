# CPU fixes and verification

The [original audit](README.md) describes revision `7f11e9d`. The current
standalone command uses flexible conjugate gradients (FCG) with a V-cycle
preconditioner by default. Plain V, plain K, K with FCG and an input-controlled
V profile remain selectable. The choice applies to the native CPU command.
The GPU comparison is still pending.

## Six audit findings

| Check | Result on the revised CPU implementation |
| --- | --- |
| Narrow high-transmissivity strip | 2.997 m³/day in and 2.996999997 m³/day out. Discrepancy 1.11e-7% and maximum head error 1.85e-13 m under the default profile. The previous default passed the reference check with 66.16% discrepancy. |
| General-head aliases | Both `gh_mask` and `ghb_mask` produce the 7.17216 m centre head within 7.53e-8 m of strict MF6. Net inflow from the boundary is 39.32863 m³/day. Partial, conflicting or unsupported inputs fail. |
| Coupled cell accounting | The Rust ledger reconstructs signed divergence at both face endpoints, including pass-through links. Gross rates include recharge, wells, streams, CHD, absolute divergence and storage. Reflecting the two-cell test preserves the tolerance even with simultaneous recharge and pumping. |
| Head markers | An active 1e30 m input fails before solving. The same magnitude is allowed in inactive cells. The threshold is 1e20 m in absolute value. |
| Storage contacts | A one-day Sy-only withdrawal from the top reaches 9.5 m. Recharge from the bottom reaches 0.5 m. Unanchored flat or outward steps still fail. |
| Recharge schedules | Batched and independent paths agree for constant and varying integer, FP32 and FP64 schedules, including strided views. Complex-valued schedules fail before conversion. |

The water audit is mandatory with and without reference heads. It evaluates
the physical rates at the updated heads and checks every free cell, each
connected set of free cells and the entire model. Separate cancellation tests
cover equal and opposite errors. See the [acceptance rules](../../../docs/rust_cpu.md#solver-profiles)
for the units and scale of both tolerances.

## Million-cell timings

The 1,000 × 1,000 `ugly_t` model used seed 42, 100 m square cells, no GHB,
FP64 and `hclose=1e-4` m. The shared Linux x86-64 host exposed an AMD EPYC
9V74 and a four-CPU quota. Rust was 1.100.1. Each count used three fresh
processes per executable in paired order (old/new, new/old, old/new).
Each process wrote the full head field. Times below are medians of the
CLI's `solve_s`, excluding file input and output.

| CPU workers | Original V at `7f11e9d` | V-FCG at `39e3078` | Solve time reduction |
| ---: | ---: | ---: | ---: |
| 1 | 10.882 s | 6.744 s | 38.0% |
| 4 | 4.416 s | 2.934 s | 33.6% |

The [individual measurements](timing.json) include total times, measured
CPU utilisation and the digest of the FP64 head arrays. Median total
times including I/O were 11.069 and 6.909 s on one worker, and 4.579 and
3.106 s on four workers, for the original and revised binaries respectively.

All six new head arrays had identical SHA-256 digests across worker counts.
Both implementations needed eight Picard steps. The old one ran 166 V-cycles,
the new one 112. The maximum difference from the saved strict MF6 heads
was 1.632e-6 m before and 1.636e-6 m after. The new profile uses additional
fine-grid vectors for FCG. Its advantage depends on geometry, conditioning
and memory bandwidth.

For context, saved MF6 6.6.2 SIMPLE engine times on this same case were
99.475 s at native closure and 301.315 s at strict closure. The original
runs used 200 outer and 2,000 inner iteration caps. Native used 1e-3 m for
both head changes and 0.1 for the residual. Strict used 1e-6 m outer,
1e-8 m inner and 1e-7 STRICT residual closure. MF6 engine times include
its own I/O. They were recorded separately from these paired Rust runs.

## Conductivity contrast and flow validation

The higher-contrast tests multiply conductivity inside the seed 42 diagonal
channel, using the same grids and fixed heads as the archived strict MF6
runs. For normalised mesh coordinates x and y, the channel mask is
`abs(y - (0.3 + 0.2*x)) < 0.02`. The unmodified benchmark already contains
conductivity structure. Each test compares the signed free-cell face flows
to MF6 FLOW-JA-FACE, checks prescribed heads exactly and recomputes the
balance from the output heads.

| Grid | Channel | Profile | hclose (m) | Max head error (m) | Relative L2 face error | Absolute budget discrepancy (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1,000² | Original | V-FCG | 1e-4 | 1.64e-6 | 1.98e-8 | 6.92e-10 |
| 1,000² | Original | V-FCG | 1e-6 | 3.40e-8 | 6.68e-10 | 2.12e-8 |
| 500² | 10× | V-FCG | 1e-4 | 1.37e-5 | 1.20e-7 | 6.16e-8 |
| 500² | 10× | K-FCG | 1e-4 | 6.74e-6 | 3.33e-8 | 3.19e-9 |
| 250² | 100× | V-FCG | 1e-4 | 7.72e-6 | 5.70e-9 | 1.90e-8 |
| 250² | 100× | K-FCG | 1e-4 | 1.25e-5 | 1.09e-8 | 9.00e-7 |
| 250² | 100× | V-FCG | 1e-6 | 4.13e-7 | 3.71e-10 | 5.84e-10 |

Both plain profiles had failed the 100× case. The FCG variants converged.
The relative L2 errors refer to the full face vector. They do not bound
the relative error of each individual low-flow face.

## Warp CPU cross-check

The Warp backport uses Picard with the fast K-cycle on the same million-cell
`ugly_t` case (seed 42, 100 m square cells, no GHB and `hclose=1e-4` m).
The NumPy host setup on the development branch and the [Rust host setup](../../../docs/rust_cpu.md#optional-rust-preparation-for-warp)
on the port produced identical FP64 heads after nine outer iterations. The
solver checked the water balance on the returned heads. A separate sum of
recharge and fixed-head flux gave a signed discrepancy of −4.8401e-6%.

| Saved MF6 6.6.2 SIMPLE reference | Maximum head difference (m) | Head RMSE (m) | Relative L2 face flow error | Maximum face difference (m³/day) |
| --- | ---: | ---: | ---: | ---: |
| Native closure | 7.4107e-4 | 2.8601e-4 | 7.7267e-6 | 0.35354 |
| Strict closure | 1.0520e-5 | 5.1455e-6 | 1.5491e-7 | 0.00647 |

The reference settings and iteration caps are given under [million-cell timings](#million-cell-timings).
Head statistics include all active cells. The flow check used the MF6 grid
connectivity to select each of 1,995,003 faces touching a free cell once.
It compared the harmonic transmissivity times the head difference with
the corresponding signed `FLOW-JA-FACE` entry. The relative error divides
the norm of the differences by the norm of the MF6 face vector.

The [narrow-strip regression](../../../docs/picard_acceptance.md) previously
accepted 0.167203 m³/day out for 2.997 m³/day in on the Warp CPU path.
With the banded correction it yielded 2.997000022 m³/day out. The ten-week
250 × 250 transient replay passed each period's balance check and differed
from the saved MF6 heads by at most 4.961e-7 m.

## Independent checks

- Across the saved 500 × 500, 52-week replay, the largest head difference
  was 8.41e-6 m. Worst relative L2 flow error across 497,503 faces per
  period was 9.40e-8. The largest absolute period discrepancy was
  4.09e-5%. Relative L2 errors for the specific-yield and elastic-storage
  totals were 3.44e-6 and 3.62e-6.
- New 50 × 50 general-head comparisons used strict MF6 fixed-point solves
  with uniform and heterogeneous conductivity, plus a six-week MF6
  fixed-point transient simulation. At `hclose=1e-6` m, V-FCG matched
  their heads within 4.81e-7 m and their net GHB budget rates within
  3.87e-10 in relative L2. The steady package applied to 49 free cells.
  The steady builder's mask extended onto one fixed cell where CHD took
  precedence. The transient package applied to 48 free cells.
- Rechecked six log-conductivity directional derivatives and five recharge
  delay gradients against central differences. Maximum relative errors
  were 1.57e-8 and 3.81e-9 or less. Twelve tangent/transpose products had
  a maximum normalised gap below 2.76e-10.

## Test coverage

The debug and release suites each passed the same 32 Rust tests. Formatting
and Clippy with warnings denied passed. The extension suite passed 125
tests and 116 subtests, with three CUDA skips. Each of the one-worker and
four-worker development runs passed 221 tests and 745 subtests, with 29
CUDA skips and five regional tests deselected. A separate FP32 threaded
run passed 17 tests. Counts overlap between configurations and suites.

## Regression commands

Run from the repository root. The direct native tests use the six local
archives and require no interpreter. The extension tests require Python,
the project's test dependencies, MF6 and a Rust toolchain.

~~~bash
cargo test --manifest-path rust/Cargo.toml --locked --release
cargo build --manifest-path rust/Cargo.toml --locked --release
rust/target/release/dw benchmark_results/rust_cpu/review/strip.npz --check
rust/target/release/dw benchmark_results/rust_cpu/review/gh_mask.npz --check
bash rust/check.sh
DARCYWARP_CPU_THREADS=1 bash rust/check-dev.sh -m 'not regional_parity'
DARCYWARP_CPU_THREADS=4 bash rust/check-dev.sh -m 'not regional_parity'
~~~

The [CPU workflow](../../../.github/workflows/rust-cpu.yml) exercises
the release CLI, core, rebuilt extension and both development worker
counts. The long alternate development solver replays and GPU tests
remain separate from this CPU suite.
