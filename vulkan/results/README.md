# Direct Vulkan on GTX 1050

[Combined assessment](../ASSESSMENT.md) covers the CUDA, Rust, native and shared Vulkan trials.

Revisions and executable fingerprints are embedded in each JSON file.
The measured checkout was [879092b](https://github.com/pdurney93/DarcyWarp/commit/879092b1e8e2392be447d392671858330741722e)
for both the Warp CUDA driver and the independent Rust executable.
The CUDA solver is unchanged from dev 0d0dec2. The numerical timer
includes device assembly, FGMRES and nonlinear acceptance. Run zero,
construction, initial head restoration, output and independent audits
are separate. Compare process times only with care. The native driver
receives precomputed static face conductances, the Python driver builds
the Warp model and checks heads on every run. The Vulkan driver checks
the final heads independently after each process.

| Case | Warm trials per backend | CUDA median s | Vulkan median s | Vulkan linear s | Newton / Krylov | CUDA pool peak MB | Vulkan buffers MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [592,515 cells](primary.json) | 6 | 0.677 | 0.492 | 0.465 | 7 / 71 | 473.88 | 348.22 |
| [124,131 high contrast](restart.json) | 6 | 0.329 | 0.273 | 0.265 | 8 / 145 | 83.30 | 63.60 |
| [2,955,075 thermal run](large-thermal.json) | 2 | 3.820 | 2.689 | 2.559 | 7 / 79 | 2366.12 | 1706.06 |

The 592,515-cell solve used 35 submissions, 5,440 bytes of scalar
readback, 3.08 ms of host submission time and 483 ms of timestamped
device work at the median. Wait time overlaps device work. These
figures support prioritising the actual memory passes over eliminating
the last few host decisions for this workload. The high-contrast solve
included six restarts. Counts matched CUDA. Each independently checked
endpoint passed local balance with a maximum head difference of
1.78e-15 m. All three met absolute physical RMS closure. Relative
imbalance alone exceeded 1e-11, as permitted by the existing combined
criterion. Each linear solve also passed its fresh true residual check.

The first two comparisons used CUDA, native, native, CUDA order with
three warm solves each. The large run used one CUDA then one native
process with two warm solves. The latter two processes both flagged
software thermal slowdown, reaching 93 and 94 °C respectively. CPU
regional tests ran during the restart and large measurements. Treat
those times as observations under laptop load. The memory columns use
different allocator scopes and exclude driver internals. The Vulkan
large-grid allocation was 577 bytes per total cell, 578 per free row.
Each extra FGMRES column adds two FP64 vectors, 16 bytes per free row.

Reproduce using the commands in [the solver guide](../README.md) with
`--repeat 3` for primary and restart, and
`--case large --order cuda auto --repeat 2` for the large run.
The older [ordered comparison](ordered.json) predates the split gather,
shared coarse solve and new buffer reuse.

## Where the time went

[Direct column timestamps](profile.json) at 6fe7f39 with DW_VK_PROFILE=1
and DW_VK_BATCH=1 reproduced the primary heads byte for byte. Of 489 ms
warm numerical time, 838 projections took 195 ms and all 916 final dot
reductions took another 12 ms. The colour sweeps took 98 ms, 71 Jacobians
57 ms, restriction and its residual passes 42 ms, initialisation 27 ms
and physical evaluations 22 ms. Per-dispatch instrumentation adds
overhead. The projection streams about 15.5 GB of logical vector payload.
Processing two or four values per thread left the same FP64 results
but overlapped the one-item timing range (roughly 456–489 ms per solve).
That additional specialization was discarded.

[The four-step schedule](schedule.json) passed each independent check
with a maximum MF6 discrepancy of 3.58e-12 m. Run the scheduled example
with three warm repeats to reproduce its scope. At 24 unknowns this
is a correctness test for history, switching stresses and replay.

## Replay controls and reversed order

[Reversing the large comparison](large-reversed.json) after the CPU
runs, with the same saved CUDA heads and two warm solves per backend,
gave **2.692 s native Vulkan and 3.701 s CUDA**. No sampled slowdown
flag was active. Temperatures reached 85 °C and 89 °C respectively.
This repeat used 863f842 and the default paths after schedule support.
The result agrees with the earlier large run within the observed spread.
It does not establish a hardware ceiling.

[Implementation controls](replay.json) at the same revision used the
592,515-cell input with two warm samples per process. The reference
processes at the two ends of the series each gave 484 ms median.
Re-encoding Arnoldi commands each time cost about 20 ms directly and
the solve took 519 ms. One direct column per decision took 489 ms and
87 submissions. Batching a whole restart needed 23 submissions but
recorded 15,527 dispatches including inactive ones and took 500 ms.
Four-column batches used 35 submissions with 5,175 recorded dispatches.

Direct child stencil gather took 519 ms. Keeping separate coarsest
passes gave 484 ms. Reusing factors across identical solves gave
509 ms, with no demonstrated gain. The shared ordered reduction took
561 ms, subgroup shuffles with in-group combination 524 ms, and the
different binary tree 544 ms. Only the tree changed any head bits.
The small sample sizes preclude ranking close results. The split gather,
pre-recorded commands and ordered subgroup partials remain in use.
Reproduce with `--reference` set to the saved CUDA head file and
`--order auto encode direct persistent restart_block gather separate shared tree shuffle auto`.

## Correction storage experiment

At be069ac only the preconditioned basis and coarse corrections use
32-bit storage in the compact variant. Coefficients, physical rows,
V basis, reductions, scalar decisions and correction accumulation
stay FP64. Each additional restart column costs 12 bytes per free row
in this variant. All comparisons below used the same initial heads
and the same full-precision convergence tests.

| Case | Warm per mode | FP64 s | Compact s | Explicit MB FP64 / compact | Newton / Krylov |
|---|---:|---:|---:|---:|---:|
| [592,515](zprimary.json) | 6 | 0.496 | 0.473 | 348 / 291 | 7 / 71 |
| [124,131 high contrast](zrestart.json) | 6 | 0.287 | 0.279 | 64 / 56 | 8 / 145 |
| [986,499](zmillion.json) | 2 | 0.916 | 0.855 | 575 / 479 | 7 / 77 |
| [2,955,075](zlarge.json) | 2 | 2.685 | 2.606 | 1706 / 1421 | 7 / 79 |

Run the first two with the saved CUDA reference heads and
`--order auto compact compact auto --repeat 3`. The million case used
`--case million --order cuda auto compact --repeat 2` with graph CUDA
at 1.224 s and 789 MB. Large used `--case large --order compact auto
--repeat 2` and saved CUDA heads. The CPU was also compiling the
portable runtime. No sampled thermal slowdown flags were active. These
short runs show consistent memory savings (481 bytes per total cell
on large) and suggest a small time saving. Compact remains opt-in.

All endpoints passed the independent checks within 1.78e-15 m of CUDA.
Both high contrast variants took six restarts. The [small restart
control](pairsmall.json) at a09db97 used restart three, exercised
eleven restarts and matched CUDA heads exactly in 7 / 42 iterations.

## Vertical line experiment

At 09a1912 the [primary comparison](linesprimary.json) gave 539 ms
for the line smoother and 489 ms for the point smoother. Each used
7 Newton steps and 71 Krylov iterations. In the [high contrast
case](linesrestart.json) with restart 16, vertical lines reduced
8 / 145 to 7 / 103 and six restarts to two. The median decreased
from 270 ms to 251 ms. These are different established multigrid
configurations, so this comparison includes changes in convergence.
Both passed the independent residual and local balance tests. Maximum
differences from point CUDA were 2.74e-13 m and 6.70e-13 m respectively.

Reproduce with saved reference heads, three warm solves and
`--order lines auto` for primary or `--case restart --order auto lines
lines auto` for high contrast. The CPU also compiled the shared runtime.
No thermal flag was sampled. Total Vulkan buffers for the line
solver needed 358 and 66 MB respectively for the two grids, compared
with 348 and 64 MB for the point cases.

## Repeated steps and derivatives

[The three-layer sweep](tripletprimary.json) on 0f342c0 gave 497 ms
with register-resident Thomas substitution versus 535 ms with general
segment traversal. All four final head hashes agree. Use saved CUDA
heads with `--order segments lines lines segments --repeat 2`.
Both paths used the same vertical line preconditioner. The CPU was
compiling the general runtime. On f5283e3 the [four-step line
schedule](schedule-lines.json) passed independent MF6 checks within
3.47e-12 m. Re-export the scheduled example and use `DW_VK_LINES=1`
with three warm repeats. A separate seven-layer test exercises multiple
coarse levels and a transient step with zero elastic storage.

The [directional check](dfd.json) compared two pairs of conductivity
and source fields on 1,035 cells using an independent centred perturbation
of 1e-4. Maximum relative head derivative error was 1.58e-8. Maximum
absolute error in the objective derivative was 1.05e-8. The discrete
transpose test differed by at most 5.32e-12.

[On 592,515 cells](dlarge.json), each backend ran two directions twice
after warm-up. Both took 53 forward and 55 or 56 reverse iterations,
with fresh residuals inside the 1e-11 relative targets. Relative field
differences from CUDA were at most 1.85e-14. The largest absolute
transpose error was 2.53e-9 for an objective derivative of -39.23.
Use `sensitivity.py --cuda` with `--fd` for small or `--grid 385 513`
for large. The large comparison used CUDA and the transpose identity.

| Warm directional call | Warp CUDA s | Direct Vulkan s |
|---|---:|---:|
| Combined head tangent | 0.740 | 0.495 |
| Weighted objective and gradient | 0.649 | 0.526 |

Both runs used f5283e3 and FP64. The native process ran first.
These times exclude solving the forward state, setting up the derivative
inputs and bulk result retrieval. Vulkan computes the combined log-K
gradient on device. CUDA returns three directional components before
the host chain rule, which is outside the timer. Native buffers held
428 MB including all inputs and output history. The CUDA pool peaked
at 871 MB across the forward and derivative calls. Telemetry in these
two files covers the native process only.

## Capacity above the largest paired case

[5,883,603 cells](capacity.json) used 5,875,434 free rows and nine levels
on b4f35f8. The two warm solves took 5.666 and 5.680 seconds, including
5.407 and 5.414 seconds of linear solves. Each completed 7 Newton steps
and 85 Krylov iterations with zero restarts and 41 submissions. Explicit
allocations totalled 2,821,564,704 bytes (480 per free row) including
1,128 MB of FP64 V and 569 MB of FP32 Z and coarse vectors. The process
took 20.92 s including topology, pipelines, a cold solve, both warm solves
and output. Peak sampled temperature was 90 °C without a reported
thermal slowdown.

The final independent audit took a separate 9.72 s. It measured physical
RMS 4.78e-15 and net imbalance 6.28e-12 against throughput 20.96. The
absolute acceptance test passed, while the relative imbalance of
8.44e-10 alone would miss the relative target. There is no cross-backend
head comparison at this size. The capacity example in the
[driver guide](../README.md) reproduces the run.

## Convertible top layer and rewetting

The [steady](wetsteady.json) and [four-step](wettransient.json) simulations
on 561 cells started with 90 free cells 0.25 m below the top layer's
bottom. All 90 rewetted through the saturated vertical connections.
Every saved endpoint passed independent local and global checks. Maximum
MF6 differences were 1.18e-11 m and 3.82e-12 m respectively. These runs
used ff5973b, Warp for static input preparation and a separate MF6 6.6.2
run for comparison. No MF6 result was used as a starting head.

At 592,515 cells [three native warm runs](wetprimary.json) gave a median
1.705 s, 447 MB of explicit buffers and independent physical RMS
1.71e-14. A [separate comparison](wetpair.json) used the same binary,
source grid and CUDA solver revision ff5973b with the comparison driver
committed in 8788bf2. The two Vulkan times were 1.761 and 1.668 s and
the two CUDA times were 2.734 and 2.685 s (545 MB peak pool). The
maximum free-head difference was 1.78e-15 m. Both took 11 Newton steps,
191 Krylov iterations and one restart. All 193,928 initially dry free
cells rewetted. No MF6 reference was run at this size.

Run `convertible.py` as shown in the driver guide with `--dry`. For the
large comparison use `--grid 385 513 --cuda --repeat 2`. These cases
use a mixed confined and convertible grid with prescribed heads and a
single well. They do not exercise dry disconnected components.

## Regional drain planes

The six historical Rust failures were rerun on the direct Vulkan
drain-plane solver at 1504c3d. The reference is
[the corrected CPU solver on dev](https://github.com/pdurney93/DarcyWarp/blob/8721f55/benchmark_results/rust_cpu/regional.json).
The initial-head hashes and all six Newton and Krylov counts match.
Tables give the mean of two warm solves in seconds. The linear column
excludes building the changing directed hierarchy. The solve includes
that cost, line searches and device acceptance. Conversion, topology,
restoration and the independent MF6 comparison are separate in each
receipt. The final column uses tight MF6 only after head-only misses.

| Case | Free rows | Newton / Krylov / restarts | Solve s | Linear s | Allocated MB | Original max mm | Tight max mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| [1601](regional/1601.json) | 311353 | 16 / 132 / 0 | 1.093 | 0.653 | 231 | 1.609 | — |
| [1403](regional/1403.json) | 346576 | 18 / 186 / 0 | 1.610 | 1.051 | 256 | 8.373 | 0.000082 |
| [1407](regional/1407.json) | 564209 | 16 / 163 / 0 | 2.283 | 1.470 | 412 | 2.605 | — |
| [1401](regional/1401.json) | 740326 | 15 / 127 / 0 | 2.361 | 1.389 | 538 | 5.580 | 0.000013 |
| [1408](regional/1408.json) | 1033146 | 19 / 201 / 0 | 4.845 | 3.184 | 747 | 25.908 | 0.000154 |
| [1809](regional/1809.json) | 1172067 | 32 / 1007 / 26 | 27.006 | 23.538 | 847 | 27.441 | 0.003243 |

All final references passed 30 gates. Original datum-aligned head
maxima failed on 1401, 1403, 1408 and 1809. The original RMS also
failed on 1408 and 1809. Each receipt retains both comparisons.
Independent physical RMS was at most 1.88e-9, relative cell imbalance
at most 5.93e-12 and absolute signed imbalance at most 1.08e-6.
There were no ungrounded current components. Only 1408 used the
exact dry-datum convention, for one row. Each linear solve met its
fresh true residual target. No sparse solves were used. The CUDA
packed path still excludes 1401 and 1408. These directed solves use
the Rust continuation policy and cannot measure API overhead against
the distinct CUDA regional algorithm.

The [first direct implementation on 1601](regional/1601-original.json)
used 44,937 dispatches, 271 MB and 1.210 s. Shared coarse sweeps and
packed slopes brought that to 33,113, 231 MB and 1.093 s with identical
heads. These were separate runs on a laptop. A CPU MF6 job ran during
the later series. The last two cases overlapped CPU compilation too.
GPU telemetry is ordered by timestamp, temperature, graphics and
memory clocks, memory in MiB, hardware and software thermal flags.
Only 1809 flagged software thermal slowdown, reaching 94 °C.

Use the [regional protocol](../README.md) with `DARCYWARP_PREP=numpy`,
`DW_VK_BATCH=4`, `--repeat 2` and an archive-matched `--setup`.
The preparation selector matters. An installed Rust extension may
change last bits of static conductances in automatic mode. Compare
fixture hashes before interpreting a change in solver behaviour.

A [cold instrumented 1809 run](regional/profile1809.json) using
`DW_VK_PROFILE=1` reproduced the warm heads byte for byte. Of 26.46 s,
10.46 s went to Arnoldi projections, 8.18 s to colour sweeps, 1.97 s to
interpolation, 1.43 s to Jacobian products and 0.65 s to physical rows.
Counts include recorded inactive indirect commands. The alternate
development export for 1809 differed by up to 2.91e-11 in saturated
coefficients and the principal scale changed by one low-order byte.
Its maximum head delta was 6.37e-12 m. The table uses only the audited
NumPy export.

## Freyberg routed steady and transient series

One leading steady solve and 24 monthly solves on 2,118 free rows
used 40 connected reaches, period-specific inflows, general heads,
wells and a convertible upper layer. All runs started from the same
prepared heads. The four-level packed line V-cycle had 2,118, 546,
141 and 45 rows. The restart was eight, with steady and transient
inner forcing of 1e-5 and 1e-8, respectively. Both controls used FP64
and a final relative tolerance of 1e-11, tighter than the historical
CUDA importer run at 1e-7. The published 0.800 s CUDA figure therefore
belongs to a different comparison.

| Executable | Warm repeats | Loop s | Linear s | Recorded dispatches | Submissions |
|---|---:|---:|---:|---:|---:|
| [81135cb initial line solver](routed/first.json) | 2 | 1.133 | 0.784 | 120006 | 1144 |
| [a09a2d5 shared sweeps and parallel tangents](routed/parallel.json) | 3 | 0.761 | 0.620 | 80837 | 1144 |
| [307a19d native complete restart](routed/paired.json) | 3 | 0.685 | 0.542 | 59489 | 597 |
| [307a19d graph CUDA](routed/paired.json) | 3 | 1.024 | — | — | — |

Times are medians of complete 25-step loops after run zero. The last
pair ran sequentially, Vulkan first. CUDA's wider numerical timer was
1.126 s and its importer wall time 1.685 s. Native export took 1.112 s,
solver creation 0.201 s and independent verification 0.882 s for the
last series. The native process took 3.026 s for all four series including
output. These workflow scopes differ. The native allocation was 12.95 MB
including 8 MiB of coherent staging and all period data and history. The
CUDA allocator reported 2.34 MB high water. The last native loop read
91,520 bytes of convergence data and used 572 scalar downloads.

All three Vulkan output files were identical including the saved reach
states. GPU routing matched independent host exchange, upstream and
downstream flow and local derivative on all 1,000 reaches. Maximum depth
error was 2.78e-17 m. Every net stream budget passed the original 0.001
absolute and relative MF6 check. All independent physical and local
checks passed. Maximum relative cell imbalance was 9.63e-12, maximum
head difference from MF6 was 0.05242 mm and the maximum active-head
difference between implementations was 1.41e-11 m. Native used 190
Newton updates, 1,647 Krylov iterations and 167 restarts. Graph CUDA
used 185 updates, 1,596 iterations and no sparse recovery. The native
experiment uses the previous endpoint, two complete MGS passes and
unshifted corrections. CUDA retains its predictor, steady continuation
and selective reorthogonalisation.

Separate instrumented screens showed line sweeps dropping from about
550 to 297 ms, then routing from 288 to 83 ms including local derivatives.
A 256-thread fused Arnoldi column reduced dispatches but gave 0.767 s,
close to the separate dispatches. With 1,024 threads, retaining an entire
short column in one group and replaying the whole restart paid off.
These measurements include device timestamp overhead and are separate
from the table. For the paired trial the matching Ubuntu 580.196.07 user
libraries were supplied process-locally after a system package update.
The paired run used the same kernel driver and GPU, with no thermal slowdown flags
and a maximum sampled GPU temperature of 84 °C. A separate CPU MF6
reference was running. Reproduce with `routed.py` as described in the
[solver guide](../README.md), adding `--repeat 3 --cuda`.

## Additional regional drain planes

One warm replay after one cold run from the archived DEM in each case,
full FP64 V and Z, restart 24. The last row requires
`DW_VK_HEAD_PAIR=1` to retain the low part in the numerical solution.
The maximum differences are against MF6 with its original settings and
with the existing tight IMS control. They use the ordinary leading
FP64 output. Follow the [regional commands](../README.md#steady-drain-planes)
and set `--repeat 1`. Each receipt includes the input and binary hashes.

| Model | Free / CHD | Newton / Krylov / restarts | Warm s | Linear s | MB | Original max mm | Tight max mm | Tight gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [1606](regional/1606.json) | 1,977,683 / 0 | 33 / 860 / 22 | 38.339 | 32.053 | 1,423 | 10.044 | 0.005053 | 30/30 |
| [1805](regional/1805.json) | 642,712 / 3,562 | 30 / 502 / 0 | 8.066 | 6.097 | 468 | 22.442 | 0.0000156 | 31/31 |
| [1807](regional/1807.json) | 1,119,702 / 1,308 | 26 / 513 / 7 | 12.978 | 10.449 | 809 | 12.162 | 0.006786 | 31/31 |

All three missed the original maximum and RMS head gates only. The
independent tight comparison passed every gate. The 1606 process was
interrupted during its second audit. The saved solver output and heads
were retained, and the tight comparison completed separately. Its
verification timer includes only that comparison. Software thermal
slowdown was active in 118 of 309 samples, reaching 94 °C. No thermal
slowdown appeared for 1805 or 1807 (92 and 86 °C peaks). All three
used the process-local 580.196.07 libraries. Each solve count matched
the corresponding Rust control. These are qualification runs under load.

On 1805 the earlier global stopping test left one free cell at
(0, 1428, 545) with absolute residual 8.2140e-10 against a local
allowance of 8.1393e-10. The prescribed-head component check required
one more unshifted correction. The strict independent audit passed.

Ordinary 1807 stalled during line search. At an independently checked
iterate 163 free cells missed local closure. With adjacent heads frozen,
the signed residuals for the immediately lower, current and immediately
higher FP64 heads at (0, 604, 1368) were +2.0462e-9, −1.5593e-9 and
−5.1648e-9 against an allowance of 2.7571e-10. Saturated depth was
6.3467e-5 m at 743.863 m elevation. This diagnoses local sensitivity
to rounding. It does not rule out all possible neighbouring states.

The paired endpoint passed the strict independent local checks at
1.116e-13 physical RMS. Its maximum head remainder was 2.274e-13 m.
Discarding that remainder failed strict local acceptance at 1.820e-10
physical RMS, despite passing the separate tight MF6 comparison.
Keep both planes for flow and budget work. Two exact dry rows were
retained. This is an opt-in result, with no wider qualification claim.

## Confined time-series derivatives

The [four-step fixture](sensitivity/fixture.json) and its
[static log-K run](sensitivity/static-fixture.json) passed all
independent local and physical gates at each accepted step. Maximum
head difference from MF6 was 3.58e-12 m. The worst relative tangent
error from centred independent CPU perturbations of size 1e-4 was
5.74e-9. Absolute transpose discrepancies were 2.22e-16 and 4.44e-16
and the loss derivative differed from finite differences by 8.82e-10.
The analytic test also covers a return to steady flow and verifies
that the gradient is reset between replays.

The masked 3 × 385 × 513 case below has a steady start and three
transient steps with changes in source strength, prescribed heads and
elastic rate. Run `transient_sensitivity.py` as in the [guide](../README.md#confined-transient-derivatives),
adding `--grid 385 513` and optionally `--shared-k` for the last row.
Each column covers the complete four-step sweep, median of two warm
trials after one cold run. The forward timer excludes the separately
reported history copies, initial restore and bulk download. Derivative
timers include endpoint restoration, assembly and device output stores.
Archive export, pipeline creation and independent checks are separate.

| Implementation | Forward s | JVP s | VJP s | Allocated MB | Host topology and load s |
|---|---:|---:|---:|---:|---:|
| [Separate fields](sensitivity/primary.json) | 2.046 | 2.510 | 2.512 | 641.04 | 0.520 |
| [Share identical inputs](sensitivity/fields.json) | 2.085 | 2.529 | 2.567 | 584.36 | 0.911 |
| [Also sum static log-K on device](sensitivity/static.json) | 2.049 | 2.518 | 2.543 | 556.03 | 0.766 |

All runs used 272, 259 and 264 Krylov iterations respectively. Every
fresh true residual and physical endpoint passed. Input sharing gave
byte-identical output. Static accumulation changed the output layout.
The loss remained 17753.96524172 and the directional derivative was
6.72265981389 with absolute transpose discrepancy 9.09e-9 or less.
Only the small cases were checked with finite differences.

Together the changes saved 85 MB (13.3%). No solve speedup was clear.
On this workload the device spent about seven seconds in the three
sweeps. Host load includes checking immutable fields. Direct reads
avoid an extra full derivative input copy. CPU regional jobs were
running with varying load, so setup differences are illustrative.
The final run reached 94 °C with three software thermal slowdown
samples, the earlier two reached 92 °C without flags. These are
Vulkan-only comparisons. Process-local 580.196.07 libraries matched
the running driver throughout.

## Drain switches and two-part heads

These additional DEM tests used `DW_VK_HEAD_PAIR=1` and the bounded
dry trial rule. Only unforced trials qualify for the bound. Incoming
faces are evaluated again. Both strict physical checks used the full
head and an independent extended-precision audit. Each row is one warm
sample under CPU load, with no thermal slowdown flags.

| Model | Free rows | Newton / Krylov / restarts | Warm s | Linear s | MB | Strict RMS | Original max mm | Tight max mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [1801](regional/1801.json) | 2,373,994 | 25 / 295 / 0 | 15.957 | 10.468 | 1,705 | 7.86e-13 | 7.146 | 0.001418 |
| [1807](regional/1807-bounded.json) | 1,119,702 | 30 / 556 / 8 | 14.000 | 11.101 | 809 | 2.14e-13 | 12.162 | 0.006786 |

Both match the revised Rust iteration counts and pass 31/31 tight
MF6 gates. Original 1801 missed the maximum head gate and original
1807 missed both head gates. The bound increased work on 1807 from
26 to 30 Newton steps. On 1801 an earlier unbounded Rust trial ended
25.42 m below the tight reference at a dry cell. See the
[Rust controls](../../benchmark_results/rust_cpu/regional_paired.json).

The nearest FP64 heads failed strict acceptance on both models (RMS
1.46e-9 and 1.82e-10). On 1801 the nearest HDS also lost the open
drain state at 92 ties. The HDS export now takes one representable
step upward only at an exact threshold with positive remainder. It
passes the independent tight MF6 comparison but still fails the
strict physical test on its own (1.47e-9). Retain both head planes.
The 1801 run used local 5429721 and published ca32cb4 has the same
tree, `03149ea9a39d0b11c746d40565485a6c73061172`.

## Convertible transient calibration

Run `transient_sensitivity.py` with `--convertible --shared-k` and
`--grid 161 257 --repeat 2` or `--grid 385 513 --repeat 1`. Switch
to the experimental vertical line preconditioner with `DW_VK_LINES=1`.
This changes both the relaxation and the aggregation. Each column
times a complete four-step sweep as above. The two grids have 123,162
and 590,202 free rows. Results use f69b5b0 on the same GTX 1050.

| Grid and smoother | Forward s | Tangent s | Adjoint s | Iterations in order | Allocated MB | Absolute transpose error |
|---|---:|---:|---:|---:|---:|---:|
| [124,131 point](sensitivity/wetadj124.json) | 1.459 | 1.121 | 1.270 | 591 / 461 / 502 | 136.6 | 6.14e-9 |
| [124,131 line](sensitivity/wetadj124lines.json) | 0.502 | 0.450 | 0.510 | 237 / 181 / 197 | 142.5 | 4.65e-8 |
| [592,515 point](sensitivity/wetadj592.json) | 6.622 | 5.814 | 6.443 | 705 / 560 / 629 | 622.2 | 9.24e-8 |
| [592,515 line](sensitivity/wetadj592lines.json) | 2.184 | 2.121 | 2.409 | 253 / 213 / 242 | 650.5 | 5.37e-7 |

All independent physical and local checks passed. The large-grid
directional derivative was −3582.78082945 with lines. The relative
transpose difference was 1.50e-10. The two preconditioners agreed
on that derivative within 1.6e-8 absolute. Lines removed all seven
and sixteen forward restarts, respectively. The medium grid took
3.85 versus 1.46 s combined without thermal flags. The large point
run reached 94 °C with software slowdown in 51 of 159 samples. Lines
reached 92 °C with no flag. The large timing ratio includes this
thermal difference and has only one warm observation per variant.
These are same-device Vulkan comparisons only.

Independent CPU finite differences (`--fd`, step 1e-4) covered
[1,035 cells with shared log-K](sensitivity/wetadj.json) and
[561 with per-step log-K and lines](sensitivity/wetlineadj.json).
The largest relative tangent discrepancy was 4.00e-10 and the
largest absolute loss derivative discrepancy was 9.29e-10. Neither
test establishes differentiability exactly at a wet/dry switch.

## Static log-K gradient with a rolling adjoint

[86328a2, 592,515 convertible cells](sensitivity/gonlylarge.json) used
the same four-step, 590,202-row line hierarchy as above with
`--shared-k --compare-gradient-only`. The two processes each restored
one cold and one warm series from identical input. All forward heads
and every entry of the static gradient agreed bit for bit. The eight
losses also matched across the two processes.

| Requested output | Forward s | JVP s | VJP s | Total s | Allocated MB |
|---|---:|---:|---:|---:|---:|
| All derivatives | 2.190 | 2.093 | 2.434 | 6.717 | 650.53 |
| Static log-K gradient | 2.132 | — | 2.478 | 4.610 | 593.87 |

The smaller request avoids a tangent solve and 56,659,392 bytes of
resident storage. It saves 37,772,928 bytes in the output. The two
reverse timings are close. The compact run reached 94 °C with software
thermal slowdown in 18 of 46 samples. The full run reached 93 °C with
no slowdown flag. Do not infer a change in per-iteration speed.

Both the [confined MF6 fixture](sensitivity/gonlyconf.json) and
[convertible 1,035-cell case](sensitivity/gonlywet.json) matched the
complete outputs for the same requested fields. Full-sweep independent
finite differences, transpose and physical checks passed. GPU tests
also cover a steady reset and multiple replays under synchronization
validation. The optional mode still needs the chronological heads.

### Two larger regional comparisons

Both schedules use DEM starts and the same ca39766 release binary
(SHA-256 prefix `98e92d8b6d2a`). The 1803 receipt also lists concurrent
source edits for the workgroup experiment below. Its process used a saved
copy of the original binary. Each row is one restored warm solve, followed
by separate independent verification. Both reproduced the corresponding
one-thread Rust Newton and Krylov counts.

| Model | Free rows | Newton / Krylov / restarts | Solve s | Linear s | Device MB | Max aligned head error mm | Accepted gates |
|---|---:|---:|---:|---:|---:|---:|---|
| [1604](regional/1604.json) | 1712335 | 25 / 288 / 0 | 11.131 | 7.567 | 1233 | 4.316 | 30/30 original |
| [1803](regional/1803.json) | 1335945 | 36 / 767 / 13 | 23.398 | 18.897 | 963 | 0.000308 | 30/30 tight |

1604 kept one exact dry zero row and had no ungrounded components.
1803 missed the original maximum and RMS (33.273 and 0.112 mm).
Its 1e-6 MF6 comparison passed after independent physical acceptance.
Relative cell imbalances were 1.38e-11 and 3.80e-13. Only 1803 flagged
software thermal slowdown, reaching 94 °C.

A [discarded workgroup experiment](regional/wide-trial.json) held up
to 512 or 1024 rows of each colour in shared memory during relaxation
and interpolation. On 1604, recorded dispatches fell from 92258 to
68628 while the cold solve took 11.133 to 11.236 s. The heads were
identical. On 1809 the instrumented 256 and 1024 runs took 26.926 and
28.118 s. Newton, Krylov and restart counts matched and 1984 heads
changed by at most 2.28e-13 m. This diagnostic did not repeat the MF6
audit. There was no evidence of a solve speedup. The implementation
still uses the original 256 pairs per workgroup.

### Growth at Arnoldi batch boundaries

At `5454d14` the sparse allocation experiment retained restart 24
(16 on the high-contrast case) and the original four-column recording.
All solves passed separate physical and local-balance audits. Trials
sharing the same Z width and fixture produced byte-identical heads with
either allocation policy. The largest difference from saved CUDA heads
on all three compared grids was 1.78e-15 m.

| Cells | Full FP64 s / MB | Growing FP64 s / MB | Growing compact Z s / MB | Warm runs per variant |
|---|---:|---:|---:|---:|
| [592,515](residency/main.json) | 0.482 / 348 | 0.487 / 235 | 0.478 / 206 | 3 |
| [124,131 high contrast](residency/hard.json) | 0.267 / 63.60 | 0.283 / 63.66 | — | 2 |
| [2,955,075](residency/large.json) | 2.660 / 1706 | 2.654 / 1329 | 2.593 / 1138 | 2 |
| [8,304,387](residency/ext.json) | — | — | 8.242 / 3184 | 1 |

The table reports median warm numerical time and maximum committed
allocation, including staging and page alignment. The primary grid used
12 columns and the larger grids used 16, saving the unused tail throughout
replay. Compact Z with full allocation used 291 MB and 0.478 s on the
primary grid. The high-contrast case reached all 16 columns during its
six restarts and paid a slight page-padding cost. Full allocation remains
the default. The measured benefit is capacity. Temperatures reached
92 °C with no sampled thermal flags in this series.

The extended run had 8,294,778 free rows, seven Newton corrections,
87 Krylov steps and zero restarts. Its linear solves took 7.870 s.
Initial allocation was 1,989 MB. Four cumulative bind operations took
51.6 ms including setup. Peak committed memory was 383.4 bytes per
total cell and 383.8 per free row. The six logical buffer lengths
alone totalled 3,971 MB against a 3,790 MB initial local budget.
No full allocation or CUDA solve was attempted on this grid. Independent
physical RMS was 4.74e-15, relative cell imbalance 1.21e-9 and signed
imbalance 2.70e-12. It is a single capacity observation on a display GPU.

Use the [benchmark](../README.md#growing-a-restart-workspace) with
`--case primary --order auto lazy lazycompact compact --repeat 3`,
`--case restart --order auto lazy --repeat 2` or
`--case large --order auto lazy lazycompact --repeat 2` and the
corresponding `--reference` file. For the extended case use
`--case extended --order lazycompact --independent-only --repeat 1`.
The separate synchronization-validation run passed all 18 device
tests with `DW_VK_BASIS=lazy`, including the restart-one backup.

### Regional 1602 and 1404

The same `5454d14` release used full FP64 allocation on both directed
planes. The table reports one restored warm solve. Both matched the
[CPU iteration counts](../../benchmark_results/rust_cpu/README.md#larger-regional-comparisons)
and passed independent physical and local conservation checks.

| Model | Free rows | Newton / Krylov / restarts | Numerical s | Linear s | Device MB | Max aligned head error mm | Gates |
|---|---:|---:|---:|---:|---:|---:|---|
| [1602](regional/1602.json) | 1871472 | 40 / 972 / 23 | 39.764 | 32.817 | 1344 | 1.271 | 30/30 original |
| [1404](regional/1404.json) | 2012852 | 26 / 559 / 10 | 25.560 | 20.491 | 1448 | 0.001035 | 30/30 tight |

1404 missed both original head gates with 21.175 mm maximum and
0.667 mm RMS. The tight comparison used the same computed heads.
Relative cell imbalance was 1.13e-11 for 1602 and 1.33e-12 for 1404.
Both runs reached 94 °C and reported software thermal slowdown.

### Streaming the input fields

The [cold process comparison](../README.md#measuring-cold-process-setup)
ran the original 5454d14 binary, then e2e92fe twice and then the
original again on each verified fixture. Each invocation read the
same file and did one complete numerical solve. All runs reproduced
the original free-head bytes, iteration counts and true-residual
acceptance. Times are means of the two process observations, in seconds.
RSS is the larger process peak in decimal MB.

| Cells | Topology | Setup including topology | Numerical | Process | RSS |
|---|---:|---:|---:|---:|---:|
| [592,515](residency/load-main.json) | 0.708 → 0.337 | 1.061 → 0.582 | 0.482 → 0.495 | 1.651 → 1.170 | 236 → 232 |
| [2,955,075](residency/load-large.json) | 2.965 → 2.255 | 3.384 → 2.625 | 2.669 → 2.721 | 6.376 → 5.717 | 591 → 535 |

The new loader reads one plane at a time, computes the six boundary
bits once and reuses the fine index map when writing the result.
The GPU commands and allocation are unchanged. Regional CPU work was
active and temperatures reached 93 °C. The improvement is in setup,
with substantial variation between individual process launches.

### Regional 1503 and 1504

Both single-step archived DEM starts used the direct executable at
`09d6bbf` and independent checkpoint checks. Warm times are single
observations on the loaded laptop. Both processes reached 94 °C and
flagged software thermal slowdown. Neither establishes a backend speed
ratio. The machine records include the cold run, timing scopes, input
hashes, thermal samples, all linear residual histories and audit results.

| Model | Active | Newton / Krylov / restarts | Solve s | Linear s | MB | Independent relative cell imbalance |
|---|---:|---:|---:|---:|---:|---:|
| [1503](regional/1503.json) | 1,337,370 | 52 / 1,966 / 54 | 59.946 | 52.620 | 965 | 3.45e-12 |
| [1504](regional/1504.json) | 1,536,322 | 54 / 3,676 / 121 | 127.592 | 117.491 | 1,107 | 1.26e-14 |

Use the regional driver with restart 24, one warm replay and a checkpoint.
For 1503 set `DW_VK_HEAD_PAIR=0`. The supplied reference missed only
the head gates at 32.874289 mm maximum and 1.497546 mm RMS. The same
checkpoint passed 30/30 gates against IMS DVCLOSE 1e-6 at 0.003351 mm
maximum and 0.000284 mm RMS.

For 1504 use `DW_VK_HEAD_PAIR=1 DW_VK_PLANE_MAX_LINEAR=2000`. Both
the compensated checkpoint and single-field HDS passed independent
balance. There were no drain switch adjustments.

The original MF6 comparison on 1504 passed 29 of 30 gates with 4.182150
mm maximum and 0.202008 mm RMS head difference. The datum-aligned RMS
exceeded 0.1 mm. The same saved solution passed all 30 gates against
the completed MF6 6.6.2 reference at IMS DVCLOSE 1e-6. Maximum aligned
difference was 0.009356 mm and RMS was 0.000360 mm. The independent
Rust result passed the same 30 gates. The reference took 9,732.61 s
for 263 outer and 22,478 inner iterations.
The tight audit verified the original checkpoint, prepared input and DEM
hashes before comparing the rounded HDS with the completed heads and
budget. CPU translation and operator construction overlapped MF6. The
top-level verification time describes the earlier original comparison.
The tight audit records its own translation and operator timings.

Leading heads matched the [Rust HDS](../../benchmark_results/rust_cpu/regional_recovery.json)
to within 4.55e-10 and 2.44e-8 mm respectively. Both comparisons use
the original active rows in linear order. Agreement across implementations
is a separate check from MF6 acceptance.
