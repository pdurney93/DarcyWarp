# GTX 1050 execution assessment

All GPU measurements here are from the same 4 GB mobile GTX 1050 and
i7-8750H laptop. They describe the tested programs. They do not establish
a hardware ceiling, an RTX 4070 Ti SUPER result or cross-vendor parity.
The native Rust and ash experiment is isolated on feature/native-vulkan.
Production CUDA and Rust changes are on dev. The shared compiler and
typed Vulkan APIs are on standalone-gpu-platform in GPU Execution.

The [solver guide](README.md) describes the supported input formats,
shader build and validation steps. Run the [shared benchmark](https://github.com/pdurney93/Gpu-execution/blob/standalone-gpu-platform/platform/benchmark_diffusion.py)
with the feature checkout for matched controls. Reuse a static plan only
while its boundary indices, masks, grid, conductances and scale agree.
Changing coefficients requires fresh Galerkin levels. A change to buffer
bindings also requires new recordings.

## What ran

| Static masked case | CUDA graph | Native Vulkan | Shared checked importer | Shared Rust Vulkan |
|---|---:|---:|---:|---:|
| 592,515 cells, 7 Newton / 71 Krylov | 0.679 s | 0.489 s | 1.792 s | 0.499 s |
| 124,131 high contrast, 8 / 145, 6 restarts | 0.337 s | 0.274 s | 0.761 s | 0.289 s |
| 2,955,075 cells, 7 / 79 | 3.788 s | 2.672 s | unmeasured | 2.670 s |

Warm numerical medians. CUDA, native and shared typed measurements
come from sequential trials in the same experiment, three warm
samples on each of the two smaller grids and two on the largest.
The checked importer ran separately. The full sequence is recorded
in [the primary trial](https://github.com/pdurney93/Gpu-execution/blob/standalone-gpu-platform/platform/results/reductions-gtx1050/diffusion-primary.json).
See
[the native controls](results/README.md) and
[the shared controls](https://github.com/pdurney93/Gpu-execution/blob/standalone-gpu-platform/platform/results/reductions-gtx1050/README.md)
for machine records, target scopes, exact revisions and repetitions.
The primary uses seed 561, 590,202 free cells, FP64 V and Z, restart
24, two ordered MGS passes, packed red-black Galerkin multigrid,
1e-11 final relative tolerance and the same initial field. The high
contrast case uses restart 16. All three reach absolute physical RMS
closure. Relative imbalance by itself can exceed 1e-11 under the
established combined acceptance criterion.

All exclude input preparation, compilation, initial restoration and
independent audits. CUDA includes numerical setup and solution retrieval.
The inner CUDA timers were 0.624, 0.319 and 3.440 s respectively. Both
Vulkan timers exclude final head export. Warp builds the model in Python.
Native Vulkan consumes the same static face fields and
assembles multigrid coefficients on device. The typed Rust example
assembles the static hierarchy on the host and then solves on Vulkan.
It transfers reduced scalars to Rust for Hessenberg rotations, back
substitution and stopping decisions. Its static preparation can be
amortized on unchanged models. It cannot yet replace the full importer
for transient, convertible or coupled problems.

Independent checks found no local failures and a maximum discrepancy
of 1.78e-15 m against CUDA. All backends matched iteration counts.
The original six-sample controls on the first two cases were
0.677 / 0.492 s and 0.329 / 0.273 s for CUDA / native. Direct Vulkan
exceeded the 65% throughput target on this hardware. The newest large
shared run reached 94 °C with software slowdown in 20 samples. A 1 ms
difference between the Vulkan implementations is inconclusive.

The shared results are from [0d5e913](https://github.com/pdurney93/Gpu-execution/commit/0d5e913877550a5a4440533db4405082ab680786).
Runtime and shader validation used separate executions. An earlier
typed build had a SPIR-V decoration error even though heads agreed on
this driver. The corrected version derives subgroup ranks using an
integer scan and assigns disjoint slices without permuting FP64 terms.
Single-column replay took 0.499 s versus 0.562 s with ordinary dispatch
on the primary grid. Four-column replay reduced product readbacks but
overshot the stopping point and took 0.551 s. The typed implementation
retains all basis columns needed by the current solve. Its peak logical
storage was 300 MB on primary, 71 MB on high contrast and 1,548 MB
on the large grid. Static setup took 0.582, 0.152 and 4.134 s,
respectively. Repeated solves benefit from retaining this state.

[Sharing the signed topology](https://github.com/pdurney93/Gpu-execution/blob/standalone-gpu-platform/platform/results/reductions-gtx1050/README.md#sharing-topology-and-accumulating-four-corrections)
then saved 28 bytes per free row with identical heads. At f60844c
the shared peak fell to 284, 67 and 1,465 MB. Alternating the two
builds gave 489.5 → 498.2 ms, 288.9 → 283.5 ms and 2,557.6 → 2,534.7 ms.
Timing ranges overlap. The demonstrated benefit is memory capacity.

## Production safeguards and regional coverage

The [CUDA report](../docs/cuda_reference.md) separates initial-state
restoration, construction, numerical work, independent verification and
wall time. First warm runs can still add captures. Packed eligibility
stays conservative. A closed drain can leave a free row without a
positive diagonal at the DEM on 1401 and 1408. The CUDA trial on 1809
that missed the tight head gate by returning 11.495 mm remains rejected.
The earliest visible discrepancy was at Newton step 22, followed by
99 versus 100 columns at step 23. Printed diagnostics cannot isolate
the first rounding difference. Production selection, graph defaults,
recovery and tolerances stay in place. The iterative controls reject
requests for direct recovery. The original production policy can use
cuDSS when eligible and retains the SuperLU fallback. Rust dw-core has
no SuperLU correction.

The independent confined CPU checker now reuses current connectivity
and evaluates the simpler confined faces directly. Three alternating
warm samples dropped from 0.756 to 0.547 s at 592,515 cells with
identical results. This time is outside the numerical results above.

The [Rust receipts](../benchmark_results/rust_cpu/README.md) cover the
six previous failures, including 1809. One-sided inflow at switches,
strict scaled directed Galerkin correction and rechecking exact dry
equations restored difficult solves. The opt-in compensated path retains
the low head term in steady drain planes. It checks perched endpoints
in the line search and preserves open drain switches in the HDS
projection. Keep both terms in the checkpoint for flux assessment.
Ordinary trials that failed remain failures. These controls did not
require SuperLU.

Two further DEM starts passed independent physical acceptance on Rust
and native Vulkan. Both implementations took 52 / 1,966 Newton / Krylov
iterations on 1503 and 54 / 3,676 on 1504. The original 1503 maximum
was 32.874 mm. Both passed all 30 tight gates at 0.003351 mm maximum.
1504 used paired heads and a 2,000-column work limit.
The original MF6 comparison on 1504 passed 29 of 30 gates with 4.182150
mm maximum and 0.202008 mm RMS head difference. The datum-aligned RMS
exceeded 0.1 mm. The same saved solution passed all 30 gates against
the completed MF6 6.6.2 reference at IMS DVCLOSE 1e-6. Maximum aligned
difference was 0.009356 mm and RMS was 0.000360 mm. The independent
Rust result passed the same 30 gates. The reference took 9,732.61 s
for 263 outer and 22,478 inner iterations.

The native implementation independently exercised 1809 in 27.006 s,
32 Newton steps, 1,007 Krylov iterations and 26 restarts. Its tight
maximum head difference was 0.003243 mm. Regional comparisons use
original DEM starts, independent physical checks and the original
5 mm maximum and 0.1 mm RMS head gates. Only head-only misses after
independent acceptance are eligible for the existing tighter MF6
diagnostic. See [regional receipts](results/README.md#regional-drain-planes).
This campaign did not rerun the full 74-model corpus. The fitted
Canterbury model and its calibration environment were unavailable.
Historical RTX results use different workloads or solver revisions.

## Where time and memory went

The [timestamped native run](results/profile.json) attributed 195 ms
of 489 ms to 838 projection updates and 12 ms to 916 final reductions.
Sweeps took 98 ms, Jacobian actions 57 ms, restriction plus its residual
passes 42 ms, initialization 27 ms and physical evaluations 22 ms.
The paired primary native run spent about 3 ms submitting commands.
Large vectors dominate this workload. Small levels and repeated host
decisions matter more on the high-contrast and routed workloads.
Reordering arithmetic just to reduce dispatch count is risky. An
earlier checked compiler trial changed low bits in FloodWarp until
product rounding before addition was restored.

The primary used 474 MB at CUDA pool high water, 348 MB of explicit
native buffers and about 947 MB of checked runtime accounting. These
counters have different scopes. On 2.96 million cells lazy basis growth
cut native allocation from 1,706 to 1,329 MB with bitwise identical
results. Optional FP32 Z storage reduced it further and changes rounding.
Retain FP64 as the reference. The separate [capacity trial](results/README.md#growth-at-arnoldi-batch-boundaries)
reached 8.30 million cells and 3,184 MB with no equivalent CUDA timing.

[Convertible, routed and derivative trials](results/README.md)
extend beyond static diffusion. All 193,928 initially dry free sites
rewetted in the large convertible comparison. Its native solve averaged
about 1.71 s against 2.71 s CUDA. The 25-step Freyberg series including
40 stream reaches took 0.685 s native and 1.024 s CUDA, with separate
solver timing scopes in the receipts. On the large four-step convertible
forward, tangent and adjoint workload vertical lines cut total time
from 18.879 to 6.714 s with relative transpose difference 1.50e-10.
Each variant had one warm run. The point run encountered software
thermal slowdown. Lines cost extra time on the primary steady model. Keep both established
configurations. No general smoother change follows from a single case.

After incorporating dev 6f7afc8 into the experiment, the locked
release build at 0a6d528 passed nine host tests and 19 physical Vulkan
tests under Khronos 1.4.313 synchronization validation. These included
the small frozen FGMRES probe, rewetting, routed flow, paired drain
switches, transient storage, tangent and adjoint checks. No layer
errors were reported. Timing runs had validation disabled.

## Platform recommendation

The checked compiler already reduced one matched independently audited
solve from 20.770 to 2.028 s. Compiled partial tiles, certified scatter
maps and reusable bindings brought projection synchronizations from
10,894 to zero. Later expanded segmented profiles had no interpreted
launches and 8,313 dispatches, 276 downloads and 284 synchronizations.
Preserve bounds, alias, transactional and rollback checks on imported
programs. Independent tiles and grouped scatters have different ordering
and ownership requirements.

Use a shared typed Rust mathematical library as the fast route alongside
the Warp importer. The library already expresses the dominant operations
without matching application names. Keep the direct ash program as a
diagnostic control. The current results support retaining CubeCL for
these typed kernels. They do not justify rewriting the entire runtime. The fastest measured
path is workload dependent. Retain the native shader reference for
controlled measurements of reduction order, graph costs and portability.
Do not select a new default solver from these measurements.

1. Give packed signed stencils and their transpose explicit topology,
   separate mutable coefficients, scaling, true residuals and optional
   fused first products. Require a fresh binding when topology changes.
2. Specify FP64 reduction order and rounding, including tail lanes,
   projection plus next dot, grouped destinations and rollback. Use
   subgroup shuffles only after checking capabilities. Keep the shared
   memory tree and test cancellation on other vendors.
3. Support checked red-black and vertical tridiagonal plans, child
   gathers, prolongation and Galerkin assembly as reusable operations.
   Reuse immutable maps independently of coefficients and right sides.
4. Keep graphs, scratch and basis storage alive together. Rebind on
   growth. Support bounded conditional dispatch with exact stopping,
   true residual verification and an ordinary path for short tails.
5. Next measure dynamic hierarchy updates, device scalar control and
   paired-head boundary operators on the same DEM-start models. Profile
   repeated calibration and check directional derivatives before
   promoting any experimental execution path.
