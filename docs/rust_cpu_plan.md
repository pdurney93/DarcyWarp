# Rust CPU backend for DarcyWarp

**Optimise the time to one validated calibration.** Start with one model
and add threads where they reduce the elapsed time. Use spare cores for
independent fits and recharge scenarios. Keep the Rust backend optional until
it preserves heads, fluxes, water budgets and derivatives and demonstrates a
measurable speedup.

This plan lives in `pdurney93/DarcyWarp` on `plan/rust-cpu`. The base is
[Lincoln-Environmental/DarcyWarp at 4c89380](https://github.com/Lincoln-Environmental/DarcyWarp/tree/4c89380aca3132c50921b1f7670992d6401bfeb6)
from `feature/integrated-hydrology`. This document preserves the original
proposal. See the [implementation and qualification results](rust_cpu.md)
for current coverage, measurements and limitations on `feature/rust-cpu`.

## What would justify the port?

Measure time from a changed parameter vector to a checked objective **and its
gradient**. Then measure elapsed time to the same calibration target. The second
measure captures line searches, rejected trials, checkpoint replay and any
change in optimiser behaviour. For uncertainty work also measure accepted
realisations per hour under a fixed core and memory budget.

The [archived Canterbury comparison](../NPF_PACKED.md) already has a fast
CPU baseline. Its 250 m model has 718,814 free rows. One packed run recorded
the following seconds on an AMD EPYC 9V74.

| Component | Seconds | First question for the fork |
| --- | ---: | --- |
| Public forward solve | 7.60 | How much can the next parameter update reuse? |
| ↳ Numerical setup | 2.86 | Can topology, buffers and observation maps persist? |
| ↳ Numerical work | 3.31 | Where do sparse gathers and reductions saturate memory bandwidth? |
| ↳ Independent acceptance | 1.26 | Can we reduce copies while keeping the independent check? |
| Bind derivatives | 0.52 | Can we reuse storage with explicit invalidation? |
| Objective and reverse | 1.90 | Can the accepted operator and preconditioner serve both solves? |
| **Forward + bind + reverse** | **10.02** | **Measure all three together.** |

Indented entries are parts of the public solve. Its remaining 0.17 s includes
other work. This single-run sum excludes construction and the tangent check.
Eliminating all 3.31 s of forward iterations alone would cap that improvement
at 10.02 / 6.71 ≈ 1.49×. The archive reports about 5.19 s for a reused
forward solve after changing K, plus the K update. A fresh warm gradient
baseline is essential. The existing dense-to-packed gains belong to DarcyWarp.

### Proposed criteria for continuing development

1. Require every numerical check relevant to the stage. Retain a failure case for
   every discrepancy. An invalid result contributes zero accepted work.
2. After the confined prototype, aim to **halve the median elapsed time**
   for a warm objective and gradient on both the public 35% strip
   and a larger regional-scale synthetic grid, against the fastest qualifying
   existing CPU configuration on the same machine. Confirm the gain at a
   fixed calibration target. If it misses, profile the gap before widening scope.
3. Qualify transient calibration separately on Freyberg. Require the same
   scientific results and a measured end-to-end gain before adopting Rust
   for that workload. Keep a confined-only option if that is where it wins.
4. Treat **within 2× of CUDA elapsed time** as a stretch goal for each
   identical workload. Report a GPU comparison only when both implementations
   complete the same work. Keep Warp/CUDA available throughout.

## First implementation sequence

Create `feature/rust-cpu` from `plan/rust-cpu` when implementation begins.
Review each change in the fork. Keep upstream branches and release defaults
untouched. Record the upstream SHA for each qualification run and re-run the
checks when merging upstream changes. All required inputs for the first
decision must be public or generated.

| Stage | Deliverable | Evidence required before moving on |
| --- | --- | --- |
| 0 · Baseline | Pin the reference build, test inputs, optimiser and acceptance controls. Time first use and repeated changes to K. | Reproduce the existing packed, adjoint and coupled checks. Store a machine-readable run record for every attempt. |
| 1 · Serial prototype | FP64 confined layered NPF on a structured grid. Support anisotropic K, holes, prescribed heads, general heads and prescribed volumetric sources. Implement one weighted head objective and its log-K gradient. | A single Python call exercises the entire forward and reverse path. Compare the result with independent assembly, Warp and finite differences. |
| 2 · Optimised confined solver | Reuse memory and multigrid topology, optimise traversal, then add deterministic parallel kernels. Include recharge and pumping gradients. | Run the two public performance cases, a short fixed-target fit, repeated K updates and cold rebuild comparisons. Decide whether to expand. |
| 3 · Transient and nonlinear flow | Add variable steps, storage and checkpoint replay for confined flow. Then add convertible cells, pass-through connections, nonlinear packages, safeguarded Newton and FGMRES. | Pass per-step balance, restart, active-set and complete trajectory derivative checks. Reproduce the 20-step groundwater benchmark. |
| 4 · Calibration and streams | Add reach routing, stream exchange, history and direct flux sensitivities. Connect to the Freyberg inverse workflow. | Match one fixed-start fit and held-out forecasts. Then benchmark 32 paired randomised maximum likelihood (RML) fits. |
| 5 · Integrated hydrology | Plug the verified aquifer into the existing Python session. Profile land and routing before porting them. Qualify land derivatives independently. | Demonstrate identical accepted decisions, ledger entries, restarts and uncertainty samples at a fixed resolution. |

Allow roughly **1–2 weeks** for the first feasibility experiment and **4–8
weeks total** for a qualified confined prototype with one experienced
numerical developer. Re-estimate after profiling. A usable coupled forward
path is a multi-month project. Full CPU feature parity, transport, heat,
unstructured refinements and a standalone Rust application are outside this
proposal.

### First experiment

- [ ] Fix two tiny analytical systems and one heterogeneous masked strip using
  [the current case builder](../working_tests/benchmark_npf_packed.py). Save
  heads, face flows, boundary budgets, objective, gradient and true residual.
- [ ] Assemble an explicit small independent matrix. Implement the free-row
  operator and transpose, then the symmetric V-cycle and preconditioned
  conjugate gradients (PCG). Compare operator actions before timing any solve.
- [ ] Add the Python entry point, a single control vector, repeated head
  observations, a prior term and a directional derivative check. Perturb K,
  restore it, inject a failed trial and compare with a fresh build.
- [ ] Run the same experiment at one thread and across physical core counts.
  Publish time by component, maximum numerical differences, peak memory and
  the decision to continue, narrow the scope or stop.

## How the backend fits into DarcyWarp

Keep Python responsible for input, model construction, observation definitions,
parameter transforms, optimisation and reporting. Keep the current Warp solver
as a selectable reference. Proposed opt-in through
[create_solver](../DARCY_WARP_PACKAGE/factory.py) uses `dim=3`,
`backend="rust"`, `device="cpu"` and `formulation="mf6_6_6_2_npf"`.
Existing calls keep their defaults. Unsupported combinations fail before any
state changes. Return the backend used, convergence reason, true residuals,
iteration counts, budgets and timings.

| Proposed location | Responsibility |
| --- | --- |
| `rust/dw-core` | Rust library with no Python dependency. Own grid, face coefficients, physical residual, PCG, multigrid, derivative actions and reusable workspace. |
| `rust/dw-python` | Optional PyO3 and NumPy extension built with maturin. Validate shapes, strides, masks, units and FP64 inputs. Release the GIL during native work on owned buffers. |
| `DARCY_WARP_PACKAGE/solvers/rust_cpu.py` | Adapter for construction, updates, solve, accepted state, linearisation and close. Keep the normal package install usable without a Rust toolchain. |
| `tests` and `working_tests` | Parameterise existing reference cases, add independent derivative checks, and use one benchmark driver for all backends. |

Keep the public arrays in layer, row, column order. Pack only free rows for
the linear algebra. Maintain the full mapping for inactive cells, fixed-head
exchange, repeated observations and fluxes. Cross the Python boundary once
per evaluation where possible. Never call Python from an inner iteration.

### Lifetime and reuse

- **Grid changes** rebuild the topology, hierarchy, maps and workspace when
  dimensions, connectivity or active and prescribed masks change.
- **Parameter changes** refresh conductances, restraints and all affected
  coarse weights. A changed step length or storage field refreshes storage
  terms. A pure prescribed source update can reuse an unchanged operator.
  Compare each update against a clean rebuild.
- **Trial and accepted states** occupy distinct buffers. Only publish a
  trial after acceptance. A failure leaves the last accepted head, channel
  state, clock, counters and budgets intact. Invalidate stale derivative
  handles using model and state versions.
- **Long histories** start with full storage for small cases. Add bounded
  checkpoints and deterministic forward replay. Verify that restoring
  derivatives leaves live forward state unchanged. Measure peak memory,
  saved steps and recomputed steps alongside speed.

### Numerical contract

Follow [packed NPF](../DARCY_WARP_PACKAGE/solvers/npf662_packed.py).
Eliminate prescribed rows but retain their diagonal restraint and flux.
Build coarse operators from real faces, preserving holes and disconnected
components. Test against `Pᵀ A P`, transpose transfers, symmetric red-black
sweeps and a positive preconditioner. Use PCG only for a grounded, symmetric
positive definite **unscaled** operator with a fixed symmetric positive
preconditioner. Recheck the true row-scaled residual at convergence. Detect
loss of curvature and ungrounded components. Use FGMRES for nonsymmetric
systems once qualified. Record all recovery attempts.

Use [the existing discrete adjoint](../NPF_ADJOINT.md) as the contract.
For accepted physical equations `F(h,m) = 0`, let `m` be model controls,
`Hh` simulated heads at observations, `d` measured heads, `W` inverse error
scales and `R` the prior penalty. Use column gradients.

```text
J        = 0.5 ||W (Hh − d)||² + R(m)
F_hᵀ λ   = ∂J/∂h
∇m J     = ∂J/∂m − F_mᵀ λ
```

Accumulate repeated observations before solving. Differentiate the physical
balance at the converged solution, including direct parameter effects on
fluxes. For log-K apply the K multiplier in the pullback. For areal recharge
include area and time-unit conversions. Validate both the tangent (JVP) and
transpose (VJP) actions. One scalar objective needs one adjoint solve per
accepted implicit step regardless of the number of parameters. A transient
gradient still traverses the history backwards, propagating previous-head and
channel derivatives. A steady reset cuts only the history it actually resets.

### CPU execution

Start with a reproducible single-thread implementation. Measure allocations,
memory traffic and time by phase before introducing SIMD or threading. Use
contiguous per-cell stencils, checked index widths and scratch reuse. Try
fused vector operations and cache-sized row blocks. Partition faces and
repeated observations so accumulation has a fixed order. Use a bounded Rayon
pool, barriers between colours, fixed reduction trees and a serial coarse
solve when parallel overhead dominates. Keep strict FP64 as the reference.
Test each change in isolation with the same stopping rules.

For one maximum a posteriori (MAP) fit, sweep 1, 2, 4 and more physical cores
and use the smallest count within 5% of the best median time. For RML or
recharge scenarios, sweep workers × threads under the same physical-core
and memory limits. On 16 cores try 1×16, 2×8, 4×4, 8×2 and 16×1. Limit BLAS
threads to one per worker. Keep model buffers local to each worker and
measure NUMA placement on multi-socket hosts. Independent fits may benefit
from concurrency even when one solve stops scaling.

## Qualification before timing

The following are proposed additional FP64 targets for benchmark development.
Keep all tighter existing case checks, solver controls, local and component
acceptance rules. Freeze tolerances before comparing implementations. If a
reference misses a target, investigate and document it before counting a run.

| Check | Acceptance evidence |
| --- | --- |
| Analytical controls | Compare one-cell storage, two-cell exchange, rectangular cells, anisotropy and disconnected components. On the small well-conditioned controls require maximum error ≤ 1e−8 m in head and ≤ 1e−8 m³ in integrated boundary volume. Include the six-hour 12.00 → 11.70 m storage example. |
| Independent balance | Recompute each accepted step with the [steady](../DARCY_WARP_PACKAGE/validation/npf662_reference.py) or [transient](../DARCY_WARP_PACKAGE/validation/npf662_transient_reference.py) reference where applicable. Record true residual, worst cell, signed and absolute imbalances, component budgets, storage and face exchanges. Target relative cell imbalance ≤ 1e−10 on the synthetic strip. |
| Regional and MF6 replay | For the confined Canterbury case require independent acceptance, relative imbalance ≤ 1e−8 and RMS head difference from the matched FP64 solver ≤ 1e−6 m. Check maxima and individual fluxes too. Replay supported inputs with MODFLOW 6.6.2 at matching steps and package conventions using existing case-specific limits. A skipped reference remains unqualified. |
| Derivative actions | On smooth controls require relative error ≤ 1e−8 in the dot test between JVP and VJP. Independently compare the full objective derivative with centred differences over relative steps 1e−2 through 1e−6. Require ≤ 1e−5 on two adjacent steps and a decreasing Taylor remainder before roundoff dominates. Include independent field directions, combined directions and several seeds. |
| State and parallelism | Compare clean builds, reused models, retries, uninterrupted runs and checkpoint replay. Require identical acceptance decisions and repeatability at fixed configuration. Compare across thread counts using the same physical and derivative tolerances. Exercise invalid diagonals, stale handles, dry cells, duplicate records and non-finite inputs. |

Scale controls and observations first. For scalar derivative comparisons
use `abs(a − b) / max(abs(a), abs(b))` away from zero. When both magnitudes
are below 1e−8, use a predeclared absolute error limit of 1e−10 in scaled
units. Tighten primal and adjoint solves to establish numerical noise.
Test the transpose and the independent finite difference separately because
an error shared by both derivative actions can pass a dot test.

### Recharge and demand uncertainty

Start with prescribed recharge, including its conversion to a volumetric
source and the reverse mapping to the original grid. Next reproduce
[Freyberg's uncertain recharge experiment](../benchmark_results/freyberg/dw_comparison/robust/README.md)
with a regional multiplier. Compare recovered recharge, K, storage,
held-out heads and streamflow. A good head fit can hide compensating errors.

Then use the [integrated session](integrated_hydrology.md) with paired
weather, irrigation, soil and aquifer draws. Preserve rainfall, ET, run-on,
infiltration, vadose delay, well delivery, conveyance loss, channel exchange
and storage in separate ledgers. Cancel each internal transfer once. Check
local and cumulative closure against gross volumes and separately compare
recharge, pumping, peak flows and timing. Hold grid, time controls and seeds
fixed for backend comparisons. Refine space and time separately afterwards.

The existing groundwater adjoint covers the response to supplied forcing.
A coupled derivative also needs the dependence of that forcing on land
states, routing and management. Compare gradients only on unchanged active
sets. Record wetting, donor limits, irrigation triggers, quotas, adaptive
substeps and well cut-offs. Test each side of a switch and flag discontinuous
directions. Keep those controls in paired ensembles until validated. For
head-dependent allocation, differentiate the converged feedback equations
and check the result against a complete perturbed rerun.

## Benchmark protocol

| Workload | Fixed inputs and comparison |
| --- | --- |
| Public synthetic tests | Reuse the 1 × 160 × 192 strip at 100%, 75%, 50% and 25% occupancy, the 1 × 352 × 512 strip at 35%, and the 3 × 64 × 112 confined and mixed cases. Add a generated 1 × 1,424 × 1,458 strip at 35% for the second speed target. |
| Canterbury | Use the [checksum-verified driver](../working_tests/benchmark_npf_canterbury.py) only when the issued archive is available. Record unavailable inputs explicitly. Keep the archive out of the fork. |
| Transient GPU comparison | Repeat the [5 × 500 × 500, 20-step tests](../source/npf_gpu_native.rst) on one host. The archived RTX 4070 Ti SUPER results of 0.972 s convertible and 1.378 s confined cover forward history only. Report FP64 and mixed preconditioning separately. |
| Calibration | On [Freyberg](../benchmark_results/freyberg/dw_comparison/workflow/README.md) start at 10% sampling with 6,354 latent parameters. Fit heads at months 1, 3 and 6 and validate months 7–24. Compare fitted objective, gradient, parameter errors, forecast RMSE and the 32-draw distribution, including CRPS, coverage and interval width. |

1. Pin input digests, initial states, seeds, precision, observation weights,
   prior, solver tolerances and optimiser settings. Compare like algorithms
   first, then the fastest qualified CPU baseline. Include dense, packed and
   eligible direct paths. For a fixed-start fit use the same L-BFGS-B bounds,
   objective threshold, projected gradient tolerance and evaluation budget.
   Set these from the reference run before Rust timing.
2. Report cold build and first call separately. For repeated evaluations
   alternate backend order, reuse topology, apply identical parameter changes
   and reset initial conditions. Run at least ten paired warm evaluations.
   Include refresh, copies, solve, independent audit, observation loss,
   reverse, replay and parameter pullback. Synchronise device work before
   stopping the clock. Count all failed trials and line searches in fits.
3. Record median, p90, paired speedup with a confidence interval, peak memory,
   iteration and failure counts, hardware, affinity, compiler flags, dependency
   versions and revision. Publish raw results. Re-run noisy or inconclusive
   comparisons. Count ensemble setup and report wall time and CPU time
   separately. Do not extrapolate a GPU gradient from forward-only data.

### Reproduce the starting point

With the repository's test dependencies installed and MODFLOW 6.6.2 on
`PATH`, run from the repository root. The sweep writes to `packed_results`
and also exercises CUDA if Warp detects a GPU.

```bash
export PYTHONPATH=.:tests:working_tests DARCY_FLOAT=float64 OPENBLAS_NUM_THREADS=1
DARCYWARP_TEST_CPU_ONLY=1 python -m pytest -q -ra \
  tests/test_npf_packed.py tests/test_npf662_adjoint.py \
  tests/test_sfr_history.py tests/integrated
python -m working_tests.benchmark_npf_packed
```

At the pinned base, 25 tests and 114 subtests passed with Python 3.12.14
and Warp 1.17.0 on an AMD EPYC 9V74. Three CUDA tests skipped. All seven
dense/packed CPU pairs completed. The maximum absolute difference in heads
was 5.60e−12 m or less and the largest packed relative dot error was
7.27e−11 or less. All seven packed solves reused the hierarchy after the K
update. This checks the existing CPU reference. The sweep times the first
gradient and a changed-K forward solve separately. Stage 0 must add the
changed-K gradient measurement.
