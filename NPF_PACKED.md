# Packed NPF solves

The native 3D NPF solver can store Newton corrections, the Krylov basis
and multigrid levels on free cells. The physical model, accepted heads,
fluxes, stresses and parameters still use the original DIS indices.
The Python factory and compatible MF6 runs use the [native Rust engine](docs/rust_cpu.md#layered-solver-defaults)
on CPU. It always uses packed multigrid. A V-cycle smooths along vertical
lines for multiple layers and uses point smoothing for a single layer.
Confined symmetric systems use PCG. Convertible and other nonsymmetric
systems use FGMRES. Both use the same V-cycle.

```python
head, info = model.solve(acceptance_mode="independent")
print(info["backend"], info["krylov_method"], info["preconditioner"])
```

`solve_transient_npf` reports the same choices per period. For imported
models inspect `report["backend"]` and `report["steps"]`. See
[MF6 selection](docs/rust_cpu.md#automatic-mf6-selection) for overrides.

## Development and Warp solver selection

The following layout controls apply to `backend="rust-dev"` and
`backend="warp"`. The `kcycle` constructor name selects the multigrid family.
Inspect `info["multigrid"]["cycle_kind"]` and `info["npf_layout"]` for
the actual cycle and layout.

* `dense` keeps the established solver, including its existing compact
  CUDA basis optimisation on sparse grids.
* `packed` requests the free-cell hierarchy. The FP64 CPU implementation
  chooses PCG for grounded confined systems with a symmetric unshifted
  operator, including prescribed sources, CHD, GHB and confined storage.
  Use `npf_krylov_method="fgmres"` to force flexible GMRES. Convertible
  cells, dynamic connectivity, pass-through links, head-dependent stress
  packages and CUDA retain FGMRES.
* `auto` is the default for the fast NPF CPU multigrid backend. It covers
  steady and transient, confined and convertible models, including single
  layers. The memory check counts vertical rows, the flexible Krylov basis
  and row maps. It retains dense storage if the estimated saving vanishes.
  The same policy covers pass-through cells, specified and reducing wells,
  drains, rivers, general and constant heads, recharge, barriers, segmented
  evapotranspiration and routed or prescribed-stage streams. A grid with
  no free cells, an invalid initial multigrid diagonal, or a conflicting
  explicit option keeps the dense path. Check `info["layout_reason"]`.
* The first transient period resolves this policy. Subsequent periods keep
  it and refresh the coefficient values. For direct uniform confined solves
  use `npf_layout="dense"`. Legacy level and convergence overrides remain
  available. Explicit solver tuning takes precedence over automatic selection.
* The packed path accepts `NPF662KCycleControls(levels=...,
  use_cuda_graph=...)`. With no controls it allows up to nine levels,
  stopping below 128 unknowns. An explicit diagonal preconditioner,
  mixed precision or specialised line/cycle controls retain the existing
  implementation. Inspect `layout_reason` for fallback. The importer keeps
  mixed precision, GPU and explicit profile settings.

For native CUDA, a wet steady convertible layer with at least 8,192
free rows uses the packed V-cycle when every free row has a positive
source and a positive drain at its initial head. Dense and sparse
drain inputs use the same coverage test. Mixed boundary laws,
partially drained regional grids and imported solver profiles retain
their own selection. Explicit dense layout and explicit cycle controls
take precedence. On the [8,192-cell drain comparison](https://github.com/pdurney93/Gpu-execution/blob/9105394/platform/results/darcy-consolidation/README.md#native-steady-drain-derivatives-on-the-gtx-1050)
the automatic path reduced forward Krylov iterations from 154 to 20.
A fresh construction with warm kernels took 99 ms to solve and 287 ms
through the tangent and reverse actions on a GTX 1050.

CUDA uses direction-major arrays, contiguous across cells for a fixed
direction. CPU uses contiguous per-cell stencils. Both use FP64 weights
and 32-bit indices. A fine face stencil takes 48 bytes per free row in
one layer and 72 in 3D, excluding vectors and maps. FP32 weights would
reduce these to 32 and 48 bytes. Packed weights stay FP64 pending
mixed-precision validation.

Warp CPU records conditional FGMRES graphs when the packed hierarchy
is reused. CUDA requests them where supported. Set
`NPF662KCycleControls(use_cuda_graph=False)` to disable packed captures.
A replay returns one Krylov report per linear solve. Inspect
`info["fgmres_graph_solves"]` and `info["krylov_scalar_readbacks"]`.
The graph computes the true residual at each restart. Hierarchy value
refresh checks a single invalid-diagonal counter on the host. Reused
hierarchies can replay coarse assembly and line factorization as a separate
graph. Only hierarchy-owned buffers are captured. The fine gather always
uses the current faces and tangents, including the Newton donor correction.
Routed derivative actions retain their explicit stream orchestration.

Compact Warp CPU FGMRES keeps the scalar order within each 256-row dot
product and adds partial sums in their original order. In a cached forward
graph with at least 2,048 free rows, each SIMD lane sums one whole block.
The first dot product stores the Jacobian result in groups of eight blocks.
Later projections stream those groups while forming the next dot or squared
norm. An incomplete group stays in compact order. The same storage serves
both layouts, with at most seven zero padding entries outside the operator.
The correction basis and multigrid right-hand side stay in compact row order.

At each such CPU restart, the solver gathers the current scale into the
Jacobian scratch vector. The original residual buffer then holds each new
Jacobian result. Both buffers resume their usual roles for true residual
checks. Smaller and eager CPU projections still interleave two blocks of
four-value groups. The packed and FGMRES modules enable Clang vectorization
when no custom CPU flags are set. Neither changes FP64 evaluation order.

Compact CUDA projections assign each row to one thread. The last tile uses
zero contributions for unused lanes. Cached forward CUDA graphs read the
current scale from the direction-major stencil and compute the first dot
partials in the Jacobian kernel. A second pass always uses the updated
work vector. See the [projection comparison](benchmark_results/hawea_cpu/warp_cold/projection/).

## Equations and safeguards

* The solver computes the physical residual and accepted budgets using
  the native face, storage and package kernels. On sparse CPU grids the
  physical face loop visits active rows, including prescribed cells.
  Free corrections eliminate prescribed rows while retaining the face
  contribution on the free diagonal. Net CHD flux remains observable.
* The saturated hierarchy uses row-major free indices, four or six
  directional neighbours and geometric 2 × 2 or 2 × 2 × 2 blocks. Only
  actual positive-direction faces contribute. Internal flux cancels.
  Boundary and storage restraints sum directly to avoid subtracting
  large nearly equal diagonals. Holes create no hydraulic edges. Long
  vertical links contribute diagonal restraint in the smoother. The
  physical Jacobian keeps the entire link.
* For head-dependent packages the packed inverse uses current face conductances,
  local boundary and storage tangents, and the donor saturation derivative
  on the Newton diagonal. The full Jacobian still applies stream routing
  between reaches. A dry component can cause a zero pivot. In that case
  the inverse retries with saturated conductances and the physical residual
  check is unchanged.
* In layered models with those packages the hierarchy coarsens horizontally.
  Red and black columns alternate in the horizontal plane. Each sweep solves
  the tridiagonal vertical segments within a column. The column is split at
  inactive or fixed cells. Each colour stores row IDs in vertical order
  with a start offset per segment. Each coefficient refresh computes the
  forward inverse and backward multiplier once. For two or three layers
  with enough memory, Warp CPU caches short segments in sweep order
  (at most 72 bytes per row per level). Other Warp CPU grids sweep all rows
  of one colour, using zero end coefficients to separate segments.
  CUDA assigns one thread to each segment.
* When all three layers have identical free masks, a column has one
  horizontal neighbour map and constant offsets between layers. Both
  packed layouts use the same three-row Thomas solve. The CPU cache
  groups the three corrections together through restriction, prolongation
  and both sweeps. It stores five indices, twelve horizontal weights,
  seven vertical factors and three corrections per column (196 bytes).
  The initial inverse comes from the assembled diagonal. The other two
  pivots are validated while packing the stencil. The direction-major
  kernel reads the existing face tables, holds all intermediate values
  locally and writes each row once. The external Krylov vectors retain
  free-cell DIS order. A different free mask in even one layer retains
  the general segment handling. See the [Hāwea column tests](benchmark_results/hawea_cpu/warp_cold/vertical_lines/).
* The steady inverse uses summed faces and a gain of 1.5. For transient vertical
  lines the nominal horizontal cell spacing doubles at each coarsening.
  Each level halves the sums of crossing horizontal conductances and uses
  unit gain. Vertical faces, storage and boundary anchors retain their full
  sums. This approximation affects only the inverse. Changing between steady
  and transient invalidates captured factors and restart graphs.
  Each coarse row gathers up to two red child contributions. A red line
  solved with zero black neighbours needs only its new horizontal coupling.
  Prolongation skips black values because the reverse sweep overwrites them.
* Packed forward FGMRES can cache the exact Jacobian with any smoother
  and any layer count when the estimated memory saving covers 136 bytes per
  free cell. Check `info["multigrid"]["packed_jacobian"]`. The hierarchy
  maps all six physical neighbours once, including vertical connections
  through inactive layers. A missing face and a fixed neighbour both read
  the cell's own correction with zero off-diagonal weight. The sign bit of
  the stored index marks a missing face so a fixed head still contributes
  its centre derivative. Each linear solve refreshes the twelve signed
  slopes, local tangent and scale, even when it reuses the inverse. This
  pass also checks for a zero row with a nonzero right-hand side. Warp CPU
  loops over the rows in one launch. CUDA assigns one row to each lane.
  Both preserve the face order and final FP64 division. True residuals,
  adjoints and physical checks continue to use the original operator.
* A layered wet-cell partition is invariant when positive vertical and
  confined horizontal faces alone connect both ends of every potential
  edge. The solver checks this when types or faces change. The independent
  activation check uses its own face data. Other grids update connectivity
  when a wet edge opens or closes. Current storage and boundary restraint,
  local balances and the final certificate are still checked on each step.
* The default packed stream solve requests inner forcing 1e-5 for steady
  flow and 1e-8 for transient flow. It keeps the accepted trial flows,
  storage and derivatives. Parallel stream trials still require an ordered
  endpoint. Explicit Newton controls take precedence.
  When an Arnoldi estimate passes but the true residual fails, the next
  restart uses a tighter estimate with the same true convergence criterion.
  For routed reaches, an accepted solution within the last 10% of the
  relative imbalance limit can receive one extra Newton correction. The
  solver keeps it only if the physical checks pass and the residual improves.
  See the [Hāwea stream benchmark](benchmark_results/hawea_cpu/README.md)
  for prescribed stages and supply limits.
* Piecewise-constant prolongation and summed restriction are transposes.
  Red then black relaxation leaves zero black residual in exact
  arithmetic. Restriction therefore visits only red cells. The reverse
  sweep is black then red, including a symmetric bottom solve. A fixed
  positive gain of 1.7 scales the point-smoothed coarse correction. Tests compare
  summed levels to `P.T @ A @ P`, check horizontal scaling separately and
  probe symmetry and positivity in both cases.
* PCG applies the unscaled operator. The row-scaled equation is generally
  nonsymmetric. Each estimated stop is checked against the true scaled
  native Jacobian action. Recurrence drift restarts the solve. Curvature
  failure, ungrounded rows and invalid diagonals stay visible. Existing
  Newton recovery, local balance, component, roundoff and independent
  acceptance policies still apply.
* FGMRES uses the existing native scaled Jacobian and restart safeguards.
  The packed forward graph with transient vertical lines performs two
  modified Gram-Schmidt passes on the first two columns and after a restart.
  On later columns of the first block it estimates the squared input norm
  from the squared projections plus the remaining squared norm. It repeats
  the pass when at most a quarter of the input norm survives or the estimate
  is nonfinite. The decision stays on the device. The graph reports
  `reorthogonalizations_skipped` with the true residual. Every block still
  evaluates the true residual before accepting a linear solve.
  See [the paired Hāwea runs](benchmark_results/hawea_cpu/warp_cold/arnoldi/README.md)
  for per-step work, graph timing and independent replay.
  JVP and VJP share the forward hierarchy. The transpose solves
  `D^-1 A^T u = D^-1 g`. Gather and scatter preserve full-grid parameters
  and observations, including repeated observation indices. Routed
  sensitivities use persistent full-grid scratch for nonlocal contributions.
  Checkpoint replay restores the physical derivatives and refreshes the
  PCG diagonal for that step. Reuse the model for new K fields or time
  steps to retain topology and buffers. Rebuild if the grid or masks change.
  See [NPF derivatives](NPF_ADJOINT.md).

## CPU evidence

[Recorded measurements](benchmark_results/npf_packed_cpu.json) give
the controls, timing boundaries, Krylov counts, comparison errors and
numerical checks. These are single runs on an AMD EPYC 9V74 with Warp
1.17.0 and single-threaded BLAS. The starting DarcyWarp `dev` revision
was `47cd278a`. The reference calibration branch was `445b5b9d`, beyond
the previously audited `84ee8a1e`. No CUDA device was available.
Compilation to SM 89 PTX succeeded for the packed, adjoint and FGMRES
modules. Graph capture, device timing and GPU memory are unmeasured.

### Canterbury at 250 m

The grid is 1 × 1,424 × 1,458. Of 723,317 active cells, 4,503 have
prescribed heads, leaving 718,814 free rows. All native comparisons
start from the same DEM with prescribed values applied. The study's
nearest-valid DEM treatment for seven missing pixels, K fields, recharge,
GHB and geometry are unchanged. Native comparisons use FP64, inner
forcing 1e-7, restart 10 for FGMRES, a shared 160-iteration budget
per outer step and independent acceptance. No sparse recovery was used.

| Native solve | Build (s) | Setup (s) | Numerical (s) | Solve call (s) | Krylov | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense K, six levels | 0.59 | 1.68 | 88.73 | 91.89 | 60 | 3,738 |
| Dense K, five levels, cached FP64 line factors | 0.77 | 9.16 | 59.59 | 70.19 | 60 | 3,769 |
| Packed V, six levels | 0.74 | 3.03 | 3.39 | 7.84 | 50 | 2,920 |
| Packed V, auto, eight occupied levels | 0.73 | 2.86 | 3.31 | 7.60 | 49 | 2,827 |

Numerical time is `info["seconds"]`. The public solve call includes
preparation, numerical work, endpoint verification and result handling.
Archive decoding and model construction are outside the call. The
independent endpoint checks alone took 1.26 s on both cached dense and
auto packed runs. RSS is the process high-water mark through the
forward call, including loaded study arrays. Memory depends on the
driver and array lifetime. The native model retains full-grid data for
physics, package outputs and verification. Its peak exceeds that of the
standalone study implementation.

The original 2D replay took 152.22 s against 151.02 s reported. Its
own 2.5e-6 stopping controls left a 7.58e-5 m maximum difference from
standard NPF. The standard NPF replay took 91.89 s against 100.54 s
reported. The study's SciPy implementation took 7.25 s in its iteration
loop against 7.41 s reported, plus 0.47 s preparation and 1.24 s
independent checks. It used 1,656 MiB, took 3.09 s for the adjoint and
agreed with dense NPF to 7.78e-10 m. It uses its own unscaled stopping
and physical polishing sequence. Only the native rows in the table
use matched Newton and acceptance controls.

The native six-level solutions agreed to 7.94e-10 m maximum and
6.07e-11 m RMS. Independent maximum differences in m³/day were
2.12e-8 for faces, 6.14e-8 for GHB, 1.02e-8 for CHD and 6.07e-8 for
cell residuals. The auto packed run had physical RMS 7.61e-10 m³/day,
relative cell imbalance 8.41e-13 and signed imbalance 1.56e-6 m³/day.
The native gate accepts physical RMS ≤ 1e-12 m³/day **or** relative
imbalance ≤ 1e-8, subject to the additional independent, head, local
and component checks. These results qualified by relative imbalance.

### What produced the speedup

Each row below solves the same first Newton equation to the same true
scaled residual target of 0.00193208. The six-level preconditioner
builds are outside these times.

| Basis and preconditioner | Krylov | Iterations | Preconditioner (s) | Total (s) |
| --- | --- | ---: | ---: | ---: |
| Full grid, K | FGMRES | 25 | 32.77 | 36.27 |
| Active, K | FGMRES | 25 | 35.14 | 36.39 |
| Free, K | FGMRES | 25 | 35.02 | 36.22 |
| Free, V, gain 1 | FGMRES | 45 | 1.54 | 3.72 |
| Free, V, gain 1.7 | FGMRES | 23 | 0.79 | 1.88 |
| Free, V, gain 1.7 | PCG | 23 | 0.65 | 1.15 |

Restricting the basis alone barely changed wall time. The dense
preconditioner still traversed the grid. The major gain came from
compact neighbour access, direct aggregation, the matched transfer
pair and symmetric red-black smoothing together. Construction fell
from 1.34 to 0.28 s and hierarchy storage from 420.91 to 103.40 MB.
The weighted coarse correction then reduced iterations. PCG eliminated
Arnoldi orthogonalisation and retained five extra vectors, reusing
the finest right-hand side and correction buffers. FGMRES at restart
10 stores 21 vectors just for its two bases. These timings isolate
algorithm changes. Individual cache misses, bandwidth, allocation
cost and the separate contribution of each smoother kernel were not
instrumented.

### Derivative and repeated-evaluation costs

For the observed-head objective, sum the squared normalised residuals
and multiply by one half. Accumulate observations sharing a cell before
the transpose solve. The conductivity derivative is pulled back to
transmissivity with the original thickness and fixed GHB conductance.

| Run | Bind (s) | Tangent (s) | Objective + reverse (s) | Solve + bind + reverse (s) |
| --- | ---: | ---: | ---: | ---: |
| Cached dense | 0.52 | 41.55 | 33.82 | 104.52 |
| Packed, six levels | 0.53 | 1.72 | 1.89 | 10.26 |
| Packed, auto | 0.52 | 1.77 | 1.90 | 10.02 |

The totals sum component timings, excluding model construction and
the separate tangent test. The cached dense derivative used its saved
accepted state, revalidated with zero Newton updates. The auto packed
run required 33 reverse and 35 tangent iterations. The relative dot
error was 2.76e-10. With seed 2026 and a centred relative perturbation
of 1e-4, the directional derivative was -5620.97790 by finite difference
and -5620.97734 by adjoint, a relative difference of 9.97e-8.
Two changed K fields reused the hierarchy and took 5.186 and 5.192 s
per solve, plus 0.385 and 0.296 s respectively to update K. Both
used 49 Krylov iterations. The process peaked at 3,354 MiB including
derivative fields and both finite differences.

### Geometry and package coverage

The issued all-convertible case has 762 prescribed heads below their
cell bottoms. Both layouts reject it at input validation. The study's
existing deep mixed experiment, starting at its confined solution, had
331 zero diagonal entries among 267,849 convertible cells. All 331 were
dry with neighbours and nonzero residuals up to 164.93 m³/day. This
diagnosis concerns the linearisation at that state. Geometric isolation
was absent and globally ruling out a wet solution would require more
evidence. The coastal experiment had no such initial rows. Neither mixed
Canterbury experiment is counted as a qualifying regional solve here.

The synthetic sweep used independent checks and a relative cell
imbalance tolerance of 1e-10. Numerical seconds exclude setup and audit.
The mixed case has a convertible top layer and two confined layers.

| Grid | Target active | Type | Dense (s) | Packed (s) | Ratio |
| --- | ---: | --- | ---: | ---: | ---: |
| 1 × 160 × 192 | 100% | Confined | 0.685 | 0.106 | 6.5× |
| 1 × 160 × 192 | 75% | Confined | 0.954 | 0.087 | 10.9× |
| 1 × 160 × 192 | 50% | Confined | 1.027 | 0.068 | 15.1× |
| 1 × 160 × 192 | 25% | Confined | 1.167 | 0.062 | 18.9× |
| 1 × 352 × 512 | 35% | Confined | 6.872 | 0.261 | 26.4× |
| 3 × 64 × 112 | 50% | Confined | 0.512 | 0.086 | 6.0× |
| 3 × 64 × 112 | 50% | Mixed | 0.490 | 0.196 | 2.5× |

The 103,680-cell convertible benchmark used the existing tuned dense
profile with FP32 current-coefficient line factors and the packed FP64
preconditioner. Both solve FP64 physics with the same 1e-7 relative
gate and independent checks. This is a comparison with the tuned
profile, separate from the matching FP64 comparisons above.

| 4 × 120 × 216 | Tuned dense (s) | Packed (s) | Max head difference (m) | Max exchange difference (m³/day) |
| --- | ---: | ---: | ---: | ---: |
| Steady without SFR | 0.786 | 0.518 | | |
| Steady, 1,500 reaches | 0.734 | 0.546 | 1.52e-8 | 9.09e-10 |
| Three transient steps, 1,500 reaches | 1.075 | 0.762 | 1.69e-10 | 9.82e-12 |

The transient public call fell from 2.062 to 1.549 s. Packed took 40
Krylov iterations against 31 dense, with cheaper applications. It
reused the hierarchy on steps two and three. Maximum outlet difference
was 8.95e-10 m³/day. Strong vertical anisotropy and extensive pass-through
links can favour line relaxation. Use the dense line controls for
these cases when they converge faster. GPU selection is unchanged.

### Reproduction

Use a Linux checkout with Warp 1.17, the existing test dependencies and
the pinned MODFLOW 6.6.2 executable for live comparisons. Allow the
Warp cache to populate before collecting timings. These scripts emit
the timing records locally and require no study modules.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_npf_packed.py tests/test_3d_groundwater.py tests/test_sfr_history.py tests/test_npf662_adjoint.py tests/test_mf6_import.py
python -m working_tests.benchmark_npf_packed
python -m working_tests.benchmark_npf_packed_ablation
```

The sweep uses fresh subprocesses and runs CUDA when available.
The ablation defaults to a synthetic grid. With the original
`CANTERBURY_FORWARD` archive path set, the regional commands are

```bash
CANTERBURY_LAYOUT=dense python -m working_tests.benchmark_npf_canterbury
export CANTERBURY_DENSE_HEAD="$PWD/canterbury_dense.npy"
CANTERBURY_LAYOUT=cached python -m working_tests.benchmark_npf_canterbury
CANTERBURY_LAYOUT=packed python -m working_tests.benchmark_npf_canterbury
CANTERBURY_LAYOUT=auto python -m working_tests.benchmark_npf_canterbury
```

The benchmark checks the archive digest and writes the dense reference
to its current working directory. Use the following for regional
attribution and the routed comparison.

```python
import os
from pathlib import Path

import warp as wp
from working_tests.benchmark_npf_canterbury import build, inputs
from working_tests.benchmark_npf_packed_ablation import compare
from working_tests.benchmark_npf_sfr_runtime import compare_layouts

wp.init()
archive = inputs(Path(os.environ["CANTERBURY_FORWARD"]))
model = build(archive, "cpu")[0]
compare(model)
model.close()
print(compare_layouts("cpu", baseline="tuned"))
```

The five-file CPU regression run passed 183 tests with 10 skips.
Live MF6 maximum head errors were 3.13e-12 m for masked steady
flow and 9.86e-11 m for mixed transient flow. Maximum steady face-flow
difference was 1.34e-11 m³/day. Tests cover independent analytical heads,
holes, disconnected components, pass-through, near-dry and forced dry
states, mixed storage, stress sensitivities and routed steady-to-transient
checkpoint replay. Eight targeted Model Optimizers checks also passed
with FP64 packed overrides in a separate test harness. There are no
changes to Model Optimizers.
