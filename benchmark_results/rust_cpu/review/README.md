# Rust CPU implementation audit

This audit describes the earlier implementation at `7f11e9d`. See the
[fixes and measured results](results.md) for current behaviour and tests.

Reviewed `feature/rust-cpu` at `7f11e9d` against upstream dev `198deed`. The
fixtures here are synthetic numerical diagnostics. They exercise the current
solver without changing its implementation, tolerances or defaults.

**Fix the native 2D acceptance and input checks before using its discharge
for recharge calibration.** On a narrow test grid, both cycle profiles
passed the head comparison while accounting for only half of the input.
On a second grid, the executable silently omitted a general-head boundary.
The 52-week regional replay and sampled adjoint tests agreed closely with
their independent references.

## Findings in priority order

### 1. High — Native 2D can accept a large water imbalance

[The Picard acceptance test](../../../rust/dw-core/src/kcycle/unconfined.rs#L647)
uses the update size, inner usability and maximum residual divided by the
local diagonal. The solver computes physical fluxes, but neither total
imbalance nor a physical cell residual is a final acceptance criterion.
[The optional CLI check](../../../rust/dw-cli/src/main.rs#L296) compares
heads to within 0.001 m. It misses this example even with correct reference
heads.

The 3 × 1,001 strip has 10 m square cells, fixed heads of 100 m at both
ends, no flow at the sides, bottom 0 m, top 120 m, conductivity 1,000 m/day
and recharge 1e-5 m/day. Free cells receive 2.997 m³/day in total.
All results below use the same input. The discrepancy is 200 times
(inflow minus outflow) divided by (inflow plus outflow). It is different
from the fraction of input unaccounted for.

| Profile | Head tolerance (m) | Outer iterations | Outflow (m³/day) | Discrepancy | Maximum head error (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuned V | 1e-4 | 1 | 1.50705 | 66.160% | 0.865 |
| K | 1e-4 | 1 | 1.49348 | 66.965% | 0.873 |
| Tuned V | 1e-6 | 35 | 2.98904 | 0.266% | 0.00471 |
| K | 1e-6 | 43 | 2.98804 | 0.299% | 0.00529 |

The reference solves the discrete equations directly. In each row, for
one-based face index j from 1 through 500, the flux magnitude is
`Q = recharge × dx² × (500.5 − j)`. Given the previous head x, set
`b = Q/(2K)` and `u = x + b/x`. The next head is
`(u + sqrt(u² + 4b))/2` by the harmonic face law. Reflect the left
half about the middle column. The centre head is 100.0012499922 m.
Summing face flows back from these heads gives a maximum cell error
below 3e-9 m³/day. The included reference uses this recurrence.

MF6 6.6.2 with FP64 input and SIMPLE strict closure agreed within
7.62e-9 m. Native SIMPLE closure failed the independent budget check
with 170.78% listing discrepancy. Both had 200 outer and 2,000 inner
iteration caps. The strict settings were outer 1e-6 m, inner 1e-8 m and
1e-7 STRICT residual closure. The strict solution had an independently
recomputed discrepancy of 2.15e-6%. Only strict MF6 was used to qualify the
reference. A 3 × 3,001 strip increased the default Rust error to about
10.6 mm. Both profiles returned success without a reference and failed
with `--check`. Widening the 1,001-column strip to 32 rows reduced the
default discrepancy below 0.008% for both profiles.

This is sensitive to geometry. [Coarsening](../../../rust/dw-core/src/kcycle/unconfined.rs#L451)
requires at least four cells in both coarse directions. The narrow strip
gets no coarse level, so the two profiles share the same single-level
solver with different controls. A small diagonal-scaled residual can leave
long-wavelength head errors. At 1e-8 m, V reached 0.0048% discrepancy
and K exhausted the 60-iteration budget.

**Fix first** — Require both a cell-level physical balance and a global
budget check per period, with an absolute allowance near zero throughput.
Check disconnected components separately so opposite errors cannot cancel.
Continue iterating if possible and report nonconvergence otherwise. Preserve
the head criteria and test narrow grids with and without reference arrays.

### 2. High — Unsupported general-head data can be silently omitted

[The archive reader](../../../rust/dw-cli/src/main.rs#L119) checks
`ghb_mask` only. The [steady case builder](../../../working_tests/run_2d_unconfined_warp_vs_mf6.py#L463)
uses `gh_mask`, `gh_head` and `gh_width`. In an otherwise valid native
archive with these extra fields, both profiles solve the no-GHB problem.
The 3 × 5 example has 5 m fixed heads at the left and right, stage 9 m
in the centre column and 1 m boundary width. A strict MF6 fixed-point
iteration of the runner's head-dependent law converged in 12 solves to a
centre head of 7.17216325 m. The native CLI returned 5 m and success.
Supplying the independent heads and requesting a comparison detects the
error. The alternate spelling `ghb_mask` is rejected correctly.

Reject both active mask spellings and conflicting physics metadata before
solving. Require unsupported grid specifications such as `dy != dx` to
fail explicitly. Retain support for harmless provenance fields.

### 3. Medium — Coupled residual tolerance depends on orientation

[Coupled cell accounting](../../../DARCY_WARP_PACKAGE/integrated/rust_backend.py#L268)
doubles the absolute values of faces stored at the current cell.
[The Rust budget](../../../rust/dw-core/src/setup.rs#L280) stores a face only at
its originating index. The other endpoint can therefore miss the same
flow. The calculation also uses net source and omits stream exchange from
the scale.

Mirror a 1 × 1 × 2 confined aquifer with 10 m cells, top 10 m, bottom
0 m, initial head 5 m, one fixed end, K = 10 m/day, zero storage and
100 m³ of recharge in the free cell over one day. Both solutions give
6 m at the free cell and zero residual. Mirroring changes its computed
throughput from 100 to 300 m³ and its allowed residual from 1.01e-6 to
3.01e-6 m³. The observed defect is in validation. Both heads were correct.
The [tolerance formula](../../../DARCY_WARP_PACKAGE/integrated/balance.py#L24)
uses 1e-8 m³ plus 1e-8 times the gross volume.

Reconstruct signed divergence at both endpoints, including pass-through
links, and use consistent gross package terms, storage and stream exchange.
Compare with the [independent water audit](../../../DARCY_WARP_PACKAGE/integrated/groundwater.py#L72)
and verify invariance under reflection.

### 4. Medium — A reserved head marker can pass validation

[The native model](../../../rust/dw-core/src/kcycle/unconfined.rs#L279)
checks finiteness but accepts an active fixed head of 1e30 m. An identical
reference also passes `--check` with zero error. The example separates
this cell from the free equation with another fixed cell. Apply the
[project-wide marker rule](../../../DARCY_WARP_PACKAGE/validation/head_checks.py#L5)
to active initial, prescribed, calculated and reference heads. Preserve
valid inactive markers.

### 5. Medium — Valid transient steps can be rejected at storage contacts

The [storage coefficient](../../../rust/dw-core/src/kcycle/unconfined.rs#L39)
is zero exactly at the top and bottom when specific storage is zero.
The [component check](../../../rust/dw-core/src/kcycle/unconfined.rs#L294)
then rejects a closed grid before solving. With Sy = 0.2 and a 1-day
step, the exact uniform state moves from 10 to 9.5 m under a withdrawal
of 0.1 m/day, or from 0 to 0.5 m under equal positive recharge. Both
profiles reject both cases. Starting 1e-8 m inside the interval succeeds.
Consider a one-sided storage predictor for motion into the aquifer while
preserving the rejection of genuinely singular components.

### 6. Medium — Batched recharge has a dtype-dependent failure

[The schedule wrapper](../../../DARCY_WARP_PACKAGE/solvers/rust_cpu.py#L728)
passes variable depths to a float64 PyO3 parameter without converting
them. A two-period float32 or integer array of shape (2, 1, 7) raises a
TypeError in native mode. Independent mode accepts both, and float64 works
in both modes. Convert variable depths to contiguous float64 once after
checking for real numeric values. Test constant and varying arrays, including
non-contiguous views.

### Calibration and threading constraints

- The [schedule](../../../rust/dw-core/src/sequence.rs#L152) scales only the
  base cell RHS. The [history objective](../../../rust/dw-core/src/history.rs#L26)
  scales the entire assembled source, including recharge and wells. This
  distinction is documented. With zero base RHS and nonzero recharge, a
  factor of zero leaves recharge intact in the schedule and suppresses it in
  the objective. Use the same forward definition when testing a gradient.
- The independently checked stepwise driver retains the last accepted step
  on failure. The batched native driver rolls the whole schedule back.
- The 2D model floors saturated thickness. A very large withdrawal can
  produce an accepted head below the cell bottom. Flag floor-active cells
  before interpreting a solution as an MF6 wetting or drying result.
- The CLI and Rust core run without Python. The dedicated layered API
  and the development workflow have different coverage. Broad development
  workflows still use Python model setup and control, Warp arrays and
  graphs, and dynamically compiled Rust kernels. A complete package-level
  port to a standalone executable remains open.
- FP32 and FP64 inventory checks each type-checked 468 specializations.
  The forward plans comprised 250 direct, 154 ordered and 64 serial kernels.
  These are code path counts. Their runtime costs vary. Above the
  launch threshold, ordered reductions still require serial accumulation.
  The 2D solver allocates and assembles its hierarchy on each linear solve.
  Profile scratch reuse and the serial coarse-grid dot products after
  addressing validation. Recompute head-dependent coefficients on reuse.
- The four checked-in GitHub workflows do not run Cargo or force the Rust
  backend. Default pytest discovery targets `tests/`, excluding
  `rust/tests/`. Add explicit Rust CI for native and extension tests plus
  serial and threaded development runs. Preserve the pending [GPU test](../../../docs/rust_dev_validation.md#gpu-cycle-comparison).

## Verification and counterchecks

The host used an AMD EPYC 9V74 under Linux x86-64 with a four-CPU quota,
Rust 1.100.1, Python 3.12, Warp 1.17.0 and MF6 6.6.2. The MF6 binary had
SHA-256 `9acdb07cae589555355b5d25b5ec1a7af7a0127ff95339ee14971ec7df6641ab`.
The numerical tests used FP64 unless otherwise specified.

### Does the strip defect affect the layered API?

The dedicated layered solve rejected the strip at its default physical
tolerance. The physical RMS residual had reached about 9.37e-10 m³/day
at the precision of the head differences. With an explicit
`npf_final_physical_tolerance=1e-8` for this test, native and independently
checked modes on one and four workers gave the same 100.0012499917 m
centre head, about 5.2e-10 m from the discrete reference. The false
success in finding 1 was specific to the standalone 2D path in these tests.
Any physical tolerance needs to account for attainable precision as well
as flow scale.

### Builds, regression tests and adjoints

- Formatting and Clippy with warnings denied passed. The workspace debug
  tests and default-member release tests each passed the same 22 tests.
  The five-cell example ran successfully. The standalone release executable
  ran with an empty environment and no Python executable on its search path.
- The Rust API suite passed 117 tests and 116 subtests, with three CUDA
  skips. The rebuilt extension passed 221 tests and 745 subtests at each of
  one and four workers in the development suite. Each run skipped 29 CUDA
  tests and deselected five regional tests. The counts overlap across
  suites and worker configurations. An additional 17 threaded tests passed
  in FP32.
- Separate four-worker comparisons passed 24 steady combinations of
  geometry and boundary or anisotropy options across six grids, from
  100 × 100 through 1,000 × 1,001. These exercise the development path.
- Six randomized 3 × 7 × 11 layered problems gave a worst relative
  difference of 1.57e-8 or less between log-conductivity directional
  derivatives and central differences. One- and four-worker heads and
  gradients matched exactly on these small cases. Some work falls below
  threading thresholds at this size. Twelve tangent/transpose checks
  involving head, GHB and face outputs had a worst normalized gap below
  2.76e-10.
- Five coupled recharge-delay gradient checks differed from central
  differences by at most 3.81e-9 in relative terms. The largest full water
  budget residual was 1.21e-9 m³. These checks sample the differentiable
  paths and do not establish correctness at every activation threshold.

### Regional replay

A native four-worker V replay of the 500 × 500 model over 52 weekly
periods used the saved MF6 input, heads and cell budget. All prescribed
heads were preserved. The maximum head error was 8.18e-6 m and the worst
absolute reported water discrepancy was 3.90e-5% or less. Comparing
497,503 faces at each period endpoint gave a worst relative L2 flow
error of 9.00e-8 or less. Across the 52 period totals, relative L2 errors
were 3.45e-6 for specific yield and 3.64e-6 for elastic storage.

The MF6 regional reference was reused. The three long development
regional solver replays were not repeated. CUDA was unavailable, so the
separate GPU V versus K decision remains open.

### One million cells

The native release V solver ran the standard 1,000 × 1,000 `ugly_t`
seed 42 case with 100 m cells and no GHB. Each run used a fresh process
and wrote FP64 heads. Runs alternated in the order 1, 4, 4, 1, 1, 4.
The table gives medians of three runs per configuration.

| Workers | Solve (s) | Total (s) | CPU seconds per wall second | Solve speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10.572 | 10.771 | 1.00 | 1.00× |
| 4 | 4.539 | 4.724 | 3.09 | 2.33× |

All six head arrays had identical SHA-256 digests. Every solve took eight
outer iterations and 166 cycles. Maximum head error against the saved
strict MF6 solution was 1.63e-6 m. The CPU usage confirms parallel execution
on this case. These shared-host measurements compare thread counts only.

## Reproduce the standalone findings

Run from the repository root. Each invocation is independent. The commands
deliberately exercise both false successes and errors on the audited revision.

~~~bash
cargo build --release --locked --manifest-path rust/Cargo.toml
d=benchmark_results/rust_cpu/review
bin=rust/target/release/dw
for c in v k
do
    "$bin" "$d/strip.npz" --threads 4 --cycle "$c" --check
    "$bin" "$d/strip.npz" --threads 4 --cycle "$c" --check --hclose 1e-6
    "$bin" "$d/gh_mask.npz" --threads 4 --cycle "$c"
    "$bin" "$d/ghb_mask.npz" --threads 4 --cycle "$c"
    "$bin" "$d/active_marker.npz" --threads 4 --cycle "$c" --check
    "$bin" "$d/drain_from_top.npz" --threads 4 --cycle "$c" --check
    "$bin" "$d/fill_from_bottom.npz" --threads 4 --cycle "$c" --check
done
~~~

Inspect the strip's `mean_inflow`, `mean_outflow`, `max_head_error` and
`budget_discrepancy_pct` together. For the GHB pair, omit `--check`
to isolate the input validation problem. On the audited revision,
`ghb_mask.npz` exits with an unsupported boundary error and the two
storage cases exit with an unanchored component error. The other inputs
return success. A corrected solver should reject the active marker,
handle both boundary spellings consistently, solve the two contact
problems and either close the strip budget or fail explicitly.

### Core and development commands

Use a Python environment with the project dependencies, matching Rust
extension built from this checkout, and MF6 on the search path for the
development suite. The commands below run the main tests.

~~~bash
(
    cd rust
    cargo fmt --all --check
    cargo clippy --workspace --all-targets --locked -- -D warnings
    cargo test --workspace --locked
    cargo test --release --locked
)
export PYTHONPATH="$PWD:$PWD/tests:$PWD/working_tests:$PWD/benchmark_results"
DARCY_FLOAT=float64 DARCYWARP_TEST_CPU_ONLY=1 bash rust/check.sh
for t in 1 4
do
    DARCY_FLOAT=float64 DARCYWARP_TEST_CPU_ONLY=1 WARP_DEVICE=cpu \
    DARCYWARP_CPU_BACKEND=rust DARCYWARP_CPU_THREADS="$t" \
    python -m pytest -q -ra rust/tests/test_dev.py rust/tests/test_threaded_dev.py \
        rust/tests/test_kcycle.py tests -m 'not regional_parity'
done
~~~
