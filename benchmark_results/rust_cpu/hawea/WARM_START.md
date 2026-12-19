# Transient dry heads on the native Rust CPU solver

The [independent audit](audit/README.md) repeats the comparison sequentially
and tests the original initial heads, strict solver defaults and both worker
counts. The timings below describe the earlier shared-load experiment.

Keeping connected dry cells at their previous heads cut the one-worker
Hāwea workflow from **403.0 to 238.5 seconds** on this shared machine.
All 1,807 steps passed independent groundwater and routing checks with the
original 419 prescribed-stage reaches. The final implementation reproduced
the earlier experiment that disabled every transient lift on this model,
including all 518 saved vectors. It also solved the isolated dry-source
cases that need a wetting guess.

[Before, by step](warm_start/before_steps.csv) · [After, by step](warm_start/after_steps.csv) · [Saved heads compared by period](warm_start/weekly.csv) · [All-step head differences](warm_start/heads_by_step.csv) · [Totals and memory](warm_start/comparison.json)

## Why the starting head mattered

Hāwea has 32,436 active cells on a 3 × 235 × 170 grid. Each of the 10,812
active convertible top cells connects vertically to a confined cell below.
In this formulation a dry cell can lose horizontal conductance while retaining
full vertical conductance. A head below the local bottom can therefore
satisfy the transient balance even under positive recharge.

The original solver started every nearly dry positive-source cell at the
bottom plus 1% of its thickness. For example, at period 51, step 0
(zero-based), recharge totalled 4.39994 m³/day. The rule raised 953 guesses
by a mean of 12.0005 m and a maximum of 52.5610 m. That introduced vertical
head gradients and storage changes that Newton then had to undo. Preserving
those heads reduced this step from 8 to 3 Newton iterations, 114 to 42
FGMRES iterations and 9 to 3 line search trials.

### When the solver still raises a head

1. [Model::initial_state](../../../rust/dw-core/src/flow.rs) applies fixed
   heads and evaluates the supplied transient guess. The existing grounding
   check uses positive current face slopes, including vertical pass-through
   links. An active storage or boundary slope, a stream restraint or a path
   to a prescribed head grounds the component. The cached saturated multigrid
   operator cannot establish this on its own.
2. If a component lacks a restraint, only eligible positive-source cells in
   that component receive the 1% guess. If it still floats, a dry source
   immediately across a closed lateral face may open the connection. The
   solver recomputes the physical state and checks grounding again. A truly
   floating component still fails, including one with zero net residual.
3. A tiny positive slope can pass the connectivity check yet produce a huge
   first Newton correction. If all 28 line search trials fail, the solver
   can try one more direction on initially near-dry cells with a local
   deficit and upward correction. It caps the lift at the 1% guess and
   backtracks until the physical RMS falls. This matters when even 1% would
   exceed the small-inflow solution. The retry counts against the original
   outer budget and the solver rechecks grounding.

The steady rule raised 912 initial guesses in both builds. The baseline
raised 535,160 transient guesses across all 1,806 transient steps. In the
changed run 535,162 cell visits met the old eligibility rule.
**None needed a lift or a retry.** The same code handles every model.
Storage always uses the supplied physical previous head. The equations,
pumping reductions, stream routing and convergence limits are unchanged.
No sparse direct solver was available to the benchmark.

## Work and timing

| Measure | Before | After | Reduction |
| --- | ---: | ---: | ---: |
| Newton iterations | 9,235 | 5,035 | 45.5% |
| FGMRES iterations | 142,170 | 74,494 | 47.6% |
| Line search trials | 9,392 | 5,078 | 45.9% |
| Trials beyond the first per Newton iteration | 157 | 43 | 72.6% |

Newton work fell on 1,686 steps and stayed the same on 121. FGMRES used
more iterations on 25 steps. The step tables include both individual
counts and timings. An iteration reduction does not guarantee an equal
reduction in runtime because forcing, setup and output still take time.

| Build and mode | Workers | Native calls (s) | Additional verification (s) | Workflow (s) | Process CPU (s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before, native | 1 | 392.09 | — | 402.99 | 344.04 | 247.4 |
| After, native | 1 | 228.51 | — | 238.46 | 213.99 | 251.3 |
| Before, native | 4 | 394.81 | — | 406.20 | 350.53 | 262.9 |
| After, native | 4 | 232.15 | — | 242.29 | 217.23 | 262.4 |
| Before, independent | 1 | 338.60 | 224.22 | 576.17 | 530.89 | 391.7 |
| After, independent | 1 | 216.13 | 230.71 | 457.90 | 414.40 | 394.2 |

Native calls include the Rust physical checks. Workflow timing starts
after model and seed loading and includes forcing, output and any extra
verification. Independent runs check the groundwater equation and
reroute all reaches at each step. The before audit also reconstructs the
old lifts from the supplied heads and forcing. These measurements exclude
the post-run replay comparison. Peak RSS covers the Python process and
extension. One- and four-worker native runs each matched all numerical
step diagnostics and all 518 saved head vectors of their own checked run.

The [environment and input hashes](environment.json) also apply here.
The machine was a shared AMD EPYC 9V74 Linux VM with a four-core quota.
The two native timings for each version ran concurrently with other
simulations. The independent runs also overlapped builds and tests.
Treat timings as individual observations under load. The earlier isolated
249.58 s figure in the [historical report](README.md) used different
machine load. With fewer than 65,536 unknowns, the main FGMRES matrix
actions and reductions are serial even with four workers.

## Independent physical checks

| Maximum across 1,807 steps | Before | After |
| --- | ---: | ---: |
| Audited relative cell imbalance | 1.79046e-6 | 1.75628e-6 |
| Audited head residual RMS (m) | 9.43308e-7 | 9.95140e-7 |
| Per-reach exchange difference (m³/day) | 9.095e-13 | 9.095e-13 |

The head residual moved closer to the 1e-6 m limit. Every step passed
with relative tolerance 2e-6, linear tolerance 1e-5, FGMRES restart 40 and
a 1,500-cycle limit. The separate MODFLOW 6.6.2 run terminated normally.
Its maximum absolute budget discrepancy was 0.0104745%.

| Comparison | Head RMSE (mm) | Maximum absolute difference (mm) | Wet/dry differences |
| --- | ---: | ---: | ---: |
| Before vs MF6 | 0.376187 | 5.658975 | 0 |
| After vs MF6 | 0.376273 | 5.658973 | 0 |
| After vs before at MF6 times | 0.009104 | 5.378236 | 0 |
| After vs before at period ends | 0.028981 | 11.630861 | 0 |

Each row covers 8,400,924 heads across 259 snapshots. MF6 saved the steady
state and the fifth of seven steps in each transient week. The last row
uses the actual week ends, where MF6 did not save heads. Its largest
difference occurred at period 47 in top-layer row 47, column 112. Both
heads were below the 337.7462 m bottom.

### What happened between MF6 outputs

Across **all 58,611,852 Rust head pairs** the RMS difference was 0.014108 mm
and the maximum was 11.630861 mm. The two builds differed in
[one wet/dry classification](warm_start/wet_dry.csv) out of 19,537,284
convertible cell comparisons. Wet means head strictly above the bottom.
The affected cell was in layer 0, row 166, column 122 with a bottom of
252.4317 m. Indices below are zero-based.

| Period and step | Before, head minus bottom (mm) | After, head minus bottom (mm) |
| --- | ---: | ---: |
| 237, step 6 | −1,369.154 | −1,369.154 |
| 238, step 0 | +0.1532 | −0.0473 |
| 238, step 1 | +242.8613 | +242.8597 |

This cell crossed the bottom one step later in the changed run. Both
solutions passed the independent equation checks. MF6 did not save that
step, so the record cannot establish which classification was closer to
MF6. A second difference in eligibility at period 229, step 4 arose from
the near-dry threshold alone. Both preceding heads were above bottom.

For this extra comparison we replayed each week from the preceding end
heads of its own independently checked run. Every step had to reproduce
the continuous run's iteration counts, trials, linear residual and relative
imbalance exactly. Both saved vectors in every week matched exactly.
The [stepwise comparison](warm_start/heads_by_step.csv) includes all
intermediate states. This extra replay was outside the performance timings.

## Limits and other backends

The [Rust tests](../../../rust/dw-core/tests/flow.rs) exercise separated
components, storage, pass-through layers, conductivity changes, rejected
solves and restart. The [Python tests](../../../rust/tests/test_backend.py)
cover 96 two-cell combinations of starting head, inflow and specific yield,
a dry source under a stream, pumping, rewetting, schedule replay and central
finite differences for tangent and adjoint actions. A model without a
restraint or an eligible positive source can still fail. The retry addresses
a stalled first line search. It does not override linear failures, later
stagnation or exhausted iteration limits.

Warp CPU already uses [component-aware activation](../../../DARCY_WARP_PACKAGE/solvers/npf662_state.py).
The [transient driver](../../../DARCY_WARP_PACKAGE/solvers/npf662_history.py)
preserves physical storage before changing a numerical guess. The
[CUDA-native path](../../../DARCY_WARP_PACKAGE/solvers/npf662_3d.py) can
defer activation until [Newton recovery](../../../DARCY_WARP_PACKAGE/solvers/npf662_newton.py).
The [candidate kernel](../../../DARCY_WARP_PACKAGE/solvers/npf662_kernels.py)
already accounts for vertical connectivity at the bottom. Neither path
has this unconditional Rust reset. The [packed Warp CPU run](../../hawea_cpu/results/comparison.json)
used 5,027 Newton iterations with its own controls. No Warp changes were
made. CUDA applicability was assessed from code on this CPU-only machine.

## Reproduce the comparison

Use a Linux Python 3.12 environment with the repository test dependencies,
Maturin, stable Rust and the pinned MODFLOW 6.6.2 executable on PATH.
Set `HAWEA` to the absolute path of the [original input directory](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea)
including the archived `results/rust_cpu` step file and head blocks.
Start at the root of the updated checkout.

```bash
work=$(mktemp -d)
git worktree add --detach "$work/before" 106b9027bd5bb4327fb3074aad1206796e3a5d9d
python -m zipfile -e "$HAWEA/hawea-mf6.zip" "$work"
(cd "$work/model" && mf6)
bash benchmark_results/rust_cpu/hawea/run_pair.sh \
    "$work/before" "$HAWEA" "$work/model" "$work/runs"
```

The [script](run_pair.sh) runs the six workflows in sequence. It builds
isolated release wheels with locked dependencies. The merged baseline
contains the same solver and runner as the first merge at `c41cf14` used
for timing. Baseline replay matches the original [1c1afeb archive](https://github.com/pdurney93/DarcyWarp/commit/1c1afeb496da683714c2d435e6f4164018b6a404).
The [changed solver](https://github.com/pdurney93/DarcyWarp/commit/f8e82b3104e968fac588038043baf223c7de8480)
uses the same model, steady seed, forcing and tolerances. Only the
preceding computed state supplies transient history. The
[comparison](compare_warm_start.py) validates the schedule, step
diagnostics, active grid, head vectors and MF6 times before writing
`$work/runs/report`. In the step tables, `native_s` and `seconds` are
from the independent run. The numbered timing columns are native replays.
The script saves every independent head vector in the same run for
convenience. The measured runs wrote only the 518 standard vectors.
Additional verification I/O will affect the independent workflow time.

### Regression checks

The Rust workspace and release runs each passed 45 tests. Formatting and
Clippy passed. The Python selection passed 234 tests and 278 subtests.
Five CUDA-only checks were skipped. Both FP32 and FP64 development builds
type-checked 480 kernel specializations. The native layered solve uses FP64.

To repeat the Python checks, install the updated wheel and use the standard
[CPU test environment](../../../rust/check.sh) with MF6 on PATH.

```bash
export PYTHONPATH="$PWD:$PWD/tests:$PWD/working_tests:$PWD/benchmark_results"
export DARCY_FLOAT=float64 DARCYWARP_TEST_CPU_ONLY=1 WARP_DEVICE=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DARCYWARP_CPU_THREADS=1
unset DARCYWARP_CPU_BACKEND
python -m pytest -q -ra rust/tests tests/integrated tests/test_npf_packed.py \
    tests/test_npf662_adjoint.py tests/test_sfr_history.py tests/test_mf6_import.py \
    tests/test_npf_audit_reuse.py tests/test_packed_transport_cpu.py \
    tests/test_picard_physical.py tests/test_storage_replay.py
```

Source data from Otago Regional Council's Hāwea model. New simulation
results are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [conversion notes and attribution](README.md#earlier-accuracy-and-reproducibility).
