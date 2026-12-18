# Rust CPU verification against dev

This record covers the numerical kernels used by the DarcyWarp development
API at [upstream commit 198deed](https://github.com/Lincoln-Environmental/DarcyWarp/commit/198deedcbc187e7b2cdd0c50cd2d2a4c224f86ff).
It does not extend the dedicated `dw-core` timing results to these solvers.

The test host ran Linux x86-64, Python 3.12.14, Rust 1.100.1, Warp 1.17.0
and MODFLOW 6.6.2. The MF6 executable had SHA-256
`9acdb07cae589555355b5d25b5ec1a7af7a0127ff95339ee14971ec7df6641ab`.
The numerical runs used FP64 unless a case selected a mixed or single
precision path. CUDA was unavailable.

## Multiple CPU workers

The [full development workflow](rust_cpu.md#run-a-dev-workflow-on-the-cpu)
can use multiple workers on the CPU. The measurements below concern the
Rust kernels selected through the development API. The [dedicated
layered solver](../benchmark_results/rust_cpu/audit.md) runs separate code.

Both FP32 and FP64 builds type-checked all 468 forward variants.
Of these, 250 allow direct parallel writes, 154 support parallel
calculation with ordered updates, and 64 run serially. These are counts
of compiled variants. Small launches, strided arrays and unresolved
overlaps can also use serial Rust. Dependency-sensitive examples include
lake balances and ordered stream segments. Kernel counts alone cannot
predict the parallel fraction of a particular model.

### One million cells

The [paired FP64 run](../rust/bench_dev.py) used the steady 1,000 × 1,000
unconfined fixture on a Linux host with a four-CPU quota. The two solves
returned bitwise identical head arrays. Maximum active head error against
the saved MF6 field was 5.3142e-6 m, within the 0.001 m test limit.

| Workers | Solve time | Outer iterations | Relative speed |
| ---: | ---: | ---: | ---: |
| 1 | 176.218 s | 9 | 1.00× |
| 4 | 108.685 s | 9 | 1.62× |

The four-worker solve completed 30,765 direct and 18,472 ordered batches.
This was one warm run per worker count on a shared host. Some test and
compilation work overlapped the single-worker run. The timer covers
`solve` after model construction and a smaller warm-up. MF6 supplied a
reference head field only. Reproduce the comparison from the repository
root with the extension installed.

```bash
DARCY_FLOAT=float64 OPENBLAS_NUM_THREADS=1 python -m rust.bench_dev --size 1000 --threads 4
```

### Weekly transient groundwater

The four-worker [Picard replay](../tests/test_unconfined_solvers_500x500.py)
ran 52 weekly periods on the 500 × 500 grid. It passed the strict Picard,
head accuracy, water-balance and production acceptance tests. Each of the
following FP64 arrays was bitwise identical to its saved single-worker
counterpart across all 13 million cell-periods.

* Head
* Total storage rate
* Specific storage contribution
* Specific yield contribution

The convergence flags and nonlinear iteration counts also matched for
each period. The largest absolute final head difference from MF6 was
0.000117097 m and final RMSE was 0.0000330277 m. Comparing 497,503
faces per period gave a maximum relative L2 flow difference of
1.85726e-6. Internal water-balance discrepancy was 0.000199968%
cumulatively and 0.000441129% in the worst week.

The solve took 430.68 seconds and missed the existing 30-second target.
The test suite was running concurrently, so this is an acceptance result
with a timing observation. There was no paired timing run for this case.
The other regional solvers in the earlier record were not rerun here.

### Correctness checks

The four-worker development run passed 217 tests and 745 subtests with
29 CUDA skips. It excluded the five regional tests. The native test suite
passed 14 Rust tests. All 17 worker tests passed in the FP32 configuration
and separately against the installed Python package in FP64 outside the
checkout. These checks overlap the development run. A separate stress
run reduced the minimum launch size to four lanes for four workers.
It passed 43 tests and 250 subtests covering heat, legacy routing,
unsaturated flow, transport and adjoints, with six CUDA skips. The pool
reported 762,634 direct batches, 37,437 ordered batches and 570 transpose
batches. That threshold override is for testing small fixtures only.

The [worker tests](../rust/tests/test_threaded_dev.py) compare one, two
and four workers where applicable. They check the following results.

* A 333 × 411 reduction preserves the bits of the serial sum both in eager
  execution and on graph replay. Its three ordered batches include an
  uneven final batch. Strided views and overlapping copies with a
  cross-row dependency take the serial path. A deliberately invalid
  graph raises a worker error on replay. A valid graph then runs on its
  recorded team after the original scope has closed.
* A 4 × 133 × 17 layered NPF solve reproduces the serial heads, face
  rates, cell residuals, tangent and adjoint byte for byte. Its heads
  also match the analytical profile. A dot-product test checks the
  tangent against the transpose.
* The sparse well and recharge comparison checks 70,211 entries with
  repeated destinations. It compares both net source and gross rate.
  The separate transport scatter test has 70,013 entries and checks both
  the forward accumulation and its transpose.
* Explicit SSPRK2 and implicit backward Euler give byte-identical
  transport gradients for 8,509 cells. Advective tracking and the seeded
  random walk give identical positions for 9,023 particles.

The [catchment test](../rust/dw-core/src/land.rs) uses 9,021 surface
cells and 36,084 soil pixels. It checks the worker pool inside a routed
step with and without tracing. Substep counts, face volumes, surface
storage, uptake, soil stores, recharge, delay derivatives and priority
allocation agree with the serial implementation.

## Previous single-worker verification

The remaining results describe the original single-worker development
path. They include a wider set of regional runs than the threaded checks.

| Check | Result |
| --- | --- |
| Kernel inventory | Rust type-checked 468 variants in each of the FP32 and FP64 configurations. This includes both SFR2 routers and the specialized short vertical line sweeps. |
| Development tests with Rust selected on CPU | 183 passed and 745 subtests passed. 29 CUDA tests skipped. Regional comparisons are reported separately below. |
| Rust-specific integration tests | 18 passed, including a separate run from the installed wheel outside the repository with an empty kernel cache. |
| Dedicated Rust library and extension | 13 native library tests passed. The Python regression run passed 97 tests and 116 subtests with three CUDA skips. This run overlaps the integration tests. |

The [integration tests](../rust/tests/test_dev.py) check that the Rust
selection prevents a Warp launch of a DarcyWarp kernel. They cover heads,
accepted face flows, residuals, the analytical head response to a point
source and its transpose, UZF1, LAK3 and SFR2. They also check implicit
and explicit transport, transposes, mass transfer, advective paths, seeded
random walks, mixed-precision vector operations, strided views and graph
replay. The [development suite](../tests/) covers legacy output records,
native MF6 references, local refinement, heat, transport receipts, restart
and gradient identities. The suite also passed on the default Warp CPU path.

In a separate run, the main test process rejected any direct Warp launch
of a DarcyWarp kernel. It recorded 351 distinct forward kernel names and
16 transpose products. This count groups specializations by function name
and excludes child processes, Rust integration tests and regional runs.
The inventory establishes translation coverage. Numerical validation is
limited to the inputs and overloads actually exercised.

## Steady groundwater

The [field comparison](../tests/test_comparison_results.py) starts each
K-cycle solve from the DEM and compares the second solve to the saved MF6
field on active cells. The table gives maximum absolute head difference in
metres. The accepted limit is 0.0002 m. Each of the first five grids ran
all four field and boundary combinations.

| Grid | Variable T | Variable T with GHB | Uniform T | Uniform T with GHB |
| --- | ---: | ---: | ---: | ---: |
| 100 × 100 | 0.00003052 | 0.00009968 | 0.00003958 | 0.00006559 |
| 100 × 250 | 0.00008427 | 0.00003901 | 0.00003079 | 0.00005194 |
| 100 × 1,000 | 0.00003853 | 0.00003767 | 0.00003122 | 0.00002738 |
| 250 × 1,000 | 0.00005868 | 0.00006511 | 0.00006486 | 0.00005116 |
| 400 × 400 | 0.00003132 | 0.00008361 | 0.00003699 | 0.00007001 |
| 1,000 × 1,001 | — | 0.00006633 | — | — |

T denotes transmissivity. GHB denotes a general-head boundary. A dash
marks a combination that was not run. The solver and comparison tolerances
were unchanged. These tests compare accuracy, with no timing claim.

The [steady unconfined tests](../tests/test_2d_unconfined.py) start from
saved solver inputs and compare the converged result to a separate set
of MF6 fields. Their maximum absolute head tolerance is 0.001 m.

| Grid | Maximum absolute difference (m) | RMSE (m) |
| --- | ---: | ---: |
| 1,000 × 1,000 | 5.314e-6 | 2.732e-6 |
| 2,000 × 2,000 | 4.073e-6 | 1.821e-6 |
| 3,000 × 3,000 | 5.808e-6 | 1.814e-6 |

## Weekly transient groundwater

The [regional tests](../tests/test_unconfined_solvers_500x500.py) used
a newly generated MODFLOW 6.6.2 reference on a 500 × 500 unconfined
grid with 100 m square cells. Each calculation used one backward Euler
step per week for 52 weeks. The face comparison uses 497,503 faces at
each endpoint and divides the L2 norm of the flow difference by the
MF6 flow norm for that week. The maximum permitted ratio is 0.01.

| Nonlinear solver | Final head RMSE (m) | Worst weekly head RMSE (m) | Worst weekly relative L2 face-flow difference |
| --- | ---: | ---: | ---: |
| Picard with K-cycle | 3.303e-5 | 3.303e-5 | 1.85726e-6 |
| FAS | 5.61e-7 | 8.56e-7 | 3.24178e-8 |
| Semismooth Newton with K-cycle | 5.61e-7 | 8.56e-7 | 3.24424e-8 |

FAS and semismooth Newton remain experimental on dev. Both completed
every step without a retry, fallback or forced acceptance. The absolute
budget discrepancy for each of their weekly steps was below 0.1%.
The head errors agree to the precision reported by the tests.

Picard passed strict convergence and the existing production acceptance
checks. Its greatest absolute head difference was 0.0001171 m. The
cumulative water-balance discrepancy was 0.0002000% and the largest
weekly discrepancy was 0.0004411%. These percentages describe internal
water balance.

The separate Picard runtime target of 30 s was missed. Picard took 489 s,
FAS took 609 s and semismooth Newton took 1,887 s on this host. Other tests
were running concurrently. These results do not measure speed relative to
MF6 or the dedicated Rayon solver.

### Signed storage rates

MF6 reports release to the aquifer in cubic metres per day. The 2D
solver reports accumulation per unit area in metres per day. The
[replay analysis](../working_tests/run_transient_unconfined_replay_analysis.py)
now multiplies the latter by the negative cell area before comparison.
The [regression test](../tests/test_storage_replay.py) checks both signs,
the split between yield and specific storage, a fixed-head cell and
a period with zero reference flow.

For Picard, the following ratios use the L2 norm of the difference
divided by the L2 norm of the corresponding MF6 rates. The full-series
column combines all cell and time indices before computing the ratio.

| MF6 storage term | Full series | Worst week |
| --- | ---: | ---: |
| STO-SY | 8.2040e-5 | 3.9612e-4 |
| STO-SS | 8.6878e-5 | 4.0690e-4 |
| Sum | 8.2095e-5 | 3.9602e-4 |

Week 13 had the largest relative error in all three comparisons. The
replay analysis separately reproduced the combined ratio using the
248,502 active, non-fixed cells in each week. The maximum absolute
cell-level rate difference was 0.004814 m³/day.

## Reproduce the checks

Use the [installation guide](rust_cpu.md), place the pinned MF6 executable
on `PATH` and run these commands from the repository root. The regional
comparisons write several GB of reference data. The final two commands
select the steady field combinations in the first table.

```bash
bash rust/check.sh
bash rust/check-dev.sh -m 'not regional_parity'
bash rust/check-dev.sh -m regional_parity
WARP_TRUTH_CASES=100x100,100x250,100x1000,250x1000,400x400 \
  WARP_TRUTH_VARIANTS=all bash rust/check-dev.sh -k warp_heads_within_tolerance
WARP_TRUTH_CASES=1000x1001 bash rust/check-dev.sh -k warp_heads_within_tolerance
```

After the Picard comparison, run the following in the directory containing
its `warp_transient_heads.npz` and the native `mf6_storage_budget_terms.npz`
to reproduce the storage table. The 10,000 m² factor is specific to this grid.

```python
import numpy as np

terms = [("sy_", "record_sto_sy"), ("ss_", "record_sto_ss"), ("", "storage_total")]
with np.load("warp_transient_heads.npz") as dw, np.load("mf6_storage_budget_terms.npz") as mf:
    assert float(dw["dt"]) == float(mf["dt_days"]) == 7
    for prefix, record in terms:
        release = -10_000 * dw[prefix + "storage_terms_per_period"]
        native = mf[record + "_per_period"]
        assert release.shape == native.shape == (52, 500, 500)
        error = (release - native).reshape(52, -1)
        reference = native.reshape(52, -1)
        weekly = np.linalg.norm(error, axis=1) / np.linalg.norm(reference, axis=1)
        full = np.linalg.norm(error) / np.linalg.norm(reference)
        print(record, full, weekly.max(), weekly.argmax() + 1)
```
