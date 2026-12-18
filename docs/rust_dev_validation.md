# Rust CPU verification against dev

This record covers the numerical kernels used by the DarcyWarp development
API at [upstream commit 198deed](https://github.com/Lincoln-Environmental/DarcyWarp/commit/198deedcbc187e7b2cdd0c50cd2d2a4c224f86ff).
It does not extend the dedicated `dw-core` timing results to these solvers.

The test host ran Linux x86-64, Python 3.12.14, Rust 1.100.1, Warp 1.17.0
and MODFLOW 6.6.2. The MF6 executable had SHA-256
`9acdb07cae589555355b5d25b5ec1a7af7a0127ff95339ee14971ec7df6641ab`.
The numerical runs used FP64 unless a case selected a mixed or single
precision path. CUDA was unavailable.

## Coverage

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
