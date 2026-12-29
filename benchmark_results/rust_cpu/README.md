# Rust CPU qualification

[Hāwea](hawea/README.md) covers all 1,807 steps with prescribed-stage streams,
independent groundwater and routing checks, and timings against MODFLOW 6.
The [warm start comparison](hawea/WARM_START.md) measures the effect of
retaining dry transient heads on the native layered solver.

The [efficiency audit](efficiency/README.md) compares native solves, K updates,
peak memory and adjoints against `6361c08`. It includes separate MF6 native
and strict closure checks and the higher-datum convergence limit.

[Confined and transient CPU results](storage/README.md) cover the 2D and
layered defaults, storage budgets, MF6 comparisons and gradient checks.

[Warp CPU versus Rust CPU](warp_comparison/README.md) compares the 2D
solvers through one million cells and a four-layer calibration step.

[Native CPU results and audit fixes](review/results.md) cover the current
CLI default, physical flow checks, general heads and high-contrast tests.

The [CPU performance audit](audit.md) compares the revised solver against
`f3e6229` and measures 1, 2 and 4 threads with independent acceptance
enabled. The results below describe earlier revisions.

The [implementation guide](../../docs/rust_cpu.md) covers installation and
the numerical APIs. The [plan](../../docs/rust_cpu_plan.md) sets the checks.
These are CPU results from an AMD EPYC 9V74 with a four-core quota, FP64 and
one BLAS thread. See [versions, digests and affinity](environment.json).
The code was developed from public integrated hydrology commit `4c89380`.
The earlier measurements were collected during development of `9620ce7`. The
changes to transient channel branch selection do not affect the steady
strip cases or the Freyberg model without channel storage.

## Rust initialisation and repeat updates

The [setup measurements](initialization.json) compare the previous Rust
backend at `3e3f9a2` with `4365089`. The same single-threaded Python driver
built a 5 × 128 × 128 model with 80,114 active cells, 14,322 drains and
nonuniform K. Each timing is a median of 11 calls after one warmup.
The before and after runs were sequential on the same host. Treat the
ratios as workload-specific measurements.

| Operation | Previous Rust backend | New Rust backend | Time ratio |
| --- | ---: | ---: | ---: |
| Construct solver and build model | 22.05 ms | 16.25 ms | 1.36× |
| Replace cell RHS, initial heads and recharge | 6.90 ms | 0.49 ms | 14.18× |
| Native solve starting at equilibrium | 35.77 ms | 12.06 ms | 2.97× |

The equilibrium run checks constant active heads and zero Krylov iterations.
It measures setup, physical evaluation, checks and output handling with
`acceptance_mode="native"`. The update test replaces arrays with identical
values to isolate validation and ownership costs. Neither test measures
calibration speed. To reproduce the baseline, run the same
[driver](../../working_tests/benchmark_rust_setup.py) against each matching
Python checkout and rebuilt wheel.

The [repeat of the independently checked 35% strip](strip-initialization.json)
used ten alternating pairs with changed K and one CPU thread. Median
objective and gradient times were 0.188 s in Rust and 0.561 s in Warp CPU.
The median of paired speedups was 3.05× (bootstrap 95% interval 2.88–3.11×).
The earlier Rust median on this case was also 0.188 s. The measured benefit
of this change is concentrated in construction and repeated field updates.
Maximum warm head and relative gradient differences from Warp were
5.51e−14 m and 6.16e−12, respectively.

Both 5 × 32 × 32 histories produced identical head arrays at every step
with `Model::march` and the independent per-step driver. Over 20 weekly
steps, maximum differences against MODFLOW 6.6.2 were 5.48e−9 m for
confined flow and 1.04e−12 m for convertible flow. The Freyberg rerun gave
a maximum head difference of 5.11e−11 m and relative gradient difference
of 5.43e−10 or less against Warp. The four centred directional checks
remained within 6.09e−9 relative error.

## Time to a checked objective and gradient

Each pair uses the same changed K field, initial heads, head residuals,
weights and observation support. The timed section includes updating K,
solving, independent acceptance, binding derivatives, evaluating the loss
and returning conductivity, source and GHB conductance gradients. The
comparison is with the packed Warp CPU K-cycle implementation. Other CPU
algorithms can have different crossovers.

| Generated 35% strip | Rust threads | Rust median | Warp CPU median | Median paired speedup | Bootstrap 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1 × 352 × 512](strip-1.json) | 1 | 0.188 s | 0.551 s | 2.94× | 2.79–3.01× |
| [1 × 1,424 × 1,458](regional-2.json) | 2 | 3.404 s | 8.856 s | 2.58× | 2.47–2.71× |

Each row uses ten alternating warm pairs following one cold evaluation.
The interval resamples those paired ratios and only reflects variability
within that run. The JSON includes construction time, first use, individual
phase times, iterations, peak process RSS in KiB for both models combined,
p90 and numerical comparisons. The independent audit is included in
`forward`. Cold construction and the extra dot test are outside `total`.

Across the reported pairs and their cold evaluations, the maximum absolute
head difference was 1.71e−13 m, maximum relative gradient difference
9.97e−12, maximum Rust relative imbalance 2.72e−11 and maximum Rust tangent
versus adjoint dot error 5.49e−11. The [additional cases](additional-cases.json)
cover 100%, 75%, 50% and 25% occupancy and confined and mixed three-layer
grids. These short runs check correctness.

Before packing rows by colour and switching to the independent matrix-free
steady checker, the preliminary [small](strip-preliminary.json) and
[large](regional-preliminary.json) runs measured 2.19× and 1.35× respectively.
The large case missed the planned 2× target at that point. Several changes
were made together, so the difference cannot be assigned to a single change.

The small grid also took [0.194 s with two threads](strip-2.json) and
[0.200 s with four](strip-4.json). Short three-pair runs on the larger grid
took [3.890 s with one](regional-1.json) and
[3.295 s with four](regional-4.json). Start with one thread for smaller
models and try two for large grids. Sweep threads again on the target host.
The larger strip is synthetic. The issued Canterbury 250 m archive and a
CUDA device were unavailable. Neither a field-scale Canterbury result nor
a same-host GPU speed ratio can be inferred from this table.

## Transient groundwater and coupling

* The [20-week benchmark](weekly-large.json) accepted 20 of 20 independently
  audited steps for each 5 × 500 × 500 model. With two Rust threads, the
  confined history took 77.47 s and the convertible one 175.32 s, including
  host updates and per-step independent checks. These measurements overlapped
  another workload. The archived CUDA benchmark uses a different timing
  boundary.
* The same forcing pattern on [5 × 32 × 32 models](weekly-mf6.json) was
  replayed by MODFLOW 6.6.2. Maximum absolute head errors were 5.48e−9 m
  or less for confined flow and 1.04e−12 m or less for convertible flow.
* [Native tests](../../rust/dw-core/tests/flow.rs) include a six-hour
  12.00 to 11.70 m storage case and prescribed-head exchange. The hierarchy
  test verifies the fine operator, Galerkin coarse matrices, symmetry and
  positive quadratic forms on masked grids. [Python tests](../../rust/tests/test_backend.py)
  cover clean builds, one to four threads, stale state, failed solves,
  nonlinear stress and flux derivatives, variable steps, channel history,
  checkpoint replay, near-dry rewetting and a delayed recharge gradient
  through the land and groundwater models.
* The [seven coupled cases](coupled.json) accepted 98 intervals with no
  timestep retries. The largest absolute interval water-balance residual
  was 7.60e−10 m³ or less. The comparisons include local runoff, subgrid routing, dry conditions,
  channel storage, head-dependent delivery, checkpoint restart and seeded
  paired uncertainty scenarios. The live [MF6 stress replay](../../tests/integrated/test_replay.py)
  feeds the accepted recharge, well and runoff volumes to a separate model
  at matched times for two starting heads. That executable verifies the
  groundwater and stream response. The land processes are checked separately
  with the original implementation and the individual water ledgers.

An additional coupled regression uses a delay of 0.08 days, irrigation
efficiency 0.5 and crop coefficient 0.65. With the initial relative
groundwater tolerance of 1e−11 the largest interval residual was
1.43e−8 m³. Requiring 1e−12 unconditionally made some low-flow intervals
stall. The integrated driver now seeks 1e−12 with extra Newton iterations
when representable, retaining the same 1e−11 independent acceptance
criterion as the reference. The maximum residual in the faster-drainage
case fell to 1.22e−11 m³ or less. The regression retains its original
absolute check of 1e−8 m³.

## Freyberg calibration

The public 10% experiment uses 2,118 active cells, 6,354 latent parameters,
212 sites and 636 observations at months 1, 3 and 6. The
[derivative check](freyberg-gradient.json) also includes four regional
shifts, including recharge. At the same input, maximum head difference
was 5.11e−11 m and relative full-gradient difference was 5.43e−10 or less.
The largest relative centred-difference error across the four tested
directions and both step lengths was 6.09e−9.

For the [fixed-start MAP experiment](fit.json), both solvers reached
the reference target of 20% of the starting objective in five accepted
L-BFGS-B iterations and seven evaluations. The final losses were
1665.75290863 in Rust and 1665.75290823 in Warp. Relative parameter
difference was 2.70e−11. Timed from the warmed optimizer call through its
return, Rust took 1.203 s and Warp CPU 10.288 s, **8.55×** for this one fit.
Independent 25-period MF6 replays then gave a held-out head RMS difference
of 0.00258 mm or less. A [preliminary timing](fit-during-tests.json)
overlapped tests and is retained separately. This short fit measures time
to the specified target, without requiring optimizer convergence.

### Paired randomised maximum likelihood fits

[32 Rust fits](rust-rml.json) and [32 Warp fits](warp-rml.json) used
the same public rank-160 pilot, prior draws and noise, two workers, one
solver thread per worker and eight L-BFGS-B updates per member. Both sets
required 294 objective evaluations. The largest relative difference in a
final parameter vector was 7.07e−9 and in a final objective was 1.97e−9
or less. Wall times of 28.82 s and 245.11 s include worker startup and
exclude preparing the archived MAP and sketch, forecasting and scoring.
The two runs saw different concurrent workloads. Use the isolated MAP
experiment for a timing comparison. Throughput fields describe completed
fixed-budget fits, without certification of posterior quality.

The [forecast record](forecasts.json) reports independent MF6 simulations
of those parameter vectors through month 24. Held-out mean-head RMSE was
2.003 mm, CRPS 1.420 mm and mean width of the 80% interval 11.092 mm.
Coverage was 99.01%, well above nominal. Median absolute errors in the
inferred K and storage fields remained about 22% and 42%. Solver agreement
and small head errors leave substantial parameter uncertainty.

| MF6 replay comparison | Worst 10th or 90th percentile difference, all months | Months 7–24 | 0.1 mm all-period check |
| --- | ---: | ---: | --- |
| Rust versus shipped archive, original settings | 0.09906 mm | 0.03121 mm | Pass |
| Rust versus fresh Warp fits, original settings | 0.15234 mm | 0.04957 mm | Fail |
| Paired, depth tolerance alone tightened | 0.15107 mm | 0.04385 mm | Fail |
| Paired, depth and groundwater tolerances tightened | 0.00000189 mm | 0.00000189 mm | Pass |

The largest original discrepancy was in the initial steady period. The
[preliminary run](preliminary-forecasts.json) also exceeded the archive
threshold there. The paired diagnostic keeps the fitted vectors fixed and
changes only the independent simulator's convergence settings, in temporary
copies. Tightening SFR depth to 1e−10 alone left the discrepancy.
Additionally setting IMS outer and inner head tolerances to 1e−10 and
1e−11, residual tolerance to 1e−8 and iteration ceilings to 300 reduced the
largest individual head difference to 3.17e−9 m or less. This is evidence
that the original replay is sensitive to numerical stopping. The original
all-period failures remain recorded.

## Verification runs

The repository CPU suite passed 179 tests and 745 subtests. It skipped
30 CUDA tests and excluded five regional cases. The focused run at
`4365089` passed 11 Rust tests and 79 Python tests with 116 subtests.
Three CUDA tests skipped. The [setup tests](../../rust/tests/test_initialization.py)
compare intermediate terrain fields and map transposes, exercise duplicate
boundary stresses and verify rollback after a rejected schedule. These
suites overlap. The focused script also runs rustfmt, Clippy, an independent
Cargo executable and a build of the Python extension.

## Reproduce

From the checkout, activate a virtual environment, install Rust with Clippy
and rustfmt, and put the MODFLOW 6.6.2 executable on PATH. Run the checks
with the following commands. The shell script builds the local extension.

```bash
python -m pip install -e '.[test]' pyemu
export PYTHONPATH="$PWD:$PWD/tests:$PWD/working_tests:$PWD/benchmark_results"
export OPENBLAS_NUM_THREADS=1 DARCY_FLOAT=float64 DARCYWARP_TEST_CPU_ONLY=1
./rust/check.sh
python -m pytest -q -ra tests -m 'not regional_parity'
python -m working_tests.benchmark_rust_setup --output setup.json
python -m working_tests.benchmark_rust_cpu --threads 1 --output strip.json
python -m working_tests.benchmark_rust_cpu --regional --threads 2 --output regional.json
python -m working_tests.validate_rust_history --size 32 --mf6 "$(command -v mf6)" --output history
python -m working_tests.validate_rust_history --size 500 --threads 2
```

With the independently issued archive, set `CANTERBURY_FORWARD` to its
path. Run `CANTERBURY_LAYOUT=dense python -m working_tests.benchmark_npf_canterbury`
and then `CANTERBURY_LAYOUT=rust CANTERBURY_DENSE_HEAD=canterbury_dense.npy python -m working_tests.benchmark_npf_canterbury`.
The loader checks the original digest. Only generated data were used to
exercise that adapter here.

Use fresh working directories for the public Freyberg runs. The fetcher
checks the public model files against a pinned pyemu revision.

```bash
repo=$PWD
scratch=$(mktemp -d)
cd "$scratch"
python -m freyberg.fetch
(cd model && mf6)
cp "$repo/benchmark_results/freyberg/results/freyberg.dw" frey.dw
python -m working_tests.validate_rust_freyberg
python -m working_tests.benchmark_rust_fit --output fit.json
for backend in warp rust
do
    mkdir "$backend"
    cp -R model frey.dw "$backend/"
    (cd "$backend" && python -m working_tests.benchmark_rust_rml --backend "$backend" --workers 2)
done
cd rust
python -m working_tests.score_rust_rml --paired ../warp --output forecasts.json --gate paired
```

The default `--gate all` fails if any reported all-period comparison exceeds
0.1 mm. The explicit `--gate paired` checks the tighter paired simulation
for all periods, the original held-out intervals and the matched fit
parameters and costs. Both modes print the full results and identify any
failed original comparisons.

## Steady regional drain switches

[Six release receipts](regional.json) from [1738c7a](https://github.com/pdurney93/DarcyWarp/commit/1738c7a6328bb46dba625d843dc304feac588d93)
cover the six previous Rust failures in [the CUDA comparison](../cuda_reference/gtx1050.json).
All used matching DEM hashes, a single i7-8750H thread, packed FP64
FGMRES(24), the strict profile, at most 400 iterations per correction
and at most 80 Newton steps. All six passed independent physical and
local balance tests without a sparse solver. Two passed the original
MF6 head gates. Four required the existing tighter MF6 diagnostic for
head-only misses. The gates remained 5 mm maximum and 0.1 mm RMS.
These are single qualification runs on a laptop also used for other
development. Solve time excludes assembly, import, retrieval and audit.

| Model | Solve s | Newton / Krylov | Original max mm | Tight max mm | Accepted RMS mm |
|---|---:|---:|---:|---:|---:|
| 1601 | 7.11 | 16 / 132 | 1.609 | — | 0.02843 |
| 1403 | 11.71 | 18 / 186 | 8.373 | 0.0000817 | 3.65e-7 |
| 1407 | 14.71 | 16 / 163 | 2.605 | — | 0.07818 |
| 1401 / 1402 | 20.38 | 15 / 127 | 5.580 | 0.0000130 | 5.71e-8 |
| 1408 | 35.31 | 19 / 201 | 25.908 | 0.000154 | 6.37e-6 |
| 1809 | 161.69 | 32 / 1007 | 27.441 | 0.003243 | 8.66e-5 |

Only 1408 had an exact unforced dry zero equation. Its fluxes and slopes
were checked again at the bottom datum. Derivatives at that singular
endpoint are explicitly unavailable. See the [numerical safeguards](../../docs/rust_cpu.md#steady-drain-switches-in-the-layered-rust-solver).

The one-sided initial derivative fixed the initial grounding failure
but did not resolve the later FGMRES stalls. Row scaling alone still
exhausted 400 iterations on 1809. Constant interpolation of unequal
directional slopes also stalled. Weighted interpolation let an earlier
candidate converge in 3,192 iterations. Extra colour sweeps reduced
that to 1,007 with the same Newton count and tight head maximum. Timings
during development had different thermal and CPU loads. The failed
original solves have no meaningful speed ratio.

Use MF6 6.6.2, rebuild the Rust extension, and follow the regional setup,
native and tight stages in [the CUDA guide](../../docs/cuda_reference.md).
Then run the following with a fresh label.

```sh
python "$regional" solve "$work" $cases --profile rust --label nativecpu
python "$regional" audit "$work" $cases --profile rust --label nativecpu
```

The per-model environment receipt fingerprints the loaded extension
separately from the source checkout. The historical Rust controls have
no extension fingerprint. This subset does not qualify the full corpus.

## Three more DEM starts

[Individual receipts](regional_extended.json) include the clean revision,
binary hash, original and tight MF6 comparisons, timings and failures.
The table reports single release runs on the same i7-8750H during
development. The solve column covers the native solve alone. Numerical
time adds setup and retrieval. Neither includes independent verification.

| Model | Active | Newton / Krylov | Solve s | Numerical s | Original max mm | Tight max mm |
|---|---:|---:|---:|---:|---:|---:|
| 1606 | 1,977,683 | 33 / 860 | 339.53 | 346.19 | 10.044 | 0.005053 |
| 1805 | 646,274 | 30 / 502 | 68.44 | 71.33 | 22.442 | 0.0000156 |
| 1807, paired | 1,121,010 | 26 / 513 | 91.34 | 94.74 | 12.162 | 0.006786 |

All three missed only the original head maximum and RMS gates. All
passed the existing tight-reference adjudication. Prescribed heads
take precedence over coincident package entries. The archived starting
array, including its fixed rows, is hashed before applying CHDs.

Use the same commands with `--profile rust` for 1606 and 1805.
The earlier 1805 endpoint missed one cell's local flow tolerance.
The prescribed-head component check now requires another unshifted
correction. On 1807 use `--profile rust-pair` and keep the
[two-part output](../../docs/rust_cpu.md#optional-two-part-heads-for-shallow-saturated-cells).
The strict independent physical RMS was 1.141e-13 with both terms
and 1.819e-10 after rounding. The latter failed local balance.
The separate MF6 comparison uses HDS and cannot certify strict local
closure. Ordinary 1807 remains unqualified. No solver profile or
acceptance threshold was relaxed.

## Paired DEM solves and dry heads

The [paired results](regional_paired.json) include earlier failures,
source tree IDs, measured binary hashes and both MF6 references.
These are additional single CPU trials. Run the regional commands
above with `--profile rust-pair`. Only the full two-part checkpoint
passes the strict independent flow test on both models.

| Model | Newton / Krylov | Solve s | Numerical s | Original max mm | Tight max mm |
|---|---:|---:|---:|---:|---:|
| 1801 | 25 / 295 | 149.07 | 155.67 | 7.146 | 0.001418 |
| 1807 | 30 / 556 | 89.00 | 92.23 | 12.162 | 0.006786 |

Both HDS files passed all 31 gates against the tight reference after
head-only misses against the supplied IMS controls. This comparison
uses the existing regional allowances. It does not establish strict
local closure after reducing the heads to a single FP64 field.

On 1801 ordinary Newton stalled. Before bounding unforced trials,
the two-part solve balanced but chose a dry head 25.424 m below MF6
at zero-based cell (0, 1070, 755). A wet neighbour was below this
cell's bottom. Testing bottom and re-evaluating inflows recovered the
upper dry datum. The checkpoint then passed strict independent checks
but rounding to nearest closed flowing drains and failed regional
physical acceptance. Preserving the open side of 92 drain switches
in HDS passed that check. Both checkpoint fields remained bitwise
identical. The recorded nearest export failed and received no
head-only exception. See the [export convention](../../docs/rust_cpu.md#optional-two-part-heads-for-shallow-saturated-cells).

On 1807 the bounded trials cost four extra Newton corrections and
43 more Krylov steps. The maximum change in leading heads was
2.29e-12 m. No drain switch needed directed rounding there. The
runtime difference between the two 1807 trials cannot establish a
speedup. Ordinary Rust and CUDA defaults remain unchanged.

### Larger regional comparisons

[Four further DEM starts](regional_large.json) use the ordinary single-thread
Rust profile at `a40ecde`. Each passed independent physical acceptance.
Times are single observations on the i7-8750H. Numerical time includes setup
and solution retrieval and excludes the independent audit. Differences are
maximum absolute heads in millimetres over the aligned active cells.

| Region | Active cells | Newton / Krylov | Solve s | Numerical s | Original MF6 mm | Tight MF6 mm |
|---|---:|---:|---:|---:|---:|---:|
| 1604 | 1,712,335 | 25 / 288 | 199.65 | 212.30 | 4.316 | — |
| 1803 | 1,335,945 | 36 / 767 | 283.78 | 290.97 | 33.273 | 0.000308 |
| 1602 | 1,871,472 | 40 / 972 | 459.27 | 466.12 | 1.271 | — |
| 1404 | 2,012,852 | 26 / 559 | 329.20 | 339.65 | 21.175 | 0.001035 |

1604 and 1602 passed the original comparisons. The original head gates
failed on 1803 and 1404. Each passed the existing tight comparison
without a change to the DarcyWarp solution. Reproduce with the regional
commands above using `cases="1604 1803 1602 1404"` and `--profile rust`.

### Two larger drain planes from the DEM

[Results and gates](regional_recovery.json) at `bd7704e` use the archived
free-row DEM starts. Each ran once with one Rust thread while MF6
reference and compiler work shared the laptop. These are correctness
trials. Numerical time includes setup and retrieval. Independent
acceptance is separate. Both used iterative FGMRES and a packed point
V-cycle with no recovered step.

| Case | Active | Newton / Krylov | Solve s | Numerical s | Relative cell imbalance |
|---|---:|---:|---:|---:|---:|
| 1503 | 1,337,370 | 52 / 1,966 | 1,687.50 | 1,712.30 | 3.45e-12 |
| 1504 | 1,536,322 | 54 / 3,676 | 3,132.43 | 3,145.20 | 1.02e-14 |

1503 used `--profile rust`. The original comparison passed 28 of 30
gates, missing only the head gates (32.874289 mm maximum and
1.497546 mm RMS). Exactly the same HDS file passed all 30 gates
against MF6 6.6.2 with IMS DVCLOSE 1e-6, at 0.003351 mm maximum and
0.000284 mm RMS. The separate physical audit passed before comparison.

1504 used `--profile rust-pair --rust-max-cycles 2000` on the solve
stage. This raises the per-correction work budget for this trial only.
The compensated line search tests the exact perched endpoint. Both
checkpoint and rounded HDS passed independent balance, including 29
exact dry zero rows. No HDS drain adjustment was needed.

1504 passed 29 of 30 gates against the original MF6 reference.
The maximum aligned difference was 4.182150 mm (limit 5 mm). RMS was
0.202008 mm (limit 0.1 mm). The unchanged Rust HDS passed all 30
gates against the completed MF6 6.6.2 run with IMS DVCLOSE 1e-6.
Maximum aligned difference was 0.009356 mm and RMS was 0.000360 mm.
This tighter reference took 9,732.61 s, 263 outer iterations and
22,478 inner iterations. The saved solver timing excludes that work.
The audit used the original active rows, with no ungrounded component.
The verified DEM and solution hashes and both comparisons are retained.
Translation and operator construction for the final audit overlapped
the independent MF6 run. Reading heads and budgets waited for normal
termination. No separate translation audit at the native head was repeated.

Use the same regional driver with `--defer-comparison` on the solve
stage to run independently of MF6. Complete the audit stage with the
original reference first. Only head-only failures after independent
acceptance can be reassessed with the tighter control.
