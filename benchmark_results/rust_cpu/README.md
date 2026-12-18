# Rust CPU qualification

The [implementation guide](../../docs/rust_cpu.md) covers installation and
the numerical APIs. The [plan](../../docs/rust_cpu_plan.md) sets the checks.
These are CPU results from an AMD EPYC 9V74 with a four-core quota, FP64 and
one BLAS thread. See [versions, digests and affinity](environment.json).
The code was developed from public integrated hydrology commit `4c89380`.
Measurements were collected during development of `9620ce7`. The final
changes to transient channel branch selection do not affect the steady
strip cases or the Freyberg model without channel storage.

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
30 CUDA tests and excluded five regional cases. After the final coupled
tolerance change in `51c80e0`, the focused run passed seven Rust tests
and 51 Python tests with 116 subtests. Three CUDA tests skipped. These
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
