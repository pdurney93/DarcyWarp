# Confined and transient CPU solvers

For the tested FP64 CPU grids, use V-cycle preconditioned flexible CG
(V-FCG) for the 2D five-point operator and the packed Galerkin V-cycle
for layered NPF. These are the new automatic choices on eligible grids.
Explicit solver controls and GPU choices are preserved. See the
[2D settings](../../../docs/rust_cpu.md) and
[layered layout rules](../../../docs/3D_CARTESIAN_NPF.md) for exclusions.

## 2D solves

The [driver](../../../rust/bench_storage.py) uses square 100 m cells, a
seeded high-contrast conductivity field (`ugly_t`, seed 42), 100 m
thickness, heads of 26 and 20 m on the west and east boundaries and
a sinusoidal perturbation to the linear initial head. The confined
top is 10 m and the convertible top is 45 m. For the steady solve,
recharge is 0.0001 m/day. The transient rows include **all three steps**
of 1, 7 and 30 days at 0.0001, −0.00005 and 0.00015 m/day respectively.
Each step starts from its own solver's previous accepted head.
Specific storage is 1e−5 per metre. Specific yield is 0.15 for the
convertible layer and zero for the confined layer.

Times are medians of three runs following a full warm-up. The order
alternates. The API columns sum time in `model.solve` on newly built
models, excluding model construction and separate recharge updates.
The standalone Rust executable reports `solve_s`, including solver setup,
worker startup and internal water checks, excluding archive I/O.
The additional common water check is untimed. The numbers after API and
`dw` give Rust worker counts. Warp uses CPU kernels.

| Model | Grid cells | Warp V-FCG (s) | Rust API 1 (s) | Rust API 4 (s) | dw 1 (s) | dw 4 (s) | Warp / dw 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Steady confined](confined.json) | 62,500 | 0.187 | 0.071 | 0.044 | 0.078 | 0.060 | 3.14× |
| Steady confined | 250,000 | 0.851 | 0.401 | 0.179 | 0.400 | 0.204 | 4.17× |
| Steady confined | 1,000,000 | 3.484 | 1.857 | 0.887 | 1.875 | 0.829 | 4.20× |
| [Transient confined](confined-sto.json) | 62,500 | 0.544 | 0.209 | 0.143 | 0.213 | 0.157 | 3.48× |
| Transient confined | 250,000 | 2.182 | 1.086 | 0.490 | 1.100 | 0.558 | 3.91× |
| Transient confined | 1,000,000 | 8.921 | 4.696 | 1.809 | 5.231 | 2.030 | 4.39× |
| [Transient unconfined](convertible-sto.json) | 62,500 | 0.518 | 0.256 | 0.237 | 0.232 | 0.165 | 3.13× |
| Transient unconfined | 250,000 | 2.011 | 1.323 | 0.766 | 0.955 | 0.502 | 4.01× |
| Transient unconfined | 1,000,000 | 7.305 | 4.618 | 3.013 | 4.142 | 2.022 | 3.61× |

All 135 timed runs passed. Confined heads matched bit for bit across
implementations and thread counts at every step. For transient unconfined
flow the API heads also matched bit for bit. The executable differed from
Warp by at most 3.20e−11 m. The independent check reconstructs harmonic
face fluxes, exact storage change and recharge on each accepted state.
It requires unchanged prescribed heads, a head-equivalent cell residual
below 1e−6 m and an absolute budget discrepancy below 1e−4%. The highest
discrepancy across sizes was 1.66e−6%. This convertible benchmark stays
between the top and bottom of the aquifer.

The final implementation in `ee6d9da` also fixes storage removal when a
low-level workspace is reused across transient and steady calls. After
rebuilding, all 27 runs spanning the nine models on Warp, the four-worker
Rust API and the four-worker executable reproduced their recorded head
digests at every step. The [2D regression tests](../../../rust/tests/test_warp_v_fcg.py)
compare reused and fresh workspaces, verify accepted storage rates for
transport and check general-head exchange against an analytical result.

A separate [52-week replay](weekly.json) of an existing 500 × 500
unconfined MF6 history, with seven-day periods and specific yield 0.1,
passed the standalone checks. The largest head difference was 8.41e−6 m.
This replay ran alongside other tests and is excluded from timing comparisons.

### Alternative algorithms

The 250 × 250 controls use the same forcing, initial heads and external
checks. Entries are seconds per complete case. A dash marks an omitted
control. The final column repeats the four-worker API time from the
main series. Rust K and PCG also used four workers.

| Model | Warp PCG | Warp classic K | Warp fast K | Warp V-FCG | Rust PCG | Rust classic K | Rust V-FCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Steady confined](controls-confined.json) | 5.642 | 2.824 | 3.793 | 0.200 | 5.627 | 0.300 | 0.044 |
| [Transient confined](controls-confined-sto.json) | — | 8.241 | 7.790 | 0.520 | — | 1.124 | 0.143 |
| [Transient unconfined](controls-convertible-sto.json) | — | 12.371 | — | 0.533 | — | 2.084 | 0.237 |

The confined V and K runs share a relative residual tolerance of 1e−11
and absolute floor of 1e−9. In a pilot the K-cycle stalled near
1.06e−10 on the 30-day step with a floor of 1e−10. The common floor
keeps the comparison reproducible. The external water and reference
checks were unchanged. PCG is a steady confined control here.

## Independent MODFLOW 6 comparison

The [2D checker](../../../rust/check_storage.py) runs MF6 6.6.2 with native
SIMPLE closure and with stricter closure. Both allow 200 outer and 2,000
inner iterations. Strict uses outer and inner head tolerances of 1e−6
and 1e−8 m and a STRICT residual of 1e−7. Each grid was checked separately
against a Rust API run whose head digests match the timed Warp and Rust
API runs. The table gives the worst step for each metric on the
1,000 × 1,000 grid. Relative L2 error is the norm of the difference
divided by the norm of the MF6 field. The flow check covers 1,996,002
unique faces touching a free cell per step using signed `FLOW-JA-FACE`.
Storage compares the combined `STO-SS` and applicable `STO-SY` terms.

| Model | Max vs native MF6 (mm) | Max vs strict MF6 (mm) | Relative face flow L2 vs strict | Relative storage L2 vs strict | Worst DW budget discrepancy (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Steady confined | 0.668 | 5.58e-06 | 2.44e-10 | — | 1.76e-13 |
| Transient confined | 0.611 | 3.99e-06 | 1.44e-09 | 1.4e-09 | 1.32e-09 |
| Transient unconfined | 0.08 | 4.3e-06 | 1.02e-08 | 1.28e-08 | 2.39e-08 |

For context, the million-cell MF6 engine times were 21.99 / 35.69 s
(steady confined), 25.81 / 47.59 s (transient confined) and 9.20 / 19.08 s
(transient unconfined), with native / strict closure. These are individual
validation runs including MF6 output files, with other validation work
on the host. The timing ratios above use only the DW runs.

## Four-layer objective and gradient

The [paired benchmark](../../../working_tests/benchmark_rust_cpu.py) uses
4 × 192 × 320 cells (245,760 total, 158,608 free), anisotropic
conductivity, a masked strip, fixed ends and general heads. The mixed
case has a convertible top layer over three confined layers. Transient
sources are 0.0002, −0.001 and 0.0006 m³/day per free top-layer cell
for 1, 7 and 30 days. Each timing includes a conductivity update, all
forward steps with independent acceptance, the final objective and a
reverse solve for conductivity, source and general-head conductance.
The last step treats the preceding heads as fixed. A separate
[finite-difference test](../../../rust/tests/test_cpu_defaults.py)
checks the reverse chain through all three mixed-layer steps for
initial heads, specific storage and specific yield on both backends.

| Model | Warp dense K (s) | Warp dense V (s) | Warp packed V (s) | Rust packed 4 (s) | Median paired speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Steady confined](layered-confined.json) | 14.975 | 21.720 | 2.161 | 0.574 | 3.76× |
| [Transient confined](layered-confined-sto.json) | 34.904 | 44.227 | 5.184 | 1.837 | 2.82× |
| [Transient mixed](layered-convertible-sto.json) | 21.427 | 20.392 | 10.123 | 4.667 | 2.17× |

Each column shows a median of three warm runs after a cold pair, without
initial construction. The speedup is the median of the three Warp/Rust
ratios for paired packed solves. Dense controls ran during other validation
work and give approximate comparisons. Dense K beat dense V on the two
confined examples. Packing made the larger difference. Dense K is still
available for grids where packing is unsuitable.

Across these pairs the maximum free-head difference was 4.29e−12 m or
less and the maximum relative gradient difference was 6.04e−11 or less.
The limits were 1e−7 m and 1e−5 respectively. The cold pairs also passed
a source tangent/adjoint dot-product test at 1e−8. The timed Warp
linearization used a relative tolerance of 1e−12. Each case also passed
a separate check of automatic layout selection at the usual 1e−11
adjoint tolerance. The JSON files include these checks under `auto`.

### How much does the reference tolerance matter?

The [layered MF6 check](../../../rust/check_layered_storage.py) uses a
smaller 4 × 48 × 64 grid (7,688 free). It covers steady confined flow
and both transient cases over three seven-day periods with the same
source magnitudes as above. Both DW backends passed independent water
checks. With native SIMPLE tolerances, MF6 reported convergence in all
three cases but missed the tighter independent water check. With outer
and inner tolerances of 1e−10 and 1e−11 m and a STRICT residual of 1e−10,
all three MF6 runs passed. Both settings use extended iteration limits
and the mixed model uses BICGSTAB. [Full per-step results](mf6-layered.json)
include MF6 budget, source and boundary checks.

| Case | Max head difference, native (mm) | Max storage relative L2, native | Max sum of absolute storage differences / gross flow, native | Max head difference, strict (m) | Max storage relative L2, strict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Steady confined | 0.551 | — | — | 1.02e−10 | — |
| Transient confined | 3.178 | 13.75% | 0.00443% | 2.13e−10 | 1.07e−8 |
| Transient mixed | 2.332 | 3.33% | 0.395% | 2.82e−10 | 5.61e−9 |

The confined storage signal was small on step three. Absolute differences
summed to 0.00225 m³/day against 50.84 m³/day of gross flow. For mixed
layers the largest fraction was on step one, 0.277 m³/day against
70.21 m³/day. The two storage columns use different denominators and
their maxima can occur on different steps. The strict comparison brought
relative face-flow differences below 5.27e−10. These checks quantify
numerical agreement at the chosen resolutions. They do not estimate
recharge or parameter uncertainty.

### Single-layer NPF

The [single-layer NPF control](plane-confined-sto.json) uses the same
transient confined objective and gradient on 1 × 352 × 512 cells
(62,754 free). The automatic packed V path took 1.577 s on Warp
and 0.650 s on four Rust workers. The dense K and dense V controls
on Warp took about 48.3 and 34.9 s respectively during other CPU
work. Reproduce by omitting `--layered` in the 3D command below and
selecting `--automatic`, `--warp-cycle k` or `--warp-cycle v`.

## Reproduction

Linux, AMD EPYC 9V74, four-CPU quota, Rust 1.100.1 release, Python 3.12.14,
Warp 1.17.0, NumPy 2.3.1, SciPy 1.17.0, FP64. Install the official
Linux build of MF6 6.6.2 on
`PATH` and build the extension and executable from this checkout.
Run from the repository root with enough temporary space for the MF6
head and cell-budget files.

```bash
python -m pip install -e '.[test]' matplotlib
python -m pip install --no-deps ./rust/dw-python
cargo build --manifest-path rust/Cargo.toml --release --locked -p dw-cli
export DARCY_FLOAT=float64 WARP_DEVICE=cpu DARCYWARP_PREP=rust
export DARCYWARP_CPU_BACKEND=warp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for problem in confined confined-sto convertible-sto
do
  for n in 250 500 1000
  do
    python -m rust.bench_storage --size "$n" --case "$problem" \
      --profiles warp-v rust-1 rust-4 dw-1 dw-4 --repeat 3 --automatic --mf6 \
      --output "$problem-$n.json"
  done
  python -m rust.bench_storage --size 250 --case "$problem" \
    --profiles warp-v warp-fast warp-k rust-k warp-pcg rust-pcg \
    --repeat 3 --output "controls-$problem.json"
done

python -m working_tests.benchmark_rust_cpu --layered --threads 4 --repeats 3 \
  --warp-adjoint-rtol 1e-12 --confined --transient --output layered.json
python -m rust.check_layered_storage --output mf6-layered.json
```

For steady confined layers omit `--transient`. For transient mixed layers
omit `--confined`. The default benchmark requests packed V explicitly.
Add `--warp-cycle k` or `--warp-cycle v` for the dense controls. To check
implicit selection, omit the cycle and tolerance switches and add
`--automatic --repeats 1`. Use a distinct output name for each run.
