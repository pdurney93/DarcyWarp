# Warp CPU and Rust CPU with matched solver settings

For this million-cell steady problem, four-worker standalone Rust took
**2.65 s** and Warp CPU took **14.09 s** using the same V-FCG algorithm.
Warp's previous fast K-cycle took 127.22 s. The 3D calibration test
favoured a packed multigrid hierarchy with a different V-cycle.

## 2D unconfined flow

These are median solve times in seconds over three warm repetitions.
The [default runs](v-fcg.json) exercise each backend with no explicit
cycle or Picard settings, using the same initial heads, conductivity,
fixed heads and recharge. The two Rust paths use specified worker
counts. The standalone solver runs without Python.

| Grid cells | Warp V-FCG | Rust API, 1 | Rust API, 4 | Rust CLI, 1 | Rust CLI, 4 | Warp / CLI 4 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 62,500 | 0.797 | 0.345 | 0.246 | 0.307 | 0.203 | 3.93× |
| 250,000 | 3.337 | 1.570 | 0.826 | 1.395 | 0.682 | 4.89× |
| 1,000,000 | 14.087 | 7.379 | 3.454 | 6.284 | 2.646 | 5.32× |

The V-cycle uses transpose restriction, bilinear prolongation with the
same edge convention, two Chebyshev pre-sweeps, two in reverse order
after correction and 30 coarse PCG steps. Flexible conjugate gradients
restart when the operator changes. All 45 solves produced identical
FP64 heads within each size, including across implementations and
thread counts. The 250 × 250 grid took 7 outer iterations and 98 V-cycles,
the 500 × 500 grid took 7 and 104, and the 1,000 × 1,000 grid took 8 and 112.

The Python API performs Picard iteration and independent acceptance.
Warp uses Warp kernels throughout the inner solve. The Rust extension
keeps grid topology and scratch buffers in Rust across successive
linearisations and calls the native V-FCG loop. The Rust API check
rejects a run that falls back to generated kernels. On a separate
million-cell trial before this binding, the generated Rust path took
9.39 s with four workers.

With the input read and setup included, the million-cell medians to
heads in memory were 14.173 s for Warp, 3.539 s for the four-worker
Rust API and 2.813 s for the four-worker executable. Setup uses Rust
where available. A single Warp-only control with NumPy host preparation
took 15.306 s to solve and 15.569 s to heads, with identical output.

The final four-worker CLI times ranged from 2.57 to 2.73 s. An earlier
three-run comparison with explicit V-FCG settings measured 14.20 s
on Warp and 3.20 s on four Rust workers, a 4.44× ratio. Both series
are included in the data. Host load, build and memory effects can
shift the ratios. These timings apply to this CPU and problem family.

## 3D objective and gradient

The [layered benchmark](../../../working_tests/benchmark_rust_cpu.py)
uses 4 × 192 × 320 cells, 159,760 active and 158,608 free. It includes
a convertible top layer, anisotropic conductivity, a masked strip,
fixed ends, recharge and general heads. Each pair applies the same
conductivity change, solves NPF with independent acceptance and
computes a weighted head objective and gradients for conductivity,
sources and general-head conductance. The order alternates across
three warm pairs following one cold pair. Timings exclude initial
construction. Each phase is a separate median, so the columns can
differ slightly from the sum.

| Warp path | Forward incl. audit (s) | Reverse (s) | Total incl. K update (s) | Paired Rust 4 total (s) | Median paired speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Packed V](npf-packed.json) | 1.991 | 1.556 | 3.584 | 1.508 | 2.36× |
| [Dense K](npf-k.json) | 8.590 | 7.500 | 16.199 | 1.467 | 11.04× |
| [Dense V](npf-v.json) | 10.375 | 8.068 | 18.337 | 1.419 | 12.93× |

Packed V uses a Galerkin hierarchy on free cells with red-black smoothing.
The two dense runs use the same five-level vertical-line preconditioner
settings apart from the cycle type. Dense K required a median 49 forward
Krylov iterations versus 120 for dense V. Packed V required 69. The
driver checks the actual layout and cycle, requires multigrid applications
and rejects sparse recovery. The dedicated Rust layered engine uses a
packed hierarchy. Its nonlinear and linear iteration counts can differ
from Warp. The 2D V-FCG implementation is specific to 2D.

The requested final relative tolerance was 1e-10. All accepted pairs
passed independent checks, the 1e-7 m head gate and 1e-5 relative
gradient gate. Across all three profiles the largest free-head difference
was 1.27e-12 m and the largest relative gradient L2 difference was
1.06e-11 or less. Each cold pair also checked a tangent/adjoint dot
product against 1e-8.

Two initial dense V trials failed qualification. Warp's default adjoint
relative tolerance of 1e-11 gave a dot-product error of 1.90e-8.
At 1e-13 the derivative solver reached 500 iterations with residual
2.31e-13 against a target of 1.73e-13. The table uses 1e-12 for all
three Warp derivative solves. Dense V then gave 7.20e-9, dense K
2.01e-11 and packed V 7.93e-12. We retained the original acceptance gates.
The [one-worker](adjoint-1.json) and [four-worker](adjoint-4.json)
packed comparisons at the default derivative tolerance also passed.
Their median paired speedups were 2.21× and 2.44×. This is one
calibration evaluation per pair, excluding optimiser overhead.

## Previous 2D solver settings

The [earlier measurements](steady.json) used the same grid family and
a separate series of three runs per primary path. Switching Warp from
the previous fast K-cycle to V-FCG reduced the million-cell solve time
by a factor of 9.03.

| Cells | Warp fast K (s) | Warp classic K (s) | Rust classic K, 1 (s) | Rust classic K, 4 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 62,500 | 13.833 | 17.963 | 1.633 | 1.470 |
| 250,000 | 40.099 | 52.421 | 5.817 | 4.225 |
| 1,000,000 | 127.218 | 146.188 | 22.638 | 14.553 |

The Warp classic controls used one run per grid. At identical classic
K settings the Warp and Rust API heads matched exactly. A single
million-cell control with NumPy preparation took 127.89 seconds using
Warp fast K and also reproduced its original heads.

The choice of Rust execution path matters. On 250 × 250, explicitly
setting `inner_implementation="fast"` on the Rust API took 13.48 s on
one worker and 12.15 s on four in single control runs. It dispatched
109,420 kernel calls with no native cycles. The classic path ran 270
native cycles and recorded just 232 kernel submissions. Its four-worker
median was 1.47 s. For workloads requiring a K-cycle, classic was the
faster Rust API option. V-FCG was faster still at 0.246 s.

On the million-cell case the classic Rust API needed nine outer iterations
and 235 K-cycles. Standalone Rust used eight outer iterations and 112
V-cycle preconditioner applications. Moving from one worker to four
gave 1.56× on the classic API and 1.97× on the standalone solve in
that earlier series.
Those ratios describe threading on this machine. They do not isolate
the contribution of the Rust language.

## Numerical agreement

Each timed 2D run passed the solver's acceptance checks. We independently
reconstructed the conductance of each face from the returned heads and
the harmonic mean of adjacent saturated transmissivities. The free-cell
residual RMS and external water balance had to agree with the solver's
reported values to 1e-8 in their respective units. The absolute budget
discrepancy limit was 1e-4 percent. We checked fixed heads exactly and
compared SHA-256 digests of the FP64 heads across repetitions, matched
implementations and worker counts.

The [MF6 check](../../../rust/check_cpu_faces.py) compares each unique
solution with MODFLOW 6.6.2 on the same full-precision arrays. We used
SIMPLE with maximum iterations of 200 outer and 2,000 inner in both
cases. Native closure uses 1e-3 m for outer and inner head change and
0.1 for the residual. Strict closure uses 1e-6 m outer, 1e-8 m inner
and 1e-7 STRICT for the residual. All three grids passed the limits of
5e-4 m maximum head difference and 1e-4 relative L2 face flow difference
against strict MF6. The flow norm uses signed `FLOW-JA-FACE` values,
counting each connection touching a free cell once. These are differences
between numerical solutions of the same model.

### Million-cell heads and signed face flows

| Solution | Max head difference vs native MF6 (m) | Max vs strict MF6 (m) | Relative L2 face difference vs strict MF6 | Absolute budget discrepancy (%) |
| --- | ---: | ---: | ---: | ---: |
| Warp fast K | 7.41e-4 | 1.05e-5 | 1.55e-7 | 4.84e-6 |
| Classic K, Warp or Rust API | 7.44e-4 | 1.76e-5 | 1.97e-7 | 1.31e-6 |
| V-FCG, all three paths | 7.52e-4 | 1.64e-6 | 1.98e-8 | 6.92e-10 |

The [face records](faces.json) cover 1,995,003 unique signed connections
at this size. We verified the new V-FCG head arrays byte for byte against
the checked native Rust arrays. MF6 inputs and outputs were reused after
input array checks except for the 500 × 500 native closure, which was
run here. The separately measured MF6 million-cell engine times, including
its own I/O, were 99.47 s native and 301.31 s strict.

### Regional regression checks

A separate four-worker Rust API run used the existing steady MF6
fixtures with their stored controls. These are additional accuracy
checks on different inputs. The CPU timings above use the seeded
heterogeneous case.

| Cells | Outer iterations | Maximum absolute head difference (m) | Head RMSE (m) |
| ---: | ---: | ---: | ---: |
| 1,000,000 | 9 | 5.412e-6 | 2.743e-6 |
| 4,000,000 | 10 | 5.831e-6 | 2.448e-6 |
| 9,000,000 | 14 | 5.000e-7 | 2.415e-8 |

## What was timed

The [steady benchmark](../../../rust/bench_cpu.py) uses the branch's
`ugly_t` case, seed 42, with square 100 m cells, fixed heads, recharge of
1e-4 m/day and no general heads. Each grid uses an identical input file
across solvers. The cell size stays fixed as the grid grows, so these
are different spatial extents. Each solve starts with the prescribed
initial heads and a fresh solver. All profiles use FP64 and a maximum
outer head change of 1e-4 m.

- **Warp fast** runs the Warp CPU K-cycle with checks every ten cycles.
  **Warp classic** uses the classic K-cycle with checks every five cycles.
- **Rust API classic K** uses `create_solver(dim=2, backend="rust-dev", device="cpu", ...)`
  with `inner_implementation="classic"`. The Python driver calls native
  Rust K-cycles. Warp classic uses the same settings and outer driver.
  Both API backends use the branch's Rust host preparation where available.
- **Native Rust** runs the standalone `dw --cycle v-fcg` executable. Each
  flexible conjugate gradient direction uses one V-cycle. This CPU profile
  also changes the hierarchy, smoother, relaxation, convergence checks
  and iteration count. It checks every two cycles and enforces cell,
  connected-region and model budgets. The [solver guide](../../../docs/rust_cpu.md)
  describes its acceptance tests. Python launches the executable and
  verifies its output outside the solve.

For each size we warmed each path on a 100 × 100 grid. We ran one job at
a time, reversing the order of the five primary profiles on the second
of three passes. The main tables use the median elapsed seconds per
profile and ratios of those medians. Extra controls ran once. Warm runs
exclude imports, process launch, first compilation and writing heads.

API solve time covers `model.solve`, including its own acceptance tests.
Native solve time comes from `dw` and includes worker creation, topology
and hierarchy construction, iteration and acceptance tests. Time to heads
also includes reading the uncompressed NPZ and constructing the model.
The additional cross-checks run after timing.

## Reproduce

The original K-cycle comparison used `5e13f40`. The matched comparison
was collected during the changes committed in `1c6ea3c`. We verified
the implicit worker choice and diagnostic labels separately. The system ran
Linux with an AMD EPYC 9V74, a four-CPU quota, Rust 1.100.1 in release
mode, Python 3.12.14 and Warp
1.17.0. The Warp CPU runs consumed about one CPU. BLAS and OpenMP used
one thread. No GPU was used. Use a recent Rust toolchain and an empty
results directory. Run from the repository root with MF6 6.6.2 on
`PATH` for the optional reference check.

```bash
python -m pip install -e '.[test]' matplotlib
python -m pip install --no-deps ./rust/dw-python
cargo build --manifest-path rust/Cargo.toml --release --locked -p dw-cli
unset DARCYWARP_CPU_BACKEND
export DARCY_FLOAT=float64 WARP_DEVICE=cpu DARCYWARP_PREP=rust
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m rust.bench_cpu --directory results/defaults --matched-v-fcg --with-rust-api
python -m rust.check_cpu_faces --directory results/defaults
DARCYWARP_CPU_BACKEND=rust DARCYWARP_CPU_THREADS=4 python -m pytest -q -s \
  tests/test_2d_unconfined.py::test_unconfined_regional_grids
python -m rust.bench_cpu --directory results/steady --sizes 250 1000 500 --repeat 3 --controls 1
python -m rust.bench_cpu --directory results/numpy --sizes 1000 250 --repeat 1 --numpy-only --matched-v-fcg
for cycle in k v
do
  python -m working_tests.benchmark_rust_cpu --layered --threads 4 --repeats 3 \
    --warp-cycle "$cycle" --warp-adjoint-rtol 1e-12 --output "results/npf-$cycle.json"
done
python -m working_tests.benchmark_rust_cpu --layered --threads 4 --repeats 3 \
  --warp-adjoint-rtol 1e-12 --output results/npf-packed.json
```

The steady driver writes one JSON line per sample, one head array per
profile and the exact input NPZ for each grid. The reference check reads
these files, checks the head hashes and writes `faces.json`. The archived
[baseline timings](steady.json) group samples by profile with their medians,
head digests, iteration counts, numerical diagnostics and execution order.
The [V-FCG results](v-fcg.json) also include the initial explicit profile
measurements and NumPy preparation checks.
