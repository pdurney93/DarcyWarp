# Packed CPU transport

## Selecting the solver

`linear_preconditioner="auto"` selects a packed multigrid V-cycle for
implicit CPU transport. Supply `"diagonal"` to compare with Jacobi scaling.
An explicit `"packed"` request requires a CPU. A diagonal system with no
intercell transfers needs only diagonal scaling. The CUDA transport path
keeps its existing preconditioner.

`TransportSolver` and `TransientTransportSolver` retain the SSPRK2/MUSCL
time integration default. Select `method="backward_euler", advection="upwind"`
to run an implicit solve. `CoupledTransportSolver` includes the directed
transfers between domains in the same hierarchy. Particle walks, explicit
stages and time-step controls are unchanged.

Use `backend="rust"` for the generated native CPU kernels. The packed
cycle is a single serial kernel. Other eligible kernels keep their existing
worker policy. The Python API and NumPy/SciPy still assemble the hierarchy
from host arrays. This implementation adds no dependency on another checkout.

`HeatSolver` uses the same choice for implicit heat transport, including
the inner linear solves for TVD advection. The heat capacity and thermal
face coefficients enter the approximation in energy units.

Refined heat and solute transport assemble the preconditioner from the
actual hybrid ELL/CSR or CSR matrix. They reuse the hierarchy while the
operator is unchanged. For the separate groundwater solver, see
[packed NPF](../NPF_PACKED.md). The legacy 2D flow algorithms have separate
controls.

## Numerical checks

The hierarchy stores a positive diagonal and directed donor and dispersion
links. Structured levels aggregate pairs along each axis. General graphs
use bandwidth ordering and groups of up to four. Restriction sums residuals
and prolongation applies a constant correction. On a monotone operator the
coarse equation is `P.T @ A @ P`. The preconditioner limits outgoing weights
when necessary and uses only primary face terms for general tensors. The
full operator still supplies the Krylov residual, including cross terms and
boundary fluxes. Mass, positivity and retry checks retain their tolerances.

Changing hydraulic receipts, retry durations and flow reversals refresh the
coefficients. Backward Euler derivatives freeze the tangent levels and use
the transposed hierarchy for the adjoint. The rectangular, axis-aligned
setup constructs the same harmonic face coefficients in arrays and sums the
six physical faces in the original order. Full tensors and sloping terrain
retain the general stencil assembly where supported.

Run `python -m pytest -q tests/test_packed_transport_cpu.py`. The checks cover
a 3D discrete cosine solution on an odd grid, a shortened last step,
reversed flow, exchange mass, coarse matrices and transpose dot products.

## One-step CPU measurements

The closed grid has 128 × 96 × 8 unit cells and water volume 0.3 per
cell. Timings start from a shared prepared transport problem and include
solver initialization, preconditioner construction and one accepted step.
They are medians of three warmed trials with alternating solver order.

| Dispersion | Iterations, diagonal / packed | Diagonal | Packed | Maximum packed error vs discrete solution |
|---:|---:|---:|---:|---:|
| 0.05 | 11 / 5 | 216 ms | 165 ms | 1.06e-13 |
| 8 | 87 / 12 | 2,230 ms | 318 ms | 9.17e-10 |

The reference divides each orthonormal Neumann cosine coefficient by
`1 + 2 D sum(1 - cos(pi k / n))` over the three axes before inversion.
The maximum concentration difference between the methods was 3.18e-9
or less. These are algebraic errors for the selected grid and time step.

Each run used a single pinned CPU thread, FP64, a one-second step, upwind
advection, a relative tolerance of 1e-10 and restart 30. The first compilation
is excluded. The setup cost can dominate on small grids and easy steps.
The measurements describe these cases on a shared CPU.

### Reproduce the comparison

Run this example in the package environment on one CPU core. The loop
reports total milliseconds and the last iteration count.

```python
from statistics import median
from time import perf_counter
import numpy as np
from DARCY_WARP_PACKAGE.transport import StructuredGrid3D, TransportProblem, TransportSolver

nx, ny, nz = 128, 96, 8
grid = StructuredGrid3D(nx, ny, nz, x_faces=np.arange(nx + 1),
                        y_faces=np.arange(ny + 1), z_faces=np.arange(nz + 1))
initial = np.random.default_rng(815).uniform(.25, 1.25, grid.shape)
options = dict(backend="rust", threads=1, method="backward_euler", advection="upwind",
               maximum_time_step=1., linear_relative_tolerance=1.e-10,
               linear_maximum_iterations=1200)
for d in (.05, 8.):
    times = {"diagonal": [], "auto": []}
    iterations = {}
    problem = TransportProblem(grid, .3, 0., 0., 0., dispersion=d)
    for trial in range(4):
        for choice in list(times)[::1 if trial % 2 == 0 else -1]:
            start = perf_counter()
            solver = TransportSolver(problem, linear_preconditioner=choice, **options)
            result = solver.run(initial, stop_time=1.)
            elapsed = perf_counter() - start
            assert result.accepted_steps == 1 and result.rejected_steps == 0
            iterations[choice] = result.linear_iterations
            del solver
            if trial:
                times[choice].append(1000 * elapsed)
    for choice in times:
        print(d, choice, median(times[choice]), iterations[choice])
```
