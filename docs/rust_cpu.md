# Rust CPU solver

Use this fork to run structured, layered FP64 groundwater and coupled
hydrology models on a CPU. The default backend remains Warp. The
[original plan](rust_cpu_plan.md) describes the target and the
[run records](../benchmark_results/rust_cpu/) give the measured limits.

## CPU threads

The Rust backend defaults to one worker per model. Set `threads=2` or
`threads=4` in `create_solver` to give a single solve and its adjoint
more workers. The model and its replay workspaces share a Rayon pool.
For ensembles, count the threads used by all concurrent workers against
the available physical cores or CPU quota.

Large dot products, matrix products and red-black smoothing already use
that pool. Large PCG search-direction, solution and residual updates,
multigrid restriction stencils and coarse corrections now use it as well.
Restriction accumulates into coarse cells in the original order. Most setup,
face assembly, gradient assembly and the separate Python acceptance check
remain serial. Small grids stay below the parallel loop thresholds. See the
[paired timings and thread counts](../benchmark_results/rust_cpu/audit.md).

## Install

Use Python 3.10 or later and a current stable Rust toolchain with Cargo
(Rust 1.88 or later for slice chunking). In an activated virtual environment
at the root of the `feature/rust-cpu` checkout, run

```bash
python -m pip install . ./rust/dw-python
```

Installing just `.` keeps the existing Python package and requires no Rust
compiler. The extension builds separately with maturin. Python still imports
the Warp dependency for existing model types and reference checks. A CUDA
device is optional. Both Rust crates build against the committed Cargo lock
file and public dependencies.

The numerical library runs without Python. Try the
[five-cell calibration](../rust/dw-core/examples/five_cells.rs) directly.

```bash
cd rust
cargo run --release --locked -p dw-core --example five_cells
```

After pulling changes to this branch, rebuild the extension with
`python -m pip install --no-deps ./rust/dw-python` and restart any Python
process that loaded the old extension. The adapter and extension share a
version-specific calling convention.

## Native model setup

You can use the same setup code from Cargo or through `build_from_layers`.
The [five-cell example](../rust/dw-core/examples/five_cells.rs) constructs
the model and its stresses entirely in Rust. Run `cargo doc --no-deps -p dw-core`
from `rust/` to browse the library API locally.

| Rust entry point | What it prepares |
| --- | --- |
| [`Model::from_layers`](../rust/dw-core/src/setup.rs) | Layer interfaces, active, prescribed and pass-through masks, three K axes, barrier faces, red and black rows and the first active receiver in each column |
| `Model::boundary` and `Model::stress_table` | Checked dense fields, stable sparse entry order, reducing wells and segmented EVT |
| `Model::prepare_period` | Scalar or cell storage, previous heads, stream links and split fractions, signed cell and well rates, recharge and gross throughput |
| [`Model::march`](../rust/dw-core/src/sequence.rs) | A sequence of variable timesteps, source multipliers, recharge and well schedules with channel storage carried forward |
| `Model::exchanges` and `Model::forcing_transpose` | Accepted face fluxes, prescribed and general-head exchanges, residuals and the transpose of the well and recharge map |
| `Model::update_log_k` and `Prior::combine` | Conductivities relative to the original model and a weighted log-parameter penalty and gradient |
| [`Terrain::from_dem`](../rust/dw-core/src/terrain.rs) | Limited terrain slopes, residual relief, storage breakpoints, native sills, Manning coefficients and one-way outlets |
| [`Projection::new`](../rust/dw-core/src/projection.rs) | Overlap weights between rectilinear grids, recharge volumes, their transpose and the root-zone clearance check |

Dimensions and cell coordinates use zero-based layer, row, column order.
Supply three full conductivity slices in x, y, z order to `from_layers`.
A `Period` takes volumetric cell rates in `rhs`, depth rates in `depth`,
flattened coordinate triples in `wells` and one signed volumetric rate per
entry in `rates`. Scalar fields have length one. Positive timestep lengths
require a previous head. Use `prepare_period` then `solve` for a single period.

Python retains owned inputs for the independent audit. It handles array
shapes, exact binary checks before casting, public entry formats, and
existing package objects. The default audit separately reconstructs signed
and gross sources and the recharge map, compares them cell by cell, then
evaluates the independent physical residual. Numeric updates validate only
the affected fields. Changing the grid or masks requires a rebuild.

## Solve and calibrate

This example computes the loss for two observations of the same cell.
It returns the head field, diagnostics and derivative with respect to one
log conductivity multiplier per cell.

```python
import numpy as np
from DARCY_WARP_PACKAGE import create_solver

shape = (1, 1, 5)
with create_solver(dim=3, backend="rust", device="cpu", threads=1,
                   nz=1, ny=1, nx=5, dx=1.0) as m:
    m.build_from_layers(
        z_interfaces=np.broadcast_to([[[1.]], [[0.]]], (2, 1, 5)),
        kx_field=1., ky_field=1., kz_field=1., active=True,
        bc_mask=np.array([[[1, 0, 0, 0, 1]]]),
        bc_values=np.array([[[1., 0., 0., 0., 0.]]]),
    )
    loss, grad, h, info = m.log_k_objective(
        np.zeros(shape), [(2, 0., 1.), (2, 0., 2.)], prior_weight=0.1
    )
    np.testing.assert_allclose(h.ravel(), [1., .75, .5, .25, 0.])
    np.testing.assert_allclose([loss, grad.flat[0]], [.625, 5/32])
    assert info["independent_acceptance"]["independent_accepted"]
    print(m.budget()["flux"][..., 0])
```

The control multiplies all three original conductivities by `exp(z)` on
every evaluation. It always uses the fields from the last build. The loss is
half the sum of squared weighted errors plus half the squared norm of
`prior_weight * z`. Observations use zero-based, C-order flat indices, a
target and an inverse standard deviation. The optimizer can use any
parameterisation by applying its own pullback to the returned gradient.
`log_k_gradient` evaluates the data term at the accepted state.

### Inputs, signs and state

* Arrays use (layer, row, column). Interfaces have one additional layer.
  Scalar values broadcast to a field. For rectangular cells specify
  `dx` per column and `dy` per row. Use consistent length and time units.
* `rhs` and individual WEL entries are volumes per time, positive into
  the aquifer. Areal `R_field` has units of length per time. It reaches the
  uppermost active cell after multiplication by column area. Repeated well
  entries retain their identity even when signed rates cancel.
* `solve()` returns heads and diagnostics. The normal path also evaluates a
  separate DarcyWarp physical reference at the accepted heads. The optional
  `acceptance_mode="native"` omits that cross-check. All timings reported
  for checked forward solves include independent acceptance. The setup
  benchmark explicitly times a native zero-iteration solve separately.
* `budget()` returns rates. Positive `flux[..., 0:3]` runs toward increasing
  column, row and layer index, respectively. A vertical pass-through exchange
  is stored on its upper cell. Positive `storage` means accumulation.
  `chd` is injection by fixed heads. Positive `ghb`, `drn`, `riv`,
  `reducing_wel` and `evt` are outward. `residual` is the signed net inflow
  on free cells. `recharge` and `wel` are already in `source`.
* `update_K_fields`, `update_recharge`, `update_wel_entries`, `update_rhs`
  and other parameter changes invalidate bound derivatives and budgets.
  Rebuild for a new grid or mask. A failed solve on unchanged inputs
  preserves the accepted state. An input update invalidates that state
  until the next accepted solve. Save the old controls when using a line
  search. A failed coupled interval rolls back the complete session.
* Confined symmetric systems use PCG on unscaled free rows with a symmetric
  red-black multigrid cycle and a true scaled residual check. Nonlinear flow,
  long vertical connections and stream coupling use FGMRES with backtracking
  Newton updates. Diagnostics expose iteration counts, trials, physical RMS,
  the worst residual, relative cell imbalance, head correction and timing.
  The optional `polish_fraction` requests further residual reduction after
  acceptance. It cannot admit a step that failed the specified tolerances.
  Ungrounded components fail explicitly, including balanced singular systems.

### Tangent, adjoint and transient history

After an accepted solve, `op = m.linearize()` binds the physical Jacobian.
`op.jvp(direction)` applies the tangent and `op.vjp(head_weights, fields=...)`
applies the transpose. `op.action(seeds, fields, reverse=True)` accepts
simultaneous head and flux seeds. The derivatives include the direct
dependence of output flows on parameters. A previous solve's operator becomes
stale on update or acceptance. Call `op.refresh()` after the next solve.
`op.restore(op.checkpoint())` replays on separate native storage. Checkpoints
belong to the creating model and conductivity version. The Rust core also
checks that identity on restore, even when a constant head would satisfy
both the original and modified operators. A replay workspace shares immutable
geometry, conductivities and face data until a conductivity update. It owns
its own solver state and multigrid scratch space.

| Field | Meaning and array layout |
| --- | --- |
| `conductivity`, `flux` | Cell shape plus a final x, y, z coordinate |
| `source`, `fixed`, `ghb_head`, `ghb_conductance`, `ss`, `sy`, `previous` | Cell-shaped inputs |
| `recharge`, `wel` | Areal depth rate on the horizontal grid and signed rate per well, respectively |
| `stress` | Controls in DRN, RIV, reducing WEL, EVT order. Four slots per record, one output rate per record |
| `hfb` | One control per horizontal barrier |
| `head`, `ghb` | Cell-shaped outputs |
| `sfr` | Per-reach controls in order of inflow, lateral, rain, bed K, Manning n, old upstream and old downstream discharge. Outputs are depth, outflow, gain from the aquifer and inflow |

Stress controls use (conductance, elevation) for drains, (conductance,
stage, bottom) for rivers, (maximum, lower, upper) for reducing wells and
(maximum, surface, extinction depth, surface fraction) for EVT. Unused
slots are zero. Internal EVT knots are fixed. The forward stream report
adds numerical release and Courant number to the four differentiable
columns. Reach order follows the public network.

Use `solve_transient_npf` for a sequence of positive step lengths, optional
RHS factors, separate recharge, WEL and reach schedules and a starting head.
It returns each accepted head and the period diagnostics. The default
runs the independent check at every step. With `acceptance_mode="native"`
and no `sfr_forcing` override, a single extension call advances the whole
schedule. That path holds stream inputs fixed, carries stored endpoint
discharges between periods and rolls the entire run back on failure. The
stepwise path for independent checks or changing SFR inputs retains the
last individually accepted step. Source factors multiply only the base
cell RHS. Recharge and signed well rates are applied separately.

An individual
`solve(transient=True, head_prev=..., dt=..., ss=..., sy=...)` also defines
a template for the bounded-memory trajectory objective.

```python
# With a built model m and previous head h0
m.solve(transient=True, dt=.25, head_prev=h0, ss=1.e-5, sy=.15)
out = m.history_gradient(
    [(.25, 1.), (.5, .75), (.25, 1.2)],
    [(0, 2, 8.1, 2.), (2, 2, 8.2, 2.)], block=2
)
print(out["cost"], out["gradient"]["source_factors"], out["replayed"])
```

This reduced objective starts from the template's **previous** head and
channel state. Each pair contains duration and a multiplier on the **entire
assembled volumetric source**, including signed wells and recharge. Other
controls stay fixed. The general schedule driver applies `source_factors`
only to its separate RHS. Use the per-step operator for arbitrary changing
packages, as in the [Freyberg inverse](../benchmark_results/freyberg/adjoint.py).
Observation tuples prepend the zero-based step. Gradients include shared
physical fields, initial heads, initial channel endpoints and each source
multiplier. The native objective saves block starts, replays each step once
and reverses windows of snapshots. The reverse pass uses the final state
of each replayed window directly. A block length near the square root of the
step count limits retained states. Its internal steps use native residual
checks. Tests compare them with independently audited forward histories.

## Coupled recharge and demand

Use the existing [integrated model](integrated_hydrology.md) with
`Session(..., backend="rust", threads=1)`. The example runs from the checkout.

```python
from examples.integrated_hydrology import experiment
from examples.integrated_uncertainty import compare

s = experiment(backend="rust", storage=1.)
result = s.delay_gradient([(10, 0, 12., 2.), (11, 1, 11.45, .75)])
print(result["gradient"])  # loss derivative per day of delay at each soil pixel
for step in s.run():
    print(step.start, step.land.recharge.sum(), step.budget.residual)
for summary in compare(count=8, seed=137, backend="rust", workers=2):
    print(summary)
```

Rust computes the subgrid kinematic-wave fluxes, donor-limited run-on,
infiltration, evaporation, soil stores, percolation, delayed drainage,
irrigation request, allocation and groundwater exchange. The Rust backend
builds terrain from the original DEM and reuses the same conservative
overlap weights for recharge and its adjoint. NumPy terrain and SciPy
weights are prepared on demand for reference use. Python supplies the
timeline, crop, weather and soil inputs, feedback iteration, independent
ledgers, restart files, ensemble orchestration and optimisation. Coupled interval transfers are volumes in m³. Surface steps
use seconds, soil parameters use mm and days, aquifer rates use m³/day.

`delay_gradient` leaves the session at its starting time. It differentiates
the accepted exponential drainage update on the native soil grid and applies
the transpose of the recharge projection and the coupled aquifer and stream
adjoint. It counts rate-capped drainage and rejects vadose capacity limits,
drainage switches, adaptive retries and head-dependent delivery. It retains
a snapshot per observed interval through the final observation. Use paired
ensembles for these feedback paths, discrete irrigation triggers, quotas,
wetting transitions and other unqualified land controls.

## Coverage limits

The Rust entry point supports the fast layered `mf6_6_6_2_npf` formulation.
It handles confined and convertible cells, anisotropy, nonuniform widths,
inactive and pass-through cells, HFB, fixed and general heads, wells,
drains, rivers, segmented EVT and acyclic stream routing. Streams require
active reaches without diversions, prescribed stages or in-channel evaporation.
The reach solve uses a bracketed implicit root. Inputs without a feasible
nonnegative outflow fail. Gradients are local to the selected physical branches.

Transport, heat, particle tracking, legacy formulations, local refinements,
the dedicated 2D API and CUDA remain on their existing backends. The
optional extension and the independent Rust library target the numerical CPU
work in the plan. This branch retains Python for the public DarcyWarp API.
See the [validation commands and limits](../benchmark_results/rust_cpu/README.md)
before using the results in a calibration.
