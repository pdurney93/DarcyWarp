# Import an existing MODFLOW 6 model (initial development implementation)

Edit the explicit workspace, output and device settings in
[examples/run_mf6_model.py](../examples/run_mf6_model.py), then run:

    python -m examples.run_mf6_model

The reusable entry point is
DARCY_WARP_PACKAGE.mf6_import.run_mf6_model. FloPy reads the workspace,
including external array files, and DarcyWarp solves the imported model.
The original files are not rewritten and MF6 is not executed. An optional
reference_head_file points to an existing native MF6 binary head file.

Existing output directories are allowed. The example passes overwrite=True,
which replaces only darcywarp.hds, darcywarp.hds.partial,
darcywarp_report.json and darcywarp_rejected.npz; all unrelated files are retained. The library
defaults to overwrite=False to protect previous run results.

With `device="cpu"` the default is `precision="float64"` and automatic
[packed V-cycle selection](../NPF_PACKED.md), including models with SFR,
DRN, RIV, EVT and pass-through cells. CUDA selects packed FP64 for eligible masked steady grids
([dispatch rules](production_validation.md)). Other CUDA runs retain `mixed_fast`,
with FP64 physical state and an FP32 multigrid preconditioner.
To use the previous CPU mixed profile, pass `precision="mixed_fast"`.
Explicit layout, multigrid and Newton settings take precedence.
CUDA graphs are enabled where supported. Pass `use_cuda_graphs=False`
to disable capture for the run. Use `solver_options={"npf_use_cuda_graph": False}`
to disable multigrid capture. Resume requires a verifiable checkpoint
with matching physical inputs and head history. Regenerate legacy
checkpoints that lack this information.

NPF solves use physical acceptance on the selected device by default.
The JSON step records include `npf_layout`, `layout_reason`,
`multigrid_cycle`, head precision and preconditioner precision.
The fast NPF backend uses its own precision regardless of `DARCY_FLOAT`.
Physical acceptance
thresholds use the selected checked-in benchmark profile, including its
relative cell-imbalance criterion. The importer reads the actual
working_tests/npf_ghb_five_level_controls.json for steady convertible,
GHB/DRN/RIV and confined WEL models, npf_runtime_controls.json for other
convertible models, or
npf_confined_runtime_controls.json otherwise. The package profile uses
up to 240 Newton iterations, 4000 shared Krylov iterations per outer iteration,
restart 8 and the qualified
1e-7 relative cell-imbalance limit. The head-equivalent RMS gate remains
1e-6 in model length units. Explicit solver_options take precedence.

Use `acceptance_mode="independent"` to add the CPU physical reference to
each production endpoint. Use `acceptance_mode="periodic"` with a positive
`acceptance_interval` to add it on multiples of that interval. Step numbers
are one-based across the entire TDIS schedule, including steady steps.
A failed check rejects the timestep and preserves the preceding channel
checkpoint and saved groundwater outputs. Nullspace and roundoff
safeguards can still require the reference. The per-step report separates
production and independent acceptance time.

For steady convertible imports (including mixed confined/convertible layers),
the numerical starting profile uses restart 16, 500 shared Krylov iterations
per outer iteration and the selected multigrid preconditioner. The continuation shift starts at 8%
of the median of the direction-averaged full-thickness horizontal conductance
scales, Kx*b*dy/dx and Ky*b*dx/dy, over convertible active cells. The initial
head-step cap is five median convertible cell thicknesses. These are the
empirically qualified regional defaults, not universal optimum controls;
both are explicitly overridable. The diagonal shift is on the numerical
correction only and decays to zero. Physical fluxes, storage, residuals and
acceptance always use the original equations. No transient storage term is
regularised. The Newton diagonal is enabled for current-coefficient
preconditioners in both steady and transient NPF; set newton_diagonal=False
for diagnostic comparison. Drying damping and projection cannot suppress
default NPF vertical exchange, and dry projection is committed only after
physical acceptance. An exact dry zero row is distinguished from
a wet floating or forced component and from a transient cell releasing storage.

Progress is printed and flushed by default: model and grid summary, profile
and resolved settings, stress-period translation, operator setup, reference
and component preparation, multigrid setup, Newton and FGMRES progress,
physical acceptance and elapsed times. Inner Krylov progress uses existing
residual readbacks at restart boundaries, throttled to approximately five
seconds after the first block; it adds no GPU synchronisation.
Pass verbose=False to suppress these messages. The JSON report records the
selected profile, resolved options, per-step effective solver settings,
iteration counts and final physical metrics. Initial head, thickness and
conductivity ranges and dry/saturated convertible-cell counts are reported
without changing the MF6 initial condition.

The Newton solver now detects stagnation using the measured true FGMRES
residual (four restart blocks with less than 0.1% reduction). It rejects
failed directions with less than 1% total linear residual reduction, first
retrying the unchanged Newton Jacobian with fully saturated K-cycle
coefficients and then with diagonal preconditioning when the selected
K-cycle stagnates. Existing Picard and full-saturated correction directions
remain available. These are numerical recovery paths, not changes to the
accepted physical equations or convergence criteria. Progress reports
the preconditioner, residual reduction and line-search damping. A rejected
timestep retains a JSON failure report with nonlinear history and
darcywarp_rejected.npz with rejected heads and residuals; no rejected
head is written to the accepted output.

## Initial supported contract

- Single GWF model, structured DIS with positive scalar or variable [DELR and DELC](grid_refinement.md) and positive
  thickness in active cells. Layer interfaces may vary spatially. DIS
  `IDOMAIN=-1` cells connect the nearest owning layers through consecutive
  pass-through cells. `IDOMAIN=0` interrupts the connection. The two active
  endpoints supply the vertical resistance. Storage and recharge remain
  with the original receiving cells, and original active elevations are
  preserved even where excluded layers have zero thickness.
- IC, default NPF conductance and axis-aligned anisotropy; confined or NEWTON
  convertible cells; default STO specific storage and specific yield with
  matching ICONVERT and ICELLTYPE.
- HFB on adjacent cells in one layer for confined and NEWTON convertible
  NPF. Positive characteristics add a series resistance, negative values
  multiply the native face conductance, and zero closes the connection.
  Stress-period blocks replace the previous barrier list. An omitted block
  inherits it and an empty block removes the barriers.
- CHD, GHB, WEL, RCH/RCHA, DRN and RIV. Multiple packages are combined;
  multiple GHB entries in a cell are conductance-weighted, and DRN/RIV/WEL
  entries retain individual physical inputs. Recharge receiving cells are
  resolved from the original MF6 list or IRCH array. IDOMAIN-excluded and
  prescribed-head RCHA cells receive no recharge; list recharge on excluded
  cells is rejected. Recharge is passed as volumetric RHS forcing.
- WEL `AUTO_FLOW_REDUCE` uses the MF6 6.6.2 cubic reduction for abstraction
  in convertible cells. The reduction interval begins at the cell bottom
  and spans the specified fraction of layer thickness. Injection and
  confined-cell pumping retain the requested rate. Independent entries keep
  their original rates and package fractions, including across stress periods.
  The report records requested and realised reducing-well outflow separately
  from ordinary signed WEL source budgets.
- EVT and EVTA provide MF6 groundwater evapotranspiration, including list
  segments, optional surface-rate fraction and array receiving layers. The
  3D solver retains individual EVT records and sums their volumetric fluxes
  per cell. The result reports realised EVT inflow, outflow and net rate.
- RCHA and EVTA with `AUXMULTNAME` follow MF6 6.6.2 array-loader semantics.
  An explicit `PERIOD` block resets an omitted auxiliary multiplier to
  zero. A stress period without a new block inherits the previous multiplier.
- SFR supports wide and tabular channel sections, per-reach groundwater
  exchange, diversion priorities, separate rainfall, runoff and evaporation,
  fixed-stage and inactive reaches, and optional kinematic channel storage.
  Period inputs can change upstream fractions, roughness, streambed
  conductivity and TAB6 sections. Accepted reach stages, depths, flows and
  storage appear in `sfr_reaches`. The run-level `sfr_topology` maps connection
  and diversion arrays to zero-based reach indices. See [SFR implementation and verification](SFR_PORT.md).
- TDIS fixed timesteps (including TSMULT), zero-duration steady initialization
  and steady/transient transitions. Supported scalar TS6 inputs are evaluated
  over the original timestep interval.
  Inherited periods and explicitly empty list stress periods are distinguished.
- MF6 UZF6 (`UZF6`) and LAK6 (`LAK6`, including `TAB6` tables) run on the native
  Rust CPU solver and are implemented in `physics/uzf6.py` and `physics/lak6.py`
  with Rust ports in `dw-core` (`uzf.rs`, `lake.rs`,
  `smoothing.rs`). UZF6 supports `IVERTCON` chains, `LANDFLAG`, `SIMULATE_ET`
  (`UNSAT_ETWC` and `UNSAT_ETAE`), `LINEAR_GWET`/`SQUARE_GWET`, `SIMULATE_GWSEEP`,
  native surface-wave states carried between steps, and TS6 forcing on
  `FINF`, `PET`, `EXTDP`, `EXTWC`, `HA`, `HROOT` and `ROOTACT` (`LINEAR` and
  `STEPWISE`). UZF exchange is applied on free variable GWF cells (`ibound > 0`,
  excluding CHD), matching MF6 `uzf_solve` and `uzf_cq`. LAK6 supports
  `VERTICAL`, `HORIZONTAL` and `EMBEDDEDV` connections, `BEDLEAK` conductance
  including `'NONE'`, `TAB6` stage-volume-area tables, `MANNING`, `WEIR`,
  `SPECIFIED` and internal lake-to-lake outlets, `ACTIVE`/`INACTIVE`/`CONSTANT`
  lake statuses, per-period `RAINFALL`, `EVAPORATION`, `RUNOFF`, `INFLOW`,
  `WITHDRAWAL`, `STAGE` and outlet settings, and TS6 on numeric LAK settings.
  UZF6 and LAK6 can run alone, together, or alongside SFR (and other native
  packages such as GHB, WEL, DRN, RIV, EVT and CHD). Committed UZF moisture and
  LAK stage states advance only after an accepted step. LAK off-diagonal
  stage-exchange couplings between connections of the same lake enter the
  native Krylov operator and the independent reference Jacobian.
- MF6 row/layer ordering and original model length/time units are retained.
  Both input forms use [shared forward controls](3D_CARTESIAN_NPF.md#shared-mf6-forward-profiles).
  The default is `jrel`. Use `convergence_mode="strict"` for higher accuracy.
  Python also accepts `convergence_mode="mf6"` to reproduce imported IMS stopping.
- All accepted timesteps are written to darcywarp.hds (double-precision MF6
  binary HEAD format). darcywarp_report.json records timings, scalar budgets
  and optional head comparisons at matching time-step records. Original OC
  selection, MF6 binary CBC, observations and listing-file output are not
  reproduced.

For combined UZF6 and LAK6 use qualified FP64 closure. Native Rust CPU,
Warp CPU, Warp CUDA and native Vulkan can run UZF alone or with lakes and streams.
With CUDA resident history and device acceptance, the previous UZF
waves stay on the GPU. Trials write to separate storage. The endpoint
kernel checks finite live waves and returns counts with the diagnostic
fields. The importer reads full wave arrays at requested checkpoints.
Explicit state reads and independent verification can also transfer waves.
Warp CPU uses host memory. The two paths share the UZF kernels.
Both reuse unchanged soil geometry and compiled MVR provider groups.
The host still binds forcing, checks input changes, schedules transfers
and writes diagnostic records. Rejected trials preserve committed state.
Compile with `prepare_mf6_setup` and pass the resulting `.dw` file to
`run_mf6_model`. Set `resume=True` to continue from an accepted checkpoint.
The wave fronts, moisture history and lake stages are required for restart.
Head-only continuation, resident checkpoint intervals, compensated heads
and auxiliary inputs to these packages remain unsupported on Rust.

For native Rust with UZF or LAK and no SFR or MVR, a single accepted
step supports the groundwater source to head derivative at fixed initial
wave, stage and storage history. For a signed cell rate direction use
`solver.linearize().jvp({"source": direction})`. For the transpose use
`solver.linearize().vjp(head_weights, fields=("source",))`. The weighted
head objective also accepts `fields=("source",)`. These actions include
the groundwater feedback through vertical routing and shared lake stages.
They apply on smooth branches. Switching between physical roots or across
wetting thresholds can invalidate a local derivative. Direct changes to
infiltration, lake forcing, conductivity and preceding state, as well as
multi-step inversion, are outside this interface. A prescribed source
perturbation does not change UZF infiltration.

Native Vulkan runs LAK with horizontal or vertical contacts
and optional stage-volume-area tables. Select device="vulkan:0" and
FP64 with a locked release hydrology worker supporting DWVK000J.
Specified, Manning and weir outlets can connect lakes in dependency order.
All four mover rules can route terminal stream discharges to lakes and
external lake releases to streams. Mixed routing currently requires
rectangular SFR chains without stream storage or evaporation. Lake
calibration and embedded contacts remain excluded.

For UZF use the locked hydrology worker from Gpu-execution main at
`73c1aab` or later. DWVK000L uses two alternating wave buffers, an
immutable seed and shared trial storage. Compatible device steps return
terminal history and per-step fluxes. DWVK000K retains intermediate
wave histories for independent verification. Both keep ET retry
storage on the GPU and support
boundary-to-lake and boundary-to-soil rights without an SFR package.
One invocation evaluates a complete IVERTCON chain. Accepted histories
stay on the device within compatible batches. The client retrieves them
for checkpoints and outputs and rebinds them between batches. At high
absolute elevations the client can shift the transient vertical origin
for precision. It restores model elevations on output. A rejected
line search or exhausted inner solve may retry from another starting
head with the same committed histories and closure tests. No UZF or
mixed mover gradients are enabled.

Warp and Vulkan also support ordered transfers from pumping wells, drains with
optional depth, rivers and general head boundaries to active surface
receivers. UZF runoff can feed streams and lakes. The independent
reference reconstructs the received forcing for endpoint checks.

For LAK, Warp CPU and CUDA support
horizontal and vertical connections, tables and acyclic lake outlets.
Use FP64, device acceptance and detailed diagnostics for lake exchange
records. CUDA resident history writes restart states when an explicit
`checkpoint_interval` is supplied. The stage solution runs on the
requested device, including each backtracking candidate. Endpoint
diagnostics and checkpoints download lake budgets and stages.
An acyclic network can move water between one SFR and one LAK package
using terminal stream providers and external lake outlets. All four rules
are available with active receivers. Repeated device sweeps propagate
receipts through the entire network in each trial. The groundwater
linearization holds these receipts fixed. The independent audit rebuilds
receipt forcing and checks the rights against the final provider rates.
Embedded connections and negative withdrawals are excluded on Warp.
See the [measured scope](../benchmark_results/mf6_surface/README.md).

Within one GWF model the Rust MVR ledger supports SFR, UZF and LAK
receivers. Providers include stream reaches, UZF rejected infiltration
and seepage, lake outlet numbers, depth-dependent drains, pumping wells,
rivers and general head boundaries. Reducing wells and intermodel movers
remain excluded. FACTOR requests a fraction of initial availability.
EXCESS leaves the specified reserve. THRESHOLD delivers the requested
rate only when fully available. UPTO takes the smaller of the requested
rate and remaining supply. Diversions precede MVR and ordinary stream
splits follow it. Detailed step records include `mvr_rates` in file order.
These internal volumes must be excluded from external water sources.
See the [device coverage and results](../benchmark_results/mf6_surface/README.md).

Fixed native schedules, adjoint gradients and `log_k_gradient` are not
supported with UZF/LAK. Timesteps must have positive duration (`dt > 0`).
`independent` and `periodic` acceptance verify local and global discrete mass
balance at the accepted root. UZF6's smooth recharge switch (`DEM5 = 1e-5` m)
and unsaturated nonlinearity can admit multiple exact roots for identical
discrete inputs; `independent` acceptance certifies closure at the root
DarcyWarp converges to, not agreement with a particular MF6 branch on
multistable cases. Against tightly converged MODFLOW 6.6.2 (`OUTER_DVCLOSE 1e-8`,
`OUTER_MAXIMUM 300`, giving `DVCLOSE = 1e-7` m), single-root cases verified here
agree to `< 2e-7` m in head and to `< 1e-4` relative in UZF (`GWRCH + GWET + GWD`)
and LAK GWF budget terms; `darcywarp_report.json` and `darcywarp_steps.jsonl`
record `uzf` and `lak` package budgets and `uzf_lak_inflow`/`uzf_lak_outflow`.

Unsupported packages or physical options raise UnsupportedMF6Model rather
than being silently substituted. Current exclusions include DISV/DISU,
vertical pass-through cells, active-cell pinch-outs, rotated anisotropy, XT3D, alternative
conductance/storage options, time-array series, ATS, MVR and coupled
multi-model simulations. SFR settings outside the supported contract are
reported by package and keyword. GHB, WEL, DRN, RIV and RCH list entries on
CHD cells are suppressed, matching native MF6 zero exchange on prescribed
heads. These suppressed records are counted by package and stress period.
List stresses on IDOMAIN=0 cells are invalid in native MF6 and are rejected
by default. Explicitly set ignore_inactive_boundaries=True to omit invalid
non-CHD records, with a warning and counts in the JSON report; this repairs
invalid input rather than establishing parity with the original input.
Inactive or duplicate CHD entries remain errors. Inactive/dry head markers
in native reference active cells are not compared. Full drying/rewetting parity is outside the native
solver's current qualification.

This is a correctness-first single-step driver. It updates package data
between stress periods and rebuilds when CHD membership changes. It does
not yet group steps into a GPU-resident history. A failed timestep is not
written as an accepted head; an incomplete run leaves a .partial file.

## Independent regional and layered audit

Run working_tests/benchmark_regional_mf6.py with the explicit stage and
tolerance settings in its main block. It supports single-step steady
structured DIS grids with CHD/GHB/DRN/RCHA, including multilayer models.
The native-head audit verifies translation, both directions of face flows,
vertical and horizontal conductance, recharge receiving layers, individual
package entries, native residual reassembly and agreement of the CPU and
production device evaluators. The accepted-head audit additionally checks
maximum/RMS head differences, gross package budgets and independent physical
acceptance. The default archive comparison gates are 0.005 m maximum head
difference, 0.0001 m RMS and 0.1 m lagged native saturated thickness difference;
select stricter gates for tightly converged native outputs. Flux checks use
1e-6 absolute and 1e-10 relative tolerance; gross package budgets use 1e-3 of
native package throughput. These comparison tolerances do not modify the
solver's acceptance criteria. Failed gates retain the JSON receipt and
spatial fields, but raise an error and cannot enter the benchmark table.

## Regression tests

    pytest -q tests/test_mf6_import.py
    pytest -q tests/test_uzf_lak_rust.py

Tests cover translation from native input files, stress-period reuse and
clear, geometric timesteps, unsupported input, binary head round-trip and
native MF6 parity when the pinned reference executable is available. A single
integrated multilayer regression checks the actual Newton preconditioner
diagonal, Jacobian action, removal of the correction shift, vertically
connected drying and the native/accepted-head audits. CUDA
and CPU use the existing test device selection. This development adapter
must be qualified against independent regional workspaces before being
advertised as a general MODFLOW replacement.

### Experimental prescribed-stage closure

For controlled, fresh forward runs only, pass a
`DARCY_WARP_PACKAGE.solvers.stage_experiment.StageExperiment` instance as
`stage_experiment` to `run_mf6_model` with device acceptance and automatic
controls. Use prescribed-stage models and independently audit the outputs.
The arguments in order are the relative inner forcing, head-equivalent
RMS tolerance (m), relative volumetric tolerance, absolute RMS tolerance
and local absolute allowance (both in model volume per time). Rust shares
the two absolute tolerances and exposes a polishing fraction. Warp CUDA
can opt into adaptive forcing. Vulkan needs a worker that confirms the
experimental parameters. These are experiments, with acceptance against
the requested thresholds. Do not interpret success as passing the defaults.
Omit the argument for normal production operation.

The optional keyword `steady_linear` overrides inner forcing on steady
steps only. Adaptive forcing, if requested, applies to transient steps.
