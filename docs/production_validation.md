# Production solver qualification

Use [dev](https://github.com/pdurney93/DarcyWarp/tree/dev) as the implementation reference.
The baseline is 4ef5f8e. This is a development build. Use the public
factory and pass the physical problem and device. The CPU engine needs
the Rust extension. Use `run_mf6_model(workspace, output, device="cpu")`
for a native MF6 workspace or a prepared setup. Select `device="cuda:0"`
for CUDA. Select `acceptance_mode="independent"` to add physical verification.

## Execution contract for GPU Execution

* Resolve explicit backend, layout, precision, solver and thread choices first.
  CPU uses Rust by default. The 2D generic FP64 path uses tuned V-FCG
  on eligible grids with Picard for convertible flow. Preserve storage
  diagonals, signed faces and the independent budget gate. Classic,
  K-cycle, Newton, FAS and specialized transient paths remain available.
* The native 3D and compatible MF6 path packs active free rows. Use FP64
  positive-face connectivity, Galerkin coarsening, reverse post-smoothing,
  vertical line relaxation when selected and a V-cycle. Use PCG only on
  symmetric eligible systems. Preserve the true scaled residual check.
  Keep flexible GMRES for nonsymmetric Jacobians, stream coupling and
  difficult corrections. Retain the separate prescribed-stage profile.
  [Details and overrides](rust_cpu.md) include discrete derivatives and rollback.
* On CUDA the direct layered default can select packed FP64 for steady
  grids of at least 16,384 cells, at most four layers and at most 85%
  active area without pass-through or switching packages. This is a
  conservative selection rule inferred from sample grids. It is not a
  measured crossover for every card. Automatic MF6 imports use this route
  on simple compatible grids. Other CUDA imports retain the qualified
  dense mixed profile with FP64 physics, FP32 preconditioning, cached
  vertical lines and flexible GMRES. Retain physical line search,
  continuation, true residual checks, rejected-direction retries and
  sparse recovery. A failed step must never become the next initial state.
* Reproduce the packed cell order, red/black dependencies, restriction
  and prolongation, graph invalidation on changed storage or topology,
  and reduction precision. Capture supported operations by default.
  `use_cuda_graphs=False` disables MF6 captures across the run.
  A failed capture must allow ordinary execution.
* Check external tangents, local physical flows and component datum
  errors even if global RMS is small. A weakly anchored disconnected
  component starting at 9 m must recover 8 m. Preserve a compensated
  head's residual term through differences, switches and flux evaluation.
  Re-evaluate storage on entry to a transient period. Never substitute
  a Krylov residual for the physical checks. Keep signed and gross
  package flows including opposing entries at one cell.
* Replays must restore heads, stream state and accepted history. Check
  physical input identity and the hash of the committed head prefix.
  Match both forward sensitivities and the discrete transpose to finite
  differences with the same active set. The portable Vulkan check below
  exercises one packed problem. Full MF6 parity on Vulkan remains open.

## Regional checks

The i7-8750H and GTX 1050 (4 GiB) shared the host with other jobs.
Times below are single runs in seconds. Solve uses the step solve timer,
excluding model construction and translation. Wall includes loading,
output and any independent audits. RSS is peak host memory in MiB.
The comparisons use original active rows, and identical DEM initial heads
were verified for both Zell cases and Freyberg.

| Run | Solve | Wall | RSS | Outer / Krylov | Maximum head error vs MF6 |
|---|---:|---:|---:|---:|---:|
| Freyberg 25 steps, native CPU | 0.642 | 6.96 | 185 | 71 / 646 | 0.0633 mm |
| Freyberg 25 steps, CUDA | 3.173 | 15.69 | 524 | 121 / 418 | 0.0633 mm |
| Zell/Sanford 1503, Rust | 466.86 | 505.40 | 3,674 | 52 / 1,966 | 0.00336 mm |
| Zell/Sanford 1504, Rust paired heads | 1,383.37 | 1,423.49 | 4,393 | 54 / 3,676 | 0.00936 mm |

Freyberg used a new MF6 6.6.2 run with storage output. Maximum sum
of absolute gross package rate errors divided by gross native throughput
was 3.25e-5 across the 25 steps, including SFR. No sparse recoveries.
The Zell references were saved MF6 6.6.2 runs at IMS DVCLOSE 1e-6
(6,950 and 9,733 s respectively). Their respective head RMS errors
were 0.000284 and 0.000360 mm. Gross DRN, GHB and RCH errors normalized
as above were 3.11e-10 and 5.18e-10. Independent cell imbalance was
3.45e-12 and 1.02e-14. There were 51 and 53 shifted corrections,
zero datum corrections. The second run explicitly requested compensated
heads and a 2,000 iteration budget. See [historical comparison against
both IMS settings](../benchmark_results/rust_cpu/README.md).

Hāwea's prepared 1,807 steps produced identical binary head histories
before and after the component checks, with 5,038 outer and 74,587 Krylov
iterations and peak relative imbalance 1.76e-6. The two runs took
342 / 484 s in solve and 474 / 651 s on the run clock under different
concurrent loads. This comparison cannot establish a speedup.

The bundled Canterbury check uses the 100 m grid, fitted stage-two
transmissivity and recharge scale, 300 m thickness and GHB multiplier 2.
Rust PCG and packed CUDA FGMRES took 62 and 43 iterations. Head differences
were below 5e-12 m. Centered finite differences and the conductivity
adjoint agreed to 1.1e-9 relative or better with GHB conductance held fixed.
This is a confined one-layer check, separate from the issued 250 m archive.

```sh
export DARCY_FLOAT=float64 CANTERBURY_FORWARD=bundled
CANTERBURY_LAYOUT=rust CANTERBURY_SAVE_HEAD=cpu.npy python -m working_tests.benchmark_npf_canterbury
CANTERBURY_DEVICE=cuda:0 CANTERBURY_LAYOUT=packed CANTERBURY_DENSE_HEAD=cpu.npy python -m working_tests.benchmark_npf_canterbury
```

[Matched CPU, CUDA and physical Vulkan timings](https://github.com/pdurney93/Gpu-execution/blob/78cf372e7817f4538dd5cc24e396471973d44fa1/platform/results/darcy-consolidation/README.md)
cover the same 4,650 free rows with independent acceptance.

## Branch disposition

The Rust CPU and GPU feature tips (051360c), Rust plan (d282aee)
and dev hardening (b4f4db0) were already ancestors of the baseline.
They are safe to retire. Main hardening points to the same commit
as main (92265fa). Keep main as the separate release history.
The two main cleanup branches include earlier packaging, comments,
CI and solver edits. The GHB staging fix and regional marker were
already present. Keep their historical review context until release
maintenance is closed. Ported main's restart and comparison safeguards
without replacing native setup, variable spacing or accepted heads.
A read-only comparison of 2e41980 found no additional Warp code outside
the independent Vulkan work. No DarcyWarp branches were removed.

## Resident Vulkan derivatives

Use the GPU Execution direct release worker from f3294ba or later.
Pass `npf_vulkan_calibration=True` to a direct 3D solve and construct
`NPFLinearization(model)` for JVP, VJP or weighted objective gradients.
The adapter maps physical DIS perturbations and observations with NumPy.
The same resident FGMRES graph solves for head or adjoint fields. The
two-layer test checks the transpose identity with face flows, prescribed
heads, conductivity, HFB, GHB, storage, DRN, RIV, EVT and reducing WEL,
then compares the anisotropic response with central differences.

For native histories, bind one operator after the accepted forward trajectory.

```python
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

heads, report = model.solve_transient_npf(
    dt=durations, head_prev=initial, ss=ss, sy=sy, npf_vulkan_calibration=True,
)
op = NPFLinearization(model)
try:
    response = op.jvp(dict(conductivity=dk))
    cost, gradient = op.objective_gradient(
        heads - targets, inverse_sigma, fields=("conductivity", "ss", "sy"),
    )
finally:
    op.close()
```

Conductivity has shape (layers, rows, columns, 3) ordered x, y, z.
Shared parameter gradients sum over time. The previous control applies
only to the initial head. Source directions, heads and observation weights
have a leading timestep axis. Scalar weights also work. Each action uses
one trajectory solve. Reverse diagnostics are in reverse chronological
order, while returned arrays remain chronological. The worker keeps the
forward trajectory. Host maps reuse the packed readback and construct
one endpoint at a time. Call op.refresh() after each new physical solve.

For a source-only action use
`model.solve_linearized_vulkan(forcing, transpose=True)` with chronological
(steps, layers, rows, columns) head seeds. Omit transpose for source
directions. Only free rows enter these actions. Each returns the field
history and true residual reports. A steady step breaks storage coupling.

For harmonic faces without HFB, passing a dictionary instead enables
the fused log-K calibration route. Supply log_direction, observations
(one source direction, target and inverse standard deviation triple per
step) and optionally gradient_only. Read info["calibration"]. Use
model.differentiate_vulkan to change directions without another forward
solve. A physical update requires a new solve. Use NPFLinearization for stream
derivatives. The fused log-K route excludes streams. Directed drain
continuation remains forward only.

Direct MF6 runs retain compatible periods on the device by default.
Durable checkpoints cover four accepted steps by default (the
output_buffer_steps setting) and the last step. Set checkpoint_interval=1
for durability at every accepted endpoint.

CUDA and direct Vulkan default to device acceptance. Use acceptance_mode
set to "independent" for external verification or "periodic" with a
positive acceptance_interval. Compensated heads, unproven dry component
grounding and directed fixed reservoir budgets retain additional checks.
Native Rust CPU uses its native checks by default. Benchmark regular runs
in device mode and report independent verification separately.

## Stationary solute on direct Vulkan

Use TransportSolver(problem, device="vulkan:0") for steady prescribed water
fluxes with FP64 concentration, SSPRK2 and either MUSCL or upwind. The
direct wheel must include gpu_execution.transport (fe577e1 or later).
The accepted and trial concentrations remain on the GPU. Only scalar mass
accounts, requested snapshots and observation samples return to the host.
The standard solver applies its existing step and cumulative mass tests,
positivity checks and retry rules. For implicit transport specify
method="backward_euler", advection="upwind". The solver binds constant
water and dispersion once per reset. Run tests/test_shared_diffusion.py with
FINITE_VOLUME_BIN pointing to a release worker to exercise the bridge.

## Native CUDA storage histories

For three uniform layers with a convertible top, no head-dependent
packages and no explicit hierarchy, Krylov or Newton override, the
history driver selects a packed FP64 V-cycle from 100,000 sites and
cached mixed K-cycle line factors from 500,000 sites for moderate
conductivity contrast. Contrast over 100 in any direction keeps the
packed FP64 inverse. The outer solve and physical stopping tests remain
FP64. Explicit layout and graph settings take precedence.

On a physical GTX 1050 the four-step 124,131-site solve took 0.497 s
and the 592,515-site solve took 2.144 s using the new defaults.
Both reproduced their corresponding explicit profiles without recovery.
Use working_tests.benchmark_resident_models with transient or large
and the auto profile. See the [native comparison data](https://github.com/pdurney93/Gpu-execution/blob/013b24e/platform/results/darcy-consolidation/README.md)
for earlier automatic, explicit and direct Vulkan controls.

## Hāwea production profiles

With automatic precision and default options, a transient MF6 model
with SFR, two to four layers and no pass-through cells uses packed
FP64 on CUDA. The prescribed-stage profile applies when all reaches
have specified stage and the GHB roundoff bound exceeds the strict
absolute tolerance on a convertible model. It uses restart 40,
inner forcing 1e-5 and final relative tolerance 2e-6. Other stream
steps keep their regular controls. Explicit settings take precedence.

[GTX 1050 production comparison](https://github.com/pdurney93/Gpu-execution/blob/7336178/platform/results/darcy-consolidation/hawea-production.json)
covers all 1,807 steps, output at every step, checkpoints every four
steps and device acceptance. Both applications used precompiled kernels
and fresh sessions on the same card.

| Backend | Model prep s | Numerical setup s | Solve s | Wall s |
|---|---:|---:|---:|---:|
| Warp CUDA | 5.57 | 9.11 | 60.97 | 115.67 |
| Direct Vulkan | 1.79 | 16.28 | 48.88 | 97.85 |

The direct worker retains compatible plans across periods. GPU Execution
8959c01 shares repeated inputs within each schedule update. Storage and
GHB totals use the accepted device state. Earlier direct runs took
63.19 and 25.70 seconds of cumulative setup before these optimisations.
The saved Vulkan heads were unchanged. Against Warp CUDA, the active
head difference was 5.53e-6 m RMS and 0.00808 m maximum. The separate
offline storage comparison took 37.98 s for both histories.

## Transient solute on direct Vulkan

Use TransientTransportSolver(grid, device="vulkan:0") for FP64 SSPRK2
on wet active cells. The shared worker updates solute mass at both
water stages and derives concentration from the new volume. It keeps
trial and accepted mass separate. An interval checkpoint copies both
accepted fields on the device. Upwind and MUSCL share the stationary
flux, dispersion and donor limiter implementation. For changing dispersion, both
SSPRK stages use the union of their face columns and the resident
stencil. Missing coefficients contribute zero. A new column outside
the resident stencil requires a new plan. Use GPU Execution main from a7c1c0e for
backward Euler with upwind. Wetting or drying automatically uses one
implicit event step even under SSPRK2. Inventory in an isolated dry
cell includes retained loading and dissolves on rewetting. Implicit
steps bind the endpoint stencil only and share the direct solver's
restarted Krylov implementation with a diagonal preconditioner.
The restart range is 2 to 64. An exhausted iteration budget rejects
the trial and leaves the accepted state available for a smaller step.

Run working_tests.benchmark_resident_models with case interval and
profiles auto and vulkan separately. On the GTX 1050, carrying forward
each accepted stage and reusing the grid cut 32-step wall time from
2.759 to 0.871 s on CUDA and 2.836 to 0.906 s on Vulkan. Trial requests
with scalar reports took 0.099 and 0.037 s respectively. Both accepted
all steps without retry and preserved mass to better than 1e-12 relative.

Case implicit uses the same four intervals and output schedule. Warm
trials took 0.125 s on Vulkan and 0.448 s on Warp CUDA, with wall times
of 0.978 and 1.152 s respectively. Both used 152 iterations and zero
retries. Maximum concentration difference was 1.89e-15. Relative mass
errors were -4.04e-10 on both against the native 1e-9 bound.

## Direct heat transport

Use HeatSolver or DarcyHeat with device="vulkan:0", FP64 and upwind,
tvd or mf6_tvd advection. Heat and solute share the same orthogonal face grid. Thermal
steps use harmonic conductivity, bulk solid and fluid storage, thermal
dispersion, gross sources and withdrawals, prescribed inflow temperature,
specified boundary temperature or flux, and signed heat input. The solve
uses temperature increments with true residual tolerances of 1e-11 W
absolute and 1e-11 relative. Each steady component needs a thermal anchor.
The water and energy checks precede acceptance. Checkpoints restore the
accepted temperature, water inventory, clock and budget. For repeated
histories restore a checkpoint on the same solver to reuse preparation.

The direct TVD solver uses the native directional or strongest-inflow
face rule, a damped Newton solve with analytical limiter derivatives,
two upwind Jacobi sweeps and the original nonlinear residual target.
A rejected trial preserves temperature, time, water and budget.
Use the heat case in working_tests.benchmark_resident_models for four
changing volumes with reversing flow. Run the auto and vulkan profiles
one after the other. Each records warm reconstruction and an additional
evaluation from the same initial checkpoint.

The GTX 1050 used 67 Krylov iterations per four-step case. Maximum
temperature difference was 6.22e-15 °C. Sharing the face grid cut setup
from .118 to .094 s on Vulkan and .046 to .015 s on CUDA. Warm wall time
including setup was .161 s on Vulkan and .067 s on CUDA. Restore and
replay took .081 and .043 s. CUDA remains faster for this case.

With --heat-advection tvd the GTX 1050 took 86.3 ms on direct Vulkan
and 101.8 ms on Warp CUDA for all four advances. Both accepted 20 Newton
updates and used 71 Krylov iterations. Maximum temperature difference
was 3.55e-15 °C. Setup took 112.3 and 16.7 ms, so warm wall including
setup and output favoured CUDA at 119.1 ms versus Vulkan at 207.0 ms.

## Native routed sensitivities

For a steady model or native transient history with rectangular or tabulated SFR
networks, pass npf_vulkan_calibration=True and construct NPFLinearization
as above. Use the direct worker with Session.bind_channel_partials.
The sfr direction has shape (reaches, 5) in package order with columns
inflow, lateral, rainfall, bed conductivity and Manning roughness.
sfr_evaporation and the optional sfr_stage are vectors. With
boundary_flows=True the sfr output columns are depth, outlet discharge
and exchange into the stream. Supply the same shape in boundary_forcing
for a reverse action. Histories prepend time to outputs and accumulate
shared parameter gradients. The GPU propagates routed influences during
both matrix actions and true-residual checks.

Active reaches use the regular branch or a restricted dry direction. Detached
reaches route flow with zero bed exchange. Inactive reaches have zero
forcing and no incoming transfers. A mapped reach can use a prescribed
stage. A reach may share that cell with other reaches.
Confluences and fixed fractional splits work on acyclic networks. Use
sfr_forcing to change ordinary receiving fractions or diversion requests
between timesteps while preserving network topology. The sfr_diversion
direction follows network.diversions order across packages. It perturbs
the requested value on each step. All priorities consume remaining
flow in order, then ordinary splits share the remainder. The derivative
uses the active branch at an allocation threshold. Active stages use
the wetted top width and max_picard on device. Hold dry inlet and dry checkpoint
discharges fixed. Use sfr_previous_depth for the right derivative at
zero depth where the storage equation is regular. Perturbations of
a dry inlet discharge or a dormant depth are rejected. tests/test_shared_channel_adjoint.py checks the
native parameter and observation ordering against central differences,
the transpose identity and native Warp CUDA.

## Direct 2D unconfined flow

Select device="vulkan:0" and formulation="unconfined" in the 2D
solver or use solve_transient_2d_unconfined. The native Picard driver
forms the capped saturated thickness, updates transmissivity and GHB
conductance, and applies the existing secant or fixed storage law.
Each frozen system uses the direct packed FGMRES plan, even on a thin
grid. The period balance still checks local and component errors at
the accepted head. Initial head and previous storage head may differ
in 2D and 3D. Use a worker with Grid::encode_with_previous.

Only linear iterations are GPU resident in this 2D driver. The host
still updates each Picard iterate. Inspect linear_solves,
linear_plan_reuses and numerical_solution_seconds for total linear
work. The dedicated Warp transient fast path, semismooth Newton and
2D SFR are separate schemes. Use native layered NPF for a resident
Vulkan time history when that is the intended physical law.

## Kinematic SFR history on direct Vulkan

SFRPackage.storage_weight enables kinematic storage in a
native 3D transient history. Set initial_stage or restore a channel
checkpoint before calling solve_transient_npf. The worker consumes
the initial pair of discharges once and retains all accepted endpoints
on the GPU. Histories return signed storage releases, Courant numbers
and reach budgets in package order. Save model.sfr_state() alongside
the matching groundwater heads and restore with restore_sfr_state.

tests/test_sfr_history.py exercises four changing inflows, evaporation,
both Courant branches and a restart after step two. On the GTX 1050
heads, depths, exchange, release, evaporation and outlet flow agreed
with native CUDA within 1e-8 in model units. The independent audit
and resumed trajectory passed. The direct schedule used one bulk
readback and no intermediate solver head readbacks.

For a wet trajectory use sfr_previous for an initial discharge direction
with two columns per storage reach, inlet then outlet. The alternative
sfr_previous_depth uses equivalent changes in Manning depth. Hold the
initial discharges fixed for roughness derivatives. Supply the initial
direction separately if the checkpoint depends on roughness. Observe
sfr_state with shape (periods, storage reaches, 2) for both endpoints.
Reverse actions apply the discharge recurrence in reverse chronological
order. The active Courant branch is held fixed. The three-step native
test perturbs inflow, lateral supply, rainfall, bed K, roughness,
evaporation and checkpoint discharges together. It checks both head
and reach outputs against central differences and the transpose identity.

## Saved native adjoint steps

With a direct worker providing Session.checkpoint_linearized, call
saved = op.checkpoint() after constructing or refreshing NPFLinearization.
After another accepted solve at fixed geometry and conductivity call
op.refresh(conductivity_changed=False). op.restore(saved) selects the
earlier Jacobian for jvp and vjp without changing the current groundwater
heads or SFR state. Refresh to return to the latest Jacobian and call
saved.close() to release the device slot. A conductivity refresh invalidates
prior checkpoints. Retaining an incompatible schedule, including a
separate steady step before a transient run, keeps its worker alive.
Prefer solve_transient_npf for a whole trajectory. A saved action uses
one additional temporary device slot and performs no nonlinear solve.

### Tabulated channel geometry

Use Reach.cross_section or the package section overrides in normal NPF
construction. Each point supplies station, height and roughness multiplier.
Empty sections retain the rectangular solver. Local derivatives include
the wetted perimeter, top width and section rating slopes. Inputs to
sfr_previous_depth use the inverse rating of that section. The direct
worker selects the tabulated specialization only for schedules with tables.
The six-reach layered test matched native CUDA active fields and stream
rates within 9e-13. Device iteration times were 0.284 s on Vulkan,
11.005 s on packed CUDA and 13.509 s on automatic dense CUDA. See
[the matched measurement](https://github.com/pdurney93/Gpu-execution/tree/main/platform/results/darcy-consolidation)
for timing scope and independent audits.

## Reading NPF timings

Use solve_seconds for the iterative work, including nonlinear updates,
preconditioner refreshes, recovery inside the solve and convergence checks.
The direct native call also exposes this as seconds. numerical_solution_seconds
is the established inclusive interval of numerical_setup_seconds,
solve_seconds and solution_retrieval_seconds. Report independent_acceptance_seconds
and public wall time separately. A resident schedule charges bulk setup
and retrieval only once. Use the existing solve_seconds or seconds field
for historical Vulkan receipts before this change, where the inclusive
field omitted setup and retrieval. Compensated retry diagnostics report
the failed attempt separately. Model translation and output writing are
outside the iteration timer.

## Native Vulkan period reuse

A single solve_transient_npf call shares the validated grid, conductivity,
storage coefficients and fixed masks. Repeated durations with an unchanged
stream binding share packed schedules. Each source field still reflects
that period's multiplier, recharge and wells. The accepted previous head
moves with each step. Scheduled independent verification and the extra
dry-component check retain the previous storage derivative.

The native history report separates schedule_preparation_seconds,
numerical_setup_seconds, numerical_seconds, solution_retrieval_seconds,
production_acceptance_seconds and independent_acceptance_seconds. The
inclusive seconds measurement also covers host bookkeeping and receipts.

GTX 1050, locked release worker 42a37cd, warm second call under cProfile.
Use working_tests.benchmark_npf_packed.build with shape (2, 80, 128),
fraction 0.65, the returned h as head_prev, the top layer convertible,
Ss 0.0002, Sy 0.2 and npf_vulkan_calibration=True. Repeat durations
[0.25, 0.25, 0.5] eight times. Use multipliers 1.0, 0.9 and 1.2 for
eight consecutive steps each.

|Seconds|Prior|Shared periods|
|---|---:|---:|
|Setup including restore|0.0982|0.0279|
|Numerical solve|0.2928|0.3056|
|Output|0.0246|0.0284|
|Warm wall|0.4686|0.4217|

Both calls used 337 Krylov iterations. The improvement came from setup.
The run used device acceptance and one trajectory readback. All 24
head fields, the source JVP and source VJP matched the prior result.
The transpose product error was 1.09e-11 or smaller. The periodic test
compares each endpoint and storage budget with independent one-step solves.

## Canterbury adjoint field mapping

On the 100 m packaged fit, run
`python -m working_tests.benchmark_native_calibration vulkan result.npz`.
The direct worker was 42a37cd on GTX 1050. Model load and construction
took 0.205 and 0.178 s. Medians over three warm K updates follow.
The CUDA references are the existing matched runs.

|Seconds|Warp CUDA auto|Warp CUDA packed|Prior Vulkan|Vulkan with reused indices|
|---|---:|---:|---:|---:|
|Numerical forward|0.349|0.348|0.204|0.196|
|Tangent|0.210|0.212|0.209|0.185|
|Reverse|0.203|0.204|0.224|0.190|
|K update through objective and gradient|0.949|0.914|0.867|0.763|

Warm Vulkan setup took 0.207 s, readback 0.020 s and binding 0.029 s.
Setup increased relative to the earlier 0.141 s measurement. The physical
solve used 11 outer and 63 Krylov iterations with no recovery. The
tangent and transpose took 33 and 34 iterations. The worker reported
197,227,552 allocated bytes. Python peak RSS was 596,168 KiB. Independent
audits were disabled in the production measurements. The centered
objective derivative agreed to 7.08e-10 relative and transpose errors
were below 1.16e-11. Fixed, repeated and pass-through faces retain their
physical orientation. Stream and well records still accumulate by cell.

With the subsequent shared conductivity update, the same benchmark took
0.106 s for setup, 0.194 s for the numerical solve and 0.663 s for the
warm objective and gradient. The worker received 13,685,376 bytes of a
41,364,744-byte model. The 0.0075 s pipe write is included in setup.
This measures Python to Rust transfer. GPU upload remains part of setup.
The additional input snapshot raised Python peak RSS to 620,100 KiB.
The latest head, tangent and three gradient fields matched the previous
Vulkan run. The largest absolute difference from packed CUDA was below
3e-14. The earlier iteration counts and acceptance settings apply.

Device-accepted native Vulkan models now bind the validated positive
session faces for flux and derivative output. This includes barrier and
vertical pass-through connections. The cache distinguishes the prepared
face revision from independent assembly. The audit regression injects
a reciprocal face error and verifies that an independent run rejects
the resulting heads. Imported models retain their own setup.

With GPU Execution 0e36479 the GTX 1050 warm Canterbury setup was
0.092 s. Worker submission took 0.008 s within setup. Numerical forward
took 0.195 s, retrieval 0.016 s, tangent 0.175 s and reverse 0.187 s.
The warm objective and gradient took 0.633 s compared with 0.914 s for
packed Warp CUDA. Python peak RSS was 618,616 KiB. Centered derivative
error remained below 7.08e-10 relative. The same physical gates passed
in 11 outer and 63 Krylov iterations with no recovery.

## Transport on proportional wet storage

A common factor on all active wet volumes scales orthogonal dispersive
face coefficients and prescribed concentration offsets by that factor.
Keep the interval reference and recompute the stability limit from its
diffusive and advective parts. Use general preparation for cross terms,
a changed wet mask or unequal ratios. The Vulkan worker accepts one
reference operator and both stage factors with exact endpoint volumes.

The 32,768-cell GTX 1050 interval fixture took 0.516 s on Vulkan and
0.518 s on CUDA graphs for 32 SSPRK2 steps. Backward Euler took 0.646 s
and 0.988 s respectively. Both took 152 linear iterations with no
rejections. Numerical trials took 0.039 and 0.108 s explicit and 0.118
and 0.488 s implicit. The separate inventory audit took under 0.001 s.
Maximum final concentration difference was below 2e-15. Run
`python -m working_tests.benchmark_resident_models interval vulkan result.npz`
and use implicit or auto to change the method or use Warp CUDA.
