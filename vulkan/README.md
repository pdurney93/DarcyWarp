# Experimental direct Vulkan groundwater solver

This standalone Rust binary implements the Cartesian
packed FGMRES path. It accepts a masked DIS grid, prescribed heads and a signed
source. It has no runtime dependency on Warp, Python or a CUDA library.
DarcyWarp is needed to prepare the benchmark and independently audit results.
Keep this experiment separate from the production solver.

## Reproduce

Use a Rust toolchain with edition 2021 and slice::as_chunks support, ash 0.38,
glslangValidator and spirv-val. Use the same Python environment as
working_tests/benchmark_cuda_packed.py. From the repository root, run

```sh
export DARCY_FLOAT=float64 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. DARCYWARP_PREP=numpy
cargo test --release --manifest-path vulkan/Cargo.toml
cargo build --release --manifest-path vulkan/Cargo.toml
python vulkan/fixture.py export /tmp/dw.input
python working_tests/benchmark_cuda_packed.py /tmp/cuda.json --save /tmp/cuda.npy
vulkan/target/release/dw-vulkan /tmp/dw.input /tmp/dw.head 24 3
python vulkan/fixture.py verify /tmp/dw.head --reference /tmp/cuda.npy
```

Set DW_VK_PCI to a PCI address such as `0000:01:00.0` to pin a device with
VK_EXT_pci_bus_info. Otherwise a discrete GPU is preferred. Vulkan 1.2,
shaderFloat64, robustBufferAccess, six storage bindings and 256 invocations
per workgroup are required. Use VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
for correctness runs only. Append `shared` to the binary invocation for the
portable shared-memory ordered reduction. The auto path selects `lanes` on devices
with 32-wide subgroup shuffle support. It writes one FP64 value per subgroup
and folds each eight-leader sequence in the final kernel. `shuffle` instead
combines the leaders in the first kernel. All three use descending offsets
16, 8, 4, 2, 1 followed by serial leader sums and the 256-lane strided final
sum. `tree` explicitly requests a different reduction order for experiments.
Validate the ordered paths on every new adapter with
`cargo test --release --manifest-path vulkan/Cargo.toml -- --ignored`.
This compares a complete projection and norm against an independent ordered
CPU calculation, including cancellation, a partial tile and over 256 tiles.
For `lanes`, DW_VK_BLOCK selects 32, 64, 128 or 256 threads per projection
workgroup. Logical tiles always contain 256 elements, with zero padding.

For the restart case add `--grid 161 257 --contrast 2` to all Python commands,
`--restart 16` to the CUDA command and replace 24 with 16 in the native
command. Use `--grid 961 1025` and restart 24 for the large case.

### Optional FP32 preconditioner storage

Use `DW_VK_Z_BITS=32` or the `compact` benchmark variant to store only the
V-cycle corrections and completed Z columns in FP32. The default remains
64 bits. All coefficient arithmetic, V, projection, true residuals, head
updates and physical acceptance stay FP64. The Jacobian and the final
correction both promote the same stored Z entries. Stores during smoothing
also round, so iteration histories may differ. A non-finite stored value
invalidates the solve. Rerun in FP64 on failure.

The Z allocation must hold at least one full FP64 head vector even for
restart one. The line search reuses that memory after correction, with an
FP64 descriptor interpretation and a barrier before the next cycle. Each
additional Krylov column needs 12 bytes per free row in compact mode,
including the FP64 V vector. This is an experimental memory option.

## Contract and scope

The little-endian DWVK0001 file contains three u32 dimensions (x fastest),
one byte per cell (inactive 0, free 1, prescribed 2), then six FP64 planes
in DIS order. They are initial heads with prescribed values installed, source,
principal row scale and the three positive-direction saturated conductances.
There are no solved heads or preconditioner factors in the input. The output
is one FP64 value per free cell in increasing DIS order. The audit restores
the immutable prescribed values, checks all active heads against CUDA when
provided, and reruns the independent NPF reference including grounding and
local balance.

Rust builds colour permutations, six direction-major signed adjacency planes
and eight child slots per parent. Negative links encode missing (-1) and
prescribed (-2 and lower) heads. Only positive faces count towards grounding.
Device assembly gathers crossing faces and anchors, rejecting invalid diagonals.
The V-cycle uses forward red then black and reverse black then red sweeps,
the six extra coarse sweep pairs and gain 1.7. Restriction gathers the four
possible red children in increasing corner order. The CUDA atomic order is
not prescribed, so bitwise agreement across backends is not guaranteed.

V is in compact DIS order. Z stores independent preconditioned columns in
colour order. A complete cycle writes directly to the current Z column. The
Krylov product fuses the first dot. Each of two modified Gram-Schmidt passes
fuses the vector update with the next dot or norm. Givens rotations,
triangular solves, accumulation and the fresh scaled true residual run on
device. A failed estimate tightens only the subsequent estimate. Rust checks
restart stagnation and enforces the true target and the physical acceptance
test. The line search caps the initial displacement at 50 m and tests up
to 20 successive halvings against the dual flow and head merit. The dead
first Z column holds the last accepted head throughout rejected trials.
Breakdown, budget exhaustion and unsupported recovery fail closed. Use production DarcyWarp for sparse recovery. Never interpret a failed native run as a qualified solve.

The JSON Lines stream separates topology, pipeline construction, recording and
restoration from solve time. Run zero is cold. Subsequent runs restore the same
initial heads and rebuild numerical factors on device. The recorded solve time
includes scalar readbacks and Rust decisions, excluding disk I/O, model
preparation, final output transfer and independent verification. GPU timestamps
span complete submitted commands. Allocated bytes cover all explicit Vulkan
buffer allocations including the 8 MiB coherent staging buffer, excluding
private driver and pipeline memory.

The context adapts AGPL-3.0-only code from
[pdurney93/Gpu-execution at f98bbdf](https://github.com/pdurney93/Gpu-execution/blob/f98bbdf/native/rust/vulkan-probe/src/context.rs).
The solver follows DarcyWarp dev 0d0dec2, especially npf662_packed.py,
npf662_fgmres.py and npf662_kernels.py.

## Replay and measurement

`DW_VK_BATCH=4` records four columns per decision interval. Set it to the
restart length to record the entire block. Each batch resets a small table
of indirect dispatch sizes. Givens rotation zeros those sizes on exit.
The first column uses direct dispatch. The remaining columns read the table,
including barriers from compute writes to indirect reads. Dispatch counts
include zero-group commands. The usual default is four, limited to restart length.
Use DW_VK_BATCH=1 for direct dispatch only.

Large levels compute red residuals in contiguous order into the unused
Arnoldi work buffer before gathering them by parent. DW_VK_SPLIT=0 restores
the direct stencil gather. The last level runs all 15 colour sweeps in
one workgroup with shared memory when it fits and has a parent. Set
DW_VK_COARSE=0 to replay separate sweeps. The anchor and RHS arrays share
storage because assembly finishes before the first cycle. Column zero
initialises the correction only at the first iteration of a new solve.
Restarts retain its value for the next triangular correction.

`DW_VK_PROFILE=1` adds per-dispatch timestamps where supported. Each
kernels_ns entry gives count and cumulative nanoseconds up to that dispatch,
including its synchronization and timestamp overhead. Use separate runs
without profiling for numerical comparisons.

Use `python vulkan/benchmark.py /tmp/results.json --binary vulkan/target/release/dw-vulkan`
for sequential CUDA, Vulkan, Vulkan, CUDA trials. Set `--case restart` or
`--case large` for the other matched cases. To test Vulkan against saved
active heads use `--reference /tmp/cuda.npy --order auto shared auto`.
The receipt records executable and fixture hashes, revision, raw timings,
temperature and clock samples where available, solver controls and the final
independent verification per process.

## Confined stress periods

Run the prepared four-step MF6 comparison from the repository root.

```sh
python vulkan/scheduled.py export /tmp/series.dwvk
vulkan/target/release/dw-vulkan /tmp/series.dwvk /tmp/series.head 24 2
python vulkan/scheduled.py verify /tmp/series.head
```

The prepared fixture starts steady and takes transient steps of 1, 2
and 1 days. It exercises elastic storage, duplicate signed wells, recharge,
general heads, drains, rivers and prescribed heads. The exporter rejects
changes in the prescribed mask, pass-through cells and unsupported
packages. Every component still requires a prescribed path. Inputs to
`--setup` must be prepared DarcyWarp files. Supply matching double-precision
heads via `--mf6` for verification. The audit reads the previous native
solution at each step and independently evaluates the water balance,
including local closure, before comparing all active heads.

DWVK0003 starts with the same grid data as DWVK0001. A u32 step count
follows. Each step starts with a u32 period type (0 steady, 1 transient)
and a u32 entry count, then free-row FP64 arrays for
signed and gross source, integrated storage capacity divided by dt,
GHB conductance and stage, then n+1 CSR offsets encoded as exact FP64
integers. Each entry stores conductance, level, bed and kind (0 for DRN
and 1 for RIV). Prescribed heads in DIS order finish the record.
All forcing is resident. The device snapshots the preceding accepted
head and updates equation scaling and hierarchy anchors each step.
Each physical evaluation refreshes the actual Jacobian tangent, including
after every rejected trial. Static face conductances, maps, pipelines,
Krylov storage and the Arnoldi graph survive stress-period changes.

The Rust loader shares immutable, bit-identical input fields across
steps. It compares complete bit patterns after a fingerprint match
and compacts validated data before reading the next step. CSR offsets
and entries stay together, as do specific yield, prescribed heads
and stream data. The stage command supplies offsets for every field
in that step. State, history, slopes and corrections never alias
these fields. A one-step run skips the comparison. The input format
stays unchanged. `schedule_saved_bytes` counts avoided FP64 payload.
Use `committed_bytes` for device allocation including alignment after each step.

Each JSON line reports one step. The first step restores the initial
state once per simulated history. The per-step output copy on device
is measured separately in archive_s and costs one extra submission.
Only the final repetition's full history is downloaded for verification.
Forcing and output storage grow with step count. This mode targets short
schedules. Longer series need a bounded staging queue.

For matched implementation studies, pass the following names to
`benchmark.py --order` with an existing `--reference` or start with
`cuda`. The raw settings record the selected path in each trial.

| Name | Operation |
|---|---|
| auto | Device-selected ordered reduction, default scheduling |
| direct | One direct column per submission |
| restart_block | One indirect batch per restart |
| encode | Re-record each Arnoldi batch immediately before use, retaining Vulkan command allocations |
| persistent | Reuse immutable Galerkin factors after the cold solve |
| gather | Evaluate child stencils inside the gather |
| separate | Separate coarsest colour passes |
| shared, shuffle, lanes, tree | Select the reduction order or implementation explicitly |

DW_VK_REENCODE=1 enables the encoding control. Its encode_ns is included
in linear_s and solve_s. DW_VK_REUSE=1 only applies to an immutable
DWVK0001 fixture within one process. Scheduled problems always rebuild
anchors and factors. Default reference timings include numerical assembly.

### Vertical line control

For multilayer steady or scheduled fixtures select `--order lines` in the
benchmark or `DW_VK_LINES=1` on the executable. This is a different
established preconditioner and may change the iteration count. It is
separate from the matched point-smoother reference. The grid coarsens
only horizontally. Adjacent vertical rows share a colour and each
negative upward link starts a new free segment. Within a segment the
Thomas recurrence follows the two vertical links. Negative links
stop substitution, including at internal prescribed heads.

The factor shader overwrites dead diagonal storage with multipliers,
rejects invalid pivots and leaves the anchors intact for aggregation.
One invocation owns each segment. Forward elimination reuses Arnoldi
scratch in FP64. Only red rows contribute to the residual after a
black sweep, by horizontal coupling at up to two corners per aggregate.
The coarse gain is 1.5. The reverse sweep replaces every black value.
The ignored GPU integration test manufactures heads on seven layers
with internal holes and prescribed cells and checks both Z widths.
For scheduled lines, each trial rebuilds the hierarchy from the current
Jacobian tangent before the physical decision. This keeps the factors
consistent across DRN and RIV switches and rejected trials. The column
graph reads the period type from device state. Transient steps halve
each aggregate's horizontal face contributions and use unit prolongation
gain. Steady steps recover full horizontal scaling and gain 1.5.
A period with zero storage is still transient when tagged as such.
Older DWVK0002 schedules lack period types and remain supported by point
smoothing. Re-export them to enable lines.

With three layers and identical free masks, the line solver uses
constant layer strides within each colour. It keeps all three Thomas
intermediates in registers. This layout is invariant under horizontal
coarsening. Use `--order segments` or set `DW_VK_PLANES=0` alongside
`DW_VK_LINES=1` to force linked traversal for direct comparison.

## Confined directional derivatives

Use a weighted head objective with one log multiplier for all three
conductivities of each free cell, plus an additive source. In the
following example two unrelated directions and observation fields
reuse an accepted forward solve, the unchanged hierarchy, the two
Krylov bases and the recorded Arnoldi commands.

```sh
python vulkan/sensitivity.py /tmp/check.json --binary vulkan/target/release/dw-vulkan --fd --cuda
```

The finite-difference check solves independent perturbed CPU systems
and checks the tangent and objective derivative. Reserve it for small
grids. The optional CUDA check runs after the native process exits and
compares the three fields to Warp's JVP and VJP. Inputs are resident
during both timings. CUDA returns three directional conductivity
components and the Python check applies the log transform after timing.
Vulkan writes the combined log gradient directly. Native timing includes
archiving the results on device. Both exclude final bulk download.

DWVK0004 extends the steady harmonic fixture with a little-endian u32
pair count, three free-row FP64 half-resistances in x, y, z order and
four free-row FP64 fields per pair. The fields are log-K direction,
source direction, observed head and inverse standard deviation. All
arrays follow free DIS order. Fixed heads and their conductivities are
constant. Each pair appends three arrays to the forward head output,
in tangent, source gradient and log-K gradient order. The device retains
the inputs and outputs for the entire run. The extra storage is
`8 * (3 + 7 * pairs)` bytes per free row.

For harmonic conductance C and cell half-resistance r, the derivative
of C with respect to that cell's log multiplier is C²r. The forward
sensitivity subtracts the induced flux divergence from the perturbed
source. The reverse pass solves the transpose of the **physical**
operator, then applies the same face derivative using the adjoint
jump with zero variation on prescribed rows. The physical operator
is symmetric here. Row scaling is applied after transposition in both
the matrix and right-hand side. These solves require a recomputed
relative residual of 1e-11 and cap the iteration count at 500. A zero
right-hand side clears the correction and skips Arnoldi. This static format requires confined cells and excludes streams and barriers.

### Confined transient derivatives

Run the four-step prepared MF6 fixture, including a steady start, GHB,
DRN, RIV, changing forcing and two timestep lengths.

```sh
python vulkan/transient_sensitivity.py /tmp/series.json --binary vulkan/target/release/dw-vulkan
```

The driver checks every endpoint against MF6 and the independent
physical evaluator. It verifies the full trajectory using two independent
perturbed CPU solves and a transpose test. Use `--grid 15 23 --fd` for
a masked three-layer check. Larger synthetic grids omit finite differences
by default but retain forward checks, weighted loss and transpose checks.

DWVK0008 places the DWVK0004 derivative payload before the DWVK0003
step count. Each complete series has one input quartet per endpoint,
in chronological order. Call `scheduled.write_steps` with `derivatives`
set to the flattened list of quartets. The output starts with every
forward head, then one derivative triplet per quartet. Each log-K
gradient is the contribution of that endpoint. Sum over time for
a parameter shared across steps. Changing prescribed values are allowed,
with zero variation in prescribed heads and K. Storage is fixed.

With elastic rate C at a transient step, the tangent RHS gains
C times the preceding tangent. The adjoint RHS gains the **next**
step's C times the next adjoint. A steady step cuts this coupling.
Every accepted endpoint stays on device. In each sweep the stage
kernel restores its prescribed heads and active DRN/RIV slopes and
rebuilds the corresponding hierarchy. An exact switch rejects the
derivative. This differentiates the local branch only. The same
true residual check applies at every endpoint. A zero input does
not skip a nonzero contribution from another timestep. The current
implementation stores every step's inputs, heads and derivative
outputs, so its memory scales linearly with the number of steps.

When every step uses the same permeability field, pass `--shared-k`
or set `shared_k=True` in `write_steps`. DWVK0009 accepts one series
only. The initial derivative count must equal the step count. After
the three resistance arrays, supply one log-K direction followed by
a source direction, observation and weight per endpoint. In the
output the forward heads precede chronological tangent and source
gradient pairs, then one static log-K gradient. Each free cell owns
its accumulation in reverse step order, starting with an overwrite
on every replay. This saves two FP64 fields per additional step and
avoids summing time contributions on the host. Use DWVK0008 when
separate endpoint contributions are required.

### Static log-K calibration without tangent output

For DWVK0009 and DWVK000B only, run the binary with
`DW_VK_GRADIENT_ONLY=1` to request a forward and reverse sweep. Use
the same input file. The reader still validates all fields but skips
uploading the perturbation directions. Each reverse step consumes the
future adjoint before overwriting its storage. A steady step breaks
the coupling to the preceding step. An initially
empty direction never reuses a previous correction.

The output contains the forward heads followed by one static log-K
gradient in free DIS order. Sum the per-step VJP losses for the
objective. This mode intentionally omits source gradients and tangents.
With T steps it saves 3T FP64 fields on device relative to the full
shared-field run, and 2T FP64 fields of download. It still stores all
forward heads and the observation series.

Add `--shared-k --compare-gradient-only` to the Python transient
sensitivity driver to run both variants separately. The driver checks
the complete sweep against the independent physical and transpose
tests, then compares all forward heads and the static gradient bit for
bit and checks the losses on every replay. Pass `--fd` for finite
differences on small synthetic grids.

### Convertible transient derivatives

The scheduled derivative formats DWVK000A and DWVK000B pair the derivative
payloads of DWVK0008 and DWVK0009 with the geometry and specific yield of
DWVK0005. Both tangent and adjoint use current endpoint coefficients.
Streams, horizontal flow barriers and directed drain continuation are
excluded. Use the same persistent point or vertical line hierarchy as
for forward execution.

```sh
python vulkan/transient_sensitivity.py /tmp/wet-series.json \
  --binary vulkan/target/release/dw-vulkan --grid 15 23 --convertible --shared-k --fd
```

The synthetic test starts dry on part of the upper layer. The first step
is steady, followed by three changes in forcing and two step lengths.
Independent Newton solves perturb both sources and log K in both
directions. The transpose test compares the weighted tangent with the
sum of the source and log-K gradient products.

The stage kernel restores the endpoint, prescribed heads and current
boundary slopes. After a barrier one work item per free cell reconstructs
its four horizontal donor derivatives. Conservation makes each transposed
off-diagonal the negative of the corresponding local face derivative.
The diagonal stays unchanged. Apply row scaling after transposition.
For full harmonic weight C, donor saturation S and half-resistance r,
the log-K derivative uses C²Sr. Saturation enters once. Vertical faces
use S = 1. Line smoothing keeps full and current weights separate.

Storage has the form F(h) − F(h_old). The tangent couples to the
preceding solution with F′ at its accepted head using the current
step's rates. In reverse use the next step's rates at the current head.
A steady step still disconnects the two states. The gradient describes
the accepted branch. An exact donor tie with unequal saturation,
or an exact active DRN or RIV switch, rejects differentiation.

### Testing capacity

The native benchmark can run above CUDA pool capacity using a separate
CPU physical and water balance audit. In this mode there is no CUDA
reference or head difference. Choose a problem that fits the device and
leave room for the display, driver, pipelines and other processes.

```sh
python vulkan/benchmark.py capacity.json --binary vulkan/target/release/dw-vulkan \
  --case capacity --order compact --independent-only --repeat 2
```

The device reports the largest local heap's initial available bytes using
VK_EXT_memory_budget when advertised, otherwise the raw heap size. Each
allocation is checked against the remaining snapshot of its own heap.
Availability can change during a solve. The six logical buffer sizes in
order are FP64 fields and scratch, indices, V, Z plus coarse vectors,
scalar state and indirect commands. The allocated byte count also
includes the coherent staging buffer and Vulkan allocation padding. It
excludes driver-managed pipeline and command-buffer allocations.

### Growing a restart workspace

The default `DW_VK_BASIS=full` binds all of V and Z at startup. On devices
supporting sparse buffer residency and a compute queue with sparse binding,
`DW_VK_BASIS=lazy` reserves the same virtual ranges and binds pages before
each new Arnoldi batch. Try `--order auto lazy compact lazycompact` to compare
both policies and both Z widths. The solver rejects a requested sparse path
on unsupported devices. It never shortens the Krylov restart to fit.

V and Z are column-major. V also holds component labels, Z also holds trial
heads. The first bind covers both aliases and the coarse correction vectors
at the end of Z, including any partial page shared with a fine column.
The solver waits for prior work, binds both buffers together and waits for
completion before replay. Bindings only grow and persist across solves,
timesteps and derivative runs. Pipelines, descriptors and recorded dispatches
are unchanged. A later batch can run out of memory. This terminates the run
even if an earlier solve succeeded. Use full allocation to test worst-case fit.

`allocated_bytes` counts initial physical allocations. Each result includes
cumulative `committed_bytes`, sparse queue submissions in `basis_binds`
and time for allocation, binding and fence waits in `basis_bind_ns`.
The first binding belongs to setup. Later growth is charged to numerical
time. Ordinary compute submissions and timestamps exclude sparse binds.
The benchmark reports the maximum committed bytes per trial. Virtual
buffer lengths in `buffer_bytes` always cover the complete restart.

### Convertible layers

DWVK0005 extends the step format with bottoms and signed thicknesses
immediately after the step count, each in free then fixed DIS order.
A positive thickness selects convertible behaviour. A negative value
represents a confined cell of that magnitude. Every step also stores
area × thickness × specific yield / dt before the prescribed heads, with
zeros on steady or confined rows.

Each trial refreshes horizontal conductances, eight signed face slopes
and the live storage and boundary tangent. The upstream rule and quadratic
end caps match DarcyWarp's NPF 6.6.2 kernels. Vertical conductances stay
saturated. The Jacobian uses both derivatives of a face and the saturated
point hierarchy retains its step-initial tangent. The true residual uses
the same live FP64 slopes as Arnoldi. Each transient storage increment
compares the trial to the last accepted step, including during backtracking.
Opposing source entries contribute to the gross package accounting and
the negligible-row test. Relative equation and local flow tolerances use
the absolute value of their signed sum.

These commands exercise a masked three-layer grid with a convertible top
layer. Omit `--transient` for steady state, or omit `--dry` for a wet start.
Provide an approved MODFLOW 6.6.2 executable to check heads and the
independent native MF6 budgets. Without it the driver checks the native
Vulkan output against the CPU physical evaluator only.

```sh
python vulkan/convertible.py wet.json --binary vulkan/target/release/dw-vulkan \
    --dry --transient --mf6 /path/to/mf6
```

The synthetic dry cells can rewet through vertical faces. This path
requires a positive physical diagonal and prescribed restraint in each
connected component. It cannot certify arbitrary isolated dry rows or
a change in hydraulic connectivity. Keep the independent verification
and use the production solver for unsupported cases.

For a matched graph-enabled CUDA run add `--cuda` to the steady
convertible driver. It restores the same initial heads before each warm
solve and requires packed FGMRES, true residuals within target, independent
acceptance and no sparse recovery. The maximum free-head difference must
be at most 1e-8 m. This driver runs CUDA after Vulkan. The process and
telemetry fields refer to Vulkan and separate CUDA wall times exclude
the final cross-backend comparison.

### Steady drain planes

The separate DWVK0006 experiment ports the directed plane solver from
DarcyWarp dev 1738c7a. It applies to one steady, initially wet, fully
convertible plane with optional CHD, positive source on at least one drain
and every drain at its initial head. The existing prepared exporter
accepts static GHB, signed sources and DRN here. The Vulkan loader
rejects other switching packages, multiple steps, lines or FP32 Z for
this mode. DWVK0005 checks for ordinary schedules still apply. Three
additional FP64 scalars before the first step describe the initial
shift, median positive saturated principal and displacement cap. The
scale and cap follow the Rust medians of transmissivity and thickness.

Follow the archive, DEM, native and tight preparation instructions in
[the CUDA guide](../docs/cuda_reference.md). With a fresh output path
and the same work directory, run the following from the repository root.

```sh
python vulkan/regional.py "$work" 1601 audit1601.json \
    --binary vulkan/target/release/dw-vulkan --repeat 2
```

The driver verifies both the archive and prepared starting heads
against the recorded DEM hash. By default it prepares the archive
again. To reuse the identical forcing and geometry pass `--setup` with
a previously prepared file. The independent solution audit compares
the last native heads to the original MF6 reference. Only the existing
head-only exception permits a second audit against a tight MF6 run.
Both comparisons stay in the receipt.

When the reference is still running, add `--checkpoint /path/to/new-folder`.
The first invocation saves raw heads and `unverified.json` after the
true-residual checks. It exits with an error if the original MF6 receipt
is unavailable. Rerun the identical command after reference completion.
The driver rebuilds the input, verifies the model, DEM, fixture, executable,
Vulkan environment and head hashes and reruns the entire independent
audit. It preserves the original solver revision and timings alongside
the audit revision. Keep the folder private. Only the final report with
successful checks establishes qualification.

To check the physical equations before MF6 finishes, supply both
`--checkpoint` and `--defer-comparison`. This runs the independent balance
checks, including the extended precision check for paired heads. The
intermediate report records `mf6_comparison="pending"` and `qualified=false`.
Omit `--defer-comparison` on the subsequent invocation. It verifies the
original checkpoint from scratch and does not read the intermediate report.

For a perched cell, a very small saturated thickness can depend on bits
lost when adding a correction to a large absolute head. The optional
`DW_VK_HEAD_PAIR=1` variant retains the FP64 rounding remainder using
TwoSum. It uses the previous-head buffer, idle in steady flow. Backtracking
backs up both parts in Z after the correction. Even restart one reserves
two vectors in this mode. Only the steady directed plane accepts this
option. Each replay resets the remainder.

For a wet-start cell with zero net source and no GHB, paired trials
that cross below bottom use the bottom itself. In this steady plane
the drain is closed there and the dry cell cannot export water.
A wet neighbour can still supply inflow. Re-evaluate every face and
accept a dry datum only under the same zero-row and balance checks.
This selects the upper endpoint when an interval of dry heads gives
zero flow. It leaves ordinary FP64 trials unchanged.

The binary then writes two complete free-row arrays in DIS order. Keep
both. Evaluate depth as `(high - bottom) + low`. The face law subtracts
the two high and two low parts before combining the differences.
GHB and DRN use the same convention. The host independently checks the
combined iterate in extended precision and records a separate strict
audit of the rounded high part. A host where NumPy long double has only
53 bits of precision cannot verify this option. The standard regional
MF6 comparison uses FP64 HDS. When a positive tail is the only
difference between a flowing drain and its exact switch elevation,
the export uses the next higher representable head. This projection
preserves the active drain branch. It leaves the checkpoint and native
output unchanged. Receipts report the strict audits for all three
representations and the adjusted cell count. A passing comparison
does not certify strict local closure of either FP64 projection. CPU
reference evaluation and HDS writing are outside the numerical timer.
Failed endpoint checks are written before the driver exits with an error.

At a drain switch only the first correction uses the open derivative
for positive source and local inflow deficit. Initial grounding is
checked before shifting. The correction uses the scaled diagonal shift
until the relative or physical reduction criterion in dw-core is met.
Neither the physical residual nor the final operator contains a shift.
Rust orchestrates the existing 28-trial residual descent and displacement
cap, with dry step damping on unrestrained positive sources. True scaled
correction tolerance is 1e-6. Limits are 80 outer steps and 400 Krylov
iterations per correction. Final checks use RMS 1e-12 or relative
1e-10, head RMS 1e-8 m, local balance and the unshifted polishing rule.

The GPU builds separate directed couplings on each positive face.
Each coarse operator uses R A diag(w) Rᵀ. Interpolation weights come from
40 ordered red-black pairs on A w = anchor starting at unity. Restriction
sums the red residual, interpolation uses gain 1.35, and smoothing uses
two pairs per side on the first level, four on the next and eight deeper.
The upper bound is eight levels. Two otherwise unused vertical planes
hold temporary labels and component averages, followed by interpolation
weights and the dry projection mask.

GPU connected components link only positive current conductances. The
integer parent forest and component counts occupy dead V storage before
Arnoldi. Before unshifted corrections and acceptance, a group reduces
each component's actual external restraint to a per-row mean for the local
head check. A component without restraint fails closed. The sole exception
is a newly dry, unforced singleton with exactly zero residual, boundary
tangent and both slopes on every incident face. Moving that dry donor up
to its bottom leaves both saturation and derivative zero. It cannot open
a drain or replace a dry donor with a wet one. Give only the inverse a
unit diagonal there and project its correction to zero. This is a primal
datum convention and does not define an adjoint at a singular endpoint.
The component reduction targets models with few components. Its cost
grows with the product of component count and free rows.

On the drain hierarchy the two vertical links and upper child plane are
always empty. The point stencils omit those terms. Once each colour
fits in 256 lanes, a single group keeps the two colours in shared FP64
arrays during each group of ordered sweeps. A lane handles one index in
each colour. Opposite-colour reads finish before the next half-sweep.
Pre-smoothing ends on black, so that only red residuals remain. The
return sweep starts from the prolonged red values. The terminal solve
does both phases plus the same three middle pairs. Interpolation uses
the original positive/negative face order. Set `DW_VK_COARSE=0` to
retain separate dispatches for all these sweeps. Device floating-point
contraction can affect the last bits between separately compiled paths.

The plane stores one saturated conductance per positive axis per row,
four neighbour indices (+x,+y,−x,−y), four live directed couplings and
four children per parent. A face has the same donor and opposite fluxes
in the two rows, including the deterministic equal-head tie. The negative
off-diagonal at one endpoint gives the positive self derivative of the
other. Every physical trial refreshes those four couplings in the fine
operator. Grounding, V-cycles, Jacobian actions and true residuals read
them until the next trial. At a prescribed neighbour there is only
one unknown. Its self derivative enters the row tangent and multigrid
anchor. Two extra coefficients per fixed cell supply +x and +y faces
whose owners have no free row. As in MF6, CHD suppresses GHB and DRN
entries on the prescribed cell. The receipt records those counts.
Inactive exclusions continue to fail export.

The high bit of each component count marks connectivity to a prescribed
head through a positive current conductance. Such components use each
row's own boundary conductance or flux tolerance plus the usual flowing
face roundoff allowance. The donor saturation derivative belongs only
to the Jacobian. A local miss forces another unshifted correction even
when the global RMS tests pass. The independent audit reconstructs
the head field from the returned free rows and the prescribed inputs.
Other convertible schedules retain explicit derivatives for both endpoints.
The fine diagonal also serves as the row scale. A one-step schedule
reads the live solution directly on exit, without a separate archive.

### Reproducible model preparation

Pin `DARCYWARP_PREP=numpy` for the recorded reference fixtures. Auto
selection can use the optional Rust extension for static geometry, which
can change the last bit of some face conductances. The benchmark drivers
record the requested policy, extension hash when loaded, NumPy version,
source revision, local changes and native binary hash before the solve.
Check the exported fixture hash before comparing solver revisions.
The scheduled exporter merges validated drain and river lists by free
row, preserving duplicate order within each package and processing
drains first. Run its tests from this directory with
`PYTHONPATH=.. python -m unittest discover -s tests`.

### Routed streams and current line factors

DWVK0007 adds a reach count following the step count in DWVK0005. Each
step ends with ten FP64 values per reach in downstream order. These are
the zero-based free row, chain-start flag, bed top and thickness, bed
conductance, Manning multiplier including width, inflow, lateral supply,
depth tolerance and iteration limit. Reaches occupy distinct free rows.
The loader checks every slot before upload and requires a persistent path
from every row through confined or vertical faces to a prescribed head
or a GHB that conducts throughout the schedule. No stream derivative or
numerical shift contributes to this proof.

The GPU solves independent rectangular chains at the initial state and
on every trial. The wet polynomial uses a checked discharge bracket and
falls back to the hybrid Newton and bisection iteration, including supply
limits. The local 1e-4 m perturbation holds upstream supply fixed. Full
routing is repeated for the nonlinear residual. The output appends
upstream flow, depth, exchange positive into the stream, downstream flow
and the local derivative for each step and reach. The exporter rejects
branched routing, channel storage, evaporation, nonzero rainfall, inactive
or fixed stages, diversions and cross sections. Aquifer storage is supported.

For convertible line solves, four immutable horizontal face planes precede
the head buffer. Every trial rebuilds the line hierarchy from the current
conductances and adds the nonnegative donor derivative to the diagonal.
The full Jacobian retains both endpoint derivatives. Failed pivots stop
the experiment. The saturated point inverse is an explicit control.

Use the pinned MF6 model from the Freyberg benchmark, with heads and CBC
already generated. The independent checker compares every saved head,
every net SFR budget and each reach with the DarcyWarp CPU router.

```sh
python vulkan/routed.py /path/to/model /tmp/series.json \
    --binary "$PWD/vulkan/target/release/dw-vulkan" --repeat 2
```

Restart is eight. Steady and transient inner forcing use 1e-5 and 1e-8,
and final relative tolerance stays at 1e-11. The direct version currently
starts from the previous endpoint and uses unshifted corrections. Its
iteration counts can differ from the production predictor and steady
continuation path. The native timing excludes input preparation, restoring
initial heads, saving history, output and independent verification.

When the three free masks agree and a whole level fits in 256 columns,
one workgroup now smooths the three-layer segments. The workgroup shares
horizontal neighbours between colours, including all 15 half sweeps at
the bottom. This retains FP64 elimination and the optional rounding at
each Z write. `DW_VK_COARSE=0` selects the separate dispatches. The line
test compares both output files byte for byte with both Z widths.

### Short Arnoldi columns and restart replay

For up to 4,096 rows, the ordered lanes mode can assign all of a column's
MGS work to one 1,024-invocation workgroup. This needs shuffle support
on 32-wide subgroups and sufficient workgroup limits. Each lane holds four
entries of the work vector and basis. The eight subgroup leaders per
logical 256-row tile still sum in order. A final subgroup combines up to
16 tile sums. Every dot, both passes and the residual norm use the same
order as the separate kernels. Select `shared` for the portable reference
or `lanes` with `DW_VK_BLOCK=128` to force separate dispatches. The JSON
field `column` records use of the single-workgroup variant. For this case
and restarts up to eight, one batch covers the restart by default.

The last batch also records back substitution, accumulation and true
verification with direct dispatch counts. Earlier exits still invoke a
separate correction. The host checks the returned error flags, iteration
budget, achieved residual, restart stagnation and Newton acceptance as
before. The coherent staging allocation remains mapped while the engine
owns it. A completed fence is still required for host access.

Add `--cuda` to the routed driver to run a separate graph-enabled CUDA
process after the native series. It uses the same prepared model, initial
heads, FP64 precision, restart and final relative tolerance. Both sides
check the MF6 head and net stream budget gates. The driver also compares
all active heads between the two final series. CUDA runs through the
production importer and reports its solver loop, numerical and wall
timers separately. Vulkan times the solve loop including hierarchy
assembly. Explicit Vulkan allocations and CUDA pool high water cover
different resources.

### Measuring cold process setup

The loader streams one dense field at a time, retaining a single input
plane while packing both orientations of each axis. It computes boundary
bits during stable two-colour ordering. The first free-row map in the
index buffer also restores output order. All free rows still receive the
same diagonal and masked-face checks. Confined topology checks every
component for an active hydraulic anchor. Directed schedules must prove
restraint using the current coefficients on the device.

On Linux, compare a build from `5454d14` with the current executable
using GNU time. Save the corresponding exported input first. The script
requires the control binary and input hashes from a prior independent
benchmark. It compares complete free-head bytes and iteration counts
after every solve. Each process starts fresh and executes one solve.
The timings exclude independent validation and input export. The
process RSS includes driver allocations.

```sh
python vulkan/benchmark_load.py vulkan/results/residency/main.json \
  /tmp/dw.input /tmp/dw-original vulkan/target/release/dw-vulkan load.json
```

Build flags and compiler versions affect binary hashes. When rebuilding
both versions locally, generate the original receipt with the matching
original executable and `benchmark.py --order auto --reference /tmp/cuda.npy`.

### Exporting a matched operator probe

The optional Rust test replays the first confined V-cycle at restart
24, reads the first V and Z columns and records the exact Jacobian
output and its first Arnoldi dot. It times only the two recorded
operator and reduction dispatches. The replay loop has one fence per
sample and no readback until the loop finishes. Select a new output
path in a private directory. Run from the repository root.

```sh
DW_PROBE_INPUT=/tmp/dw.input DW_PROBE_OUTPUT=/tmp/first.ell \
  cargo test --release --locked --manifest-path vulkan/Cargo.toml \
  --bin dw-vulkan first_product -- --ignored --nocapture
```

Use a static confined export with default FP64 Z. The JSON lines in
`/tmp/first.ell.jsonl` include one warmup and 20 timed replays. Wall
time covers queue submission and fence completion. Separate fields
record host submission and device timestamp duration. The fixture
uses the portable FP64ELL1 format described in the GPU Execution
Rust GPU guide. It orders columns by positive then negative face
on each axis, maps every prescribed link to -2, and carries the
actual first preconditioned vector. The general Rust and CUDA probes
can verify both outputs without reading any model file.

To isolate the assembled red-black V-cycle, set
`DW_PROBE_CYCLE=/tmp/first.rb` on that same test with a multilevel
fixture. A second Z column receives repeated corrections starting
from the first unscaled packed RHS. The probe confirms that this
produces exactly the first Z vector obtained during the Arnoldi
setup. It measures only the cycle from a supplied RHS. Time for
normalizing V, forming the RHS and assembling the Galerkin hierarchy
is excluded. Read the corresponding JSON lines at
`/tmp/first.rb.jsonl`. Run without per-kernel instrumentation or
validation layers for performance measurements.

FP64RB01 carries all levels from fine to coarse in little-endian
order. The eight-byte magic is followed by the number of levels and
the bottom black/red sweep-pair count as u32. Each level starts with
four u32 fields for row count, red row count, directions and total
child entries. Next come the FP64 prolongation gain, direction-major
i32 links, matching FP64 weights, one diagonal per row and i32
children in corner-major order. A missing link or child is -1.
Restriction reads only red residuals. The final two FP64 vectors
are the packed fine RHS and expected fine correction.

Set `DW_PROBE_LINEAR=/tmp/first.fs` to isolate the first complete
linear solve from that same initial state. Before each sample the
test refreshes the physical right hand side using the same assembled
operator and immutable starting head for that equation. Timing includes all FGMRES columns, restarts and
fresh residual checks. It excludes setup and independent readback
of the correction. Seven runs must agree bitwise on correction and
terminal norm, with identical iteration and restart counts. The first
run is a warmup. This is one Newton equation with the original forcing
target, not the full physical solve or its final tolerance.

The little-endian stream starts with `FP64FS01`, then three u32 values
(rows, restart, column budget), FP64 initial norm and absolute linear
target, and the FP64 right hand side in logical order. Two u32 values
(columns and restarts), the final FP64 true residual norm and the
packed FP64 correction follow. The companion `.jsonl` records residual
history, timings and submission counts. Use the stencil and cycle
probes from the same command for portable replay.

### Perched drain endpoints and correction budgets

In a steady directed plane with `DW_VK_HEAD_PAIR=1`, the line search
can try the exact bottom head for a draining, unforced row within
the quadratic saturation cap. A wet neighbour at or above the bottom
blocks that trial, as does a GHB. The two dispatches read a common
candidate, place flags in the dead fine RHS workspace, then commit
the selected endpoints. The regular physical, connectivity, line
search and dry nullspace checks still apply. This follows the
[paired Rust trial](https://github.com/pdurney93/DarcyWarp/commit/bd7704e3b948f895924ec964da691b0f30aac27d).
No positive conductance is discarded in residual evaluation.

Directed solves accept `DW_VK_PLANE_MAX_LINEAR` from 400 to 4000.
The default remains 400. This controls the maximum number of Krylov
columns per correction. It does not change restart, forcing, true
residual verification, stagnation detection or acceptance. The
additional budget is useful for an expensive unshifted final polish.
On 1504 the original run failed at correction 63. A budget of 2000
alone reached the 80-step Newton limit, with 13.72 mm head residual
RMS. Several outlets had almost drained. Their flux decreased with
depth squared while the ratio to wet conductance stayed large. The
paired endpoint path reached the mandatory unshifted polish at
correction 54. That correction required 499 columns. Preserve both
the head representation and the work limit when reproducing it.

For a later equation use a zero-based `DW_PROBE_NEWTON` index and
`DW_PROBE_RESTART` (2 to 64, default 24). The test follows the normal
Newton loop to that point, then holds the selected head fixed. The
production binary ignores these options. For example, use index 4
and restart 16 on the high-contrast input for an actual restart and
fresh residual recomputation. Use separate file prefixes for different
equations. No MF6 heads or converged solution enter the starting state.
