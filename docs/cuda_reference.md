# DarcyWarp CUDA reference on Pascal

The final CUDA source revision in this historical series is afee92a. The table uses b1bc3e4 for the optimized confined runs. The later graph change addresses transitions. In the JSON, `candidate` means the earlier 76858e7 experiment. See `labels` for the different run groups. Measurements used a GeForce GTX 1050 (4 GiB, sm_61) and i7-8750H on Linux with driver 580.196.07, Warp 1.17.0, CUDA toolkit 12.9, Python 3.12, NumPy 2.3.5 and SciPy 1.16.3. BLAS and OpenMP used one thread. [Measurements and rejected runs](../benchmark_results/cuda_reference/gtx1050.json) include thermal samples, solver counters, physical checks, per-block residuals and profiling results. [Prior profile](https://github.com/pdurney93/Gpu-execution/tree/f98bbdf/platform/results/darcy-dev-gtx1050) identified the register-heavy Jacobian and bandwidth-limited projection and smoother. No GPU model selection or runtime tuning was added.

## Confined FP64, packed V-cycle and graph FGMRES

Baseline b4f4db03. The original default generated a 4304-byte backward kernel argument list exceeding Pascal's 4096-byte limit. The forward benchmark disables Warp backward generation on **both** versions, as in the earlier profile. Production now suppresses it locally in the NPF equation module. Implicit derivatives use separate kernels. Automatic CUDA layout selection stays unchanged. Select packed explicitly.

Masked DIS, seed 561, conductivity log10 range ±1, or ±2 for the restart stress case. Identical initial arrays are restored before every warm solve. Seven Newton updates on the large grids, eight on the stress case. V-cycle cap nine levels, final relative tolerance 1e−11. No fallback, direct solve or hidden restart change. Every block's verified residual met its target. The maximum absolute active-head difference from the saved baseline was 1.78e−15 m.

| Total cells | Restart | Krylov / restarts | Warm samples per version | Cold numerical s, old → new | Warm median s, old → new | Speedup | Peak pool MB, old → new |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 592,515 | 24 | 71 / 0 | 3 | 1.635 → 1.276 | 1.102 → 0.676 | 1.63× | 562 → 474 |
| 2,955,075 | 24 | 79 / 0 | 2 | 7.930 → 5.374 | 6.058 → 3.830 | 1.58× | 2807 → 2366 |
| 124,131 | 16 | 145 / 6 | 2 | 0.921 → 0.558 | 0.518 → 0.346 | 1.50× | 102 → 83 |

The JSON keys for these final measurements are v592, vbig and vh2. Numerical time includes solver setup and retrieval. Input generation, module preloading, model construction, resetting heads and independent verification are separate. Cold means first solve in a process with a populated disk cache. Initial module load is recorded separately. First-use graph capture and any lazy loads inside the solver are included. Regional figures use the importer timers and can include first-use compilation. Do not interpret cold results as pure GPU throughput.

The historical warm wall interval including initial-head restoration and the independent CPU audit went from 1.853 to 1.902 s, 10.865 to 10.881 s and 0.863 to 0.613 s, respectively. The large audit alone rose from 4.735 to 6.967 s. After regional auditing finished, an additional back-to-back 592k pair (wallorig, wallnew) gave 1.168 → 0.679 s numerical and 2.430 → 1.574 s including verification. Host load and temperature varied. Separate smaller-grid repeats with the last specialization ranged from 0.669 to 0.853 s across batches. On the large run the board reached 94 °C with software thermal slowdown in 11 of 131 samples, no hardware thermal flag and 1354–1657 MHz graphics clock. No clock lock. Small timing differences are inconclusive.

On the large grid the last independent physical RMS was 4.75e−15, relative cell imbalance 4.24e−10 and signed imbalance −1.61e−12. The 592k graph run had 2, 1, 0, 0 new Warp captures and 14, 15, 15, 15 replays across the cold and three warm solves. The first warm solve records a factor refresh on hierarchy reuse. Each solve had seven FGMRES graph solves and seven scalar readbacks. Eager execution took 0.967 s with the same counts of Newton and Krylov iterations and the same head bound. Synchronization timers include waiting for actual device work.

The large pool high-water mark fell from 950.0 to 800.7 bytes per cell (three inactive cells), down 15.7%, or 441 MB. This implies about 19% more cells for the same pool budget at this shape and restart. Display, context, graph and other allocations still need headroom. No 16 GB capacity test was run. Persistent FP64 V and Z cost 16 bytes per free row per restart column. A separate restart-8 diagnostic used 323 MB on 592k with 73 iterations. The default restart policy stays intact. The model is lazily allocated. The JSON reports pre-solve, live and peak Warp pool bytes separately.

The original driver also included model construction in the cold wall interval. Its `setup_s` measures construction on the first run and restoration thereafter. Schema 2 separates module load, inputs, construction, restoration and reference comparison. `wall_s` now covers only the solve call through device synchronization, including independent verification. `numerical_solution_seconds` includes numerical setup, iteration and retrieval. `seconds` is the iteration loop. The benchmark records the imported solver separately from the driver and hashes the Python sources, including when a baseline archive is used.

## What changed

* Rust history 032d1b9, 56359d6, 355cbb6, 27304f8, 4a6250c and ffe8f5a established packed cycles, cached slopes, vertical solves, projection fusion and selective reorthogonalization. CUDA already had compact free rows, V-cycles, red/black point or vertical line sweeps, gathered line restriction, and separate mixed K-cycles. The CPU's serial colour traversal, three-layer column recurrence and grounded PCG selection do not transfer directly to CUDA. The GPU retains flexible Arnoldi, both projection passes and the existing selective rule only where previously used, restart checks, stagnation detection and physical recovery.
* The confined Arnoldi product reads invariant physical conductances, including prescribed and pass-through faces, and computes the first FP64 dot in the same pass. True residuals independently use signed derivatives. A nonzero free off-diagonal proves a confined row nonzero. Otherwise the full diagonal and tangent are checked. Cached plane actions store four links and ten FP64 values per free cell (96 versus 136 bytes). Slopes and scale refresh for each linearization independently of inverse reuse.
* Multilayer point stencils, diagonals and RHS stream in colour order with one inverse map. Unknowns, physical links and parent indices remain in compact DIS order. CUDA constructs fine links directly. Normalization starts the red sweep. Single-layer grids retain DIS order after the 1809 experiment below. Vertical line factors, cycle depth, strength and ordering are unchanged.
* A 32-lane projection stages eight partials per original tile, then combines them in Warp 1.17's 256-lane order. Tests check the FP64 sums and updated vectors. No basis truncation or lower-precision orthogonalization. The dead initial residual becomes Arnoldi work, the last consumed V column holds the verification matvec, and the fine solution writes to Z. Mixed cycles retain distinct FP64 input scratch. Assembly anchors become RHS storage only after coarsening finishes.
* Mixed single-layer K-cycles avoid vertical state and reuse scratch. The FP32 correction goes straight to Z and is widened for the physical product. A 631,904-cell workspace probe went from 142.4 to 105.3 MB. The mixed plane product, original operator and first dot matched exactly. The packed and dense routes keep separate fallback policies.
* Steady storage fields share a read-only zero until needed. Dynamic connectivity expands its workspace when the wet partition can change. Accepted confined trials reuse already checked state by default for packed CUDA without head-dependent boundary packages when Newton controls are omitted. Explicit controls still override this. The regular residual implementation remains available. Grouping opened drains on device retains every bisection and rollback. Owned DRN/RIV/WEL validation uses checked array operations, reducing two 302,382-entry construction plus revalidation trials from 10.20/9.78 to 1.16/1.14 s.
* Forward and reverse derivative captures are keyed separately and share workspace serially. Changed face bindings invalidate both. Each packed transient line-mode change still rebuilds graphs that bind its gain or horizontal scaling. Parameter updates refresh the current physical terms and all required inverse factors.

### Contribution and limits

The 592k warm medians after the initial fused Jacobian, colour layout, direct invariant product with fused normalization, warp projection and checked trial reuse were 0.953, 0.933, 0.848, 0.774 and 0.740 s. These are cumulative development snapshots. Memory-only changes sometimes cost time. A fresh control before the final confined verification change took 0.764 s versus 0.676 s after it. On the stress case this last step was within noise (0.350 versus 0.346 s).

Nsight Systems node tracing, two solves per trace, time divided by two, 592k cells. The original 2.96M profile attributed 28.6% to Jacobian actions and 26.2% to projections. On 592k the final confined product used 78 registers versus the original general 154, and took 108 ms. Verification went from 29 to 12 ms and the impossible-row check from 16.4 to 2.0 ms. Fine relaxation fell from about 172 to 100 ms, restriction from 56 to 34 ms. Projection plus final combine took 227 + 17 ms versus approximately 264 + 6 ms before the warp split. Physical rows still used 203 registers, but trial reuse halved calls from 16 to 8. Six profiled drain corrections fell from 910 to 438 ms including selection. Trace times cannot be added to estimate wall time. Hardware counters for spills, achieved occupancy and DRAM transactions were unavailable.

A two-element projection tile, transposed raw face layout and column-major warp partials did not improve measured time. Unrolling physical rows reduced registers to 181 without a useful solve gain. Tiled physical reduction took 0.921 versus 0.848 s. No dispatch by card name was justified.

## Regional acceptance

[Zell–Sanford USGS inputs](https://www.usgs.gov/data/modflow-6-models-used-simulate-long-term-average-surficial-groundwater-system-contiguous) from models.14, .16 and .18. Recreated DEM starts match the archived SHA-256 receipts. Only free cells use DIS top. The regional driver keeps archived STRT on CHD rows and uses zero on excluded cells. This reproduces both 1805 and 1807 receipts, where setting prescribed cells to the DEM would have failed the input check. Native MF6 6.6.2 was run independently. The suite requires translation, budget, physical and head checks, including datum-aligned maximum 5 mm and RMS 0.1 mm. It allows a tighter reference (IMS DVCLOSE 1e−6) after a head-only miss. Both results are retained. A repeated run can use an existing audit only for a byte-identical HDS. Oversized face keys now use 64-bit arithmetic and the raw RMS diagnostic now measures RMS. No acceptance threshold changed.

The five mixed rows use the established five-level mixed_fast K-cycle, FP32 preconditioner and FP64 physics, FGMRES restart 16. Times below are **solver loop seconds** for equal scopes. Numerical setup, retrieval, independent acceptance, construction and total run times are separate in the JSON. Single regional timings give directional estimates. No sparse solve in these five pairs.

| Model | Active | GTX 1050 old → new | New Newton / Krylov | Max mm | Reference | Archived RTX 4070 Ti SUPER s |
|---|---:|---:|---:|---:|---|---:|
| 1601 | 311,353 | 3.133 → 2.438 | 15 / 113 | 1.609 | native | 0.310 |
| 1403 | 346,576 | 4.435 → 3.465 | 16 / 195 | 0.00036 | tight | 0.506 |
| 1407 | 564,209 | 6.673 → 5.553 | 16 / 159 | 2.605 | native | 0.580 |
| 1401–1402 | 740,326 | 6.284 → 5.121 | 15 / 116 | 0.00216 | tight | 0.564 |
| 1408 | 1,033,146 | 11.031 → 9.479 | 19 / 178 | 0.00250 | tight | 1.010 |

Iteration counts matched. Mixed solver times fell 14–22%. The GTX remains 6.9–9.6× slower than the [historical workstation runs](../benchmark_results/usgs_full_suite_dem_4036cb8_cached_01/qualification_summary.md) on these examples. Those runs used another revision and host. No matched 4070 synthetic timing was located. The historical 74/74 at 4036cb8, including 36 tight references and four sparse cases, is **not** a qualification of this revision.

For rapid packed FP64 testing use 1601, 1403, 1407 and difficult 1809. The first three final outputs matched their packed baseline HDS byte for byte. Their loop times went from 1.125, 1.563 and 3.135 s to 1.182, 1.354 and 2.309 s. The small 1601 loop slowed. Including numerical setup and retrieval these runs went from 7.73, 12.00 and 19.69 s to 3.30, 2.54 and 4.23 s. Host construction and cache state matter. Packed 1401 and 1408 requested a dense hierarchy and were stopped. They have no packed result. Strict one-thread Rust controls failed the true scaled residual on the four packed cases and reported ungrounded or dry singular components on 1401 and 1408. No Rust fallback was substituted.

### 1809 and sparse recovery

On 1,172,067 active cells, original packed FP64 took 90.81 s (34 / 3798), numerical 117.85 s. The colour-ordered plane candidate at 76858e7 met physical acceptance in 57.35 s but missed the tight reference by **11.495 mm** after a stalled linear direction and a small diagonal retry. This run is rejected. A fixed-order gather requested direct correction and was also rejected. Restoring single-layer DIS order gave 83.67 and 66.70 s (34 / 3947 and 33 / 3317), numerical 86.37 and 70.03 s, with 0.090 and 1.210 mm tight maxima. Both retained head refinement. All passed endpoints on 1809 required the tighter native reference. Both runs remain recorded because the nonlinear trajectory varies. Atomic summation can perturb the last bits. No specific atomic operation was proven causal. Keep packed opt-in pending broader qualification.

Rust dw-core contains no SuperLU recovery. The Rust comparison has rejected direct corrections since 1c6ea3c. The regional and transient CUDA drivers also intercept sparse requests before factorization. The confined driver rejects any recorded sparse solve. Production keeps the [checked recovery policy](zell_solver_recovery.md) from upstream dev, including cuDSS on eligible CUDA systems and SuperLU fallback. The separate original mixed 1809 run took 610.65 s with seven SuperLU solves. The archived RTX mixed run took 126.83 s with ten sparse solves. A later threaded cuDSS experiment took 79.59 s **numerical** including ten solves. Different methods, hardware and recoveries preclude a direct speedup claim. No new mixed 1809 endpoint was obtained.

The focused GPU and CPU tests passed 129 tests and 143 subtests with three nvmath skips. Five transition and packed tests passed after the graph change, including two new binding tests. An earlier broader pass including SFR had 151 tests and 248 subtests pass with seven nvmath skips. These sets overlap.

The other historical recovery models (1301, 1503, 1606), remaining corpus, Canterbury calibrated replay and larger regional workloads remain unqualified here. Canterbury grid inputs alone do not reproduce the archived fit. Its Torch environment and fitted archive were absent in the benchmark checkout. No claims for Ada throughput, cuDSS, full-corpus robustness or Vulkan execution.

## Transient and calibration checks

* Freyberg uses 2,118 active cells, 40 reaches, one steady and 24 transient steps. The warm mixed solver loop took 1.678 s originally and 1.676 s finally (139 Newton, 462 Krylov). A temporary first-transient recapture cost 0.325 s for that step. Keeping the graph when the correction diagonal retains its binding reduced the step to 0.049 s. Storage-bound matvecs still invalidate, as do trial commit graphs. Mixed numerical total was 1.843 → 1.848 s and wall 2.392 → 2.433 s. Packed FP64 was 0.771 → 0.800 s in the loop (138 / 1175), a small regression. All head series passed with maximum 0.0525 mm or less, RMSE 0.0108 mm or less and all period net SFR flows within the existing 0.001 relative and absolute checks. The four-step mixed fixture had maximum 3.88e−9 m and warm loop 0.272 → 0.125 s.
* On 62,754 free cells a warm JVP/VJP pair went from 188 to 84 ms median over four pairs. Repeated captures went from two per pair to zero after the first. Maximum absolute transpose error was 3.19e−11 or less. Central-difference relative errors were 1.52e−9 confined, 1.20e−6 convertible and 5.64e−7 with package controls. A six-reach transient storage/structure check on the earlier build gave 5.59e−7. Its tabular route took about 62 s per forward run and was not requalified after the last changes.
* In paired conductivity updates, the small steady workload favoured one-thread Rust (0.541 versus 0.692 s). The four-layer transient with 158,608 free cells and a final-step adjoint took 8.672 s Rust versus 3.942 s CUDA. These are median complete evaluations including updates and independent audits, two warm samples. Maximum paired head difference was below 1.4e−12 m and relative gradient difference below 6.5e−11.

## Implications for the Rust/Vulkan backend

1. Support compact DIS maps, signed fixed/missing links, long vertical connections and direction-major stencil views with independently permuted coefficient rows. Distinguish physical Jacobian and transpose from the approximate symmetric inverse. Refresh face derivatives independently of topology.
2. Provide FP64 masked dot/norm and fused update-next-dot with explicit reduction order, partial tiles and configurable subgroup widths. Keep the flexible correction basis separate. Support native FP32 storage with exact widening, grouped boundary and component reductions and compact work queues.
3. Implement colour sweeps, segmented batched vertical tridiagonal factor/solve, restriction by child gather or scatter, Galerkin face sums and gain-scaled prolongation. Support holes, CHDs, split columns and shallow levels without CPU launches between colours.
4. Keep typed persistent buffers, views and lifetime-based scratch reuse. Graph keys must include address bindings, layout, restart, precision, direction and embedded scalar choices. Provide indirect dispatch, predicates, device-side Arnoldi/Givens state, true-residual restart checks, bounded execution and explicit diagnostic readback. Keep the checked sparse recovery interface independent of any one provider.

Next measurements should target projection bandwidth and fine stencil loads on Ada, nonlinear plane reproducibility, transient tabular routing, independent audit overhead and the unresolved corpus before changing defaults.

## Reproduce

Run from the repository root with the project dependencies, Warp 1.17.0 and pinned mf6 on PATH. Use a fresh output directory. The Rust pair needs the matching built Python extension. The baseline below reads only tracked Python sources into a temporary directory from a full clone and uses the current benchmark driver. Keep the Warp cache and environment identical. The GTX timing runs used the NumPy topology builder without the optional Rust extension on the import path.

```bash
export DARCY_FLOAT=float64 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=$PWD
work=$(mktemp -d)
export PYTHONPATH="$root:$root/benchmark_results"
mkdir "$work/base"
git archive b4f4db03 -- 'DARCY_WARP_PACKAGE/*.py' 'darcywarp/*.py' | tar -x -C "$work/base"
bench=working_tests/benchmark_cuda_packed.py
compare_grid() {
    local name=$1
    shift
    PYTHONPATH="$work/base:$PYTHONPATH" python "$bench" "$work/$name-old.json" --archive-revision "$(git rev-parse b4f4db03)" --save "$work/$name.npy" "$@"
    python "$bench" "$work/$name-new.json" --reference "$work/$name.npy" "$@"
}
compare_grid medium
compare_grid hard --contrast 2 --grid 161 257 --restart 16 --repeat 2
compare_grid large --grid 961 1025 --repeat 2
python "$bench" "$work/eager.json" --reference "$work/medium.npy" --eager --repeat 2
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --export=sqlite \
    -o "$work/nodes" python "$bench" "$work/traced.json" --reference "$work/medium.npy" --repeat 1
```

Record temperature, graphics and memory clocks, used memory and hardware/software thermal slowdown in parallel with `nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.current.graphics,clocks.current.memory,memory.used,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown --format=csv -lms 250`. Use a separate process for each peak. Node traces perturb timing.

```bash
regional=working_tests/benchmark_cuda_regional.py
archives=/path/to/original/zip/files
cases="1601 1403 1407 1401 1408 1809"
python "$regional" prepare "$work" $cases --archives "$archives"
python "$regional" native "$work" $cases
python "$regional" tight "$work" 1401 1403 1408 1809
python "$regional" solve "$work" 1601 1403 1407 1809 --label packed
python "$regional" audit "$work" 1601 1403 1407 1809 --label packed
python "$regional" solve "$work" 1601 1403 1407 1401 1408 --profile mixed --label mixed
python "$regional" audit "$work" 1601 1403 1407 1401 1408 --label mixed

python working_tests/benchmark_cuda_gradients.py "$work/gradient.json" --cases alternating confined convertible packages
DARCYWARP_CPU_BACKEND=warp python working_tests/benchmark_rust_cpu.py --warp-device cuda:0 --repeats 2 --layered --transient --output "$work/pair.json"
python working_tests/benchmark_cuda_transient.py "$work/four"
(cd "$work" && python -m freyberg.fetch && cd model && mf6)
python working_tests/benchmark_cuda_transient.py "$work/series" --freyberg "$work/model"
python working_tests/benchmark_cuda_transient.py "$work/series-packed" --freyberg "$work/model" --packed
```

For long MF6 runs the `solve` stage accepts `--defer-comparison`.
It reads no MF6 heads and still requires independent physical acceptance.
Run `audit` using the same profile, label and work directory after MF6
finishes. A pending solve alone never establishes head parity. The
default immediate comparison still requires a populated original HDS.

Run one model per process for the reported regional memory scope. Use a unique label for each solve and keep the same input and reference directories. For the Pascal baseline prefix the forward command with the baseline PYTHONPATH and pass `--archive-revision "$(git rev-parse b4f4db03)" --forward-only`. For the derivative baseline use `--legacy-pascal` instead. The stream derivative case is separately selectable with `--cases streams`.

## Matched reference and regional diagnostics after the Rust transfers

[Follow-up data](../benchmark_results/cuda_reference/followup.json) includes exact revisions and the unrounded timings. At edfc474 the 592,515-cell CUDA case took 0.645 and 0.714 s warm numerical, with 71 iterations and a maximum head delta of 1.78e−15 m. Warm solve wall times were 1.304 and 1.258 s including independent verification. The two measured head resets were separate. The packed four-step transition passed both copies with a maximum discrepancy of 1.21e−9 m. The graph binding policy is unchanged. The independent NumPy checker reuses the current connected components for local balance and specializes confined faces. Alternating evaluations on saved 592k heads returned identical checks and field arrays. After one cold pair, the three warm medians were 0.756 → 0.547 s. No budget sum or tolerance changed.

The DEM itself sits at the drain elevation. In 1401, layer 1 row 928 column 331 has neither a hydraulic neighbour nor an active external tangent. Recharge is positive. For 1408 the same applies at (162, 1217), (330, 1454) and (897, 647) in one-based row and column coordinates. The initial zero diagonals by level were [1,0,0,0,0,0,0,0] and [3,2,1,1,1,1,0,0], respectively, with no nonfinite diagonals. Isolated aggregates retain the zero until merged. These cells have positive saturated thickness. The steady continuation policy postpones boundary activation and the unshifted hierarchy is constructed before the first correction. The drain equation alone needs a positive rise of Q/C (0.0533 m in 1401). Substituting that solution into the initial heads would change the DEM comparison. The packed guard and dense fallback remain. Inspect the real assembled diagonals without solving, using a fresh output label for each rerun.

```bash
python working_tests/probe_cuda_hierarchy.py "$work" 1401
python working_tests/probe_cuda_hierarchy.py "$work" 1408
```

On 1809 the first visible difference between b4f4db03 and the rejected 76858e7 is at Newton step 22. The 50-column residual was 191.459 versus 191.466 against a target of 192.671. Step 23 then took 99 versus 100 columns. At step 34 both the Newton and saturated directions stalled in the rejected run. A diagonal retry produced a 0.691 mm correction and physical acceptance, still outside the independent head criterion. The restored DIS run at b1bc3e4 first differs in the printed linear residual on step 26. Printed precision cannot identify the first differing bit or isolate atomic ordering. The rejected run remains a failure.

An instrumented Rust 1601 run at edfc474 reduced relative imbalance from 34.075 to 0.876 in two updates. The head-equivalent RMS then reached 4.34e24 m. Restarted FGMRES reached 400 iterations with true scaled relative residual 0.00959 against 1e−6. The stall is visible before acceptance, independent of audit overhead. No direct correction was substituted. A future investigation should trace the smallest current saturated conductances and their local head scales on that accepted second step. No new Rust qualification is claimed.

The [Rust follow-up](../benchmark_results/rust_cpu/README.md#steady-regional-drain-switches)
resolved all six historical `rustref` failures on dev using correction-only
continuation and a directed plane hierarchy. The CUDA packed restrictions
and the rejection of the 11.495 mm candidate on 1809 remain in force.

## Steady regional planes on the GTX 1050

Single-step resident CUDA output can write the complete DIS history and
checkpoint from one accepted download. Importer-owned steady convertible
planes with drains and inactive cells can use active-only physical fields
when the packed hierarchy is selected. They keep prescribed cells and
the original horizontal coarsening coordinates. Multilayer, coupled
stream and lake, transient and retained derivative workspaces use the
established layouts.

A packed plane borrows trial buffers only during the linear correction.
Connectivity scratch overlaps subsequent restraint sums and anchors.
Conditional CUDA graphs retain the full FP64 Arnoldi basis. When memory
is limited the graph reconstructs missing preconditioned directions from
the same Arnoldi vectors, coefficients and V-cycle before applying the
Hessenberg weights in order. The true residual and restart dimension
are unchanged. For diagnostic runs on eligible planes, set
`DW_CUDA_Z_COLUMNS` from zero to the configured restart length.
Leave it unset to choose at allocation time.

The [1704 receipt](https://github.com/pdurney93/GroundwaterBenchmarks/blob/703a87c063b7420bb6fa9adbcfcf89cfeff5ad0a/results/gpu28/first-1704.json)
covers 4,471,511 active cells with six retained directions and restart 24.
Peak board use was 3,924 MiB. Cooling pauses invalidate a speed comparison.
The step's `cuda_memory` ledger counts live Warp arrays once across aliases.
The CUDA allocator high water mark also includes temporary storage.
Board samples additionally include the driver, graph executables, display
and other users. Those samples cannot isolate graph memory or fragmentation.
