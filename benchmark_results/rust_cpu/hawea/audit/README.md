# Hāwea CPU audit

This report records the two commits listed under [Scope and history](#scope-and-history).
The [subsequent one-worker default](../defaults/README.md) replays the audited cold trajectory without numerical overrides.

The earlier native result is reproducible **with the published controls**. A fresh one-worker run of `feature/rust-cpu` took **248.23 s**. It reproduced all 1,807 numerical step records and all 518 reference head vectors exactly. The integrated `dev` solver took **144.98 s** on the same problem, 41.6% less time. It follows a different transient trajectory. Both runs agreed with MODFLOW on wet/dry status at every saved instant.

**At the audited commits, unmodified solver defaults fail the steady step.** Selecting Rust and choosing numerical tolerances are separate decisions. For production decisions, use the cold-start comparison below and choose an error budget appropriate to the model. No failed run was restarted with easier controls, combined with another trajectory or used as a timing estimate.

[Code and dispatch](SOURCE.md) · [Reproduction](REPRODUCE.md) · [Full runs](results/complete.csv) · [Attempts in time order](results/sequence.csv) · [Independent comparisons](results/replays.json) · [CI evidence](results/ci.json)

## Scope and history

| Personal ref | Audited tip | Since the earlier result |
|---|---|---|
| `feature/rust-cpu` | [051360c](https://github.com/pdurney93/DarcyWarp/commit/051360c01d928ab7b83f6ef497d6ca5b1305a12a) | Unchanged |
| `dev` | [e326b09](https://github.com/pdurney93/DarcyWarp/commit/e326b09b989aeb9a2e594a1d09ab283873bff9c8) | 62 reachable commits since `fae0641`. Includes all feature commits and the transient initial-guess change in `f8e82b3`. |

These are the remote revisions fetched before the audit. The [original inputs](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea) are from `hawea-mf6-adjoint` at `639612f`. The verifier checked the model, MF6 archive, seed and historical step file against Git objects and checked the seven head blocks in each of the native and packed Warp archives. The Hāwea model has three layers, 32,436 active cells, 419 prescribed-stage SIMPLE reaches and 259 stress periods. Each full run solves one steady state and 258 weeks of seven transient steps.

Clean locked release builds used separate source trees and wheel directories. We checked the Python source paths, mapped shared library and SHA-256 against each wheel. The [environment](results/environment.json) and [build logs](results/build-dev.log) identify the binaries. The native core has a packed V-cycle with vertical line smoothing for multilayer fixed-stage problems, refreshed coefficients and boundary slopes, true scaled FGMRES residual checks, adaptive Arnoldi stopping, supply-limited routing and physical acceptance. [Source links and limits](SOURCE.md) distinguish the other solver profiles.

## Which Rust path runs

`create_solver(dim=3, backend="rust", device="cpu", …)` selects the compiled FP64 solver for layered NPF, including transients. The steady and transient probes each made one engine call. The default two-step history made one batched call. Independent acceptance made two calls and checked each returned state. Hāwea requires forcing updates, so its harness calls the engine once per step.

**Some Rust interfaces run only the numerical kernels in Rust.** The environment switch and `rust_cpu()` select development kernels for the Python driver. Raw MF6 and prepared `.dw` imports, `Model3DInputs`, the Warp classes, 2D and explicit legacy configurations do not automatically enter the native layered solver. The import driver rejects an explicit backend keyword. A missing extension or an omitted CPU device on the Rust factory fails explicitly. At both audited tips even `solver="KCYCLE"` can bypass the standalone engine. See the [entry-point tests](SOURCE.md#public-entry-points-at-the-audited-commits).

### Post-audit correction on dev

After recording the audit in [473b0c6](https://github.com/pdurney93/DarcyWarp/commit/473b0c6), the factory now normalizes the 3D solver name before selecting a backend. The [repeat dispatch probe](results/dispatch-fixed.json) observed one native call and zero generated kernel launches for `KCYCLE`. The [regression test](../../../../rust/tests/test_backend.py) covers lowercase, uppercase and padded names for steady and batched transient solves. The original full runs all used the canonical spelling or omitted it. The change leaves that path, solver arithmetic, tolerances and import drivers unchanged.

## Numerical controls

| Setting | Public layered solver | Published Hāwea runner |
|---|---:|---:|
| Cell imbalance limit | `1e-10` | `2e-6` |
| Head-equivalent RMS limit, m | `1e-8` | `1e-6` |
| Requested inner linear tolerance | `1e-10` | `1e-5` |
| Effective FGMRES tolerance | `1e-6` floor | `1e-5` |
| Krylov method | auto, resolves to FGMRES here | FGMRES |
| Restart length | 24 | 40 |
| Inner iteration budget | 400 | 1,500 |
| Initial heads | supplied by caller | steady pilot on active cells |
| CPU worker selection | automatic, four here | explicitly one or four |
| Physical RMS limit, outer limit, polish fraction | `1e-12`, 80, 0.9 | same |
| Layout and normal acceptance | packed, native | same |

The benchmark also spells out the default `kcycle`, `mf6_6_6_2_npf` and `fast` constructor options. Both use CPU and explicit physical inputs including cell types, previous heads, storage and timestep lengths. The published environment sets global float64, Rust CPU kernel dispatch, CPU device and worker count. The default trials cleared those switches. Warp's global precision then defaults to float32, while the standalone solver still converts to FP64. Host BLAS and OpenMP stayed at one thread. The checked variant changes `acceptance_mode` to `independent` and adds a separate stream routing check.

The historical “default” timings omitted the acceptance keyword. They did supply the numerical overrides. All 1,807 accepted steps on each published trajectory exceed the public relative imbalance limit and fail its combined physical criterion. On seeded dev, 851 steps also exceed the public head threshold. Those are post-run comparisons of the accepted states. A stricter solve would take different steps.

## The initial condition and the stopping limit

The [raw MF6 IC](results/mf6.json) and cold `model.dw` heads agree exactly on all active cells. The published seed differs from the IC by 35.855 m RMS, but is just 0.590 mm RMS and 2.529 mm maximum from the freshly solved MF6 steady head. It starts Newton close to the solution. No transient reference head is read during a solve.

With no numerical overrides, both branches reject period 0, step 0 with automatic width, one worker and four workers. The [cold search stalls](results/dev_defaults_cold_0/result.json) at relative imbalance `1.2946e-7`. The [seeded solve](results/dev_defaults_seed_0/result.json) exhausts 80 outer iterations. Both report physical RMS `1.9243e-5` m³/day. At the published controls, substituting only the production head limit or only the production linear request passes the steady diagnostic. Substituting only the production imbalance limit reproduces the stall. The [attempt register](results/sequence.csv) includes the failed trials.

An [independent steady assembly](results/roundoff.json) on the tighter cold diagnostic found 375 general-head cells, each with conductance `1e10` m²/day. At those heads one FP64 increment changes flux by 0.00056843 m³/day. The largest cell residual was 0.00028405 m³/day. The GHB cells explain 99.995% of the sum of squared residuals. Holding other flows fixed and rounding each GHB rate to its nearest representable value gives a grid RMS of `1.924315e-5` and relative contribution of `1.2752e-7`. The corresponding absolute sum is 0.05126 m³/day against a strict allowance of 0.0000402 m³/day. This estimate is local to the observed solution and the fixed-flux assumption.

The same published controls without the pilot head complete all steps on dev with 5,038 Newton and 74,587 FGMRES iterations versus 5,035 and 74,494 seeded. On the feature branch, a cold start also added just three Newton iterations and 93 Krylov iterations (9,238 and 142,263 total). The cold run is the appropriate comparison when the cost of preparing a pilot is unknown.


### Why the older import stopped

The [published import issue](../../../hawea_cpu/README.md) used the Warp import profile's `1e-7` imbalance limit. It differs from both native settings. Running the public CPU importer with its qualified controls and blocking sparse recovery reproduced the stopping point from [model.dw](results/import-prepared.json) at `1.2946224e-7` and from [raw MF6](results/import-raw.json) at `1.2945995e-7`. Both requested a sparse correction. The guard stopped them before factorization. [Native cold](results/dev_import-limit_cold_1_probe/result.json) and [seeded](results/dev_import-limit_seed_1_probe/result.json) diagnostics with that same limit also stalled, without requesting a direct solve.

A separate full cold run tested `1e-6`, half the published imbalance limit. It added 89 Newton iterations, bringing peak imbalance down to `8.91e-7`. At [period 98, step 4](results/dev_one-ppm_cold_1/mf6_wet_dry.csv), cell (0, 68, 105), MF6 was 0.003820 mm above the bottom and the tighter run was 0.000078 mm below. The 0.003898 mm difference counts as **one wet/dry disagreement**. Independent acceptance also passed every step at the tighter limit and reproduced the disagreement. The published cold run placed the head 0.000152 mm above the bottom. Improving global balance alone does not guarantee more accurate threshold decisions.

## Complete sequential comparisons

These are single measurements on an AMD EPYC 9V74 VM with a four-core quota. The archived timings use solver workflow seconds for DarcyWarp and process elapsed time for MF6. The fresh workflow includes forcing, solves, diagnostics and output. Process wall includes interpreter startup, imports and loading the prepared data. The process comparison includes MF6 input and output. The two output workloads and solver stopping tests differ.

| Run | Historical s | Fresh workflow s | Process wall s | Mean cores |
|---|---:|---:|---:|---:|
| [Feature, one worker](results/feature_published_seed_1/result.json) | 249.58 | 248.23 | 250.33 | 0.996 |
| [Feature, four requested](results/feature_published_seed_4/result.json) | 266.33 | 237.63 | 239.90 | 0.999 |
| [Feature, one, independent](results/feature_published_seed_1_checked/result.json) | 507.48 | 420.76 | 423.03 | 0.996 |
| [Feature, four, independent](results/feature_published_seed_4_checked/result.json) | 499.26 | 413.61 | 416.09 | 0.998 |
| [Feature, cold, one](results/feature_published_cold_1/result.json) | — | 230.81 | 233.12 | 0.997 |
| [Dev, one](results/dev_published_seed_1/result.json) | — | 144.98 | 147.29 | 0.996 |
| [Dev, four](results/dev_published_seed_4/result.json) | — | 142.75 | 145.12 | 0.999 |
| [Dev, one, independent](results/dev_published_seed_1_checked/result.json) | — | 325.27 | 327.54 | 0.996 |
| [Dev, four, independent](results/dev_published_seed_4_checked/result.json) | — | 314.46 | 316.58 | 0.997 |
| [Dev, cold, one](results/dev_published_cold_1/result.json) | — | 142.55 | 144.69 | 0.996 |
| [Dev, cold, four](results/dev_published_cold_4/result.json) | — | 138.06 | 140.02 | 0.999 |
| [Dev, cold, one, independent](results/dev_published_cold_1_checked/result.json) | — | 324.96 | 326.95 | 0.997 |
| [Dev, cold, one, `1e-6`](results/dev_one-ppm_cold_1/result.json) | — | 141.06 | 143.15 | 0.996 |
| [Dev, cold, one, `1e-6`, independent](results/dev_one-ppm_cold_1_checked/result.json) | — | 319.12 | 321.59 | 0.997 |
| [MODFLOW 6.6.2](results/mf6.time.json) | 637.46 | — | 635.39 | 0.997 |
| [Warp CPU, packed](results/packed/result.json) | 1,079.01 | 914.74 | 916.87 | 0.999 |
| [Original Warp CPU, SuperLU](results/direct/result.json) | 1,666.74 | 1,388.52 | 1,391.35 | 0.997 |

**Yes, Rust was faster on this machine at the tested accuracy.** With the same raw initial heads and all input and output time counted, MF6 took 4.39 times the one-worker dev process time, or 1.94 times its independently checked process time. Even the seeded feature solver was faster than MF6, by a factor of 2.54 on process wall. These are end-to-end comparisons of delivered solutions to the same forward problem. The prepared model conversion and any pilot generation are outside DarcyWarp timing. The cold runs remove reliance on a pilot. MF6 used its authored IMS closure and wrote additional budget files. No timing ratio is available for Rust's untouched tolerances.

The four-worker runs averaged approximately one busy core. On seeded dev, the five process threads accumulated about 87.46, 56.90, 0.15, 0.14 and 0.00 CPU seconds at the last sample. They did little simultaneous work. The 32,436 active unknowns lie below the parallel thresholds for the main Krylov operations. Small changes in elapsed time are insufficient evidence of scaling. The large improvement between branches comes with 45% fewer Newton steps and 48% fewer FGMRES iterations, from 9,235 and 142,170 to 5,035 and 74,494.

The packed Warp runner selected the V-cycle with current coefficients, used a warm kernel cache and recorded 94,465 Krylov iterations and zero sparse solves. The original SuperLU runner used the upstream override and a fresh kernel cache. Both reproduced 1,807 archived step records. The latter's [solver log](results/direct/output.log.gz) reached period 258, its process exited 0, and all 259 expected head files passed the comparisons. An earlier shell loop reported a parse error after the last process exited because its script was edited while running. The saved script passed a fresh syntax check and subsequent invocations.

## Independent numerical checks

The verifier used each actual MF6 output time, checked its cumulative timestep and matched only the steady state and fifth step of every transient week. That gives 259 × 32,436 = 8,400,924 paired values, including 2,800,308 convertible classifications. Wet means head strictly above the cell bottom in convertible cells. The separate 259 end-of-period vectors test replay reproducibility. There is no MF6 head at the end of each transient week.

| Full trajectory | RMS vs MF6, mm | Max, mm | Wet/dry differences |
|---|---:|---:|---:|
| Feature, published | 0.376187 | 5.658975 | 0 |
| Feature, cold | 0.376253 | 5.659935 | 0 |
| Dev, published | 0.376273 | 5.658973 | 0 |
| Dev, cold | 0.376339 | 5.659932 | 0 |
| Dev, cold, `1e-6` | 0.376279 | 5.659932 | 1 |
| Packed Warp | 0.376395 | 5.660744 | 0 |
| Original Warp with SuperLU | 0.376426 | 5.660868 | 0 |

* All 518 seeded feature vectors and all 518 packed Warp vectors exactly matched their respective archives. Dev matched the prior dev fingerprint and all 1,807 diagnostic rows. Only the two steady vectors were identical to the historical feature archive. Across those 518 comparisons dev differs by 0.02148 mm RMS and up to 11.631 mm. The largest end-of-week difference has no contemporary MF6 observation.
* The [all-step branch check](results/branches.json) compared 58,611,852 head pairs. The RMS difference was 0.014108 mm. Exactly one classification changed, at [period 238, step 0](results/branches_wet_dry.csv). This cell crosses the bottom by a difference of 0.20049 mm. All 1,807 maxima and wet/dry counts reproduced the earlier warm-start analysis. The [dev seed versus cold comparison](results/initial.json) found no classification changes in the full trajectory, with a maximum difference of 0.04189 mm.
* Both seeded trajectories at both worker counts and both independently checked cold dev runs tested groundwater and all 419 streams at every step. Each represents 757,133 reach checks. Maximum absolute exchange discrepancy against independent routing was `9.095e-13` m³/day. The fresh MF6 SFR files give 108,521 reach comparisons. On seeded dev the exchange RMS difference was 0.006812 m³/day and the maximum was 0.161611 m³/day. Signed net exchange differed from the MF6 budget by at most 1.912 m³/day over all steps, and by 544.22 m³ integrated over about 281.08 million m³ of net stream gain. MF6's own SFR records and groundwater budget differed by up to 1.074 m³/day at saved times.
* Maximum independent relative cell imbalance was `1.79046e-6` on feature and `1.75628e-6` on dev. Maximum head-equivalent RMS residuals were `9.43308e-7` and `9.95140e-7` m. Maximum absolute signed groundwater imbalance was 0.660 and 0.425 m³/day respectively. The verifier recomputed the [MF6 budget](results/mf6.json) from every inflow and outflow total. Peak absolute percent difference was 0.01047%. This signed global metric differs from the normalized sum of absolute local residuals used by Rust.
* Each full native run made 1,807 compiled calls. No guarded SuperLU, SciPy sparse direct solve, Python groundwater solve or recovery ran. The independent checks re-evaluated the solution. The [replay comparisons](results/replays.json) check the all-step binary fingerprints of both heads and reach outputs, plus numerical step diagnostics across worker counts and acceptance modes.

## Recommendation

Use the explicit 3D Rust CPU factory on dev. One worker is sufficient here. The published controls from the original initial heads delivered the speed advantage without depending on a pilot or changing a saved wet/dry classification. Retain an independent replay as a release check. Keep the default rejection visible when strict local balance is required. Investigate compensated boundary fluxes or a more precise representation of head offsets before changing the convergence contract. A public import route to the standalone engine and useful parallelism at this active grid size remain open.

GitHub reported successful [Rust CPU](https://github.com/pdurney93/DarcyWarp/actions/runs/50468099803), [numerical regression](https://github.com/pdurney93/DarcyWarp/actions/runs/50468099793) and [native transport](https://github.com/pdurney93/DarcyWarp/actions/runs/50468099814) workflows on the audited dev SHA. The feature tip is a benchmark-only commit outside the Rust workflow's path filter and had no push run. The [prior Rust workflow](https://github.com/pdurney93/DarcyWarp/actions/runs/50465073640) succeeded on `313c196`. This audit exercised the exact tip locally.

See [reproduction and data attribution](REPRODUCE.md). The underlying Hāwea data are from Otago Regional Council. Derived numerical results are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
