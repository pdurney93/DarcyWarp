# Hāwea on the native CPU solver

The [current default](defaults/README.md) uses the native Rust solver with
**one CPU worker** and starts from the initial heads in `model.dw`.
The guarded run completed all 1,807 steps and 419 reaches in **140.76 s**
with 0.3763 mm RMS and 5.660 mm maximum head difference from MODFLOW 6.6.2.
All 2,800,308 wet/dry classifications agreed at the 259 MF6 output times.

## Run the current default

With the [extension installed](../../../docs/rust_cpu.md), set `DW` to the
root of this checkout and `HAWEA` to the directory containing the original
[model.dw](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea).
Choose a new output directory for every run.

```bash
PYTHONPATH="$DW" python "$DW/benchmark_results/rust_cpu/hawea/run_rust.py" \
    --inputs "$HAWEA" --out dw_output/default
```

The [runner](run_rust.py) passes `backend="rust"` and the physical inputs.
The solver chooses the [prescribed-stage controls](../../../docs/rust_cpu.md#layered-solver-defaults)
before solving. After timing, the runner compares all step diagnostics
and the digest of 518 saved heads to the independently checked cold run.
Use `--independent` to check groundwater and reroute all reaches at every
step. Use `--reference DIR` to compare with your own independent run if
floating-point results differ across machines. `--threads 4` explicitly
requests four workers. `--seeded` reads `steady_seed.npz` and compares with
the earlier seeded trajectory.

## Earlier benchmarks

The [independent audit](audit/README.md) replayed both branch tips and the
original MF6 model sequentially. The historical 249.58 s run used native
acceptance with explicit Hāwea settings. Its relative imbalance limit
was `2e-6`. The previous default of `1e-10` rejected the steady step on
this model, even with the pilot head. See the
[entry-point trace](audit/SOURCE.md) and [run instructions](audit/REPRODUCE.md).

[Transient warm starts on dev](WARM_START.md) reduced Newton iterations from
9,235 to 5,035 and FGMRES iterations from 142,170 to 74,494. Both runs passed
independent groundwater and stream checks at all 1,807 steps. Both agree
with MF6 on wet/dry status at all 259 saved times. They differ in one
cell at an [intermediate step](WARM_START.md#what-happened-between-mf6-outputs).
The [updated results](warm_start/comparison.json) use matched release builds.
The earlier timings and reference files below remain available for comparison.

[Runner and setup](https://github.com/Lincoln-Environmental/DarcyWarp/blob/hawea-mf6-adjoint/benchmark_results/hawea/RUST.md) · [All comparison logs](https://github.com/Lincoln-Environmental/DarcyWarp/tree/hawea-mf6-adjoint/benchmark_results/hawea/results/rust_cpu) · [Saved heads](https://github.com/Lincoln-Environmental/DarcyWarp/tree/hawea-mf6-adjoint/benchmark_results/hawea/results/rust_cpu/heads) · [Inputs](https://github.com/Lincoln-Environmental/DarcyWarp/tree/hawea-mf6-adjoint/benchmark_results/hawea)

The [solver at 1c1afeb](https://github.com/pdurney93/DarcyWarp/commit/1c1afeb496da683714c2d435e6f4164018b6a404) solved all 1,807 steps with Newton, FGMRES and a vertical line multigrid V-cycle. All 419 prescribed-stage reaches were retained. No direct factorisation ran in the native solver.

| Workflow | Elapsed (s) | Process CPU (s) | Native solve calls (s) |
| --- | ---: | ---: | ---: |
| MODFLOW 6.6.2 | 637.46 | 611.69 | — |
| Rust native acceptance, 1 worker, repeat | 249.58 | 248.67 | 241.92 |
| Rust native acceptance, 1 worker, concurrent work | 328.75 | 292.73 | 319.69 |
| Packed Warp CPU, 1 worker | 1,079.01 | 1,020.98 | — |
| Packed Warp CPU, independent checks, 1 worker | 1,226.06 | 1,166.92 | — |
| Rust with independent checks, 4 threads, first run | 545.60 | 481.84 | 314.02 |
| Rust with independent checks, 1 thread | 507.48 | 496.87 | 289.94 |
| Rust with independent checks, 4 threads, repeat | 499.26 | 491.41 | 287.29 |
| Rust with native checks, 1 thread | 265.74 | 262.78 | 257.94 |
| Rust with native checks, 4 threads | 266.33 | 264.20 | 258.58 |
| Published Warp CPU runner with SuperLU | 1,666.74 | 1,651.47 | — |
| Earlier Rust kernels with SuperLU | 1,481.83 | — | — |
| Rust development kernels with iterative solves | 3,893.69 | — | — |

## Earlier native acceptance timings

[CPU performance report](https://github.com/pdurney93/DarcyWarp/blob/dev/benchmark_results/hawea_cpu/Hawea-CPU-report.pdf) · [Combined timing register](https://github.com/pdurney93/DarcyWarp/blob/dev/benchmark_results/hawea_cpu/timings.csv)

The [repeat](repeat_timing.json) after other local runs finished took
**249.58 s** on one worker, with 248.67 s of process CPU and 241.92 s in
[native calls](repeat_times.csv). The independent post-run comparison took
another 0.86 s. All 1,807 step diagnostics and 518 head vectors
matched the checked reference exactly. The interim figure of 284.23 s
was the sum of the first 1,541 step times in the concurrent run below.

Use `create_solver(dim=3, backend="rust", device="cpu", ...)` for the layered
solver. Its default physical checks run inside Rust. The separate `rust-dev`
backend supports the Warp driver with Rust kernels. The [Warp CPU comparison](https://github.com/pdurney93/DarcyWarp/tree/dev/benchmark_results/hawea_cpu)
covers the packed V-cycle on the personal dev branch.

A fresh [one-thread run](default_timing.json) omitted `acceptance_mode` on
every call. It took 328.75 s elapsed and 292.73 s of process CPU while Warp
benchmarks and tests were also running. All 1,807 [step diagnostics](default_steps.csv)
and 518 saved vectors matched the independently checked reference exactly.
The comparison took another 1.07 s after the timer stopped. The earlier
265.74 s run explicitly selected native acceptance under a lighter load.

## Interpreting the earlier timings

The [thread comparison](threads.csv) reports process CPU time divided by elapsed time as mean cores. Hāwea has 32,436 active cells. The parallel nonsymmetric matrix action and blocked reductions start at 65,536 unknowns. Four workers can help with face setup while the main linear solves stay serial. Changing the worker count reproduced all saved head arrays and every step’s numerical diagnostics.

The machine had a shared four-core quota. The initial four-thread run overlapped builds and tests. The one-thread run and four-thread repeat ran back to back while other simulations continued. Both used about 0.98 cores on average. The 1.6% elapsed time difference is small relative to the variation between runs. These runs measure workflow time on this machine. The native solve column sums the individual calls into the Rust extension. DarcyWarp elapsed time also includes forcing updates and snapshot writes after loading the model and seed. Independent runs additionally check groundwater and routing at every step. MF6 includes its own initialisation and output. The published Warp CPU timer includes first-use compilation. Its process CPU time also includes startup. The Warp CPU benchmark invokes the original [direct override](https://github.com/Lincoln-Environmental/DarcyWarp/blob/hawea-mf6-adjoint/benchmark_results/hawea/direct.py).

The optional one-thread replay used Rust's own convergence tests during the run. The measured 265.74 s includes forcing updates and output. An exact comparison with the independently checked run took another 1.09 s. All 1,807 step records matched on step lengths, iteration counts, trials, linear residual and relative imbalance. Both saved vectors in each of 259 periods matched exactly. The replay used the same inputs and tolerances.

The four-thread replay took 266.33 s and averaged 0.99 cores. Its post-run comparison took 1.05 s. The independent runs overlapped the original Warp benchmark. Both replays ran after that benchmark finished. Changes in CPU load may account for part of the timing difference.

## Earlier accuracy and reproducibility

[Step diagnostics](native_4_steps.csv) · [Saved-time checks](native_4_weekly.csv) · [Summary](native_4_comparison.json) · [Environment and hashes](environment.json)

Independent groundwater acceptance passed at every step. The maximum audited relative imbalance was 1.79e-06. The largest difference in per-reach exchange from the independent routing calculation was 9.09e-13 m³/day. The comparison to MF6 used all 8,400,924 active head values from the steady state and step five of 258 transient weeks. RMS difference was 0.3762 mm, with a maximum of 5.6590 mm and 0 wet or dry disagreements.

The native and published Warp CPU trajectories differed by 0.0102 mm RMS and at most 5.378 mm across the same 259 saved states.

The separate [Rust development run](https://github.com/Lincoln-Environmental/DarcyWarp/blob/hawea-mf6-adjoint/benchmark_results/hawea/results/rust_cpu/dev_comparison.json) used the Python driver with Rust kernels at `6361c08`. All 1,807 steps passed with zero sparse solves and zero retries. One top-layer cell at period 98 was dry in that run and wet in MF6. Their heads differed by 0.004 mm. All native runs agreed with MF6 on this classification.

Use the [reproduction instructions](WARM_START.md#reproduce-the-comparison)
to run both the historical solver and the current version. Give each run a
fresh output directory. In that historical comparison the pilot head
supplies the initial Newton guess. Storage evolves from the previous DarcyWarp solution in each continuous
run. The saved transient heads are used for verification after the solve.

The input data are from Otago Regional Council's Hāwea model. This comparison uses the DarcyWarp and MODFLOW 6 conversions and reports new simulated results under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [source and conversion notes](https://github.com/Lincoln-Environmental/DarcyWarp/blob/hawea-mf6-adjoint/benchmark_results/hawea/README.md) and [original licence](https://github.com/Lincoln-Environmental/DarcyWarp/blob/hawea-mf6-adjoint/benchmark_results/hawea/ORC-LICENSE.txt).
