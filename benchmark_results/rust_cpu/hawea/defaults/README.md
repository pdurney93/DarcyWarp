# One-worker Hāwea defaults

At [54d3866](https://github.com/pdurney93/DarcyWarp/commit/54d38662f780a3d79e7cda6f218faba837f28e83),
`create_solver(dim=3, backend="rust", ...)` uses one CPU worker. The
[Hāwea runner](../README.md#run-the-current-default) needs only `model.dw`.
It passes the grid, forcing and storage data. The solver selects packed
FGMRES with a multigrid V-cycle, vertical line relaxation and native
physical checks. Each transient solve starts from the preceding solution.

## What changed

The earlier [audit](../audit/README.md) found that four requested workers
averaged 0.999 cores, compared with 0.996 for one. Hāwea has 32,436 active
cells, below the 65,536-row threshold for the parallel nonsymmetric action.
The four-worker cold run took 138.06 s and the one-worker run took 142.55 s.
That single pair does not establish a consistent speed advantage for either
count. One worker is now the default at all grid sizes. Explicit counts,
an enclosing `rust_cpu` scope and `DARCYWARP_CPU_THREADS` retain precedence
in that order. The Rust CLI accepts `--threads N`.

The [numerical defaults](../../../../docs/rust_cpu.md#layered-solver-defaults)
also change for multilayer convertible models with prescribed-stage reaches
and large GHB rounding effects. On Hāwea the selected profile has a `2e-6`
relative imbalance limit and `1e-6` m head-equivalent RMS limit. These are
the previously **published** settings. The former strict thresholds were
`1e-10` and `1e-8` m. To enforce them, pass `npf_profile="strict"`.
The strict controls rejected this model in the earlier audit. The solver
selects the profile before the first Newton iteration and never changes it
to recover a failed solve. The replay checks for identical controls at
all 1,807 steps. The general MF6 import driver still uses the Warp solver.

## Complete replays

The [clean release build](build.log) used Cargo's locked dependencies.
Both guarded processes verified their mapped extension against the
extracted wheel and recorded the binary and wheel hashes. The native
run completed before the independent one began. Neither run set
`DARCYWARP_CPU_THREADS`, requested a worker count, passed numerical
overrides or read the pilot head. Both used the same initial conditions
as the original MODFLOW input.

| Run | Workflow s | Process wall s | Mean CPU cores | Native engine calls | Guarded calls |
|---|---:|---:|---:|---:|---:|
| [Native](dev_defaults_cold_0/result.json) | 140.76 | 143.08 | 0.998 | 1,807 | 0 |
| [Independent](dev_defaults_cold_0_checked/result.json) | 319.65 | 321.79 | 0.998 | 1,807 | 0 |

A separate run of the [documented command](../README.md#run-the-current-default)
omitted the device as well as the worker count. It selected one worker,
completed in [144.57 s](command.json) and matched all
[1,807 step records](command-steps.csv.gz) and 518 saved head vectors.
The [process](command.time.json) took 145.44 s including startup.

Process wall time includes Python startup and reading the model. Workflow
time includes forcing, solver calls and output. Mean cores equal CPU time
divided by process wall time. The Python caller and the one Rayon worker
are separate OS threads. The [guard](../audit/native.py) counts every
native engine call and aborts on the monitored SciPy, SuperLU or Warp
solver paths. Independent mode adds physical residual evaluation and
stream routing in Python after the native solve.

The previously completed [MODFLOW 6.6.2 process](../audit/results/mf6.time.json)
took 635.39 s on this host, 4.44 times the new native process time. Its
solver criteria and output workload differ. The raw MF6 head and stream
budget files from that run supplied the reference here. The
[earlier runner trial](runner.json) and its [steps](runner-steps.csv.gz)
record a separate 139.68 s cold run before the final factory cleanup.

## Numerical comparison

Both replays matched the [audited cold solution](../audit/results/dev_published_cold_1_checked/result.json)
bit for bit across every active head and all six stream fields at every
step. They also matched all 518 saved head vectors. The [native](dev_defaults_cold_0/steps.csv.gz)
and [independent](dev_defaults_cold_0_checked/steps.csv.gz) step records
include all 5,038 Newton and 74,587 FGMRES iterations. The independent
run checked 757,133 reach records. Its largest difference from native stream
exchange was `9.095e-13` m³/day. The maximum relative cell imbalance was
`1.7563e-6` and maximum head-equivalent RMS residual was `9.9514e-7` m.
The cumulative signed groundwater imbalance was −2.814 m³. All steps met
the published profile. None of these accepted states met the former strict
criteria. A strict solve would follow a different trajectory.

| Comparison | Count | RMS | Maximum absolute difference |
|---|---:|---:|---:|
| MF6 heads at matching times | 8,400,924 | 0.37634 mm | 5.65993 mm |
| MF6 stream exchange at matching times | 108,521 | 0.006813 m³/day | 0.16164 m³/day |
| Original seeded Rust archive | 518 vectors | 0.02148 mm | 11.63086 mm |

[Weekly comparisons](dev_defaults_cold_0/weekly.csv) use the steady step
and transient step 4 in each of 258 subsequent periods, counting from zero.
There were zero wet/dry disagreements in 2,800,308 comparisons with MF6.
The older seeded archive also contains end-of-period heads. It used an
earlier solver and differs numerically from this cold trajectory.
In the JSON, `exact_steps_vs_original` and `exact_steps_vs_dev` refer to
the two older **seeded** histories. `exact_steps_vs_audited_cold` is the
comparison for the current initial conditions.

## Reproduce the guarded runs

Use the [Linux audit dependencies](../audit/REPRODUCE.md) and MODFLOW
6.6.2. Set `HAWEA` to the absolute path of the original [input directory](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea)
with its MF6 zip, model and upstream results. From the personal fork root,
run the following in Bash. The input archives are used for verification
after the solves. The exact replay check is intentionally sensitive to
floating-point differences across environments.

```bash
set -euo pipefail
AUD="$PWD/benchmark_results/rust_cpu/hawea/audit"
EXP=$(mktemp -d)
git worktree add --detach "$EXP/dev" 54d38662f780a3d79e7cda6f218faba837f28e83
cd "$EXP"
export CARGO_TARGET_DIR="$EXP/target"
(cd dev/rust/dw-python && maturin build --release --locked --out "$EXP/dev-whl")
python -m zipfile -e dev-whl/*.whl dev-whl
bash "$AUD/run.sh" "$EXP" "$HAWEA" mf6 dev_defaults_cold_0 dev_defaults_cold_0_checked
PYTHONPATH="$EXP/dev-whl:$EXP/dev" python "$AUD/verify_defaults.py" \\
    --inputs "$HAWEA" --out "$EXP/records"
```

The [verifier](../audit/verify_defaults.py) checks the solver revision,
binary, worker count, thresholds, call counts, archived trajectories,
mass balance and the MODFLOW observation times. See the
[model attribution and licence](../README.md#interpreting-the-earlier-timings).
