# Reproducing the Hāwea audit

Use a full clone of [the personal fork](https://github.com/pdurney93/DarcyWarp), a fresh Linux scratch directory, a C linker, Python 3.12 and stable Rust. Put [MODFLOW 6.6.2 for Linux](https://github.com/MODFLOW-ORG/modflow6/releases/tag/6.6.2) on `PATH`. The script checks the Linux binary hash. [Environment](results/environment.json) records the actual packages, compiler, CPU quota, input IDs, extension hashes and dynamic libraries. A rebuild on another system can have a different binary hash. Each run checks the loaded binary against its own wheel.

From the repository root, choose a scratch directory outside the clone with several GB available. The build reads pinned Git objects and writes detached worktrees. The only upstream operation is a read-only checkout at [639612f](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea). The results do not depend on the branch names still pointing to those objects.

```bash
set -euo pipefail
AUD="$PWD/benchmark_results/rust_cpu/hawea/audit"
scratch=$(mktemp -d)
python3.12 -m venv "$scratch/venv"
source "$scratch/venv/bin/activate"
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 flopy==3.12.0 \
    warp-lang==1.17.0 nvtx==0.2.17 maturin==1.16.0 pytest==9.2.0 \
    shapely==2.2.0 filelock==4.7.0 matplotlib==3.11.2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WARP_CACHE_PATH="$scratch/warp"
AU="$scratch/experiment"
bash "$AUD/build.sh" "$AU"
cd "$AU"
IN="$AU/upstream/benchmark_results/hawea"
bash "$AUD/run.sh" "$AU" "$IN" mf6 \
    dev_defaults_cold_0 dev_defaults_seed_0 \
    dev_defaults_cold_1 dev_defaults_cold_4 dev_defaults_seed_1 dev_defaults_seed_4 \
    dev_one-ppm_cold_1_probe dev_strict-balance_cold_1_probe \
    dev_strict-head_cold_1_probe dev_strict-linear_cold_1_probe \
    feature_defaults_cold_1 feature_defaults_seed_1 \
    feature_published_seed_1 dev_published_seed_1 \
    feature_published_seed_4 dev_published_seed_4 \
    feature_published_seed_1_checked dev_published_seed_1_checked \
    feature_defaults_cold_0 feature_defaults_seed_0 \
    feature_defaults_cold_4 feature_defaults_seed_4 \
    dev_published_cold_1 dev_published_cold_4 dev_published_cold_1_checked \
    dev_one-ppm_cold_1 api-env api-warp packed direct \
    api-default dev_import-limit_cold_1_probe dev_import-limit_seed_1_probe \
    import-prepared import-raw dev_one-ppm_cold_1_checked feature_published_cold_1 \
    dev_published_seed_4_checked feature_published_seed_4_checked

PYTHONPATH="$AU/dev-whl:$AU/dev" DARCY_FLOAT=float64 WARP_DEVICE=cpu \
    DARCYWARP_CPU_BACKEND=rust DARCYWARP_CPU_THREADS=1 \
    python "$AUD/verify.py" --inputs "$IN" --out "$AU/validation"
```

Each job runs in its own process. The queue waits for it to exit. The width suffix is the requested worker count. Zero omits the keyword and unsets the worker environment variable. A `defaults` job passes only the CPU backend choice, dimensions, physical model and transient storage arguments. `published` uses the six overrides listed in [native.py](native.py). `seed` uses only the active part of the pilot head for the first Newton guess. `cold` uses the prepared model's original heads. Both then use their own accepted states. The original MF6 run uses its supplied IC, IMS, time discretization and output control.

The suffix `checked` adds independent Python groundwater checks and rerouting. The suffix `probe` requests a **steady diagnostic only** with one change to the published controls. The full `one-ppm` case keeps the tighter `1e-6` relative threshold throughout. A rejected step ends that trajectory. The queue preserves its exception and proceeds to the next independent experiment. Infrastructure errors stop the queue. Every complete trajectory has 1,807 accepted steps. No failed or partial timing is used in a speed ratio.

[import_limit.py](import_limit.py) observes the Warp import driver's first request for direct recovery, stopping it before factorization. The two native import-limit probes substitute the same `1e-7` relative threshold into the published controls to isolate its effect. The saved API probes use a fresh class cache per example and consume the integrated history generator. The original packed timing had warm modules. In a fresh environment, expect first-use compilation to appear in the log. The original direct runner always uses a separate fresh cache.

## What is retained

* [build.sh](build.sh) makes independent locked release builds. [run.sh](run.sh) selects each checkout and unpacks the original MF6 inputs. [measure.py](measure.py) records whole-process time, user plus system CPU, peak RSS and Linux thread samples. CPU seconds divided by wall seconds is the mean number of cores in use. One-second samples can miss short tasks and the final fraction of a second. MF6 ran before per-thread CPU recording was added and has a process thread count and total CPU only.
* [native.py](native.py) records compiled solve time, the full forcing and solve loop, checks, exceptions and hashes of all active heads and all six returned reach columns at every step. Timed native runs include additional diagnostics, hash updates and reach snapshots. Checked single-worker runs also save all intermediate heads. [entry_points.py](entry_points.py) observes solver calls on small examples in fresh processes.
* [verify.py](verify.py) checks the two reference archives, the original inputs, timestamps, the MF6 water ledger and 419 signed GWF rates, and all completed step logs. It checks both observation and end-of-period vectors. MF6 has 259 output times, with no separate end-of-week output to compare. The weekly rows preserve sums of squared differences, extrema and wet/dry counts. All reported indices are zero-based. The script rejects overlapping measurements.
* [Results](results) include the ordered timing register, checksums, summaries, process output, step diagnostics, per-period comparisons and between-output differences. Read a compressed log with `gzip -cd` or open the CSV directly with pandas. Raw grid dumps, build trees and libraries are scratch outputs. To retain or reanalyse them, keep `$AU`. Full checks against independent reruns use hashes over all steps. They do not infer equality of intermediate states from agreement at saved snapshots.

Hāwea data are from Otago Regional Council. The derived numerical results are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [source, conversions and credit](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea). The scripts follow the repository licence.
