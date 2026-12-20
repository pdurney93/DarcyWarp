# Repeating the cold-start Warp tests

[Verify the current FGMRES test or read a saved step](arnoldi/README.md#reuse-the-saved-runs).

[Verify the preceding CPU comparisons on two servers](column_sweeps/README.md#reproduce)
or [repeat the earlier packed solver measurement](packed_cpu/README.md#reproduce).
The instructions below cover the four original archived runs.

## Read the saved results

Run `bash benchmark_results/hawea_cpu/warp_cold/run.sh` without arguments
to verify all four saved trajectories and recompute their errors against
the saved MODFLOW observations. This uses Python 3.12, NumPy and the standard
library. It does not load Warp, require the original inputs or solve any
equations. To inspect one saved period and step from the repository root,
use the following code.

```python
import numpy as np
from benchmark_results.hawea_cpu.warp_cold.archive import load_step

active, heads, exchange = load_step(47, 6, run="after")
grid = np.full(active.shape, np.nan)
grid[active] = heads
_, model_head, model_rate = load_step(47, 4)
_, mf6_head, mf6_rate = load_step(47, 4, run="mf6")
print(np.max(abs(model_head - mf6_head)), np.max(abs(model_rate - mf6_rate)))
```

A request for an unsaved MODFLOW time raises an error. Its 259 head
vectors and 259 sets of reach rates use the original output times.
The Warp trajectories also include all intermediate timesteps.

The four run names are listed below. The [archive](results/states/index.json)
stores chunks of up to 96 consecutive steps. The first row holds the raw
FP64 bits, followed by reversible unsigned differences. The encoder groups
bytes by significance before compression. Identical trajectories share
one copy. Any differences in another trajectory are saved as exact bit
patterns at their flat indices. The decoder checks the chunk hashes. Full
verification also checks independent SHA-256 digests for both output fields
in each run.

To extract the original comparison inputs use `python
benchmark_results/hawea_cpu/warp_cold/archive.py --restore EMPTY_DIR`.
Extract to a single filesystem that supports hard links. Shared states
are linked, so treat the extracted arrays as read-only.

## Recheck against an existing MODFLOW simulation

Use a Linux checkout of [pdurney93/DarcyWarp](https://github.com/pdurney93/DarcyWarp)
with the three Git commits below. Use a fresh Python 3.12 environment with
the [audit dependencies](../../rust_cpu/hawea/audit/REPRODUCE.md). The tests
only require the pure Python checkout of DarcyWarp, Warp and the numerical
dependencies. Leave the optional Rust extension out of the environment.
The device trials need a machine with a supported NVIDIA GPU.

## Prepare the reference

Point `INPUTS` to [the pinned Hāwea directory](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea).
Only `model.dw` and `hawea-mf6.zip` are needed. Use the unmodified
MODFLOW 6.6.2 model. The comparison also accepts the model output
directory from the [independent audit](../../rust_cpu/hawea/audit/README.md).
The script checks the prepared input SHA-256, all 1,807 budget times,
the 259 saved head times and the 419 reach IDs at every saved time.

With `INPUTS` pointing to the prepared model directory and `MODEL` to
an existing MODFLOW output directory, recheck the saved results from
the repository root without running either solver.

```bash
B="$PWD/benchmark_results/hawea_cpu"
bash "$B/warp_cold/run.sh" --compare "$(mktemp -d)" "$INPUTS" "$MODEL"
```

## Measure a new run only when needed

For fresh timing with MODFLOW 6.6.2 on PATH, set up fresh outputs and
run one job at a time. Allow several GB of scratch storage.

```bash
set -euo pipefail
B="$PWD/benchmark_results/hawea_cpu"
work=$(mktemp -d)
python -m zipfile -e "$INPUTS/hawea-mf6.zip" "$work"
(cd "$work/model" && mf6 > ../mf6.log)
grep "Normal termination" "$work/mf6.log"
bash "$B/warp_cold/run.sh" --measure "$work/jobs" "$INPUTS" "$work/model"
```

The explicit `--measure` option in [run.sh](run.sh) creates detached worktrees for the solver code. It runs
the same [cold driver](../run_warp_v.py) against each checkout with
`PYTHONPATH` selecting the implementation. The compared runs are in this
order.

| Job | Solver commit | Checks |
| --- | --- | --- |
| before | [cd0588f](https://github.com/pdurney93/DarcyWarp/commit/cd0588fb1115bea7fb35b7b4d889ca9cb901f759) | Original Warp |
| replay | [1d4c486](https://github.com/pdurney93/DarcyWarp/commit/1d4c48638c5529106c8f1fb624e8350219ec8865) | Graphs, reduced multigrid and vector work, trial reuse |
| checked | [7dca133](https://github.com/pdurney93/DarcyWarp/commit/7dca1338a76b0b3d48ec1ec3b559b3a386df3cbb) | Full change with independent groundwater and stream checks |
| after | [7dca133](https://github.com/pdurney93/DarcyWarp/commit/7dca1338a76b0b3d48ec1ec3b559b3a386df3cbb) | Full change with device checks |

Warmup populates the Warp compiler cache. Every measured solve starts
a fresh process and reads the original initial head from the model.
Subsequent steps use only their own preceding accepted heads. The initial
measurement used an earlier version of the cold driver with the same
solver arguments, input and snapshots. It logged preconditioner time and
a first-step diagnostic. The later driver also records graph and linear
solve counts and signed imbalance. The face-cache indicator was added
for the final two runs.

The internal timer covers solver construction, input streaming, solving,
validation, exporting all intermediate heads and exchange arrays and
closing the solver. The separate process timer includes Python startup
and loading the prepared model. Both exclude the comparison and the
[call profiles](../profile_warp.py). The latter instrument submissions
through the end of period 5 only. A recorded graph runs kernels internally.
A Python launch count measures submission overhead, and cannot measure
the number of device kernels executed. Inclusive timings overlap.

## Inspect the evidence

[compare.py](compare.py) writes `results/result.json`, one CSV and a
console log per job and a table of differences. The scratch directories
retain all raw arrays. Uncompress logs with `gzip -cd`. The two SHA-256
digests per run cover the little-endian FP64 active heads and signed reach
exchanges, concatenated separately in time order. The comparison checks
the device and independent runs for identical digests.

Step and period indices start at zero. MODFLOW saved the steady step and
step 4 in each transient period. Period ends are a separate series at
step 6. The steady head belongs to both sets in the 518-vector comparison.
Dry cells are convertible cells at or below their bottom elevation.
Exchange is positive into the stream. The difference tables give sums
of squares and maxima in metres and cubic metres per day.

## CUDA

Compile PTX without a driver, or run the same cold test on a GPU. Use a
fresh output directory for each call. The explicit packed selection keeps
the GPU trial separate from automatic CPU layout selection.

```bash
export PYTHONPATH="$PWD" DARCY_FLOAT=float64 DARCYWARP_CPU_BACKEND=warp
python "$B/warp_cold/compile_cuda.py" --arch 80 --out "$work/ptx"
WARP_DEVICE=cuda:0 python -m pytest -q tests/test_npf_packed.py -k 'cuda or mixed_boundaries'
WARP_DEVICE=cuda:0 python "$B/run_warp_v.py" --device cuda:0 --profile packed \
    --inputs "$INPUTS" --all-steps --independent --out "$work/cuda"
```

The CUDA trial requires a matching device and will fail if it is unavailable.
PTX generation alone establishes neither numerical agreement nor performance.
