#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Revalidate saved Hāwea data by default. Measurement is explicit and serial.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# -eq 0 ]]; then
    exec python "$here/compare.py"
fi
if [[ $# -ne 4 || $1 != --measure ]]; then
    echo 'Usage: bash run.sh [--measure INPUTS EXTRACTED_WHEEL NEW_DIRECTORY]' >&2
    exit 2
fi
repo=$(git -C "$here" rev-parse --show-toplevel)
inputs=$(realpath "$2")
wheel=$(realpath "$3")
mkdir "$4"
out=$(realpath "$4")
prior=0d361d03c482d3404c6bd0b87b60be45e07c95f1
solver=e0e1bd104983b64e9ba52a61ecca1e5c3b9a67c1
profile="$here/../cpu_profile"
driver="$here/../../run_warp_v.py"
audit="$repo/benchmark_results/rust_cpu/hawea/audit"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WARP_DEVICE=cpu DARCY_FLOAT=float64 PYTHONDONTWRITEBYTECODE=1 WARP_CACHE_PATH="$out/cache"
unset DARCYWARP_CPU_BACKEND DARCYWARP_CPU_THREADS DARCYWARP_PREP PYTHONOPTIMIZE
cd "$out"
mkdir original before after
git -C "$repo" archive "$prior" -- 'DARCY_WARP_PACKAGE/*.py' | tar -xf - -C original
ln -s "$repo/benchmark_results" original/benchmark_results
# The native driver also checks the Git revision of the loaded Python tree.
git -C "$repo" worktree add --detach --no-checkout "$out/current" "$solver"
git -C "$out/current" sparse-checkout set --no-cone '/DARCY_WARP_PACKAGE/**/*.py'
git -C "$out/current" checkout --detach "$solver"
ln -s "$repo/benchmark_results" current/benchmark_results
gcc -O2 -std=c11 -Wall -Wextra -fPIC -shared "$profile/sample.c" -lrt -o sample.so

# A separate steady solve warms each build. The timed drivers start over
# with model.initial and do not receive a warm-up state.
measure_warp() (
    cd "$out/$1"
    export PYTHONPATH="$2" DARCYWARP_PREP=numpy DARCYWARP_CPU_BACKEND=warp
    python "$driver" --inputs "$inputs" --out compile --stop 0 >compile.log 2>&1
    python "$audit/measure.py" after python -u "$driver" --inputs "$inputs" --out after --all-steps
)

measure_warp before "$out/original"
export PYTHONPATH="$out/current:$wheel"
python "$audit/measure.py" rust python -u "$audit/native.py" --tree "$out/current" --wheel "$wheel" \
    --inputs "$inputs" --profile defaults --start cold --out rust
measure_warp after "$out/current"

measure_profile() (
    export PYTHONPATH="$2"
    python -u "$profile/profile_cpu.py" "$1" --inputs "$inputs" --library "$out/sample.so" \
        --out "$3" --periods 20 >"$3.log" 2>&1
)

measure_profile warp "$out/original" before/rows20
measure_profile warp "$out/current" after/rows20
measure_profile rust "$out/current:$wheel" rust20
python "$here/compare.py" --record "$out" --inputs "$inputs" --wheel "$wheel" --results "$out/results"
