#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# No arguments reads the archived Hāwea data without running a solver.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# -eq 0 ]]; then
    exec python "$here/verify.py"
fi
if [[ $# -ne 3 || $1 != --measure ]]; then
    echo 'Usage: bash run.sh [--measure INPUTS NEW_DIRECTORY]' >&2
    exit 2
fi
repo=$(git -C "$here" rev-parse --show-toplevel)
driver="$here/../../run_warp_v.py"
profile="$here/../cpu_profile"
inputs=$(realpath "$2")
mkdir "$3"
out=$(realpath "$3")
export PYTHONPATH="$repo" PYTHONDONTWRITEBYTECODE=1 WARP_CACHE_PATH="$out/cache"
export WARP_DEVICE=cpu DARCY_FLOAT=float64 DARCYWARP_CPU_BACKEND=warp DARCYWARP_PREP=numpy
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset DARCYWARP_CPU_THREADS PYTHONOPTIMIZE
cd "$out"
# Warm the compiler cache in a separate process. No saved heads are inputs.
python "$driver" --inputs "$inputs" --out compile --stop 0 >compile.log 2>&1
python "$repo/benchmark_results/rust_cpu/hawea/audit/measure.py" after \
    python -u "$driver" --inputs "$inputs" --out after --all-steps
gcc -O2 -std=c11 -Wall -Wextra -fPIC -shared "$profile/sample.c" -lrt -o sample.so
python -u "$profile/profile_cpu.py" warp --inputs "$inputs" --out rows20 \
    --library sample.so --periods 20 >rows20.log 2>&1
python "$here/verify.py" --record "$out" --inputs "$inputs" --results "$out/results"
