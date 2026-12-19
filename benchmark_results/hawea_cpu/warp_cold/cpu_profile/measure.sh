#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# -eq 0 ]]; then
    exec python "$here/summary.py"
fi
if [[ $# -ne 3 ]]; then
    echo 'Usage: bash measure.sh [MODEL_DIRECTORY EXTRACTED_WHEEL NEW_DIRECTORY]' >&2
    exit 2
fi
repo=$(git -C "$here" rev-parse --show-toplevel)
inputs=$(realpath "$1")
wheel=$(realpath "$2")
test -f "$inputs/model.dw" && test -d "$wheel/darcywarp_rust" || exit 2
mkdir "$3"
out=$(realpath "$3")
export DARCY_FLOAT=float64 WARP_DEVICE=cpu DARCYWARP_TEST_CPU_ONLY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WARP_CACHE_PATH="$out/cache" PYTHONPATH="$repo" PYTHONDONTWRITEBYTECODE=1
unset DARCYWARP_CPU_BACKEND DARCYWARP_CPU_THREADS PYTHONOPTIMIZE
cd "$out"
gcc -std=c11 -Wall -Wextra -O2 -fPIC -shared "$here/sample.c" -lrt -o sample.so
gcc -std=c11 -Wall -Wextra -O3 -fno-fast-math -ffp-contract=off -fPIC -shared \
    "$here/projection.c" -o projection.so
profile() {
    local engine=$1 name=$2
    shift 2
    python -u "$here/profile_cpu.py" "$engine" --inputs "$inputs" --library sample.so \
        --out "$name" --periods 20 "$@" 2>&1 | tee "$name.log"
}
PYTHONPATH="$repo:$wheel" profile rust rust20
profile warp warp20
# Also compile the experimental module before using it in a timed solve.
python -u "$here/projection.py" --library projection.so --out micro.json 2>&1 | tee micro.log
profile warp vector20 --grouped
profile warp repeat20
python "$here/codegen.py" "$out" "$WARP_CACHE_PATH" "$wheel"
python "$here/summary.py" "$out"
