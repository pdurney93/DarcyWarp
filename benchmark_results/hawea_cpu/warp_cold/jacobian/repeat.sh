#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Repeat the local pair in reverse order using the same pinned trees and cache.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo 'Usage: bash repeat.sh INPUT_DIRECTORY COMPLETED_LOCAL_WORK_DIRECTORY VCPU' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
inputs=$(realpath "$1")
work=$(realpath "$2")
cpu="$3"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DARCYWARP_CPU_BACKEND=warp WARP_DEVICE=cpu DARCYWARP_PREP=numpy DARCY_FLOAT=float64
export DARCYWARP_TEST_CPU_ONLY=1 WARP_CACHE_PATH="${WARP_CACHE_PATH:-$work/cache}"
unset PYTHONOPTIMIZE
cd "$work"
python "$here/audit.py" results
mkdir repeat
mkdir repeat/results
for name in baseline after; do ln -s "$work/$name" "repeat/$name"; done
probe() {
    taskset -c "$cpu" python "$here/../column_sweeps/probe.py" > "repeat/results/$1.json"
}
run() {
    python "$here/../vertical_lines/run.py" --work "$work/repeat" --inputs "$inputs" --cpu "$cpu" "$1"
}
probe pre
run after
probe between
run baseline
probe post
python "$here/audit.py" repeat/results --save
