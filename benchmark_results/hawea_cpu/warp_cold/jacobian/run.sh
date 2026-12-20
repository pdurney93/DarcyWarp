#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Cold Warp cached Jacobians. A Rust wheel selects the four-run hosted control.
set -euo pipefail
if (( $# != 3 && $# != 4 )); then
    echo 'Usage: bash run.sh INPUT_DIR FRESH_WORK_DIR VCPU [RUST_WHEEL_DIR]' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
inputs=$(realpath "$1")
work=$(realpath "$2")
cpu="$3"
if [[ $# == 4 ]]; then wheel=$(realpath "$4"); fi
mkdir "$work"
cd "$work"
mkdir results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DARCYWARP_CPU_BACKEND=warp WARP_DEVICE=cpu DARCYWARP_PREP=numpy DARCY_FLOAT=float64
export DARCYWARP_TEST_CPU_ONLY=1 WARP_CACHE_PATH="$work/cache"
unset PYTHONOPTIMIZE
(python -V; uname -srmo; lscpu; python -m pip freeze | grep -Ei '^(flopy|matplotlib|numpy|nvtx|pandas|scipy|warp-lang)==') > results/environment.txt

prepare_version() {
    mkdir "$1"
    git -C "$repo" archive "$2" -- 'DARCY_WARP_PACKAGE/*.py' | tar -xf - -C "$1"
    ln -s "$repo/benchmark_results" "$1/benchmark_results"
    PYTHONPATH="$work/$1" taskset -c "$cpu" python "$here/../../run_warp_v.py" \
        --stop 0 --inputs "$inputs" --out "$work/warm-$1" > "compile-$1.log" 2>&1
}

prepare_version baseline 86822fbb74c221c612c79cff4589ccceedafd70d
prepare_version after 355cbb6c046bff403f2a319a3802cc21e26e7f8f
trial="$work"
probe() {
    taskset -c "$cpu" python "$here/../column_sweeps/probe.py" > "$trial/results/$1.json"
}
run_version() {
    python "$here/../vertical_lines/run.py" --work "$trial" --inputs "$inputs" --cpu "$cpu" "$@"
}

probe pre
if [[ $# == 4 ]]; then
    # Use opposite orders on the same host. Keep a second trace for
    # each revision, including all timestep diagnostics and state digests.
    run_version after --hosted
    probe between
    run_version baseline --hosted
    probe post
    trial="$work/repeat"
    mkdir -p "$trial/results"
    for name in baseline after; do ln -s "$work/$name" "$trial/$name"; done
    probe pre
    run_version baseline --hosted
    probe between
    run_version after --hosted
    probe post
    python "$here/audit.py" "$trial/results" --save
    trial="$work"
    bash "$here/../column_sweeps/sources.sh" "$work"
    run_version rust --wheel "$wheel"
    probe post-rust
else
    gcc -O2 -std=c11 -Wall -Wextra -fPIC -shared "$here/../cpu_profile/sample.c" -lrt -o sample.so
    run_version baseline
    probe post-before
    run_version baseline --library sample.so
    probe pre-after
    run_version after
    probe post
    run_version after --library sample.so
    run_version checked
fi
PYTHONPATH="$work/after" taskset -c "$cpu" python "$here/bench.py" "$work" "$inputs"
python "$here/audit.py" "$work/results" --save
