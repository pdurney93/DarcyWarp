#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Reproduce with a locally supplied original model.dw and a fresh output directory.
set -euo pipefail
if (( $# != 3 && $# != 4 )); then
    echo "Usage: bash run.sh INPUT_DIRECTORY FRESH_DIRECTORY CPU_NUMBER [RUST_WHEEL_DIRECTORY]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
inputs=$(realpath "$1")
work=$(realpath "$2")
cpu="$3"
out="$work/results"
if [[ $# == 4 ]]; then wheel=$(realpath "$4"); fi
mkdir "$work"
mkdir "$work/raw" "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DARCYWARP_CPU_BACKEND=warp WARP_DEVICE=cpu DARCYWARP_PREP=numpy DARCY_FLOAT=float64
export DARCYWARP_TEST_CPU_ONLY=1 WARP_CACHE_PATH="$work/cache"
unset PYTHONOPTIMIZE
cd "$work"
(python -V; uname -srmo; lscpu; python -m pip freeze | grep -Ei '^(flopy|matplotlib|numpy|nvtx|pandas|scipy|warp-lang)==') > "$out/environment.txt"
gcc -O2 -std=c11 -Wall -Wextra -fPIC -shared "$here/../cpu_profile/sample.c" -lrt -o sample.so

prepare_version() {
    mkdir "$1"
    git -C "$repo" archive "$2" -- 'DARCY_WARP_PACKAGE/*.py' | tar -xf - -C "$1"
    ln -s "$repo/benchmark_results" "$1/benchmark_results"
    # Populate the JIT cache in a disposable process. The measured processes
    # load model.initial and have no access to a previous solver workspace.
    PYTHONPATH="$work/$1" taskset -c "$cpu" python "$here/../../run_warp_v.py" \
        --stop 0 --inputs "$inputs" --out "$work/warm-$1" > "compile-$1.log" 2>&1
}

prepare_version before 27bc57bb2ba38c266f6507398c89b99e334f7689
prepare_version after ffe8f5a72c31dd6d25e40bfcfcd15285da482290

measure_version() {
    local name="$1" source="$1"
    shift
    if [[ "$name" == checked ]]; then source=after; fi
    python "$here/measure.py" "$name" --source "$work/$source" --inputs "$inputs" \
       --raw "$work/raw" --output "$out" --cpu "$cpu" "$@"
}

taskset -c "$cpu" python "$here/../column_sweeps/probe.py" > "$out/pre.json"
if [[ $# == 4 ]]; then
    # Reverse the order on a second server. Save hashes against the primary
    # archive rather than uploading duplicate floating-point arrays.
    bash "$here/../column_sweeps/sources.sh" "$work"
    measure_version after
    measure_version before
    python "$here/control.py" --work "$work" --wheel "$wheel" --inputs "$inputs"
    taskset -c "$cpu" python "$here/../column_sweeps/probe.py" > "$out/post.json"
    exit 0
fi
measure_version before
measure_version after
measure_version checked
taskset -c "$cpu" python "$here/../column_sweeps/probe.py" > "$out/post.json"
measure_version after --library "$work/sample.so"
measure_version before --library "$work/sample.so"
for version in before after checked; do
    python "$here/trajectory.py" "$version" --raw "$work/raw/$version" --results "$out"
done
python "$here/check.py" --results "$out" --save
