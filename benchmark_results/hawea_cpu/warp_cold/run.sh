#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Default reads saved trajectories. Pass --measure only for new timing work.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# -eq 0 ]]; then
    exec python "$here/archive.py"
fi
mode=$1
shift
if [[ $# -ne 3 || ( $mode != --compare && $mode != --measure ) ]]; then
    echo 'Usage: bash run.sh [--compare|--measure EMPTY_DIR INPUTS MF6_OUTPUT]' >&2
    exit 2
fi
repo=$(git -C "$here" rev-parse --show-toplevel)
driver="$here/../run_warp_v.py"
measure="$repo/benchmark_results/rust_cpu/hawea/audit/measure.py"
mkdir -p "$1"
root=$(realpath "$1")
inputs=$(realpath "$2")
mf6=$(realpath "$3")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DARCY_FLOAT=float64 WARP_DEVICE=cpu DARCYWARP_CPU_BACKEND=warp
export PYTHONDONTWRITEBYTECODE=1 WARP_CACHE_PATH="$root/warp"
unset DARCYWARP_CPU_THREADS
cd "$root"
if [[ $mode = --compare ]]; then
    python "$here/archive.py" --restore "$root"
    exec env PYTHONPATH="$repo" python "$here/compare.py" --root "$root" --inputs "$inputs" \
        --mf6 "$mf6" --out "$root/results"
fi
git -C "$repo" worktree add --detach "$root/base" cd0588fb1115bea7fb35b7b4d889ca9cb901f759
git -C "$repo" worktree add --detach "$root/graphs" 1d4c48638c5529106c8f1fb624e8350219ec8865
git -C "$repo" worktree add --detach "$root/cache" 7dca1338a76b0b3d48ec1ec3b559b3a386df3cbb
# Compile ahead of timing. No process reads any head from a previous process.
for tree in base graphs cache; do
    PYTHONPATH="$root/$tree" python "$driver" --inputs "$inputs" --stop 0 \
        --out "$root/compile-$tree" >"compile-$tree.log" 2>&1
done
for name in before replay checked after; do
    flags=()
    case "$name" in
        before) tree=base ;;
        replay) tree=graphs ;;
        checked) tree=cache; flags=(--independent) ;;
        after) tree=cache ;;
    esac
    PYTHONPATH="$root/$tree" python "$measure" "$root/$name" python -u "$driver" \
        --inputs "$inputs" --out "$root/$name" --all-steps "${flags[@]}"
done
PYTHONPATH="$repo" python "$here/compare.py" --root "$root" --inputs "$inputs" \
    --mf6 "$mf6" --out "$root/results"
python "$here/archive.py" --pack "$root" --results "$root/results"
# Keep instrumentation out of timings. Counts only cover the steady solve
# and five following periods. The warmup head is never used as input.
for tree in base cache; do
    PYTHONPATH="$root/$tree" python "$here/../profile_warp.py" --inputs "$inputs" \
        --out "profile-$tree" >"profile-$tree.log" 2>&1
    cp "profile-$tree/kernel_seconds.csv" "results/profile-$tree.csv"
done
