#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# -eq 0 ]]; then
    python "$here/pinned.py"
    exec python "$here/pinned.py" --pair --results "$here/runner" \
        --build-log "$here/runner/environment.txt"
fi
if [[ $# -ne 5 || ( $1 != --measure && $1 != --measure-pair && $1 != --measure-reverse ) ]]; then
    echo 'Usage: bash pinned.sh [--measure|--measure-pair|--measure-reverse INPUTS EXTRACTED_WHEEL NEW_DIRECTORY VCPU]' >&2
    exit 2
fi
extra=()
if [[ $1 != --measure ]]; then extra+=(--pair); fi
if [[ $1 == --measure-reverse ]]; then extra+=(--reverse); fi
repo=$(git -C "$here" rev-parse --show-toplevel)
inputs=$(realpath "$2")
wheel=$(realpath "$3")
mkdir "$4"
out=$(realpath "$4")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WARP_DEVICE=cpu DARCY_FLOAT=float64 PYTHONDONTWRITEBYTECODE=1
unset DARCYWARP_CPU_BACKEND DARCYWARP_CPU_THREADS DARCYWARP_PREP PYTHONOPTIMIZE
mkdir "$out/sources"
checkout_solver() {
    local root="$out/sources/$1"
    git -C "$repo" worktree add --detach --no-checkout "$root" "$2"
    git -C "$root" sparse-checkout set --no-cone '/DARCY_WARP_PACKAGE/**/*.py'
    git -C "$root" checkout --detach "$2"
}
checkout_solver rust-before 54d38662f780a3d79e7cda6f218faba837f28e83
checkout_solver warp-before 0d361d03c482d3404c6bd0b87b60be45e07c95f1
checkout_solver current e0e1bd104983b64e9ba52a61ecca1e5c3b9a67c1
cd "$out"
python "$here/pinned.py" --measure "${extra[@]}" --inputs "$inputs" --wheel "$wheel" \
    --sources "$out/sources" --cpu "$5" --results "$out/pinned"
