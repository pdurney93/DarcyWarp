#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# -eq 0 ]]; then
    python "$here/pinned.py"
    python "$here/pinned.py" --pair --results "$here/runner" \
        --build-log "$here/runner/environment.txt"
    python "$here/pinned.py" --pair --reverse --results "$here/runner-reverse" \
        --build-log "$here/runner-reverse/environment.txt"
    exec python "$here/pinned.py" --profiles-only --results "$here/profile-runner" \
        --build-log "$here/profile-runner/environment.txt"
fi
if [[ $# -ne 5 || ( $1 != --measure && $1 != --measure-pair && $1 != --measure-reverse ) ]]; then
    echo 'Usage: bash pinned.sh [--measure|--measure-pair|--measure-reverse INPUTS EXTRACTED_WHEEL NEW_DIRECTORY VCPU]' >&2
    exit 2
fi
extra=()
if [[ $1 != --measure ]]; then extra+=(--pair); fi
if [[ $1 == --measure-reverse ]]; then extra+=(--reverse); fi
inputs=$(realpath "$2")
wheel=$(realpath "$3")
mkdir "$4"
out=$(realpath "$4")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WARP_DEVICE=cpu DARCY_FLOAT=float64 PYTHONDONTWRITEBYTECODE=1
unset DARCYWARP_CPU_BACKEND DARCYWARP_CPU_THREADS DARCYWARP_PREP PYTHONOPTIMIZE
bash "$here/sources.sh" "$out"
cd "$out"
python "$here/pinned.py" --measure "${extra[@]}" --inputs "$inputs" --wheel "$wheel" \
    --sources "$out/sources" --cpu "$5" --results "$out/pinned"
