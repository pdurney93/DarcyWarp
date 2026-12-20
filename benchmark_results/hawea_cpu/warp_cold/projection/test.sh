#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Keep verification, compilation and timed runs separate.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: bash test.sh NEW_LOG_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath "$1")
cd "$(git -C "$here" rev-parse --show-toplevel)"
export PYTHONPATH="$PWD:$PWD/working_tests:$PWD/tests:$PWD/benchmark_results:${PYTHONPATH:-}"
export WARP_DEVICE=cpu DARCYWARP_TEST_CPU_ONLY=1 DARCY_FLOAT=float64
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset DARCYWARP_CPU_BACKEND DARCYWARP_CPU_THREADS DARCYWARP_PREP

# Use the same packed, Rust, integration, PTX and archived MF6 checks.
env -u PTXAS bash "$here/../vertical_lines/test.sh" "$out"
python -m pytest -q -rs --tb=short tests/test_npf_arnoldi_projection.py > "$out/projection.txt" 2>&1
if [[ -n "${PTXAS:-}" ]]; then
    {
        "$PTXAS" --version
        for arch in sm_80 sm_90 sm_100; do
            for module in fgmres packed; do
                for file in "$out"/ptx/*"npf662_$module"_*.sm80.ptx; do
                    "$PTXAS" --gpu-name "$arch" --verbose --warn-on-spills "$file" \
                        -o "$out/ptx/$module.$arch.cubin" 2>&1 | \
                        grep -A3 -E 'Compiling entry function .*(project_and_dot|_project_tiles|_packed_product|_packed_action)_'
                done
            done
        done
    } > "$out/ptxas.txt" 2>&1
fi
