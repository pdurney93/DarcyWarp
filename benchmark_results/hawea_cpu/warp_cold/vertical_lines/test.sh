#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Run separately from the timed trials. Requires the matching Rust wheel and MF6 on PATH.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: bash test.sh NEW_LOG_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath "$1")
mkdir "$out"
cd "$(git -C "$here" rev-parse --show-toplevel)"
export PYTHONPATH="$PWD:$PWD/working_tests:$PWD/tests:$PWD/benchmark_results:${PYTHONPATH:-}"
export WARP_DEVICE=cpu DARCYWARP_TEST_CPU_ONLY=1 DARCY_FLOAT=float64
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset DARCYWARP_CPU_BACKEND DARCYWARP_CPU_THREADS DARCYWARP_PREP
python -m pytest -q -rs --tb=short tests/test_npf_packed_cpu.py tests/test_npf_packed.py \
    tests/test_npf662_adjoint.py tests/test_sfr_history.py tests/test_npf_audit_reuse.py \
    rust/tests/test_cpu_defaults.py > "$out/packed.txt" 2>&1
python -m pytest -q -rs --tb=short tests/test_3d_groundwater.py tests/test_mf6_import.py \
    tests/test_storage_replay.py tests/test_npf_transport.py tests/test_adjoint_guards.py \
    > "$out/integration.txt" 2>&1
DARCYWARP_CPU_BACKEND=rust DARCYWARP_CPU_THREADS=4 python -m pytest -q -rs --tb=short \
    tests/test_npf_packed.py -k 'three_layer or cached_jacobian or vertical_blocks or restart_optimism or mixed_boundaries or short_columns or current_connectivity or reorthogonalization' \
    > "$out/rust-dev.txt" 2>&1
for dtype in float32 float64; do
    DARCY_FLOAT="$dtype" python rust/check_kernels.py > "$out/kernels-$dtype.txt" 2>&1
done
python "$here/../compile_cuda.py" --out "$out/ptx" > "$out/cuda.txt" 2>&1
# To inspect register use without a GPU, set PTXAS to the CUDA 12.9 assembler.
if [[ -n "${PTXAS:-}" ]]; then
    {
        "$PTXAS" --version
        for arch in sm_80 sm_90 sm_100; do
            for module in columns packed; do
                for file in "$out"/ptx/*"npf662_$module"_*.sm80.ptx; do
                    "$PTXAS" --gpu-name "$arch" --verbose --warn-on-spills "$file" \
                        -o "$out/ptx/$module.$arch.cubin" 2>&1 | \
                        grep -A3 -E 'Compiling entry function .*(solve_planes|_solve_lines)_'
                done
            done
        done
    } > "$out/ptxas.txt" 2>&1
fi
python "$here/../arnoldi/trajectory.py" after > "$out/trajectory.txt" 2>&1
python "$here/../arnoldi/extra_heads.py" > "$out/mf6.txt" 2>&1
