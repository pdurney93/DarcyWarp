#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Run from a DarcyWarp test environment with rustc and MF6 6.6.2 on PATH.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/tests:$PWD/working_tests:$PWD/benchmark_results"
export WARP_DEVICE=cpu DARCYWARP_TEST_CPU_ONLY=1 OPENBLAS_NUM_THREADS=1
export DARCY_FLOAT=float64 DARCYWARP_CPU_BACKEND=rust
DARCY_FLOAT=float32 python rust/check_kernels.py
python rust/check_kernels.py
if [[ "${DARCYWARP_CPU_THREADS:-1}" != 1 ]]; then
    python -c 'from darcywarp_rust import KernelPool, KCycle2D'
fi
python -m pytest -q -ra rust/tests/test_dev.py rust/tests/test_threaded_dev.py rust/tests/test_kcycle.py tests "$@"
