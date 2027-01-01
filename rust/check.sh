#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run inside a virtual environment with the repository's test dependencies.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/tests:$PWD/working_tests:$PWD/benchmark_results"
export DARCY_FLOAT=float64 DARCYWARP_TEST_CPU_ONLY=1 OPENBLAS_NUM_THREADS=1
(
    cd rust
    cargo fmt --all --check
    cargo clippy --workspace --locked --all-targets -- -D warnings
    cargo test --workspace --locked
    cargo run --locked --release -p dw-core --example five_cells
    cargo test --locked --release -p dw-core --example package_scaling
)
python -m pip install --no-deps --force-reinstall .
python -c 'from darcywarp_rust import PACKED_VERTICAL_LINES; assert PACKED_VERTICAL_LINES'
python -m pytest -q -ra rust/tests tests/integrated tests/test_npf_packed.py \
    tests/test_npf662_adjoint.py tests/test_sfr_history.py tests/test_uzf_lak_rust.py
