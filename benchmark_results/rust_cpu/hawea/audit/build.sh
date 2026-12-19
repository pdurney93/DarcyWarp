#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Run in a fresh virtualenv with the versions in results/environment.json.
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
mkdir "$1"
cd "$1"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH CARGO_TARGET_DIR
base="$PWD"
build() {
    local name="$1" ref="$2" wheel="$base/$1-whl"
    git -C "$root" worktree add --detach "$base/$name" "$ref"
    (cd "$name/rust/dw-python" && maturin build --release --locked --out "$wheel") \
        > "build-$name.log" 2>&1
    python -m zipfile -e "$wheel"/*.whl "$wheel"
    sha256sum "$wheel"/darcywarp_rust/*.so
    ldd "$wheel"/darcywarp_rust/*.so
}
build feature 051360c01d928ab7b83f6ef497d6ca5b1305a12a
build dev e326b09b989aeb9a2e594a1d09ab283873bff9c8
git clone --filter=blob:none --no-checkout --single-branch --branch hawea-mf6-adjoint \
    https://github.com/Lincoln-Environmental/DarcyWarp.git upstream
git -C upstream sparse-checkout set --no-cone '/DARCY_WARP_PACKAGE/' \
    '/benchmark_results/hawea/direct.py' '/benchmark_results/hawea/run_dw.py' \
    '/benchmark_results/hawea/hawea-mf6.zip' '/benchmark_results/hawea/model.dw' \
    '/benchmark_results/hawea/steady_seed.npz' '/benchmark_results/hawea/results/rust_cpu/heads/' \
    '/benchmark_results/hawea/results/rust_cpu/native_4_steps.csv' \
    '/benchmark_results/hawea/results/rust_cpu/warp_steps.csv'
git -C upstream checkout --detach 639612f36ab5563115b44ffe8dd2a4f24360a875
(cd upstream/benchmark_results/hawea/results/rust_cpu/heads && sha256sum --check SHA256SUMS)
(cd dev/benchmark_results/hawea_cpu/results/heads && sha256sum --check SHA256SUMS)
echo "9acdb07cae589555355b5d25b5ec1a7af7a0127ff95339ee14971ec7df6641ab  $(command -v mf6)" | sha256sum --check
