#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Use two checkouts and isolated, locked release wheels. Linux reports RSS in KiB.
set -euo pipefail
if [[ $# -ne 4 ]]; then
    echo "Usage: bash run_pair.sh BASE_CHECKOUT HAWEA_INPUTS MF6_OUTPUT_DIR NEW_RUN_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
checkout=$(cd "$here/../../.." && pwd)
base=$(realpath "$1")
inputs=$(realpath "$2")
mf6_dir=$(realpath "$3")
mkdir "$4"
runs=$(realpath "$4")
export DARCY_FLOAT=float64 DARCYWARP_CPU_BACKEND=rust WARP_DEVICE=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

measure_run() {
    local runner=$1 name=$2 threads=$3
    shift 3
    DARCYWARP_CPU_THREADS="$threads" python -P -u - "$runner" --inputs "$inputs" \
        --out "$runs/$name" --threads "$threads" "$@" <<'PY'
import json
import resource
import runpy
import sys
from pathlib import Path

sys.argv = sys.argv[1:]
out = Path(sys.argv[sys.argv.index("--out") + 1])
runpy.run_path(sys.argv[0], run_name="__main__")
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
(out / "memory.json").write_text(json.dumps({"process_peak_rss_kib": peak}) + "\n")
PY
}

for version in before after; do
    root=$checkout
    flags=(--seeded)
    if [[ $version == before ]]; then
        root=$base
        flags=(--legacy)
    fi
    wheel="$runs/$version-wheel"
    (cd "$root/rust/dw-python" && maturin build --locked --release --out "$wheel")
    python -m zipfile -e "$wheel"/*.whl "$wheel"
    export PYTHONPATH="$wheel:$root"
    measure_run "$here/run_rust.py" "${version}_1_independent" 1 --independent --all-heads "${flags[@]}"
    flags=()
    if [[ $version == after ]]; then
        flags=(--seeded --reference "$runs/after_1_independent")
    fi
    for threads in 1 4; do
        measure_run "$root/benchmark_results/rust_cpu/hawea/run_rust.py" \
            "${version}_${threads}_native" "$threads" "${flags[@]}"
    done
done
python "$here/compare_warm_start.py" --inputs "$inputs" --runs "$runs" \
    --model-dir "$mf6_dir" --out "$runs/report"
