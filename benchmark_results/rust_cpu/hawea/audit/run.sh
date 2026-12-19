#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Linux. Pass an isolated experiment directory, the input directory and job names.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$(realpath "$1")"
inputs=$(realpath "$2")
shift 2
mkdir -p runs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
for label in "$@"; do
    (
    unset DARCY_FLOAT DARCYWARP_CPU_BACKEND DARCYWARP_CPU_THREADS WARP_DEVICE
    unset DARCYWARP_TEST_CPU_ONLY
    key="$PWD/runs/$label"
    case "$label" in
    mf6)
        python -m zipfile -e "$inputs/hawea-mf6.zip" .
        cd model
        python "$here/measure.py" "$key" mf6
        grep -q "Normal termination" "$key.log"
        ;;
    packed)
        export PYTHONPATH="$PWD/dev" DARCYWARP_CPU_BACKEND=warp DARCY_FLOAT=float64
        export WARP_DEVICE=cpu DARCYWARP_CPU_THREADS=1
        python "$here/measure.py" "$key" python -u dev/benchmark_results/hawea_cpu/run_warp_v.py \
            --inputs "$inputs" --out "$key"
        ;;
    direct)
        export PYTHONPATH="$PWD/upstream" DARCYWARP_CPU_BACKEND=warp DARCY_FLOAT=float64
        export WARP_DEVICE=cpu DARCYWARP_CPU_THREADS=1 WARP_CACHE_PATH="$PWD/direct-cache"
        mkdir "$key"
        cd "$key"
        ln -s "$inputs/model.dw" "$inputs/steady_seed.npz" .
        python "$here/measure.py" "$key" python -u "$PYTHONPATH/benchmark_results/hawea/run_dw.py"
        ;;
    import-*)
        export WARP_DEVICE=cpu DARCYWARP_CPU_BACKEND=warp DARCY_FLOAT=float64
        export DARCYWARP_CPU_THREADS=1 PYTHONPATH="$PWD/dev:$PWD/dev/benchmark_results/hawea_cpu"
        source_model="$inputs/model.dw"
        if [[ "$label" == import-raw ]]; then source_model="$PWD/model"; fi
        python -u "$here/import_limit.py" "$source_model" "$key" > "$key.log" 2>&1
        ;;
    api-*)
        export DARCY_FLOAT=float64 WARP_DEVICE=cpu PYTHONPATH="$PWD/dev-whl:$PWD/dev:$PWD/dev/tests"
        if [[ "$label" == api-env ]]; then export DARCYWARP_CPU_BACKEND=rust; fi
        if [[ "$label" == api-default ]]; then unset DARCY_FLOAT WARP_DEVICE; fi
        python -u "$here/entry_points.py" "$key.json" > "$key.log" 2>&1
        ;;
    *)
        IFS=_ read -r branch profile start width extra <<< "$label"
        export PYTHONPATH="$PWD/$branch-whl:$PWD/$branch"
        if [[ "$profile" != defaults ]]; then
            export DARCY_FLOAT=float64 DARCYWARP_CPU_BACKEND=rust WARP_DEVICE=cpu
            export DARCYWARP_CPU_THREADS="$width"
        fi
        flags=()
        if [[ "$extra" == checked ]]; then flags+=(--independent); fi
        if [[ "$extra" == probe ]]; then flags+=(--steady-only); fi
        if ! python "$here/measure.py" "$key" python -u "$here/native.py" \
            --tree "$branch" --wheel "$branch-whl" --out "$key" \
            --inputs "$inputs" --workers "$width" --profile "$profile" \
            --start "$start" "${flags[@]}"; then
            tail -12 "$key.log"
            # Keep evidence of a numerical rejection. Infrastructure errors stop the queue.
            grep -Eq 'outer iteration limit|Newton line search stalled|failed true scaled residual|singular Arnoldi system|ungrounded or dry singular component' "$key/run.json" || exit 1
        fi
        ;;
    esac
    )
done
