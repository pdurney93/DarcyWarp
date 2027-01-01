#!/usr/bin/env bash
# Run from the DarcyWarp checkout. Keep reference and application workloads serial.
set -eu
: "${BASE:?Set BASE to the GroundwaterBenchmarks checkout with .local/mf6 and .local/libmf6.so}"
: "${FINITE_VOLUME_BIN:?Set FINITE_VOLUME_BIN to the locked release hydrology worker}"
export DARCY_FLOAT=float64
mkdir -p "$1"
root=$(realpath "$1")
n=$2
shift 2
dir="$root/$n"
if [ ! -e "$dir" ]; then
    python working_tests/mf6_surface_scale.py "$dir" "$n"
fi
if [ ! -s "$dir/timers.json" ]; then
    (
        cd "$dir"
        /usr/bin/time -v -o "$root/$n-stock-time" taskset -c 0-3 "$BASE/.local/mf6" > "$root/$n-stock.log"
        sha256sum stock.hds regional.{lak.bud,lak.stage,uzf.bud,uzf.wc} > "$root/$n-sums"
        taskset -c 0-3 python "$BASE/gwbench/stock_xmi.py" "$BASE/.local/libmf6.so" > "$root/$n-xmi.log"
    )
fi
(cd "$dir" && sha256sum --check "$root/$n-sums")
if [ ! -s "$dir.dw" ]; then
    taskset -c 0-3 python working_tests/mf6_surface_prepared.py "$dir.dw" --compile "$dir" > "$root/$n-compile.json"
fi
relative=()
if [ -n "${DW_SURFACE_RELATIVE:-}" ]; then
    relative=(--relative "$DW_SURFACE_RELATIVE")
fi
for backend; do
    id="$root/$n-$backend"
    device=cpu
    name=warp
    case "$backend" in
        rust) name=rust ;;
        vulkan) device=vulkan:0 ;;
        cuda) device=cuda:0 ;;
        cpu) ;;
        *) echo "Expected rust, vulkan, cuda or cpu" >&2; exit 1 ;;
    esac
    if [ ! -s "$id.json" ]; then
        python working_tests/mf6_surface_monitor.py "$id-mem.json" taskset -c 0-3 \
            python working_tests/mf6_surface_prepared.py "$dir.dw" --execute "$id" \
            --backend "$name" --device "$device" "${relative[@]}" > "$id.log" 2>&1
        python working_tests/mf6_surface_compare.py "$dir" "$id" > "$id.json"
    fi
done
