# Repeated thermal evaluations on GTX 1050

Use `solver.reset(initial_temperature, start_time_s=0.)` on a HeatSolver
or DarcyHeat to begin a new history with unchanged geometry and material
properties. This clears the prior budget and water history. The first
HeatSolver step defaults to saturated storage unless given water_start.
DarcyHeat takes its first inventory from the new receipt. Checkpoints
remain valid on the same solver. Restore a checkpoint to continue from
its accepted inventory and temperature.

Run sequentially with FP64 Warp 1.17 and the release hydrology worker
from GPU Execution 341606d, with populated compilation caches.

```sh
python -m working_tests.benchmark_resident_models heat auto cuda.npz
python -m working_tests.benchmark_resident_models heat vulkan vulkan.npz
```

The four upwind steps reverse flow and change storage on a 64 × 64 × 8
grid with seed 825. Each returns a budget and a full temperature field.
The warm path resets the same solver, saves a checkpoint and advances.
The third path restores that checkpoint and advances again. Both compare
all four fields with the initial run. CUDA graphs were captured.

| Elapsed ms | Warp CUDA | Direct Vulkan |
|---|---:|---:|
| First construction | 210.28 | 101.13 |
| Prior warm reconstruction at 42fdcb2 | 15.22 | 93.23 |
| Warm reset including initial upload | 0.21 | 1.85 |
| Checkpoint | 0.04 | 0.54 |
| Four advances including binding and physical checks | 45.57 | 62.37 |
| Temperature retrieval | 0.84 | 2.68 |
| Reset through final retrieval | 46.71 | 67.57 |
| Separate replay verification | 4.18 | 14.31 |

Single runs. The earlier harness timed construction without an explicit
CUDA synchronization. The new measurements synchronize after setup and
checkpoint operations. Wall time excludes imports, input creation, file
output and separate verification. Vulkan spent 58.63 ms inside the
worker during warm advances and sent 1,024 forcing bytes. Process peak
RSS is in KiB in the receipts. Vulkan allocated 39,765,280 bytes.
Neither measurement establishes peak device usage. All passes took
67 iterations with maximum absolute budget error 1.36e-5 W. Across
devices maximum absolute temperature difference was below 1e-12 °C.
