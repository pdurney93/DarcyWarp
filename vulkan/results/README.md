# Direct Vulkan on GTX 1050

Revisions and executable fingerprints are embedded in each JSON file.
The measured checkout was [879092b](https://github.com/pdurney93/DarcyWarp/commit/879092b1e8e2392be447d392671858330741722e)
for both the Warp CUDA driver and the independent Rust executable.
The CUDA solver is unchanged from dev 0d0dec2. The numerical timer
includes device assembly, FGMRES and nonlinear acceptance. Run zero,
construction, initial head restoration, output and independent audits
are separate. Compare process times only with care. The native driver
receives precomputed static face conductances, the Python driver builds
the Warp model and checks heads on every run. The Vulkan driver checks
the final heads independently after each process.

| Case | Warm trials per backend | CUDA median s | Vulkan median s | Vulkan linear s | Newton / Krylov | CUDA pool peak MB | Vulkan buffers MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [592,515 cells](primary.json) | 6 | 0.677 | 0.492 | 0.465 | 7 / 71 | 473.88 | 348.22 |
| [124,131 high contrast](restart.json) | 6 | 0.329 | 0.273 | 0.265 | 8 / 145 | 83.30 | 63.60 |
| [2,955,075 thermal run](large-thermal.json) | 2 | 3.820 | 2.689 | 2.559 | 7 / 79 | 2366.12 | 1706.06 |

The 592,515-cell solve used 35 submissions, 5,440 bytes of scalar
readback, 3.08 ms of host submission time and 483 ms of timestamped
device work at the median. Wait time overlaps device work. These
figures support prioritising the actual memory passes over eliminating
the last few host decisions for this workload. The high-contrast solve
included six restarts. Counts matched CUDA. Each independently checked
endpoint passed local balance with a maximum head difference of
1.78e-15 m. All three met absolute physical RMS closure. Relative
imbalance alone exceeded 1e-11, as permitted by the existing combined
criterion. Each linear solve also passed its fresh true residual check.

The first two comparisons used CUDA, native, native, CUDA order with
three warm solves each. The large run used one CUDA then one native
process with two warm solves. The latter two processes both flagged
software thermal slowdown, reaching 93 and 94 °C respectively. CPU
regional tests ran during the restart and large measurements. Treat
those times as observations under laptop load. The memory columns use
different allocator scopes and exclude driver internals. The Vulkan
large-grid allocation was 577 bytes per total cell, 578 per free row.
Each extra FGMRES column adds two FP64 vectors, 16 bytes per free row.

Reproduce using the commands in [the solver guide](../README.md) with
`--repeat 3` for primary and restart, and
`--case large --order cuda auto --repeat 2` for the large run.
The older [ordered comparison](ordered.json) predates the split gather,
shared coarse solve and new buffer reuse.

## Where the time went

[Direct column timestamps](profile.json) at 6fe7f39 with DW_VK_PROFILE=1
and DW_VK_BATCH=1 reproduced the primary heads byte for byte. Of 489 ms
warm numerical time, 838 projections took 195 ms and all 916 final dot
reductions took another 12 ms. The colour sweeps took 98 ms, 71 Jacobians
57 ms, restriction and its residual passes 42 ms, initialisation 27 ms
and physical evaluations 22 ms. Per-dispatch instrumentation adds
overhead. The projection streams about 15.5 GB of logical vector payload.
Processing two or four values per thread left the same FP64 results
but overlapped the one-item timing range (roughly 456–489 ms per solve).
That additional specialization was discarded.

[The four-step schedule](schedule.json) passed each independent check
with a maximum MF6 discrepancy of 3.58e-12 m. Run the scheduled example
with three warm repeats to reproduce its scope. At 24 unknowns this
is a correctness test for history, switching stresses and replay.
