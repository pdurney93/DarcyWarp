# CUDA techniques in the Rust layered solver

The comparison uses `dw-core` at e947927 and 606553a on dev. Both use the same release benchmark driver. All 24 main and five follow-up pairs matched the reported iterations, loss, head RMS and relative imbalance, and the full-array fingerprints for head, flux, storage and log-K gradient. [Raw samples and development comparisons](paired.json) include process time, peak RSS, package temperatures and thermal throttle counters.

## Results on the i7-8750H

Linux x86-64, rustc 1.101.0, locked release build, FP64. The synthetic grid has 4 × 192 × 192 cells, 145,920 free rows, anisotropic K in alternating zones, opposing prescribed heads, a distributed source and one well. Each run increases K by 1% before the first solve and starts from a linear 7 to 5 m head profile. Steady uses one confined step. Transient cases use steps of 1, 7 and 30 days with changing sources and the prior head as the next initial condition. Confined uses PCG. Confined FGMRES forces the existing flexible solver on the same problem. Mixed uses FGMRES with a convertible top layer. All use the standard packed vertical V-cycle. The final adjoint differentiates one head observation with respect to log K.

Each entry shows baseline → candidate medians from three alternating pairs. Times are in seconds. Total is the median of each sample's setup, K replacement, forward and adjoint sum. It excludes input generation, fingerprints, process startup and compilation. Phase medians need not add up to it. The `process` field additionally includes input construction, fingerprints and launch overhead. Peak memory covers the whole process.

| Workers | Case | Outer / Krylov | Setup | Forward | Adjoint | Total | Time saved | Peak MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Steady | 2 / 55 | 0.097 → 0.046 | 0.475 → 0.461 | 0.234 → 0.225 | 0.826 → 0.750 | 9.2% | 92.2 → 91.5 |
| 1 | Confined | 6 / 151 | 0.095 → 0.044 | 1.335 → 1.198 | 0.229 → 0.212 | 1.766 → 1.477 | 16.3% | 123.3 → 112.7 |
| 1 | Confined FGMRES | 6 / 118 | 0.096 → 0.044 | 1.617 → 1.546 | 0.356 → 0.397 | 2.092 → 2.010 | 3.9% | 201.1 → 172.2 |
| 1 | Mixed | 9 / 131 | 0.110 → 0.048 | 1.872 → 1.747 | 0.280 → 0.267 | 2.288 → 2.090 | 8.7% | 206.0 → 200.9 |
| 4 | Steady | 2 / 55 | 0.081 → 0.031 | 0.449 → 0.410 | 0.222 → 0.198 | 0.757 → 0.653 | 13.7% | 92.1 → 91.9 |
| 4 | Confined | 6 / 151 | 0.095 → 0.035 | 1.301 → 1.051 | 0.215 → 0.177 | 1.615 → 1.274 | 21.1% | 124.2 → 113.3 |
| 4 | Confined FGMRES | 6 / 118 | 0.099 → 0.027 | 1.499 → 1.313 | 0.316 → 0.311 | 1.929 → 1.638 | 15.1% | 204.9 → 176.1 |
| 4 | Mixed | 9 / 131 | 0.078 → 0.037 | 1.804 → 1.519 | 0.264 → 0.216 | 2.156 → 1.775 | 17.6% | 209.1 → 206.0 |

The CPU package sampled 86–97 °C during these pairs and the Linux package throttle counter rose in every group. Small changes are inconclusive. The one-worker confined FGMRES adjoint median rose 11.5% in this batch. A separate five-pair check on the same binaries gave 0.3638 → 0.3640 s for that adjoint and 2.146 → 1.920 s total. Both batches are retained. The clearest gains are setup time, four-worker forward solves and confined transient memory. The peak RSS drop for one-worker confined FGMRES was 14.4%. The CUDA gains are separate and cannot be multiplied by these numbers.

## What transferred

* **Topology and sweeps.** The column-major occupancy table replaces sorting on grids with at least 25% free cells. Sparse grids still sort. Two 32-bit row indices leave room for the upward coupling in a 32-byte factor record. The first red sweep skips the horizontal stencil. Parent mappings use 32-bit indices under the model's existing signed 32-bit cell bound.
* **Locality and parallelism.** Serial sweeps complete back substitution in groups of about 1,024 rows. Larger teams use independent batches and publish a colour together. Both split only at zero vertical couplings. The one-worker tile experiment saved 8.3% steady and 5.9% mixed total time. In isolation, four-worker batching saved 7.6% and 4.6%. The extra scatter gave no reliable benefit with two workers. Parallel leaves retain the larger 4,096-row cutoff. Direct parent gather, duplicate horizontal coefficients and short-column unrolling did not justify their cost.
* **Operator lifetime.** Confined FGMRES and its transpose share face slopes across trials, time steps and replay workspaces at the same K. Successful K replacement creates a separate cache. A failed replacement preserves the old one. PCG and convertible actions release an unused confined cache. Head-dependent slopes and boundary terms still refresh. A separate six-neighbour action had inconsistent timings. Reusing the existing face layout saved about 18 MiB in isolation. Total times in that experiment rose 1.1% and 2.8% on one and four workers respectively. It was retained for memory savings.
* **Projection and storage.** The last projection accumulates the updated norm in the original four lanes, tail and block order. The first basis vector reads the RHS directly. Restart normalization uses the norm of the verified residual. Both modified Gram-Schmidt passes, scaled true checks and estimate backoff remain. The projection experiment saved 2–3% on the smaller grid. Transient partials now use the same storage calculation on demand, removing 24 bytes per cell per live transient state. At 102,400 cells this reduced peak RSS by 6.9 MiB confined and 3.1 MiB mixed, with little change in time.

These development pairs measure individual changes at different revisions. Their percentages cannot be added. No direct solve, tolerance change, new solver default or precision change was used.

## Acceptance

All 49 Rust workspace tests passed. The Python Rust and default-backend suites passed 166 tests and 96 subtests across runs, including 34 rerun with rustc on PATH and five rerun after building the native CLI. The tests include an interrupted-column serial versus parallel comparison, short restarts, K replacement, rollback, transpose checks and storage gradients.

Freyberg regional calibration with the prepared model and MF6 observations passed [the independent comparison](../../../working_tests/validate_rust_freyberg.py). The largest Rust versus Warp CPU head difference was 6.13e−11 m. Relative gradient difference was 6.25e−10. The worst of eight directional finite-difference checks across four parameter groups was 6.08e−9. This compares implementations of the transient inverse problem. It does not qualify Rust on the Zell–Sanford corpus. The earlier strict Rust regional failures in the [CUDA report](../../../docs/cuda_reference.md) remain unresolved.

## Reproduce

Run from the repository root with Linux, GNU time and a recent stable Rust toolchain. Use a temporary source export for the original library and copy only the identical benchmark driver into it. Adapt CPU affinity to the host.

```bash
work=$(mktemp -d)
git archive e947927 rust | tar -x -C "$work"
cp rust/dw-core/examples/bench_layered.rs "$work/rust/dw-core/examples/"
cargo build --locked --release --manifest-path "$work/rust/Cargo.toml" -p dw-core --example bench_layered --target-dir "$work/before"
cargo build --locked --release --manifest-path rust/Cargo.toml -p dw-core --example bench_layered --target-dir "$work/after"
for workers in 1 4; do
    cpus=2
    if [ "$workers" = 4 ]; then cpus=1-4; fi
    taskset -c "$cpus" python3 working_tests/benchmark_rust_layered.py \
        "$work/before/release/examples/bench_layered" "$work/after/release/examples/bench_layered" \
        "$work/paired-$workers.json" --side 192 --threads "$workers" --repeats 3 \
        --cases steady confined fgmres mixed
done
```

For the follow-up use `--threads 1 --repeats 5 --cases fgmres`. The driver stops on the first fingerprint difference. The built-in controls set restart 24, 400 linear and 80 outer iterations, linear and physical relative tolerances 1e−10, absolute 1e−12 and head tolerance 1e−8. Every process constructs fresh initial conditions. Compilation is separate.
