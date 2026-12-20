# Rejected additional Newton correction

The production graph optimization kept the original acceptance rules. In the [primary comparison](../../README.md), the main local difference occurred at zero-based period 240, step 4. The earlier solver used three Newton iterations and the optimized solver used two. Both passed physical and true linear residual checks. Thirty heads moved by more than 1 mm, including twenty wet cells. The difference declined at the next two steps.

## Trial and decision

The [experimental patch](experiment.patch.gz) tried one extra Newton correction in a layered packed transient stream solve when the normalized head and balance residuals had a combined Euclidean norm greater than one. The existing line search could keep only a physically accepted improvement. No change was made to how wet or dry cells are classified.

The complete [1,807-step cold trial](after/steps.csv.gz) used 5,067 Newton iterations and 77,730 Krylov iterations. That adds 32 corrections and 478 columns to the optimized solver. The experiment improved two local peaks at the original observation times.

| Zero-based period and step | Previous peak (mm) | Optimized peak (mm) | Experimental peak (mm) |
| --- | ---: | ---: | ---: |
| 3, 4 | 5.660 | 5.660 | 5.660 |
| 171, 4 | 5.373 | 5.373 | 1.284 |
| 240, 4 | 0.932 | 5.070 | 0.931 |

The trial lowered the 259-vector RMS to 0.376314 mm and introduced **one wet/dry disagreement**. At period 98, step 4, cell (0, 68, 105), the bottom is 322.763100 m. MF6 was 0.003820 mm above it. Optimized Warp was 0.000266 mm above it. The trial landed 0.000158 mm below it. The extra correction was rejected. There is no production switch for it.

The [contention trace](after/vcpu.csv) recorded 9.12% steal during this later process. Its 336.41 s elapsed time is a single observation at a different load. The decision uses the measured extra work and classification change. The reverse-order server comparison only covers the two production revisions.

## Verify without another solve

From the repository root run

```bash
suite=benchmark_results/hawea_cpu/warp_cold/arnoldi
python "$suite/validation/refinement/verify_trial.py"
```

This reads the compressed trajectories, checks the trial hashes and physical and linear residual limits, and recomputes the [local differences](comparison.json). The optional reproduction below applies the rejected change only to a disposable source tree. It requires the same dependencies as the [main experiment](../../README.md#reproduce-the-experiment), a fresh directory outside the repository and the original prepared input directory.

```bash
here="$PWD/benchmark_results/hawea_cpu/warp_cold/arnoldi"
mkdir -p "$WORK/source" "$WORK/raw"
git archive ffe8f5a -- 'DARCY_WARP_PACKAGE/*.py' tests/test_npf_packed.py | tar -xf - -C "$WORK/source"
gzip -dc "$here/validation/refinement/experiment.patch.gz" | git -C "$WORK/source" apply
python "$here/measure.py" after --inputs "$INPUTS" --output "$WORK/results" \
    --source "$WORK/source" --raw "$WORK/raw" --cpu 3
python "$here/trajectory.py" after --raw "$WORK/raw/after" --results "$WORK/results"
```
