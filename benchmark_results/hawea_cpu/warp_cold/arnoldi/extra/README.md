# Additional MODFLOW 6.6.2 observations

The original Hāwea schedule saved one head vector per period. Warp archived two vectors per period, at the observation time and the end. A new complete MF6 simulation used the same inputs and solver settings with only the [SAVE HEAD STEPS records](hawea.oc) extended. It covered all 1,807 steps. The [run log](output.log.gz) records normal termination and the existing SFR UNIT_CONVERSION deprecation warning.

All original 259 MF6 head vectors matched the saved reference bytes. The complete groundwater budget CSV and stream budget SHA-256 digests matched the [earlier run](../../results/result.json). See the [input and output digests](process.json) and [vCPU trace](vcpu.csv). The extra disk output makes this a numerical check only.

## Results

The first period has a single steady step. Its observation and period end are the same state. The 518-vector comparison includes that state twice to match the archived files. It has 517 distinct times. The additional test included every step where Newton counts differed between any two versions. Of those 35 steps, 26 were outside the two archived selections. The reference thus contains 543 distinct times, including 284 newly saved vectors.

| Warp version | Head RMS, 518 vectors (mm) | Peak, 518 vectors (mm) | RMS, 543 distinct times (mm) | Peak, 543 distinct times (mm) | Wet/dry differences, 543 times |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous dev | 0.375918 | 8.078634 | 0.374319 | 8.078634 | 0 |
| Optimized dev | 0.375901 | 8.078636 | 0.374301 | 8.078636 | 0 |
| Rejected refinement | 0.375842 | 5.660318 | 0.374192 | 5.660318 | 1 |

The largest difference in both production versions is at zero-based period 157, step 6. That period end was absent from the original 259-time MF6 output, which explains the larger maximum here. The original set still has a 5.660318 mm peak. The two production versions agree on wet/dry state across all 17,612,748 heads checked at the distinct times. The rejected trial reduced two peaks but moved one cell across its bottom at period 98, step 4.

The [summary](summary.json) and [per-step comparison](comparisons.csv.gz) use `before` for prior dev, `unrefined` for the optimized production solver, and `refined` for the additional Newton trial. The last two labels indicate whether the additional trial correction was enabled. All classifications compare heads with the cell bottom in convertible cells, using the original rule and no added tolerance.

## Verify or repeat

The [reader](../extra_heads.py) checks the five [extra blocks](index.json), joins the original observation vectors and recomputes the comparisons using the three archived trajectories.

```bash
suite=benchmark_results/hawea_cpu/warp_cold/arnoldi
python "$suite/extra_heads.py"
```

For a new MF6 run, supply the unmodified `model` folder extracted from [hawea-mf6.zip](https://github.com/Lincoln-Environmental/DarcyWarp/tree/639612f36ab5563115b44ffe8dd2a4f24360a875/benchmark_results/hawea). Use MODFLOW 6.6.2 on PATH, an available CPU, a new output directory and a temporary filesystem with at least 2 GiB free. The script copies the model to scratch.

```bash
python "$suite/extra_heads.py" --model "$MODEL" --cpu 3 --scratch "$SCRATCH" --out "$NEW_DIRECTORY"
```
