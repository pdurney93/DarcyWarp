# Canterbury 100 m conditional MAP

Run from the personal DarcyWarp dev checkout with Model Optimizers dev
b57548a, the release GPU Execution hydrology worker 341606d and the Rust
CPU extension available. Use FP64 and one process per device. The run
used the four original Model Optimizers modules adjoint, bayes, dsi and
worth in a temporary Python import directory.

```python
from working_tests.canterbury_map import fit_region

result = fit_region("vulkan:0")  # Also "cuda:0" or "cpu" with four workers
print(result)
```

The native one-layer confined model has 280,836 active cells. It starts
from the DEM and uses the packaged stage-two transmissivity divided by
300 m. Recharge and the original general-head conductances stay fixed.
Split rows and columns at the observation medians to define four K
multipliers. Use independent Gaussian priors with mean zero and standard
deviation 0.15 in log10 space and physical bounds 0.25 to 4. Fit 1,460
observations with their supplied standard deviations. Reserve every
fifth distinct cell in row-major order, keeping colocated measurements
together. The base transmissivity already incorporates these data.
The 366 reserved sites only test the incremental adjustment.

The optimizer used nine iterations and ten forward/reverse pairs.
Weighted squared residuals fell from 75,458.99 to 68,734.64 with a final
prior penalty of 48.37. Reserved head RMSE decreased from 4.0353 to
3.8418 m. The four multipliers in increasing row then column order were
4, 4, 4 and 1.071602 on all devices. Three are bound-limited. This
demonstrates calibration execution and leaves substantial model error.

| Seconds on the same host | GTX 1050 direct Vulkan | GTX 1050 packed Warp CUDA | Rust CPU |
|---|---:|---:|---:|
| Input and construction | 0.294 | 0.424 | 0.259 |
| Fit including first evaluation | 7.114 | 8.957 | 9.232 |
| Warm median forward, bind and gradient | 0.685 | 0.858 | 0.929 |
| Four tangent projections, derivative check and close | 1.047 | 1.242 | 1.063 |
| Local uncertainty and data worth | 0.005 | 0.004 | 0.009 |
| Total excluding imports and report output | 8.459 | 10.628 | 10.564 |

Each JSON records per-evaluation timings within the fit. Warm medians
exclude the first call. Geometry stays fixed, each K update refreshes
the derivative operator. Production physical checks were active, with
no independent residual audit or sparse recoveries. Forward Krylov totals
were 781, 781 and 816, reverse totals 434, 434 and 397.

After fitting, project four tangent fields to the 1,826 sites. Check the
weighted transpose against the final objective gradient, accounting for
the log transform and prior. Model Optimizers uses those site responses
to compare direct data-space prediction variance with the local
parameter covariance. Both give a conditional standard deviation of
0.00431 m for the **mean** reserved head, down from 0.04572 m. Adding a
measurement at zero-based cell (145, 767) has the largest estimated
variance reduction among the reserved sites, 6.31e-7 m². These local
Gaussian estimates omit bound truncation, structural discrepancy and
uncertainty outside the four multipliers. They cannot establish nonlinear
predictive coverage or individual head accuracy.

## Conductivity update comparison

On this i7-8750H laptop, the Rust run used four workers on a six-core
processor. The CPU receipt is reused from 1a3aeca because that backend
has its own conductivity preparation. Before fixed-grid reuse, the same
ten-evaluation fit took 7.841 s on Vulkan and 9.904 s on CUDA. The updated
GPU runs preserved every outer evaluation's Krylov and reverse counts,
parameter estimates and predictions. Both used the same device and ran
sequentially with a populated shader cache. A profiled packed CUDA
conductivity update took 37 ms compared with 101 ms previously.

Compare complete fit times and warm evaluation medians. Rust solve_s
spans the native call, including its internal setup. Warp solve_s
excludes operator setup and retrieval. The component timers have
different boundaries. Each receipt represents one fit, and small
differences between CUDA and CPU can be sensitive to host load.
