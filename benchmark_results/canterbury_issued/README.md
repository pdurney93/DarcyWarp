# Canterbury 250 m conditional calibration check

Use the issued `07_audit_and_reproducibility/final_forward_model/forward_final.npz`
in Canterbury_transmissivty_and_stream_depletion. The loader checks its
SHA-256. The 100 m example bundled in DarcyWarp is a different model.

For the project calibration see the Canterbury repository's
`dev/adjoint-calibration` at 445b5b9, in particular
`adjoint_calibration/experiment.py` and `recovery.py`. Its distributed
case varies T in each non-basement cell, basement T, recharge, the GHB
blend and pumping use. It also scores physical boundary and flux terms.
The separate `dev/rust-adjoint-stream-depletion` study at 22acbfd uses
all active cells for its confined and convertible inverse-weighted fits.

This DarcyWarp integration check isolates K and source derivatives.
It keeps the issued GHB conductances and pumping fixed. The objective
uses head residuals divided by their supplied errors plus a prior on the
log10 factors. Do not compare its scores with those project fits.
The issued field already uses the measurements. Every fifth distinct
observation cell in row-major order is reserved for measuring only the
incremental adjustment. Duplicate measurements stay together.

Use Model Optimizers dev b57548a, FP64 and the release direct worker.
Run each device separately. Report the iteration cap if the optimizer
has not converged. Do not count external cooling pauses as solver time.

```python
from working_tests.canterbury_issued_map import fit_issued, write_raster

report = fit_issued("forward_final.npz", "vulkan:0", output="fit.npz")
print(report["converged"], report["message"], report["fitted"])
write_raster("forward_final.npz", "fit.npz", "forward_final_ghb_mask.tif", "fit.tif")
```

Use `cuda:0` for packed Warp CUDA or `cpu` for four-worker Rust.
The optional raster export needs rasterio and the issued GHB mask.
Its bands are T in m²/day, T multiplier and K in m/day. The export
requires an exact match of the GHB footprint to the archive.

The one-layer confined solve starts at the DEM. It varies T by changing
isotropic K at fixed thickness. The issued fixed basement T identifies
412,751 active cells including Banks Peninsula volcanics. These share
one multiplier. Each other active cell has its own multiplier. A single
recharge multiplier applies to gross recharge before pumping subtraction.
The archive supplies unscaled net U and scaled net R at scale s.
Recover gross as (U − R)/(1 − s) only where the cap is inactive. Keep
already capped cells at their issued rate. Reapply the basement cap on
each trial. These masks and gross rates were cross-checked against the
project's recovery module. The cap transition is nondifferentiable.

The check uses the same 0.25 to 4 factor limits and independent log10
prior standard deviation 0.15 as the 100 m timing study. Coordinates
for the shared controls are scaled to improve conditioning, with the
same scaling applied to the prior and bounds. These are benchmark
settings. In particular, they permit basement T below the project
calibration's lower bound of 70 m²/day. No depletion map or water
allocation decision should be based on these diagnostic outputs.

## GTX 1050 integration check

On the 1,424 × 1,458 grid I reproduced the issued 3.35154 m head RMSE.
Active-head RMS difference from the archived simulation was 0.000158 m.
The 310,568-control Vulkan fit stopped at 50 updates and 53 evaluations
before optimizer convergence. It used 13,316 forward and 2,052 reverse
Krylov iterations with no reported recovery. The final objective
directional derivative agreed with the transpose to 5.50e-12 relative.

| Head error in m | Records | Start | After 50 updates |
|---|---:|---:|---:|
| Training RMSE | 30,366 | 3.407 | 2.889 |
| Reserved RMSE | 7,300 | 3.111 | 2.873 |
| Overall RMSE | 37,666 | 3.352 | 2.886 |

The training weighted sum of squares decreased from 688,310 to 162,016,
with a final prior cost of 75,440 in the same sum-of-squares convention.
Recharge factor was 0.94853 relative to the issued scale, giving an
absolute scale of 0.74457. Basement T hit the diagnostic lower bound,
22.27 m²/day. The 5th, 50th and 95th percentiles of the non-basement
multipliers were 0.868, 1.000 and 1.175.

The Vulkan fit took 533.23 s elapsed including 350.72 s of deliberate
host pauses at the thermal limit. Input and build took 1.08 s. Tangent
verification, array output and close took 0.98 s. Reported forward
numerical time summed to 97.20 s and reverse calls to 29.72 s. Pauses
can overlap device work. Subtracting them would give an unreliable
performance estimate. Before the first pause, the first five complete
forward, bind and reverse calls took 17.64 s versus 16.95 s for the
same five calls on four Rust workers. The short CUDA comparison also
reached 90 °C and was stopped without a qualifying time.

The issued calibration includes head observations, a GHB flux constraint
and flux targets. Its GHB test flags cells where absolute exchange
exceeds the wetted plan area times 1 m/day. The stored fields reproduce
82,980 violations among 268,614 GHB cells. This check does not score
head above the cell minimum DEM. The conditional head fit omits the GHB
and flux objectives. Keep the project's existing calibration controls
and evaluation split when comparing with project results.

## Terrain and exchange diagnostics

The issued Technical Methods Report, Rev 4, pp. 35 and 55, and QUICK_FLOW
at 84175d5 describe a penalty on the fraction of valid GHB cells with
excessive exchange. Its target is 0.01 and sigma is 0.00005. The archived
fraction of 0.308919 reproduces the weighted score of 35,741,056.
Of the flagged cells, 74,464 have heads at or below the DEM minimum.
I found no separate head-above-ground penalty in this issued objective.

The diagnostic uses the original minimum DEM in each 250 m cell. It
excludes seven missing elevations. The CPU replay of the fitted fields
matched the Vulkan predictions at the wells within 1e-6 m.

| Cell count | Issued | Conditional fit |
|---|---:|---:|
| Head above cell minimum, 723,310 valid cells | 118,943 | 126,381 |
| Basement subset | 17,206 | 26,225 |
| Non-basement subset | 101,737 | 100,156 |
| Excessive absolute GHB flux | 82,980 | 75,827 |

The head-only fit increased the terrain exceedance count even as
observation RMSE and the number of exchange violations fell. A cell
minimum can be well below local ground at a well, and the confined
model predicts hydraulic head. These counts do not measure surface
inundation. The diagnostic leaves the optimization objective unchanged.
