# Validation of the Warp column and assembly changes

These logs cover [e0e1bd1](https://github.com/pdurney93/DarcyWarp/commit/e0e1bd104983b64e9ba52a61ecca1e5c3b9a67c1).
The Linux CPU environment used Python 3.12, Warp 1.17.0 and MODFLOW 6.6.2.
Run the commands from the repository root with the pinned Rust wheel
available to Python and MODFLOW on PATH.

| Check | Result |
| --- | --- |
| [Packed solver, adjoints, stream history, acceptance and defaults](packed-tests.txt) | 62 passed, 85 subtests passed, 4 skipped |
| [Groundwater, MF6 import, storage replay, transport and adjoint guards](integration-tests.txt) | 35 passed, 137 subtests passed, 7 skipped |
| [Rust development kernel path](rust-dev-tests.txt) | 13 passed, 1 skipped |
| [FP32](rust-kernels-float32.txt) and [FP64](rust-kernels-float64.txt) Rust type checks | 493 specializations each |
| [Offline CUDA compilation](cuda-ptx.txt) | 165 SM80 PTX entries across the three solver modules |

The CUDA driver was unavailable. PTX compilation checks code generation.
There are no GPU timing or execution claims. The four-worker test covers
the optional Rust development executor. The native Rust benchmark uses
the one-worker default.

```bash
export WARP_DEVICE=cpu DARCY_FLOAT=float64 DARCYWARP_TEST_CPU_ONLY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/working_tests:$PWD/tests:$PWD/benchmark_results:${PYTHONPATH:-}"
unset DARCYWARP_CPU_BACKEND DARCYWARP_CPU_THREADS
python -m pytest -q tests/test_npf_packed_cpu.py tests/test_npf_packed.py \
  tests/test_npf662_adjoint.py tests/test_sfr_history.py tests/test_npf_audit_reuse.py \
  rust/tests/test_cpu_defaults.py
python -m pytest -q tests/test_3d_groundwater.py tests/test_mf6_import.py \
  tests/test_storage_replay.py tests/test_npf_transport.py tests/test_adjoint_guards.py
DARCYWARP_CPU_BACKEND=rust DARCYWARP_CPU_THREADS=4 python -m pytest -q --tb=short \
  tests/test_npf_packed.py -k 'cached_jacobian or vertical_blocks or restart_optimism or mixed_boundaries or short_columns or current_connectivity'
DARCY_FLOAT=float32 python rust/check_kernels.py
DARCY_FLOAT=float64 python rust/check_kernels.py
python benchmark_results/hawea_cpu/warp_cold/compile_cuda.py --out fresh-ptx
```

On the solver commit, GitHub also passed the [Rust CPU regression suite](https://github.com/pdurney93/DarcyWarp/actions/runs/50544215358), [numerical regression suite](https://github.com/pdurney93/DarcyWarp/actions/runs/50544215345) and [native transport wheel](https://github.com/pdurney93/DarcyWarp/actions/runs/50544215328) checks. The CPU comparison harness subsequently passed the [numerical](https://github.com/pdurney93/DarcyWarp/actions/runs/50548793062) and [transport](https://github.com/pdurney93/DarcyWarp/actions/runs/50548793064) checks.

## Input preparation

The [second hosted comparison](https://github.com/pdurney93/DarcyWarp/actions/runs/50548793072) ran all four full simulations and passed the numerical and trajectory checks. Its later profiling step failed at the first steady-state imbalance assertion. The Warp profiles were able to import the Rust wheel. By default, `DARCYWARP_PREP=auto` can then select Rust construction of host arrays. The full Warp runs explicitly use `DARCYWARP_PREP=numpy` and omit the native wheel from their Python path. Both settings use Warp for the flow solve.

In a local reproduction with the wheel visible, [automatic preparation](profile-auto.txt) returned a relative imbalance of `1.4346078103930309e-7` where [NumPy preparation](profile-numpy.txt) returned the archived `1.4346453778483173e-7`. Both are below `2e-6`. The difference of about `3.76e-12` violates the stricter requirement that the profiling workload match the archived run exactly. The automatic path was excluded from the timing comparison.

The [benchmark fix](https://github.com/pdurney93/DarcyWarp/commit/cf49985170a29e3a2895d2c47c8a042dae972ae0) selects NumPy explicitly for Warp profiling. The [local retest](profile-fixed.txt) passed with the wheel visible and the exact same assertion. The model, production preparation defaults and solver tolerances were unchanged. A profile-only job can repeat this test without solving the full schedule again.

## BLAS kernel selection

The [first profile-only run](https://github.com/pdurney93/DarcyWarp/actions/runs/50550188557) on an [EPYC 7763](../profile-7763/environment.txt) reproduced a second, smaller difference after the preparation fix. The first step returned [1.434650305258474e-7](../profile-7763/assertion.txt) against `1.4346453778483173e-7`. We retained the failure. It met physical tolerance, but failed exact replay. No timing from this attempt is used. The next [workflow](https://github.com/pdurney93/DarcyWarp/actions/runs/50550490364) recorded the [BLAS libraries and their selected kernels](../profile-runner/blas.json) on an Intel Xeon and passed all three exact profile checks.

A one-variable test on the original VM reproduced that exact value by changing only `OPENBLAS_CORETYPE`. [Disabling NumPy AVX-512 dispatch alone](profile-noavx512.txt) still matched the archive. [Changing OpenBLAS alone](profile-blas-zen.txt) and [changing both](profile-noavx512blas.txt) produced the same new imbalance. That runner did not identify its BLAS kernel, so the local reproduction demonstrates a sufficient cause. The exact remote selection is unknown.

The [diagnostic](projected.py) records the small dense systems that Warp solves for its FGMRES basis weights during the cold steady problem. The first 17-by-17 projected matrix and right-hand side had identical bytes under [SkylakeX](weights-default.json) and [Haswell](weights-zen.json). OpenBLAS 0.3.30 returned weights differing by up to `3.55e-15`. Both runs used 14 Newton and 300 Krylov iterations with zero sparse solves. The dense problem is a projection onto the Krylov basis. No direct solve of the groundwater matrix occurred. The final head digest changed, so bitwise identity across arbitrary BLAS kernels remains an open issue. This finding concerns Warp CPU. The native Rust engine never enters that Python routine.

For a local reproduction on an AVX-512 host with `threadpoolctl`, use the following from the repository root with the same `INPUTS` as the full test. The `Zen` OpenBLAS setting selected the Haswell kernel on this VM. Check the actual selections recorded in the two reports. These short runs diagnose rounding only.

```bash
suite=benchmark_results/hawea_cpu/warp_cold/column_sweeps
export PYTHONPATH="$PWD" DARCYWARP_CPU_BACKEND=warp DARCYWARP_PREP=numpy
export DARCY_FLOAT=float64 WARP_DEVICE=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset OPENBLAS_CORETYPE
work=$(mktemp -d)
python "$suite/validation/projected.py" "$INPUTS" "$work/default.json"
OPENBLAS_CORETYPE=Zen python "$suite/validation/projected.py" "$INPUTS" "$work/zen.json"
```
