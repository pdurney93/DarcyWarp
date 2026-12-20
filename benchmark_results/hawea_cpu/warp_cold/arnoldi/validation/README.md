# Local validation on the solver revision

These checks ran before collecting the full timing pair. The numerical tests used CPU execution. This VM had no NVIDIA driver.

| Scope | Result |
| --- | --- |
| [Packed solver, derivatives, streams, acceptance, defaults](packed.txt) | 63 tests and 85 subtests passed, 4 skipped |
| [Groundwater, imports, storage replay, transport, adjoint guards](integration.txt) | 35 tests and 137 subtests passed, 7 skipped |
| [Rust development kernels](rust-dev.txt) | 14 passed, 1 skipped |
| [FP32](kernels-float32.txt) and [FP64](kernels-float64.txt) | 494 specializations checked in each mode |
| [CUDA SM80 compilation](cuda.txt) | 166 PTX entries, no runtime test |

Run from the project root in an environment with the release Rust extension and MODFLOW 6.6.2.

```bash
export WARP_DEVICE=cpu DARCY_FLOAT=float64 DARCYWARP_TEST_CPU_ONLY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/working_tests:$PWD/tests:$PWD/benchmark_results:${PYTHONPATH:-}"
unset DARCYWARP_CPU_BACKEND DARCYWARP_CPU_THREADS DARCYWARP_PREP
python -m pytest -q --tb=short tests/test_npf_packed_cpu.py tests/test_npf_packed.py \
    tests/test_npf662_adjoint.py tests/test_sfr_history.py tests/test_npf_audit_reuse.py \
    rust/tests/test_cpu_defaults.py
python -m pytest -q --tb=short tests/test_3d_groundwater.py tests/test_mf6_import.py \
    tests/test_storage_replay.py tests/test_npf_transport.py tests/test_adjoint_guards.py
DARCYWARP_CPU_BACKEND=rust DARCYWARP_CPU_THREADS=4 python -m pytest -q --tb=short \
    tests/test_npf_packed.py -k 'cached_jacobian or vertical_blocks or restart_optimism or mixed_boundaries or short_columns or current_connectivity or reorthogonalization'
DARCY_FLOAT=float32 python rust/check_kernels.py
DARCY_FLOAT=float64 python rust/check_kernels.py
python benchmark_results/hawea_cpu/warp_cold/compile_cuda.py --out fresh-ptx
```

On [the solver commit](https://github.com/pdurney93/DarcyWarp/commit/ffe8f5a72c31dd6d25e40bfcfcd15285da482290), all three GitHub suites passed. See [numerical regression](https://github.com/pdurney93/DarcyWarp/actions/runs/50557859130), [Rust CPU](https://github.com/pdurney93/DarcyWarp/actions/runs/50557859170) and [native transport](https://github.com/pdurney93/DarcyWarp/actions/runs/50557859189).

The [additional Newton correction trial](refinement/README.md) is separate from the shipped solver. It reduced two local peaks and failed the wet/dry comparison.

## Candidate selection

[Short trial results](pilots.csv) and [per-trial traces](pilots.zip) cover the original steady solve plus the indicated transient prefix, one process at a time on vCPU 0. The two times in the CSV cover only the transient steps. Steal covers the entire process. These trials helped select a method. They do not establish a full-run speedup.

* `prev`, `prev5` and `old20` use the previous solver. `dev20` uses the committed solver.
* The `gain` trials changed correction gain and horizontal face scale (`HCOEF`) for **both** steady and transient solves. Unit gain with half horizontal weights reduced transient work but increased steady work from 300 to 355 columns. The final change is transient only.
* `twin` and `sel` use the original steady solve. `ETA` is the retained norm fraction at which a second projection pass runs. At 1 it always runs. At 0 the test only catches breakdown and restarts. The shipped value 0.25 retains the second pass when the first loses at least two bits of magnitude. The smaller cutoff skipped more work, with a weaker safeguard and no iteration benefit in the matched trial.
* `pr` tests the existing time predictor at orders one and two. The predictor changed Newton work and required an extra physical evaluation. It remains opt-in. `cs` tests one, two and six coarsest-grid sweep pairs. Fewer sweeps gave no Krylov reduction. The solver keeps six.

Trial settings in the CSV describe isolated prototypes. The installed solver has no environment overrides for these parameters. All timing conclusions in the main report use complete runs from the original model.
