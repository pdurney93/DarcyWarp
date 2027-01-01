# DarcyWarp

Solve confined and unconfined groundwater flow on structured 2D and 3D grids.
Run steady or transient models, change recharge and aquifer properties between
solves, or couple groundwater to streamflow routing.

**0.6.0.dev0** is an unreleased build on the experimental **dev** branch.
It uses Rust by default for CPU groundwater
solves and NVIDIA Warp for CUDA. It also includes local refinement, transport,
particle tracking and integrated hydrology. For the Warp release line see
[main](https://github.com/pdurney93/DarcyWarp/tree/main).

[![CI](https://github.com/pdurney93/DarcyWarp/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/pdurney93/DarcyWarp/actions/workflows/ci.yml?query=branch%3Adev)
[Quickstart](source/quickstart.rst) · [Python API](source/api.rst) · [Manual](source/index.rst) · [Changelog](CHANGELOG.md)

[Production defaults, regional results and GPU execution contract](docs/production_validation.md)

## Quick start

Use CPython 3.12, [stable Rust](https://rustup.rs/) with Cargo, and a system
linker. Pip builds the native extension. Keep `rustc` on PATH for the first
2D solve, which compiles and caches kernels. Use a fresh environment to
avoid conflicts with older standalone `darcywarp-rust` installations.

```bash
git clone --depth 1 --branch dev https://github.com/pdurney93/DarcyWarp.git
cd DarcyWarp
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
darcywarp check
```

The CPU check uses the compiled Rust extension in the wheel and runs
from any writable directory without a Rust compiler. It compares a confined aquifer
with an analytical solution and checks water balance. Expect a maximum head
of **11.250000 m**. The archive `outputs/steady_recharge/steady_recharge.npz`
contains the inputs, simulated heads and reference profile.

![Calculated heads and analytical profile across the recharge model](source/_static/steady_recharge.svg)

To reproduce the figure, run `python -m pip install ".[plot]"` in the checkout
and then `darcywarp check --plot`. See the [quickstart](source/quickstart.rst)
for Windows activation, optional dependencies and troubleshooting.

## Run an MF6 model

Install with `python -m pip install ".[mf6]"` for workspace translation.
The installed commands `dw`, `darcywarp` and `python -m darcywarp` share one CLI.

```bash
dw prepare path/to/mf6 model.dw
dw run model.dw results/cpu
dw run model.dw results/cuda --device cuda
dw run model.dw results/vulkan --device vulkan
```

MF6 runs use `jrel` by default across Rust, Warp and Vulkan. Pass
`--profile strict` for the tighter [shared forward settings](docs/3D_CARTESIAN_NPF.md#shared-mf6-forward-profiles).
For UZF, LAK and MVR see the [device and restart requirements](docs/MF6_IMPORT.md)
and [measured Sagehen results](benchmark_results/mf6_surface/README.md#default-jrel-and-resident-uzf-waves).

You can also pass the workspace directly to `dw run`. Use a separate output
directory for each run. The CLI prints the head and JSON report paths.
The summary separates model preparation, numerical setup, solve,
retrieval and acceptance when the backend reports those counters.
Staged GPU transfers are included in the phase totals. After a resume,
only newly accepted steps contribute to the solver counters.
Use `--resume` after interruption with a compatible checkpoint or `--overwrite` for a fresh run.
Vulkan requires the [GPU Execution direct release worker](https://github.com/pdurney93/Gpu-execution#readme).
Use `dw check --device vulkan` to verify the installation.

For native 2D CPU archives, the wheel includes the existing release Rust
driver. Its command accepts the same archive and cycle controls as the
standalone executable built from `rust/dw-cli`.

```bash
dw tests/fixtures/unconfined_2d/truth_50x50.npz.lzma --device cpu --check --output heads.npy
```

## Build your own model

The model below has fixed heads at opposite ends and no recharge. Head
decreases linearly from 12 m to 10 m, reaching 11 m at the centre.

```python
import numpy as np
from darcywarp import create_solver

shape = (5, 11)
fixed = np.zeros(shape, dtype=np.int32)
fixed[:, [0, -1]] = 1
boundary = np.zeros(shape)
boundary[:, [0, -1]] = [12.0, 10.0]

with create_solver(dim=2, solver="confined_pcg", nx=11, ny=5, dx=25.0, device="cpu") as model:
    model.build_from_fields(
        T_field=np.full(shape, 100.0), R_field=np.zeros(shape),
        active=np.ones(shape, dtype=np.int32), bc_mask=fixed, bc_values=boundary,
    )
    heads, info = model.solve(initial_head=np.full(shape, 10.0))
    if not info["converged"]:
        raise RuntimeError(info)
    print(heads[2, 5])
```

The [complete example](source/examples/first_model.py) supplies NumPy arrays,
solves the model and verifies the centre head. Run it from the checkout with
`python source/examples/first_model.py` after installing DarcyWarp. Existing
`DARCY_WARP_PACKAGE` imports continue to work.

By default CPU groundwater runs use one Rust worker. Use `threads=4` to
request four workers. Layered FP64 models use a packed V-cycle. To run
Warp explicitly, pass `backend="warp", device="cpu"` or `device="cuda:0"`.
See the [Rust CPU guide](docs/rust_cpu.md) for solver selection and the
[validation notes](docs/rust_dev_validation.md) for comparisons.

For a prepared MF6 model check `report["backend"]` and
`report["backend_reason"]`. Pass `backend="rust"` to require the native path.

## Import an existing MODFLOW 6 model

Install `python -m pip install ".[mf6]"` in the checkout to read a supported
structured GWF workspace with FloPy. Replace the example paths below.
The resulting `.dw` file runs with the base installation.

The supported single GWF grid excludes simulation-level exchanges.
This includes periodic links between opposite faces of one grid in
`ex-gwf-spbc`. Older imports could silently omit those links. Discard
compiled setups and results derived from workspaces with GWF6-GWF6
exchanges. An existing setup cannot recover omitted faces.

```python
from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

prepare_mf6_setup(model_directory="models/basin", setup_file="basin.dw")
report = run_mf6_model("basin.dw", "runs/first", device="cpu")
print(report["accepted_steps"])
```

Use a separate output directory per run. Check the
[import guide](source/mf6_interoperability.rst) for supported inputs,
output files and restart settings.

## Native solute transport and particle tracking

Enable `model.enable_water_receipts()` before the hydraulic solve to record
accepted flows. See [transport](docs/transport.md) and the
[receipt contract](docs/transport-receipts.md) for mobile-water closure,
mass accounting and tracking limitations. From a checkout, try
`python -m examples.run_native_solute_transport`.

## More workflows

- [Local refinement](docs/grid_refinement.md) and [advanced transport](docs/refined_workflows.md) — use `python -m pip install ".[grid]"` for geometry tools.
- [Heat transport](docs/heat.md) and [integrated hydrology](docs/integrated_hydrology.md)
- [Legacy SFR2](docs/SFR2.md) and [unsaturated flow and lakes](docs/UZF_LAK.md)
- [Native Rust library](rust/dw-core) and [five-cell model](rust/dw-core/examples/five_cells.rs)
- [Freyberg calibration](benchmark_results/freyberg/README.md) and [Hāwea validation](benchmark_results/rust_cpu/hawea/README.md)

## Documentation

Build the searchable Sphinx manual from the checkout.

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -n -W --keep-going -b html source build/html
```

Open `build/html/index.html` or use the guides directly.

- [Capabilities and limitations](source/capabilities.rst) and [structured 3D models](docs/3D_CARTESIAN_NPF.md)
- [Numerical validation](source/validation.rst), [benchmarks](source/benchmarking.rst) and [GPU performance](source/npf_gpu_native.rst)
- [CUDA reference measurements, regional checks and reproduction steps](docs/cuda_reference.md)
- [Contributing](CONTRIBUTING.md) and [distribution checks](source/docs_build.rst)

## Validation and performance

From the checkout, install `python -m pip install ".[test]"` and run
`DARCYWARP_TEST_CPU_ONLY=1 python -m pytest -q -ra -m "not regional_parity"`.
Live comparisons require MODFLOW 6.6.2 on PATH. The larger regional checks
run separately. For field models verify boundary conditions, convergence
and mass balance, and compare predictions with observations.

## Related work

[FloodWarp](https://github.com/Lincoln-Environmental/floodwarp) provides
two-dimensional surface-water and flood modelling. DarcyWarp focuses on
groundwater. Each repository documents its own numerical scope and workflows.

## Citation

The original method is described by **Durney and Fourie (2026)** in
*Environmental Modelling & Software*, **204**, 107081:
[DarcyWarp: a GPU-accelerated multigrid solver for repeated 2D groundwater solves](https://doi.org/10.1016/j.envsoft.2026.107081).

The paper covers the steady, fixed-transmissivity solver. Transient, unconfined
and subsequent precision/performance developments have their own checks in the
repository; the paper's results should be read within its original scope.

If you use DarcyWarp in research, cite the paper and record the exact software
commit or release used. [CITATION.cff](CITATION.cff) provides the software and
paper metadata recognised by GitHub's **Cite this repository** menu. Describe
the formulation, solver, precision and convergence settings alongside your results.

## Development, ownership and acknowledgements

DarcyWarp was developed by **Patrick Durney and Jaco Fourie** at
**[Lincoln Agritech Ltd](https://lincolnagritech.co.nz/)**.
**The software is owned by Lincoln Agritech Ltd.**

DarcyWarp's `mf6_6_6_2_npf` formulation independently implements selected
NPF (Node Property Flow) and STO (Storage) methods described in **USGS
MODFLOW 6.6.2**, using Python, Rust and NVIDIA Warp. MODFLOW 6 is a scientific
reference and validation comparator; DarcyWarp is not an official USGS
implementation or USGS-endorsed software.

The project also includes a modified GMRES implementation adapted from
NVIDIA Warp (Apache-2.0) in `terrain_gmres_3d.py`.

See [third-party acknowledgements and licences](THIRD_PARTY_NOTICES.md)
for the MODFLOW 6 software citation and the adapted NVIDIA Warp copyright,
modification notice and licence text. FloPy is used in independent comparison
workflows.

For questions about the code, [open an issue](https://github.com/pdurney93/DarcyWarp/issues).
For research enquiries, contact [Patrick Durney](mailto:patrick.durney@lincolnagritech.co.nz).

## Licence

This repository is licensed under the GNU Affero General Public License v3.0 or
later (`AGPL-3.0-or-later`) except where individual components specify other
terms. See [LICENSE](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md)
and the [Rust workspace](rust/Cargo.toml).
