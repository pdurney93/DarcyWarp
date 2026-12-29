Quickstart
==========

Install from the fork
---------------------

Use CPython 3.10 or newer with a wheel available for ``warp-lang==1.17.0``.
Python 3.12 is a good starting point. Install current stable Rust,
Cargo and a system linker before pip. Cargo downloads the locked crate
dependencies during the build. Keep ``rustc`` on PATH for CPU kernels
compiled on first use, including the general 2D Python interface.

The following commands use a POSIX shell. On Windows, activate the environment
with ``.venv\Scripts\Activate.ps1`` in PowerShell. If you already have the
checkout, start in its root and skip the first two lines.

.. code-block:: bash

   git clone --depth 1 --branch dev https://github.com/pdurney93/DarcyWarp.git
   cd DarcyWarp
   python -m venv .venv
   . .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install .
   darcywarp --version
   darcywarp check

The check runs on the CPU from any writable directory. It uses the compiled
Rust engine in the wheel with one unit-thickness layer. A Warp warning about an unavailable CUDA driver is normal
on a CPU host. No external model data or MODFLOW executable is needed.

Read the result
---------------

The maximum head should be **11.250000 m**. The check fails if the solver
does not converge or if the head or water-balance error exceeds the tolerances
below. Results are saved to ``outputs/steady_recharge/steady_recharge.npz``.
Choose another destination with ``--output-dir`` to keep earlier runs.

.. code-block:: python

   import numpy as np

   with np.load("outputs/steady_recharge/steady_recharge.npz") as result:
       print(result["head_m"].shape)          # (17, 41)
       print(result["max_error_m"].item())
       print(result["relative_imbalance"].item())

For a head map and centreline comparison, install the plotting extra
from the checkout and request the figures.

.. code-block:: bash

   python -m pip install ".[plot]"
   darcywarp check --plot --output-dir outputs/figures

This writes the numerical archive and PNG and SVG figures. To run on an
NVIDIA GPU with a supported driver, use ``darcywarp check --device cuda:0``.

Optional dependencies
---------------------

* ``python -m pip install ".[mf6]"`` adds FloPy for reading original MODFLOW
  workspaces. A prepared ``.dw`` file requires only the base package.
  Live comparisons also need a separate MODFLOW 6 executable.
* ``python -m pip install ".[grid]"`` adds Shapely for local grid geometry.
  The ``validation`` extra also installs the tools for comparison reports.
* ``python -m pip install ".[test,docs]"`` adds the numerical test suite's
  dependencies and documentation tools. The larger benchmark and geospatial
  workflows use ``environment.yml``.

Troubleshooting
---------------

* If the shell cannot find ``darcywarp``, try ``python -m darcywarp check``
  and ``python -m pip show DarcyWarp`` with the same interpreter.
* Run ``python -m pip check`` to diagnose conflicting packages. Use a fresh
  environment when switching branches, especially if another distribution
  provides an import named ``warp``.
* The check uses FP64. Clear an existing ``DARCY_FLOAT=float32`` setting and
  restart Python before running it.
* If the native module is missing or outdated, check ``cargo --version``
  and ``rustc --version``. Remove a previous standalone ``darcywarp-rust``
  installation, reinstall this checkout, and restart Python.


Problem definition
------------------

The example uses a 41 by 17 grid with 25 m square cells. Transmissivity is
0.001 m²/s and uniform recharge is 10⁻⁸ m/s. Fixed heads of 10 m apply at
the west/east boundary cell centres; the north/south outer faces have no flow.
All inputs use metres and seconds.

For constant transmissivity :math:`T`, recharge :math:`R`, equal boundary
heads :math:`h_0` and distance :math:`L` between their cell centres,

.. math::

   h(x) = h_0 + \frac{R}{2T}x(L-x).

Here :math:`L=(41-1)\times25=1000` m, so the maximum head is
:math:`10 + RL^2/(8T)=11.25` m. The source term is zero on prescribed-head
cells. The balance check compares recharge into the remaining cells with
discharge to the fixed-head cells.

The script requires a converged solution, absolute head error below 10⁻⁵ m
and relative water-balance error below 10⁻⁵. This is an introductory check
of a homogeneous confined case, rather than a test of every formulation.

Change explicit inputs
----------------------

Call the installed example with different inputs in a fresh Python process.

.. code-block:: python

   from darcywarp.steady_recharge import main

   summary = main(
       nx=41,
       ny=17,
       dx_m=25.0,
       transmissivity_m2_s=1.0e-3,
       recharge_m_s=1.0e-8,
       boundary_head_m=10.0,
       device="cpu",
       output_dir="outputs/my_first_model",
       make_plot=False,
   )

Set ``device="cuda:0"`` for a supported NVIDIA GPU, or set ``make_plot=True``
with the plotting extra to write figures. The example selects FP64 before importing
the solver and requires ``DARCY_FLOAT=float64``. Precision is chosen at
import time, so restart Python before changing it.

For your own model, provide same-shaped ``(ny, nx)`` arrays to
``model.build_from_fields``: transmissivity, recharge, active-cell mask,
fixed-head mask and fixed-head values. Keep the time unit consistent across
transmissivity, recharge and any transient timestep. The example uses seconds;
other workflows may use days.

The same ``R_field`` array can drive a 3D model with the same horizontal grid.
For uniform recharge of 1 mm/day in a metre/day model, pass
``R_field=0.001`` in either dimension. Both solvers apply cell area internally.

Next steps
----------

* :doc:`api` builds a solver from explicit arrays.
* :doc:`benchmarking` describes recharge/transmissivity ensembles, MODFLOW
  comparisons and plotting existing results.
* :doc:`docs_build` explains how to build the documentation locally.
* The solver guide in ``DARCY_WARP_PACKAGE/solvers/README.md`` lists the
  confined, unconfined and transient backend choices.
