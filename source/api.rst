Python API
==========

Create a model
--------------

This confined aquifer has fixed heads of 12 m and 10 m at opposite ends.
The remaining edges are impermeable. With uniform transmissivity and zero
recharge the head drops 0.2 m per column. The script checks the middle row
and prints **11.000000 m** at the centre.

.. literalinclude:: examples/first_model.py
   :language: python
   :start-at: import os

:download:`Download the complete script <examples/first_model.py>` and run it
with ``python first_model.py`` in the environment where DarcyWarp is installed.

Input and result conventions
----------------------------

* Index a 2D field as ``[row, column]`` and a 3D field as
  ``[layer, row, column]``. The example uses metres and days. Transmissivity
  is in m²/day, hydraulic conductivity in m/day and heads in metres.
* Set ``active`` to one in the flow domain. A nonzero ``bc_mask`` fixes that
  cell to its ``bc_values`` head. Set recharge to zero there. Elsewhere,
  ``R_field`` is a depth rate in m/day. DarcyWarp applies cell area.
* Use ``with`` to release solver resources even if a solve fails. Copy any
  arrays you need to keep before updating or closing the model. Check
  convergence, water balance and the physical plausibility of the solution.
* Choose precision before the first solver import. Restart the interpreter
  before changing ``DARCY_FLOAT``. The example selects FP64.

Selecting a solver
------------------

By default the factory selects Rust on CPU with one worker. For a layered
FP64 model it builds the packed V-cycle. For 2D models it compiles Rust
kernels on demand. Set ``threads=4`` to request four Rust workers. Specify
``backend="warp", device="cpu"`` to use Warp on CPU, or ``device="cuda:0"``
for CUDA. See the `Rust guide <https://github.com/pdurney93/DarcyWarp/blob/dev/docs/rust_cpu.md>`_
for backend coverage and setup.

.. py:currentmodule:: darcywarp

.. autofunction:: create_solver

For 3D fields, ``darcywarp.Model3DInputs`` groups conductivity, active cells,
boundary conditions and geometry. Use scalar ``dz`` for uniform layers or
``z_interfaces`` of shape ``(nz + 1, ny, nx)`` for layered DIS. Call
``inputs.build_solver(device="cpu")`` to build the model.
See :doc:`capabilities` for package and formulation limits.

The original ``DARCY_WARP_PACKAGE`` namespace remains available. Both
names expose the same solver classes and factory. Submodules such as
``DARCY_WARP_PACKAGE.mf6_import`` keep their original paths.

Model objects
-------------

.. py:class:: WarpDarcySolver

   Use ``build_from_fields`` for a square-cell 2D grid. Call ``solve`` to
   get the head array and diagnostics. Use ``update_R_in_place`` for subsequent
   recharge scenarios on the same grid.

.. py:class:: WarpDarcySolver3D

   Build a uniform Cartesian grid with ``build_from_K_fields`` or supply
   layer interfaces with ``build_from_layers``. See :doc:`three_dimensional`
   for NPF/STO options and transient histories.

.. py:class:: RustDarcySolver3D

   The default native FP64 model uses a packed V-cycle and line smoothing
   for multiple layers. Use ``build_from_K_fields`` for the uniform case or
   ``Model3DInputs.build_solver()`` for a layered model. Inspect
   ``info["backend"]`` and ``info["threads"]`` on return from ``solve()``.
