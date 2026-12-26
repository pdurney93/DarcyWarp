MODFLOW 6 workflows
===================

Prepare a structured model
--------------------------

Use ``python -m pip install ".[mf6]"`` in the checkout to add FloPy.
Start with a single supported DIS groundwater workspace containing
``mfsim.nam``. Replace the paths below with your input and output locations.

.. code-block:: python

   from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup
   from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

   prepare_mf6_setup(model_directory="models/basin", setup_file="basin.dw")
   report = run_mf6_model("basin.dw", "runs/first", device="cpu")
   print(report["backend"], report["backend_reason"], report["accepted_steps"])

The file contains the translated model and forcing for the original time
schedule. Copy it to a machine with the base installation to run without
FloPy or the original workspace. Recompile after changing the input.
Use a new output directory for each run. A checkpoint belongs to its
original setup.

Inspect the results
-------------------

Read ``darcywarp_report.json`` for the selected backend, controls, accepted
steps and physical checks. ``darcywarp.hds`` stores the heads in MODFLOW
binary format. Verify the model units and water balance before interpreting
the heads. Use ``backend="rust"`` to require the native CPU path, or
``backend="warp", device="cpu"`` for a Warp comparison. An explicit CUDA
device selects Warp. The default CPU route can fall back to Warp when
the native engine cannot handle a model.

Scope and restart
-----------------

The importer supports a subset of structured GWF, NPF, STO and boundary
options. Check the `MF6 import guide <https://github.com/pdurney93/DarcyWarp/blob/dev/docs/MF6_IMPORT.md>`_
before preparing a regional model. Separate Python transport and heat
capabilities do not imply direct import of GWT or GWE workspaces.
Unsupported options raise an error. Review any exclusions if enabling
``ignore_inactive_boundaries``.

For long runs, set ``checkpoint_interval`` in timesteps and use ``resume=True``
with the same inputs and output directory. CUDA runs with resident output
use bounded buffers. Periodic checkpoints for resident runs are opt-in.
