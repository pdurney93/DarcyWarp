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

Choose the convergence mode
---------------------------

``run_mf6_model`` defaults to ``convergence_mode="strict"``. This retains
the DarcyWarp local conservation, component displacement and global
physical criteria. To use imported IMS closure on a supported GWF model,
prepare a new setup with this version or pass the original MF6 workspace.

.. code-block:: python

   from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

   run = run_mf6_model("basin.dw", "runs/ims", backend="rust", threads=4,
                       device="cpu", convergence_mode="mf6")
   print(run["ims_stopping"])
   for step in run["steps"]:
       check = step["physical_acceptance"]
       print(check["ims_outer_change"], check["ims_inner_change"],
             check["ims_inner_residual"], check["strict_device_accepted"])

Use ``backend="warp"`` with ``device="cuda:0"`` or ``device="vulkan:0"``
for GPU execution with a matching worker. A setup without IMS metadata
requires recompilation for this mode. Resume with the same controls.
The legacy ``closure="mf6"`` outer-only option and explicit outer override
cannot be combined with the new mode.

IMS mode reads outer and inner DVCLOSE, INNER_RCLOSE, its norm option
and both iteration budgets in the model's own units. Each omitted value
inherits the MF6 6.8.2 complexity preset independently of other overrides.

==========  ============  ============  ============  ===========  ===========
Complexity  Outer change  Inner change  Flow closure  Outer limit  Inner limit
==========  ============  ============  ============  ===========  ===========
SIMPLE      0.001         0.001         0.1           25           50
MODERATE    0.01          0.01          0.1           50           100
COMPLEX     0.1           0.1           0.1           100          500
==========  ============  ============  ============  ===========  ===========

By default both the maximum absolute increment of the inner iterate and
the maximum absolute unscaled linear residual must pass. STRICT requires
first-iteration closure. L2NORM_RCLOSE uses either change or residual,
RELATIVE_RCLOSE uses change for a positive exit, and L2NORM_RELATIVE_RCLOSE
uses both. An exact zero linear residual qualifies. Only a full unshifted
Newton update may meet the outer change test. Residual tests run at fresh
residual evaluations. Their cadence, early negative linear exits and
iteration counts can differ from IMS. The mode imports stopping tests and
keeps the production preconditioner, line search, storage, flux laws and
GPU execution paths.

An IMS endpoint can violate strict DarcyWarp conservation. Review the
separate strict flag, local residuals and package budgets before relying
on a looser solve. The acceptance flag refers to the selected mode.
Retain strict mode for physical qualification.
