Qualifying a revision
=====================

Use the exact commit ID for every result. Neither an earlier branch run
nor a version number qualifies a new build. CUDA is **not qualified** for
this development build. The CPU and regional jobs do not use a GPU.

Regional MODFLOW comparisons
-----------------------------

The **Regional MODFLOW parity** workflow checks out the pull request head,
the pushed commit or the revision selected under **Run workflow**. Changes
to solver code, numerical tests, fixtures, native code, replay scripts and
build inputs trigger this job on the maintained branches, release branches
and branches under ``hardening/``. The confined comparison checks both the
first and repeated solves against MF6 from the same initial DEM. For a release,
require a successful regional run with no skips for the final commit.
A run on the pre-merge head cannot cover subsequent changes. Match the
commit in the uploaded evidence to the intended revision.

To repeat the job on a high-memory Linux machine, use a clean checkout,
Python 3.12, the build prerequisites for this branch and the Linux x86-64
MODFLOW 6.6.2 executable on PATH. The pinned binary and its checksum are
in ``.github/workflows/steady-2d-qualification.yml``. Allow space for a
52-period native head and budget history as well as the 3000 × 3000 grid.

.. code-block:: bash

   set -euo pipefail
   git rev-parse HEAD
   python -m pip install '.[test]'
   python -m pip check
   mf6 -v
   export DARCYWARP_TEST_CPU_ONLY=1 CUDA_VISIBLE_DEVICES=-1
   export WARP_DEVICE=cpu DARCY_FLOAT=float64 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   python -m pytest -q -ra -s -m regional_parity --junitxml=regional.xml

The small disconnected-strip and two-cell GHB controls use fine-grid PCG.
The stream test uses the nonlinear streamflow solve. All three build a
two-level cache during setup. Its diagnostic divides the fine active count
by four times the coarse active count, even for padded blocks. The strip's
inactive row is lost by majority aggregation (24 to 9). A GHB pair split
between two blocks can disappear (2 to 0). On a single row the stream
pair reduces to one prescribed cell (2 to 1). The original controls do
not use these cached fields to route flow. During K-cycle construction,
a candidate with no free cells ends coarsening. The terminal solve then
uses the last usable level. Check the head, sign and volume assertions in
``test_coarse_correction.py``, ``test_2d_groundwater.py``,
``test_model_inputs.py`` and ``test_sfr_2d.py``. Keep geometry warnings
in the run log. A density ratio alone cannot certify connectivity.

CUDA runbook
------------

Use a dedicated NVIDIA host with a compatible driver. Install the same
Python test dependencies and pinned MF6 executable as above. In a fresh
Bash shell at the clean repository root, run the commands below. Each
precision starts with new Warp and CUDA caches. The second process reuses
them. A missing GPU must fail the preflight. The FP32 controls use their
own forcing and mixed-layout checks. The FP64 controls also exercise
repeated solves, time stepping, storage, stream exchange and sparse GHB
conservation. Run the full device suite before relying on a device result.

.. code-block:: bash

   set -euo pipefail
   test -z "$(git status --porcelain)"
   sha=$(git rev-parse HEAD)
   out=$(mktemp -d)
   echo "$out"
   printf '%s\n' "$sha" > "$out/commit.txt"
   unset DARCYWARP_TEST_CPU_ONLY SKIP_WARP_TRUTH_TESTS WARP_TRUTH_CASES WARP_HEAD_TOL
   export CUDA_VISIBLE_DEVICES=0 WARP_DEVICE=cuda:0 DARCYWARP_CPU_BACKEND=warp
   export PYTHONPATH="$PWD:$PWD/working_tests"
   nvidia-smi > "$out/nvidia-smi.txt"
   python -VV > "$out/python.txt"
   python -m pip freeze > "$out/dependencies.txt"
   mf6 -v > "$out/mf6.txt"
   for precision in float32 float64; do
     export DARCY_FLOAT="$precision"
     export WARP_CACHE_PATH="$out/warp-$precision" CUDA_CACHE_PATH="$out/cuda-$precision"
     mkdir "$WARP_CACHE_PATH" "$CUDA_CACHE_PATH"
     for phase in cold warm; do
       log="$out/$precision-$phase"
       (
         python -c 'import warp as wp; wp.init(); assert wp.get_device("cuda:0").is_cuda; print(wp.__version__)'
         if [ "$precision" = float32 ]; then
           python tests/test_2d_groundwater.py scheduled_wells cuda:0
           python tests/test_2d_groundwater.py mixed_layout cuda:0
         else
           python -m darcywarp check --device cuda:0 --output-dir "$log-results"
           python -m pytest -q -ra -s --junitxml="$log.xml" tests/test_solver_scope.py \
             tests/test_coarse_correction.py tests/test_2d_groundwater.py tests/test_sfr_2d.py
         fi
       ) 2>&1 | tee "$log.txt"
     done
   done
   DARCY_FLOAT=float64 python -m pytest -ra -s -m 'not regional_parity' \
     --junitxml="$out/device-suite.xml" 2>&1 | tee "$out/device-suite.txt"

Archive the logs, XML and result files with one CSV row per case and phase.
Use this header, report metres for head errors and the model's volumetric
rate units for balance, and leave unavailable metrics blank.

.. code-block:: text

   commit,device,driver,python,warp,mf6,precision,phase,case,converged,head_max_m,head_rmse_m,signed_imbalance,balance_units,physical_acceptance,skips,log

Review every skip, warning, convergence flag, physical acceptance check
and tolerance against the stored references. Do not record a skipped,
failed or CPU-only control as GPU evidence. Retain the logs even on failure.

Saved 3D histories
------------------

For a separate six-period Cartesian replay, supply the saved archive and
the adjacent ``mf6_transient/`` model directory. Run from the repository
root. The command creates its output directory. One warm-up precedes the
measured runs. Inspect every period in ``cartesian_saved_transient.json``.

.. code-block:: bash

   python -m working_tests.replay_saved_3d_transient_gpu /data/case/mf6_transient_heads.npz \
     --output outputs/replay --device cuda:0 --implementations classic fast --repeats 3
