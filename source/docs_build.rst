Build the manual and distributions
==================================

Build searchable HTML
---------------------

From the repository root, use a Python 3.12 virtual environment.
The documentation build reads the factory signature and docstring directly
from this checkout. It can run without the solver dependencies or a GPU.

.. code-block:: bash

   python -m pip install -r docs/requirements.txt
   python -m sphinx -n -W --keep-going -b html source build/html

Open ``build/html/index.html``. The equivalent Make target is ``make docs``.
For a development environment with the solver, install ``".[test,docs]"``
with pip. The generated HTML stays in ``build/``.

Verify a distribution
---------------------

In a clean checkout with the :doc:`quickstart` prerequisites, build the
source archive and then the wheel from that archive. Run the checks from a
fresh virtual environment outside the source tree. The following commands
use a POSIX shell.

.. code-block:: bash

   python -m pip install build twine
   python -m build
   python -m twine check --strict dist/*
   check_dir=$(mktemp -d)
   python -m venv "$check_dir/venv"
   "$check_dir/venv/bin/python" -m pip install dist/*.whl
   cp tests/installed_wheel_smoke.py tests/fixtures/prepared/* "$check_dir/"
   cp source/examples/first_model.py "$check_dir/"
   cd "$check_dir"
   . venv/bin/activate
   python -m pip check
   darcywarp check
   python -I first_model.py
   python -I installed_wheel_smoke.py

The last check uses saved MODFLOW 6 heads and a prepared four-step model.
It requires the base wheel alone. Run it before adding FloPy or the test
extras. See :doc:`validation` for the larger numerical suite.
