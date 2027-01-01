"""Check import boundaries in a clean prepared process."""

import subprocess
import sys


def test_native_profile_and_3d_keep_unused_kernels_lazy():
    script = """
import sys
from DARCY_WARP_PACKAGE.solvers.flow_profiles import forward_controls
assert "DARCY_WARP_PACKAGE.solvers.registry" not in sys.modules
from DARCY_WARP_PACKAGE import WarpDarcySolver3D
assert "DARCY_WARP_PACKAGE.warped_darcy" not in sys.modules
from DARCY_WARP_PACKAGE.solvers import (
    available_backends, canonical_solver_name, select_backend, solve_selected,
)
from DARCY_WARP_PACKAGE.solvers import registry
assert available_backends is registry.available_backends
assert canonical_solver_name is registry.canonical_solver_name
assert select_backend is registry.select_backend
assert solve_selected is registry.solve_selected
"""
    subprocess.run([sys.executable, "-c", script], check=True)
