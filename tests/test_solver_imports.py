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
assert "DARCY_WARP_PACKAGE.solvers_3d" not in sys.modules
assert "DARCY_WARP_PACKAGE.kernels_3d" not in sys.modules
assert "warp" not in sys.modules
import numpy as np
from DARCY_WARP_PACKAGE import create_solver
with create_solver(dim=3, nx=4, ny=1, nz=1, dx=1., dz=1., device="vulkan:0") as model:
    ones = np.ones((1, 1, 4))
    zero = np.zeros_like(ones)
    model.build_from_K_fields(kx_field=ones, ky_field=ones, kz_field=ones,
                              active=ones, bc_mask=zero, bc_values=zero,
                              rhs=zero, initial_head=ones)
    from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model
    from DARCY_WARP_PACKAGE.solvers.npf662_state import NPF662TransientState
    case = case_from_model(model=model, top=2.)
    state = NPF662TransientState(model=model, case=case, previous=ones, dt=1., ss=0.1, sy=0.)
    assert state.previous_device is None
    assert "warp" not in sys.modules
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
