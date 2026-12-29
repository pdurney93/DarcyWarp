# SPDX-License-Identifier: AGPL-3.0-only
"""Shared physical profile selection for the Rust CPU and Vulkan engines."""
import numpy as np


_STRICT_RMS = 1e-12
_PROFILES = {
    "strict": {
        "npf_krylov_method": "auto",
        "linear_tolerance": 1e-10,
        "krylov_restart": 24,
        "max_cycles": 400,
        "npf_final_relative_tolerance": 1e-10,
        "npf_final_head_tolerance_m": 1e-8,
    },
    "prescribed_stage": {
        "npf_krylov_method": "fgmres",
        "linear_tolerance": 1e-5,
        "krylov_restart": 40,
        "max_cycles": 1500,
        "npf_final_relative_tolerance": 2e-6,
        "npf_final_head_tolerance_m": 1e-6,
    },
}


def _default_flow_profile(case, cell_type, packages):
    """Choose the audited fixed-stage controls before starting Newton."""
    # Callers validate topology and channel laws during binding.
    if (
        case.active.shape[0] < 2
        or case.ghb_conductance is None
        or not packages
        or not all(np.all(pkg.reach_status == -1) for pkg in packages)
    ):
        return "strict"
    free = (case.active != 0) & (case.fixed == 0)
    if not np.any(free & (cell_type != 0)):
        return "strict"
    # Compare half a head increment at each GHB, converted to flow, to
    # the entire L2 allowance for the strict absolute RMS criterion.
    selected = free & (case.ghb_conductance > 0)
    spacing = np.spacing(np.abs(case.ghb_head[selected]))
    half_step = 0.5 * spacing * case.ghb_conductance[selected]
    if np.any(half_step > _STRICT_RMS * np.sqrt(np.count_nonzero(free))):
        return "prescribed_stage"
    return "strict"
