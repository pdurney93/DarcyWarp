# SPDX-License-Identifier: AGPL-3.0-only
"""Shared physical profile selection for the native flow engines."""
from dataclasses import dataclass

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


@dataclass(frozen=True)
class SurfaceFlowControls:
    """Common forward controls for coupled soil, lake and mover solves."""

    head: float
    relative: float
    absolute: float
    local: float
    steady_linear: float
    linear: float
    max_outer: int
    max_cycles: int
    restart: int

    def worker_values(self):
        return (self.head, self.relative, self.absolute, self.local, self.steady_linear,
                self.linear, self.max_outer, self.max_cycles)


def surface_flow_controls(trial=None):
    """Keep the forward forcing distinct from the stricter sensitivity solve."""
    profile = _PROFILES["strict"]
    if trial is None:
        # dw-core Flow::trial uses this floor for nonsymmetric forward problems.
        linear = max(profile["linear_tolerance"], 1.e-6)
        return SurfaceFlowControls(
            profile["npf_final_head_tolerance_m"], profile["npf_final_relative_tolerance"],
            _STRICT_RMS, _STRICT_RMS, linear, linear, 80, profile["max_cycles"], profile["krylov_restart"])
    return SurfaceFlowControls(
        trial.head, trial.relative, trial.absolute, trial.local, trial.steady_linear or trial.linear,
        trial.linear, 80, profile["max_cycles"], profile["krylov_restart"])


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


def directed_plane(case, transient):
    """Identify a wet single layer initially on its drain switches."""
    if (transient or case.active.shape[0] != 1 or case.geometry != "structured_dis_layered"
            or case.sfr_packages or case.riv_entries is not None or case.riv_conductance is not None
            or case.evt_entries is not None or case.reducing_wel_entries is not None):
        return False
    free = (case.active != 0) & (case.fixed == 0)
    if not np.all(case.cell_types[free]) or np.any(case.initial[free] <= case.bottoms[free]):
        return False
    if case.drn_entries is not None:
        drains = case.drn_entries
        cells = drains.flat_cells
        return (np.array_equal(case.initial.ravel()[cells], drains.first_level)
                and np.any((drains.conductance > 0.) & (case.source.ravel()[cells] > 0.)))
    if case.drn_conductance is None:
        return False
    mask = case.drn_conductance > 0.
    return np.array_equal(case.initial[mask], case.drn_elevation[mask]) and np.any(case.source[mask] > 0.)


def packed_drain_plane(case, transient):
    """Select packed CUDA when positive recharge opens drains across the plane."""
    if (case.active.size < 8192 or (case.drn_entries is None and case.drn_conductance is None)
            or not directed_plane(case, transient)):
        return False
    free = (case.active != 0) & (case.fixed == 0)
    if np.count_nonzero(free) < 8192 or not np.all(case.source[free] > 0.):
        return False
    # A sparsely drained regional network has a different conditioning
    # regime. Do not infer coverage from the number of package entries.
    if case.drn_entries is None:
        return bool(np.all(case.drn_conductance[free] > 0.))
    drains = case.drn_entries
    covered = np.zeros(free.size, dtype=bool)
    covered[drains.flat_cells[drains.conductance > 0.]] = True
    return bool(np.all(covered[free.ravel()]))
