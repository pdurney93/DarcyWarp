# SPDX-License-Identifier: AGPL-3.0-only
"""Shared physical profile selection for the native flow engines."""

import warnings
from dataclasses import dataclass, replace

import numpy as np

from ..solver_profiles import DEFAULT_FLOW_PROFILE, FLOW_PROFILES
from ..solver_profiles import FORWARD_CONTROLS as _FORWARD
from .stage_experiment import StageExperiment

_STRICT = _FORWARD["profiles"]["strict"]
_STRICT_RMS = _STRICT["absolute"]
_ARCHIVED_STAGE = _FORWARD["archived_prescribed_stage"]
_DERIVATIVE_DEFAULTS = {
    "npf_krylov_method": "auto",
    "linear_tolerance": _FORWARD["sensitivity_linear_tolerance"],
    "krylov_restart": _FORWARD["restart"],
    "max_cycles": _FORWARD["max_cycles"],
    "npf_final_relative_tolerance": _STRICT["relative"],
    "npf_final_head_tolerance_m": _STRICT["head"],
}


@dataclass(frozen=True)
class ForwardControls(StageExperiment):
    """One immutable set of forward targets for all time steps and engines."""

    name: str = DEFAULT_FLOW_PROFILE
    max_outer: int = _FORWARD["max_outer"]
    max_cycles: int = _FORWARD["max_cycles"]
    restart: int = _FORWARD["restart"]

    def forcing(self, transient):
        return self.linear if transient else self.steady_linear or self.linear

    def worker_values(self):
        return (
            self.head,
            self.relative,
            self.absolute,
            self.local,
            self.forcing(False),
            self.linear,
            self.max_outer,
            self.max_cycles,
        )

    def warp_newton(self, controls, transient):
        return replace(
            controls,
            inner_forcing=self.forcing(transient),
            adaptive_forcing=self.adaptive and transient,
            steady_initial_shift=0.0 if transient else controls.steady_initial_shift,
            timestep_predictor=False,
            reuse_trial_state=True,
        )


def resolve_profile(name=None):
    """Select a production forward profile without inspecting model geometry."""
    if name is None:
        return DEFAULT_FLOW_PROFILE
    if name in ("auto", "prescribed_stage"):
        warnings.warn(
            f"npf_profile={name!r} is deprecated. Select 'jrel' or 'strict'. "
            f"Using {DEFAULT_FLOW_PROFILE!r}.",
            DeprecationWarning,
            stacklevel=3,
        )
        return DEFAULT_FLOW_PROFILE
    if name not in FLOW_PROFILES:
        raise ValueError(f"Unknown npf_profile {name!r}. Select 'jrel' or 'strict'.")
    return name


def archived_profile(trial):
    """Recognize saved controls without registering an extra production profile."""
    for name in FLOW_PROFILES:
        settings = StageExperiment(**_FORWARD["profiles"][name])
        if settings == trial:
            warnings.warn(
                f"stage_experiment is deprecated. Use convergence_mode={name!r}.",
                DeprecationWarning,
                stacklevel=3,
            )
            return name
    raise ValueError(
        "Retired stage experiment. Select 'jrel' or 'strict' and pass explicit solver_options."
    )


def forward_controls(name=DEFAULT_FLOW_PROFILE, *, experiment=None, overrides=None):
    """Resolve user overrides once, before constructing any backend options."""
    name = resolve_profile(name)
    if experiment is not None:
        name = archived_profile(experiment)
    result = ForwardControls(name=name, **_FORWARD["profiles"][name])
    options = overrides or {}
    changed = {}
    for option, field in (
        ("npf_final_relative_tolerance", "relative"),
        ("final_budget_relative_tol", "relative"),
        ("npf_final_head_tolerance_m", "head"),
        ("npf_final_physical_tolerance", "absolute"),
        ("linear_tolerance", "linear"),
        ("krylov_restart", "restart"),
        ("max_cycles", "max_cycles"),
        ("max_outer", "max_outer"),
    ):
        if options.get(option) is not None:
            if field in changed:
                raise ValueError("Choose one relative flow tolerance")
            changed[field] = options[option]
    if "absolute" in changed:
        changed["local"] = changed["absolute"]
    if "linear" in changed:
        changed["steady_linear"] = changed["linear"]
    return replace(result, **changed) if changed else result


def _archived_fixed_stage(case, cell_type, packages):
    """Identify the fixed-stage layout for historical benchmark replay only."""
    # Callers validate topology and channel laws during binding.
    if (
        case.active.shape[0] < 2
        or case.ghb_conductance is None
        or not packages
        or not all(np.all(pkg.reach_status == -1) for pkg in packages)
    ):
        return False
    free = (case.active != 0) & (case.fixed == 0)
    if not np.any(free & (cell_type != 0)):
        return False
    # Compare half a head increment at each GHB, converted to flow, to
    # the entire L2 allowance for the strict absolute RMS criterion.
    selected = free & (case.ghb_conductance > 0)
    spacing = np.spacing(np.abs(case.ghb_head[selected]))
    half_step = 0.5 * spacing * case.ghb_conductance[selected]
    return bool(np.any(half_step > _STRICT_RMS * np.sqrt(np.count_nonzero(free))))


def fixed_plane_recovery(case):
    """Check eligibility for the directed steady solve after a dry breakdown."""
    if (case.active.shape[0] != 1 or case.geometry != "structured_dis_layered"
            or case.sfr_packages or getattr(case, "uzf_packages", ())
            or getattr(case, "lak_packages", ()) or case.evt_entries is not None
            or case.reducing_wel_entries is not None or case.drn_entries is not None
            or case.drn_conductance is not None or case.riv_entries is not None
            or case.riv_conductance is not None or not np.any(case.fixed)):
        return False
    free = (case.active != 0) & (case.fixed == 0)
    return (np.all(case.cell_types[free]) and not np.any(case.source[free] < 0.)
            and not np.any((case.initial <= case.bottoms) & (case.source > 0.) & free)
            and (case.ghb_conductance is None or not np.any(case.ghb_conductance[free])))


def directed_plane(case, transient):
    """Identify a wet single layer initially on its drain switches."""
    if (
        transient
        or case.active.shape[0] != 1
        or case.geometry != "structured_dis_layered"
        or case.sfr_packages
        or case.riv_entries is not None
        or case.riv_conductance is not None
        or case.evt_entries is not None
        or case.reducing_wel_entries is not None
    ):
        return False
    free = (case.active != 0) & (case.fixed == 0)
    if not np.all(case.cell_types[free]) or np.any(
        case.initial[free] <= case.bottoms[free]
    ):
        return False
    if case.drn_entries is not None:
        drains = case.drn_entries
        cells = drains.flat_cells
        return np.array_equal(
            case.initial.ravel()[cells], drains.first_level
        ) and np.any((drains.conductance > 0.0) & (case.source.ravel()[cells] > 0.0))
    if case.drn_conductance is None:
        return False
    mask = case.drn_conductance > 0.0
    return np.array_equal(case.initial[mask], case.drn_elevation[mask]) and np.any(
        case.source[mask] > 0.0
    )


def packed_drain_plane(case, transient):
    """Select packed CUDA when positive recharge opens drains across the plane."""
    if (
        case.active.size < 8192
        or (case.drn_entries is None and case.drn_conductance is None)
        or not directed_plane(case, transient)
    ):
        return False
    free = (case.active != 0) & (case.fixed == 0)
    if np.count_nonzero(free) < 8192 or not np.all(case.source[free] > 0.0):
        return False
    # A sparsely drained regional network has a different conditioning
    # regime. Do not infer coverage from the number of package entries.
    if case.drn_entries is None:
        return bool(np.all(case.drn_conductance[free] > 0.0))
    drains = case.drn_entries
    covered = np.zeros(free.size, dtype=bool)
    covered[drains.flat_cells[drains.conductance > 0.0]] = True
    return bool(np.all(covered[free.ravel()]))
