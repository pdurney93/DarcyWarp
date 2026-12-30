# SPDX-License-Identifier: AGPL-3.0-only
"""Bind DarcyWarp transport stencils to a resident Vulkan worker."""
from copy import copy
import weakref

import numpy as np


class VulkanTransportBackend:
    name = "vulkan"
    device = "vulkan:0"

    def __init__(self, problem, *, transient=False, restart=0):
        from gpu_execution.transport import Transport

        if problem.storage_dtype != np.float64:
            raise ValueError("Direct Vulkan transport requires float64 storage.")
        self.problem = p = problem
        self.seconds = 0.
        self.fixed_implicit = not transient and restart > 0
        self.plan = Transport(
            volume=p.active.astype(float) if transient or restart else np.where(p.active, p.water_volume, 0.),
            extraction=p.extraction_rate,
            injection=p.injection_rate * p.injection_concentration,
            loading=p.mass_loading_rate, widths=p.cell_widths, centres=p.centres,
            discharge=p.face_flow, inflow=p.inflow, offset=p.dispersion_offset,
            cell_faces=p.cell_faces, neighbours=p.neighbours, left=p.left, right=p.right,
            axis=p.axis, indptr=p.dispersion_indptr, indices=p.dispersion_indices,
            coefficients=p.dispersion_data, transient=transient or self.fixed_implicit, restart=restart,
        )
        self.close = weakref.finalize(self, self.plan.close)

    def reset(self, initial):
        p = self.problem
        values = np.asarray(initial, dtype=np.float64)
        if values.ndim and values.shape != p.shape:
            raise ValueError(f"initial concentration must have shape {p.shape}.")
        values = np.where(p.active, values.ravel(), 0.)
        self.plan.reset(values, mass=p.water_volume*values if self.fixed_implicit else None)
        if self.fixed_implicit:
            self.plan.endpoint(p.water_volume, p.dispersion_offset, p.dispersion_data, fixed=True)
        self.seconds = 0.

    def trial_step(self, dt, *, method, advection, **linear_options):
        linear_options.pop("restart", None)
        report = self.plan.trial(dt, advection, implicit=method == "backward_euler", **linear_options)
        self.seconds += report["seconds"]
        report["limited_faces"] = int(report["limited_faces"])
        return report

    def sample(self, indices):
        return self.plan.sample(indices)

    def accept(self):
        self.plan.accept()

    def to_numpy(self):
        return self.plan.field().reshape(self.problem.shape)


class VulkanTransientTransportBackend:
    """Retain the accepted concentration and mass in the shared transport plan."""

    name = "vulkan"
    device = "vulkan:0"

    def __init__(self, problem, *, restart, implicit):
        if problem.storage_dtype != np.float64:
            raise ValueError("Direct Vulkan transport requires float64 storage.")
        self.problem = problem
        self.restart = restart
        self.implicit = implicit
        self.water = problem.water_volume
        self.worker = None
        self.pending = None

    def reset(self, initial, *, retained_mass):
        p = self.problem
        retained = np.broadcast_to(np.asarray(retained_mass, dtype=float), p.shape).reshape(-1)
        if np.any(~np.isfinite(retained)) or np.any(retained < 0.):
            raise ValueError("retained_mass must be finite and nonnegative.")
        if np.any(retained[~(p.active & (p.water_volume == 0.))] != 0.):
            raise ValueError("retained_mass is allowed only in active, initially dry cells.")
        values = np.asarray(initial, dtype=float)
        if values.ndim and values.shape != p.shape:
            raise ValueError(f"initial concentration must have shape {p.shape}.")
        values = np.where(p.active, values.ravel(), 0.)
        if np.any(values < 0.) or not np.isfinite(values).all():
            raise ValueError("initial concentration must be finite and nonnegative.")
        self.initial_mass = values*p.water_volume + retained
        values[p.water_volume == 0.] = 0.
        self.initial = values
        self.worker = None
        self.water = p.water_volume
        self.pending = None
        self.forcing = None
        self._normal = None

    def checkpoint(self):
        saved = self.worker.plan.checkpoint() if self.worker is not None else None
        return self.worker, saved, self.water

    def restore(self, saved):
        worker, slot, water = saved
        if worker is not None:
            worker.plan.restore(slot)
        self.worker = worker
        self.water = water
        self.forcing = None
        self._normal = None
        self.pending = None

    def sample(self, indices):
        if self.worker is None:
            return self.initial[indices].copy()
        return self.worker.sample(indices)

    def _state(self):
        if self.worker is None:
            return self.initial.copy(), self.initial_mass.copy()
        return self.worker.plan.field(), self.worker.plan.inventory()

    def snapshot(self):
        values, mass = self._state()
        shape = self.problem.shape
        return dict(concentration=values.reshape(shape), water_volume=self.water.reshape(shape).copy(),
                    solute_mass=mass.reshape(shape), retained_mass=np.where(self.water == 0., mass, 0.).reshape(shape))

    def prepare_step(self, start_problem, end_problem):
        start, end = start_problem, end_problem
        self.pending = None
        if not np.array_equal(self.water, start.water_volume):
            raise ValueError("Trial start water differs from the accepted water volume.")
        implicit = self.implicit or np.any(start.active & ((start.water_volume == 0.) != (end.water_volume == 0.)))
        # Backward Euler uses only the endpoint stencil, even for a changing wet mask.
        if implicit:
            stencil = end
        else:
            previous = self.worker.problem if self.worker is not None else None
            start, end = _align_stages(start, end, previous)
            stencil = start
        if (self.worker is None or not _same_stencil(self.worker.problem, stencil)
                or (implicit and not self.worker.plan.restart)):
            # Geometry is fixed by the solver. A new dispersion sparsity pattern
            # requires a new plan. Prior checkpoints retain their original plan.
            values, mass = self._state()
            worker = VulkanTransportBackend(stencil, transient=True, restart=self.restart if implicit else 0)
            worker.plan.reset(values, mass=mass)
            self.worker = worker
            self._normal = None
            self.forcing = stencil
        fields = ("extraction_rate", "injection_rate", "injection_concentration",
                  "mass_loading_rate", "face_flow", "inflow")
        if self.forcing is None or any(not np.array_equal(getattr(self.forcing, key), getattr(start, key))
                                       for key in fields):
            self.worker.plan.forcing(start.extraction_rate, start.injection_rate*start.injection_concentration,
                                     start.mass_loading_rate, start.face_flow, start.inflow)
            self.forcing = start
        plan = self.worker.plan
        normal = getattr(start, "_normal_stencil", None)
        prior, self._normal = self._normal, None
        if (normal is not None and normal is end._normal_stencil and plan.n >= 2
                and plan.settings.get("proportional_dispersion") and normal.coefficients.size == plan.terms
                and np.all(end.water_volume > 0.)):
            bind = None if prior is normal else (normal.offset, normal.coefficients)
            plan.proportional(end.water_volume, start._normal_scale, end._normal_scale, reference=bind)
            self._normal = normal
        else:
            endpoint = (end.water_volume, end.dispersion_offset, end.dispersion_data)
            if implicit:
                plan.endpoint(*endpoint)
            else:
                plan.stage((start.water_volume, start.dispersion_offset, start.dispersion_data), endpoint)
        self.pending = end.water_volume

    def trial_step(self, dt, **options):
        if self.pending is None:
            raise RuntimeError("prepare_step must precede a transient trial.")
        report = self.worker.trial_step(dt, **options)
        report.update(water_before=float(self.water.sum()), water_after=float(self.pending.sum()))
        return report

    def accept(self):
        if self.pending is None:
            raise RuntimeError("No transient trial pending")
        self.worker.accept()
        self.water = self.pending
        self.pending = None


def _same_stencil(first, second):
    return (np.array_equal(first.dispersion_indptr, second.dispersion_indptr)
            and np.array_equal(first.dispersion_indices, second.dispersion_indices))


def _dispersion_keys(stage):
    # Native CSR columns are sorted and unique per face. Encode each
    # (face, cell) pair once, with enough range for two int32 indices.
    rows = np.repeat(np.arange(stage.n_faces, dtype=np.int64), np.diff(stage.dispersion_indptr))
    return rows * stage.size + stage.dispersion_indices


def _align_stages(start, end, previous):
    """Share one stencil across SSPRK stages, without changing either operator."""
    if _same_stencil(start, end) and (previous is None or _same_stencil(previous, start)):
        return start, end
    first = _dispersion_keys(start)
    second = _dispersion_keys(end)
    keys = np.union1d(first, second)
    if previous is not None:
        # A zero coefficient can reappear on the next substep. Keep the
        # resident plan whenever the previous stencil covers both stages.
        keys = np.union1d(keys, _dispersion_keys(previous))
    if keys.size >= np.iinfo(np.int32).max:
        raise ValueError("Combined dispersion stencil exceeds int32 range.")
    rows, columns = np.divmod(keys, start.size)
    ptr = np.empty(start.n_faces+1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(np.bincount(rows, minlength=start.n_faces), out=ptr[1:])
    indices = columns.astype(np.int32)

    def aligned(stage, entries):
        if entries.size == keys.size:
            return stage
        result = copy(stage)
        result.dispersion_indptr = ptr
        result.dispersion_indices = indices
        result.dispersion_data = np.zeros(keys.size)
        result.dispersion_data[np.searchsorted(keys, entries)] = stage.dispersion_data
        return result

    return aligned(start, first), aligned(end, second)
