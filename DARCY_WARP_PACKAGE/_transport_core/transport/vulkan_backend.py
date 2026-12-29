# SPDX-License-Identifier: AGPL-3.0-only
"""Bind the stationary DarcyWarp stencil to a resident Vulkan worker."""
import weakref

import numpy as np


class VulkanTransportBackend:
    name = "vulkan"
    device = "vulkan:0"

    def __init__(self, problem):
        from gpu_execution.transport import Transport

        if problem.storage_dtype != np.float64:
            raise ValueError("Direct Vulkan transport requires float64 storage.")
        self.problem = p = problem
        self.plan = Transport(
            volume=np.where(p.active, p.water_volume, 0.), extraction=p.extraction_rate,
            injection=p.injection_rate * p.injection_concentration,
            loading=p.mass_loading_rate, widths=p.cell_widths, centres=p.centres,
            discharge=p.face_flow, inflow=p.inflow, offset=p.dispersion_offset,
            cell_faces=p.cell_faces, neighbours=p.neighbours, left=p.left, right=p.right,
            axis=p.axis, indptr=p.dispersion_indptr, indices=p.dispersion_indices,
            coefficients=p.dispersion_data,
        )
        self.close = weakref.finalize(self, self.plan.close)

    def reset(self, initial):
        p = self.problem
        values = np.asarray(initial, dtype=np.float64)
        if values.ndim and values.shape != p.shape:
            raise ValueError(f"initial concentration must have shape {p.shape}.")
        self.plan.reset(np.where(p.active, values.ravel(), 0.))
        self.seconds = 0.

    def trial_step(self, dt, *, method, advection, **linear_options):
        if method != "ssprk2":
            raise ValueError("Vulkan transport requires ssprk2.")
        report = self.plan.trial(dt, advection)
        self.seconds += report["seconds"]
        report.update(linear_converged=True, linear_iterations=0, linear_residual=0.,
                      limited_faces=int(report["limited_faces"]))
        return report

    def sample(self, indices):
        return self.plan.sample(indices)

    def accept(self):
        self.plan.accept()

    def to_numpy(self):
        return self.plan.field().reshape(self.problem.shape)
