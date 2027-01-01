# SPDX-License-Identifier: AGPL-3.0-or-later
"""Account for live Newton allocations without reading any numerical fields."""

import warp as wp


class AllocationLedger:
    """Charge intersecting device views only once in registration order."""

    def __init__(self):
        self.spans = []
        self.categories = {}

    def add(self, category, value):
        if isinstance(value, (tuple, list)):
            for item in value:
                self.add(category, item)
            return
        if not isinstance(value, wp.array) or not value.ptr or not value.device.is_cuda:
            return
        # All cross-category views here span contiguous byte ranges. A
        # direction-major transpose can advertise a smaller capacity.
        begin = value.ptr
        end = begin + value.size * wp.types.type_size_in_bytes(value.dtype)
        size = end - begin
        keep = []
        for left, right in self.spans:
            if left > end or right < begin:
                keep.append((left, right))
                continue
            size -= min(end, right) - max(begin, left)
            begin = min(begin, left)
            end = max(end, right)
        keep.append((begin, end))
        self.spans = keep
        self.categories[category] = self.categories.get(category, 0) + size

    def fields(self, category, owner):
        if owner is not None:
            for value in vars(owner).values():
                self.add(category, value)


def cuda_memory(workspace):
    """Record live array bytes separately from CUDA pool and NVML peaks."""
    ledger = AllocationLedger()
    mg = workspace.multigrid
    krylov = workspace.flexible
    for index, level in enumerate(mg.levels):
        ledger.fields(f"level_{index}", level)
    ledger.add("cached_action", mg.action_links)
    ledger.add("cached_action", mg.action_slopes)
    ledger.add("packed_indices", mg.rows)
    ledger.add("packed_indices", mg.slots)
    for name, value in vars(workspace).items():
        if name in ("left", "right", "bottom", "thickness", "fixed", "free", "types", "principal"):
            group = "geometry"
        elif name in ("c0", "q", "dl", "dr", "c"):
            group = "physical_faces"
        elif name in ("_trial_faces", "trial_c", "trial_dr", "trial_dl", "trial_q"):
            group = "trial_faces"
        elif name.startswith(("component", "active_component")):
            group = "connectivity"
        elif name.startswith(("drn", "riv", "ghb", "boundary", "well", "trial_boundary", "previous_ghb")):
            group = "boundaries"
        elif name.startswith(("metrics", "metric_", "certificate", "endpoint_")):
            group = "diagnostics"
        else:
            group = "newton"
        ledger.add(group, value)
    ledger.fields("connectivity", workspace.device_components)
    ledger.fields("relaxation", workspace.relaxation)
    ledger.add("V_additional", getattr(krylov, "V", None))
    ledger.add("Z_additional", getattr(krylov, "correction_basis", None))
    ledger.fields("krylov_scratch", krylov)
    ledger.fields("multigrid", mg)
    result = dict(live_bytes=ledger.categories, total_live_bytes=sum(ledger.categories.values()),
                  physical_rows=workspace.n, free_rows=workspace.free_count,
                  restart=krylov.restart, retained_columns=krylov.retained,
                  reconstructed_columns=krylov.recomputed_columns,
                  borrowed_face_bytes=krylov.borrowed_face_bytes,
                  borrowed_row_bytes=krylov.borrowed_row_bytes)
    if hasattr(wp, "get_mempool_used_mem_high") and wp.is_mempool_enabled(workspace.device):
        result.update(pool_live_bytes=wp.get_mempool_used_mem_current(workspace.device),
                      pool_peak_bytes=wp.get_mempool_used_mem_high(workspace.device))
    return result
