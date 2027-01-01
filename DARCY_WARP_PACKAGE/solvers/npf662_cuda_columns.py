# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bound correction storage on CUDA without changing the restart dimension."""

import os

import warp as wp


def retained_columns(work, preconditioner):
    """Keep all columns that fit and allow one output column for reconstruction."""
    restart = work.restart
    if (work.cpu or not work.packed_forward or work.ims or work.mixed_corrections
            or not work.compact or getattr(work.owner, "dis_rows", None) is None
            or not getattr(preconditioner, "packed", False) or preconditioner.lines
            or not work.owner.fgmres_graphs or not wp.is_conditional_graph_supported()):
        return restart
    requested = os.getenv("DW_CUDA_Z_COLUMNS")
    if requested is not None:
        if not requested.isdecimal() or int(requested) > restart:
            raise ValueError("DW_CUDA_Z_COLUMNS must be between zero and the restart length")
        return int(requested)
    # A single query before capture. Leave headroom for the graph executable,
    # acceptance scratch and the other clients of a display adapter.
    available = wp.get_device(work.device).free_memory - (320 << 20)
    slots = available // (8 * work.vector_size)
    return restart if slots >= restart else max(0, slots - 1)


@wp.kernel(enable_backward=False)
def retained_update(delta: wp.array(dtype=wp.float64), basis: wp.array2d(dtype=wp.float64),
                    weights: wp.array(dtype=wp.float64), columns: wp.array(dtype=wp.int32),
                    count: int):
    i = wp.tid()
    value = delta[i]
    for col in range(wp.min(count, columns[0])):
        value += weights[col] * basis[col, i]
    delta[i] = value


@wp.kernel(enable_backward=False)
def select_column(columns: wp.array(dtype=wp.int32), flag: wp.array(dtype=wp.int32), column: int):
    flag[0] = int(column < columns[0])


@wp.kernel(enable_backward=False)
def apply_column(delta: wp.array(dtype=wp.float64), direction: wp.array(dtype=wp.float64),
                 weights: wp.array(dtype=wp.float64), column: int):
    i = wp.tid()
    delta[i] = delta[i] + weights[column] * direction[i]
