# SPDX-License-Identifier: AGPL-3.0-or-later
"""Benchmark-only ablation. Use vector loads in one compact CPU projection."""

from unittest.mock import patch

import warp as wp


@wp.kernel(enable_backward=False)
def grouped_cpu(
    w: wp.array(dtype=wp.vec4d),
    basis: wp.array(dtype=wp.vec4d),
    following: wp.array(dtype=wp.vec4d),
    scalar: wp.array(dtype=wp.float64),
    column: wp.array(dtype=wp.float64),
    row: int,
    norm: bool,
    accumulate: bool,
    partials: wp.array(dtype=wp.float64),
):
    # Preserve the scalar reduction order within every 256-row block.
    block = wp.tid()
    first = block * 64
    coefficient = scalar[0]
    total = wp.float64(0.0)
    for i in range(first, wp.min(first + 64, w.shape[0])):
        value = w[i] - coefficient * basis[i]
        other = following[i]
        if norm:
            other = value
        p = wp.cw_mul(value, other)
        total += p[0]
        total += p[1]
        total += p[2]
        total += p[3]
        w[i] = value
    partials[block] = total
    if block == 0:
        if accumulate:
            column[row] += coefficient
        else:
            column[row] = coefficient


def groups(a):
    assert a.device.is_cpu and a.is_contiguous and a.dtype == wp.float64
    assert a.size == 32436 and a.ptr % 32 == 0
    return wp.array(ptr=a.ptr, dtype=wp.vec4d, shape=(a.size // 4,), device="cpu")


def install(stack, fg):
    original = fg._launch_kernel
    views = {}

    def view(a):
        if a.ptr not in views:
            views[a.ptr] = groups(a)
        return views[a.ptr]

    def intercept(kernel, dim, inputs, **opts):
        if kernel is fg.project_and_dot:
            w, b, v, mask, alpha, h, row, norm, add, out, span, lanes = inputs
            assert mask.size == 0 and span == 256 and lanes == 1
            inputs = [view(w), view(b), view(v), alpha, h, row, norm, add, out]
            kernel = grouped_cpu
        return original(kernel=kernel, dim=dim, inputs=inputs, **opts)

    stack.enter_context(patch.object(fg, "_launch_kernel", intercept))
