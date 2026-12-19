# SPDX-License-Identifier: AGPL-3.0-or-later
"""Isolated line sweep comparison on the Hāwea mask with synthetic weights.

The extra kernels are benchmark variants. Each computes the same four sweeps,
including two black solves around the point where the V-cycle would recurse.
Run explicitly, outside the complete simulation timing.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.solvers.npf662_packed import (
    F,
    I,
    _level,
    _RowLinks,
    _solve_lines,
)

w6 = wp.types.vector(length=6, dtype=wp.float64)
w7 = wp.types.vector(length=7, dtype=wp.float64)


@wp.func
def horizontal(x: F, a: _RowLinks, c: w6):
    return c[0] * x[a[0]] + c[1] * x[a[1]] + c[3] * x[a[3]] + c[4] * x[a[4]]


@wp.kernel(enable_backward=False)
def row_blocks(
    starts: I,
    ids: I,
    adj: wp.array(dtype=_RowLinks),
    w: wp.array(dtype=w6),
    inv: F,
    below: F,
    b: F,
    x: F,
    zero: int,
):
    seg = wp.tid()
    start = starts[seg]
    end = starts[seg + 1]
    prior = wp.float64(0.0)
    for k in range(start, end):
        i = ids[k]
        c = w[i]
        rhs = b[i] + c[5] * prior
        if zero == 0:
            rhs += horizontal(x, adj[i], c)
        prior = rhs * inv[i]
        x[i] = prior
    for k in range(end - 2, start - 1, -1):
        i = ids[k]
        prior = x[i] + below[i] * prior
        x[i] = prior


@wp.kernel(enable_backward=False)
def row_flat(
    starts: I,
    ids: I,
    adj: wp.array(dtype=_RowLinks),
    w: wp.array(dtype=w6),
    inv: F,
    below: F,
    b: F,
    x: F,
    zero: int,
):
    prior = wp.float64(0.0)
    for k in range(ids.shape[0]):
        i = ids[k]
        c = w[i]
        rhs = b[i] + c[5] * prior
        if zero == 0:
            rhs += horizontal(x, adj[i], c)
        prior = rhs * inv[i]
        x[i] = prior
    prior = wp.float64(0.0)
    for k in range(ids.shape[0] - 1, -1, -1):
        i = ids[k]
        prior = x[i] + below[i] * prior
        x[i] = prior


@wp.kernel(enable_backward=False)
def line_flat(
    starts: I,
    ids: I,
    adj: wp.array(dtype=wp.vec4i),
    w: wp.array(dtype=w7),
    inv: F,
    below: F,
    b: F,
    x: F,
    zero: int,
):
    prior = wp.float64(0.0)
    for k in range(ids.shape[0]):
        i = ids[k]
        c = w[k]
        rhs = b[i] + c[4] * prior
        if zero == 0:
            a = adj[k]
            rhs += c[0] * x[a[0]] + c[1] * x[a[1]] + c[2] * x[a[2]] + c[3] * x[a[3]]
        prior = rhs * c[5]
        x[i] = prior
    prior = wp.float64(0.0)
    for k in range(ids.shape[0] - 1, -1, -1):
        i = ids[k]
        prior = x[i] + w[k][6] * prior
        x[i] = prior


@wp.kernel(enable_backward=False)
def line_blocks(
    starts: I,
    ids: I,
    adj: wp.array(dtype=wp.vec4i),
    w: wp.array(dtype=w7),
    inv: F,
    below: F,
    b: F,
    x: F,
    zero: int,
):
    seg = wp.tid()
    start = starts[seg]
    end = starts[seg + 1]
    prior = wp.float64(0.0)
    for k in range(start, end):
        i = ids[k]
        c = w[k]
        rhs = b[i] + c[4] * prior
        if zero == 0:
            a = adj[k]
            rhs += c[0] * x[a[0]] + c[1] * x[a[1]] + c[2] * x[a[2]] + c[3] * x[a[3]]
        prior = rhs * c[5]
        x[i] = prior
    for k in range(end - 2, start - 1, -1):
        i = ids[k]
        prior = x[i] + w[k][6] * prior
        x[i] = prior


def run(out):
    wp.init()

    active = np.load(Path(__file__).resolve().parents[1] / "results/states/active.npy")
    rows = np.flatnonzero(active)
    slots = np.full(active.size, -1, dtype=np.int32)
    slots[rows] = np.arange(len(rows))
    level = _level(active.shape, rows, slots, "cpu", False, True)
    rng = np.random.default_rng(179)
    n = len(rows)
    adj = level.adj.numpy()
    weights = rng.uniform(0.0, 1.0, (n, 6)) * (adj != np.arange(n)[:, None])
    inv = np.ones(n) * 0.12
    below = inv * weights[:, 2]
    for buf, x in [
        (level.inv, inv),
        (level.weights, weights),
        (level.below, below),
        (level.b, rng.normal(size=n)),
    ]:
        buf.assign(x)
    refs = []

    def commands(kernel):
        wd = []
        for ids, starts in (
            (level.red, level.red_starts),
            (level.black, level.black_starts),
        ):
            if kernel == _solve_lines:
                a, w = level.adj, level.weights
            elif kernel in [line_flat, line_blocks]:
                v = ids.numpy()
                a = wp.array(
                    np.ascontiguousarray(adj[v][:, [0, 1, 3, 4]]),
                    device="cpu",
                    dtype=wp.vec4i,
                )
                w = wp.array(
                    np.ascontiguousarray(
                        np.c_[weights[:, [0, 1, 3, 4, 5]], inv, below][v]
                    ),
                    device="cpu",
                    dtype=w7,
                )
            else:
                a, w = level.adj.view(_RowLinks), level.weights.view(w6)
            size = 1 if kernel in (line_flat, row_flat) else starts.size - 1
            args = [starts, ids, a, w, level.inv, level.below, level.b, level.x]
            refs.append(args)
            wd.append((size, args))

        def sweep():
            for color, z in [(0, 1), (1, 0), (1, 0), (0, 0)]:
                size, params = wd[color]
                wp.launch(kernel, dim=size, inputs=[*params, z], device="cpu")

        level.x.zero_()
        sweep()
        with wp.ScopedCapture(device="cpu") as cap:
            for _ in range(50):
                sweep()
        return cap.graph

    kernels = [_solve_lines, row_blocks, row_flat, line_blocks, line_flat]
    graphs = {k.func.__name__: commands(k) for k in kernels}
    expected = None
    results = {k: [] for k in graphs}
    for rnd in range(10):
        for k in rng.permutation(list(graphs)):
            level.x.zero_()
            start = time.process_time()
            wp.capture_launch(graphs[k])
            elapsed = (time.process_time() - start) / 50 * 1.0e6
            if rnd:
                results[k].append(elapsed)
            v = level.x.numpy().copy()
            if expected is None:
                expected = v
            np.testing.assert_array_equal(v, expected)
    print({k: np.median(x).item() for k, x in results.items()})
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out)
