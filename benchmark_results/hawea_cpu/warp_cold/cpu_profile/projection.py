# SPDX-License-Identifier: AGPL-3.0-or-later
"""Isolate one Hāwea-sized MGS projection. No model inputs or solver modifications."""

import argparse
import ctypes as ct
import json
import time
from pathlib import Path

import numpy as np
import warp as wp
from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import project_and_dot

from grouped import grouped_cpu, groups


@wp.kernel(enable_backward=False)
def packed_cpu(
    w: wp.array(dtype=wp.float64),
    basis: wp.array(dtype=wp.float64),
    following: wp.array(dtype=wp.float64),
    scalar: wp.array(dtype=wp.float64),
    column: wp.array(dtype=wp.float64),
    partials: wp.array(dtype=wp.float64),
):
    block = wp.tid()
    first = block * 256
    coefficient = scalar[0]
    total = wp.float64(0.0)
    for i in range(first, wp.min(first + 256, w.shape[0])):
        value = w[i] - coefficient * basis[i]
        total += value * following[i]
        w[i] = value
    partials[block] = total
    if block == 0:
        column[0] = coefficient


def run(library, output):
    wp.init()
    seed, n, reps, rounds = 2508, 32436, 256, 11
    rng = np.random.default_rng(seed)
    blocks = (n + 255) // 256
    initial = rng.normal(size=n)

    def array(x):
        return wp.array(np.asarray(x, dtype=np.float64), device="cpu")

    w = array(initial)
    v, following = array(rng.normal(size=n)), array(rng.normal(size=n))
    alpha, column, partials = array([0.0001275]), array([0.0]), array(np.zeros(blocks))
    free = wp.empty(0, dtype=wp.int32, device="cpu")
    params = [w, v, following, alpha, column, partials]
    generic = [w, v, following, free, alpha, column, 0, False, False, partials, 256, 1]
    assert n % 4 == 0
    vector_args = [groups(a) for a in params[:3]] + [
        alpha,
        column,
        0,
        False,
        False,
        partials,
    ]

    def loop(kernel, args):
        for _ in range(reps):
            wp.launch(kernel, dim=blocks, inputs=args, device="cpu", block_dim=256)

    def capture(kernel, args):
        wp.launch(kernel, dim=blocks, inputs=args, device="cpu", block_dim=256)
        with wp.ScopedCapture(device="cpu") as cap:
            loop(kernel, args)
        return lambda: wp.capture_launch(cap.graph)

    lib = ct.CDLL(str(library.resolve()))
    lib.run.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 2
    lib.run.restype = None
    pointers = [a.ptr for a in params]
    methods = {
        "warp_generic_graph": capture(project_and_dot, generic),
        "warp_generic_eager": lambda: loop(project_and_dot, generic),
        "warp_packed_graph": capture(packed_cpu, params),
        "warp_grouped_graph": capture(grouped_cpu, vector_args),
        "c_contiguous": lambda: lib.run(*pointers, n, reps),
    }
    expected = None
    stats = {name: [] for name in methods}
    for round_no in range(rounds + 1):
        for key in rng.permutation(list(methods)):
            method = methods[key]
            w.assign(initial)
            column.fill_(np.nan)
            partials.fill_(np.nan)
            start = time.process_time_ns()
            method()
            elapsed = (time.process_time_ns() - start) / (reps * 1000.0)
            if round_no:
                stats[key].append(elapsed)
            arrays = [a.numpy() for a in (w, column, partials)]
            assert all(np.isfinite(x).all() for x in arrays)
            bits = [x.tobytes() for x in arrays]
            if expected is None:
                expected = bits
            assert bits == expected, key
    result = {
        "seed": seed,
        "rows": n,
        "block_length": 256,
        "repetitions": reps,
        "rounds": rounds,
        "bitwise_equal": True,
        "median_us": {k: float(np.median(v)) for k, v in stats.items()},
        "us_per_projection": stats,
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["median_us"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.library, args.out)
