# SPDX-License-Identifier: AGPL-3.0-only
"""Time Warp CPU construction with alternating NumPy and Rust host preparation."""
import argparse
import gc
import json
import os
from statistics import median
from time import perf_counter

import numpy as np

from DARCY_WARP_PACKAGE import create_solver


def fixtures():
    planar = (1000, 1000)
    a = np.ones(planar, dtype=np.int32)
    a[::7, 1:-1:11] = 0
    chd = np.zeros_like(a)
    chd[:, [0, -1]] = 1
    t = np.linspace(5., 50., a.size).reshape(planar)
    inputs = dict(T_field=t, R_field=1.e-4, active=a, bc_mask=chd, bc_values=np.full(planar, 7.))
    shape = (5, 448, 448)
    fixed = np.zeros(shape, dtype=bool)
    fixed[:, :, [0, -1]] = True
    active = np.ones(shape, dtype=bool)
    active[0, ::3, 1:-1:3] = False
    z = np.broadcast_to(np.arange(6., 0., -1.)[:, None, None], (6, 448, 448))
    k = np.linspace(.5, 1.5, active.size).reshape(shape)
    h = np.full(shape, 7.)
    drn = (active & ~fixed).astype(float)
    drn[1:] = 0.
    layers = dict(z_interfaces=z, kx_field=k, ky_field=k, kz_field=k, active=active,
                  bc_mask=fixed, bc_values=h, initial_head=h, rhs=np.zeros(shape),
                  R_field=np.zeros(shape[1:]), drn_conductance=drn, drn_elevation=h+1.)
    return inputs, layers, 1.2 * k


def measure(mode, inputs, layers, replacement):
    os.environ["DARCYWARP_PREP"] = mode
    gc.collect()
    start = perf_counter()
    with create_solver(dim=2, backend="warp", device="cpu", nx=1000, ny=1000, dx=10.) as m:
        m.build_from_fields(**inputs)
        planar = perf_counter() - start
        assert np.isfinite(m.M_inv_wp.numpy()).all()
    start = perf_counter()
    with create_solver(dim=3, backend="warp", device="cpu", nx=448, ny=448, nz=5, dx=2., dy=3.,
                       dz=1., formulation="mf6_6_6_2_npf", implementation="fast") as m:
        m.build_from_layers(**layers)
        built = perf_counter()
        m.update_K_fields(kx_field=replacement, ky_field=replacement, kz_field=replacement)
        updated = perf_counter()
        assert np.isfinite(m._tx_p).all()
    return dict(planar_ms=1.e3 * planar, layered_ms=1.e3 * (built-start), update_k_ms=1.e3 * (updated-built))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    data = fixtures()
    runs = {"numpy": [], "rust": []}
    for mode in runs:
        measure(mode, *data)
    for i in range(args.repeat):
        for mode in (list(runs) if i % 2 == 0 else list(reversed(runs))):
            runs[mode].append(measure(mode, *data))
    result = {mode: {key: median(row[key] for row in rows) for key in rows[0]}
              for mode, rows in runs.items()}
    print(result)
    with open(args.output, "w") as out:
        json.dump(dict(device="cpu", backend="warp", median=result, samples=runs), out, indent=2)
        out.write("\n")
