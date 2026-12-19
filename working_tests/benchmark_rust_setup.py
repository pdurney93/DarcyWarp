# SPDX-License-Identifier: AGPL-3.0-only
"""Time model preparation, stress replacement and a zero-iteration solve separately."""

import argparse
import gc
import json
import platform
from time import perf_counter

import numpy as np

from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D


def run(size, repeat):
    shape = (5, size, size)
    fixed = np.zeros(shape, bool)
    fixed[:, :, [0, -1]] = True
    active = np.ones(shape, bool)
    active[0, ::3, 1:-1:3] = False
    z = np.broadcast_to(np.arange(6.0, 0.0, -1.0)[:, None, None], (6, size, size))
    k = np.linspace(0.5, 1.5, active.size).reshape(shape)
    head = np.full(shape, 7.0)
    rhs = np.zeros(shape)
    drn = (active & ~fixed).astype(float)
    drn[1:] = 0.0
    recharge = np.zeros(shape[1:])

    def build():
        solver = RustDarcySolver3D(nx=size, ny=size, nz=5, dx=2.0, dy=3.0)
        solver.build_from_layers(
            z_interfaces=z,
            kx_field=k,
            ky_field=k,
            kz_field=k,
            active=active,
            bc_mask=fixed,
            bc_values=head,
            initial_head=head,
            rhs=rhs,
            R_field=recharge,
            drn_conductance=drn,
            drn_elevation=head + 1,
        )
        return solver

    solver = build()

    def update():
        solver.update_rhs(rhs=rhs)
        solver.update_initial_head(initial_head=head)
        solver.update_recharge(R_field=recharge)

    def solve():
        h, info = solver.solve(acceptance_mode="native")
        assert info["converged"] and info["krylov_iterations"] == 0
        return h

    def measure(f):
        f()
        samples = []
        for _ in range(repeat):
            gc.collect()
            t = perf_counter()
            result = f()
            samples.append(1e3 * (perf_counter() - t))
            del result
        return {"median_ms": float(np.median(samples)), "samples_ms": samples}

    np.testing.assert_array_equal(solve()[active], head[active])
    return {
        "shape": shape,
        "threads": 1,
        "active": int(active.sum()),
        "drains": int(drn.sum()),
        "python": platform.python_version(),
        "build": measure(build),
        "update_rhs_head_recharge": measure(update),
        "native_zero_iteration_solve": measure(solve),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", default=128, type=int)
    parser.add_argument("--repeat", default=11, type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.output, "w") as out:
        json.dump(run(args.size, args.repeat), out, indent=2)
        out.write("\n")
