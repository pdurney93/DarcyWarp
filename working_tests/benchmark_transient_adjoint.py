# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure tangent and transpose actions on an accepted native trajectory.

Run one profile at a time with python -m working_tests.benchmark_transient_adjoint
PROFILE OUTPUT.npz. Warm samples reuse the same physical trajectory.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
from .benchmark_resident_models import transient_inputs
from .validate_npf662_confined import make_gpu_model


def build(case, profile):
    if profile != "rust":
        return make_gpu_model(case=case, device="cuda:0" if profile == "cuda" else "vulkan:0")
    from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D
    nz, ny, nx = case.active.shape
    model = RustDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=case.dx, dy=case.dy, dz=case.dz,
                             device="cpu", threads=1, formulation="mf6_6_6_2_npf")
    model.build_from_K_fields(kx_field=case.kx, ky_field=case.ky, kz_field=case.kz, active=case.active,
                              bc_mask=case.fixed, bc_values=case.values, rhs=case.source,
                              initial_head=case.initial, top_elevation=10.)
    return model


def forward(model, case, profile, options):
    if profile == "vulkan":
        heads, info = model.solve_transient_npf(**options, npf_vulkan_calibration=True)
        return heads, info["periods"], NPFLinearization(model), []
    controls = dict(options)
    steps = controls.pop("dt")
    factors = controls.pop("source_factors")
    previous = controls.pop("head_prev")
    if profile == "rust":
        controls.pop("top_elevation")
        controls.update(acceptance_mode="native", linear_tolerance=1.e-12, max_cycles=800)
    else:
        controls.update(npf_layout="packed", npf_device_native=True)
    heads, reports, checkpoints = [], [], []
    op = None
    for dt, factor in zip(steps, factors, strict=True):
        model.update_initial_head(previous)
        model.update_rhs(case.source*factor)
        previous, info = model.solve(**controls, transient=True, dt=dt, head_prev=previous)
        if op is None:
            op = NPFLinearization(model, rtol=1.e-12) if profile == "cuda" else NPFLinearization(model)
        else:
            op.refresh(conductivity_changed=False)
        heads.append(previous)
        reports.append(info)
        checkpoints.append(op.checkpoint())
    return np.stack(heads), reports, op, checkpoints


def actions(op, checkpoints, dk, seed):
    start = perf_counter()
    if checkpoints:
        previous = np.zeros_like(seed[0])
        gradients = np.zeros_like(dk)
        reverse_iterations = 0
        for index in reversed(range(len(checkpoints))):
            op.restore(checkpoints[index])
            values = op.vjp(seed[index]+previous, fields=("conductivity", "previous"))
            gradients += values["conductivity"]
            previous = values["previous"]
            reverse_iterations += op.diagnostics["iterations"]
    else:
        gradients = op.vjp(seed, fields=("conductivity",))["conductivity"]
        reverse_iterations = op.diagnostics["iterations"]
    reverse = perf_counter()
    if checkpoints:
        previous = np.zeros_like(seed[0])
        tangent = np.empty_like(seed)
        tangent_iterations = 0
        for index, snapshot in enumerate(checkpoints):
            op.restore(snapshot)
            previous = op.jvp(dict(conductivity=dk, previous=previous))
            tangent[index] = previous
            tangent_iterations += op.diagnostics["iterations"]
    else:
        tangent = op.jvp(dict(conductivity=dk))
        tangent_iterations = op.diagnostics["iterations"]
    end = perf_counter()
    lhs = float(np.vdot(seed, tangent))
    rhs = float(np.vdot(gradients, dk))
    np.testing.assert_allclose(lhs, rhs, atol=1.e-9, rtol=1.e-7)
    return dict(tangent_s=end-reverse, reverse_s=reverse-start, tangent_iterations=tangent_iterations,
                reverse_iterations=reverse_iterations, duality_error=abs(lhs-rhs), product=rhs), tangent, gradients


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("cuda", "rust", "vulkan"))
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    case, options = transient_inputs(False, "device")
    rng = np.random.default_rng(708)
    dk = np.stack((case.kx, case.ky, case.kz), axis=-1)*rng.normal(size=(*case.active.shape, 1))
    with build(case, args.profile) as model:
        built = perf_counter()
        heads, periods, op, checkpoints = forward(model, case, args.profile, options)
        prepared = perf_counter()
        try:
            if not all(r["converged"] for r in periods):
                raise RuntimeError("Unconverged trajectory")
            seed = np.zeros_like(heads)
            seed[:, :, ::13, ::17] = rng.normal(size=seed[:, :, ::13, ::17].shape)
            seed[:, case.active == 0] = 0.
            rows = []
            for _ in range(4):
                row, tangent, gradient = actions(op, checkpoints, dk, seed)
                rows.append(row)
        finally:
            op.close()
    stats = dict(profile=args.profile, derivative_rtol=1.e-12, shape=case.active.shape, model_s=built-start,
                 forward_and_bind_s=prepared-built, cold=rows[0], warm=rows[1:],
                 python_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for key in ("seconds", "numerical_setup_seconds", "solution_retrieval_seconds",
                "independent_acceptance_seconds", "outer_iterations", "krylov_iterations", "sparse_recovery_solves"):
        stats[key] = sum(r.get(key) or 0 for r in periods)
    print(json.dumps(stats))
    np.savez(args.result, heads=heads, tangent=tangent, gradient=gradient, summary=json.dumps(stats))


if __name__ == "__main__":
    main()
