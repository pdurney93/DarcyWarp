# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare native DIS forward, JVP, VJP and repeated conductivity updates.

Invoke as python -m working_tests.benchmark_native_calibration DEVICE RESULT.npz
in the DarcyWarp checkout. Keep devices sequential. Use the bundled 100 m fit
or supply the original 250 m archive. The first evaluation warms every action.
"""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from .benchmark_npf_canterbury import build, bundled_inputs, inputs, NPFLinearization


def evaluate(model, data, k, dk, op, change, profile, acceptance):
    started = perf_counter()
    if op is not None:
        updated = k + change*dk
        model.update_K_fields(kx_field=updated, ky_field=updated, kz_field=updated)
    options = dict(npf_final_relative_tolerance=1.e-11, acceptance_mode=acceptance)
    vulkan = profile == "vulkan"
    if vulkan:
        options["npf_vulkan_calibration"] = True
    elif profile == "rust":
        options.update(linear_tolerance=1.e-12, max_cycles=800)
    elif profile != "auto":
        options.update(npf_layout=profile, krylov_restart=10)
    solve_started = perf_counter()
    h, info = model.solve(**options)
    solved = perf_counter()
    assert info["converged"]
    if acceptance == "independent":
        assert info["independent_acceptance"]["independent_accepted"]
    if op is None:
        controls = {} if profile in ("rust", "vulkan") else dict(rtol=1.e-12)
        op = NPFLinearization(model, **controls)
    else:
        op.refresh(conductivity_changed=True)
    bound = perf_counter()
    cells = data["obs_i"], data["obs_j"]
    residual = (h[0][cells]-data["obs"])/data["sigma"]
    cost = float(.5 * residual @ residual)
    forcing = np.zeros_like(h)
    np.add.at(forcing[0], cells, residual/data["sigma"])
    start_reverse = perf_counter()
    grad = op.vjp(forcing, fields=("conductivity", "source", "ghb_conductance"))
    reverse = perf_counter()
    reverse_info = op.diagnostics.copy()
    direction = np.repeat(dk[..., None], 3, axis=-1)
    start_tangent = perf_counter()
    tangent = op.jvp(dict(conductivity=direction))
    end = perf_counter()
    tangent_info = op.diagnostics.copy()
    product = float(np.sum(grad["conductivity"] * direction))
    check = float(np.sum(tangent * forcing))
    error = abs(check-product)/max(abs(product), abs(check), 1.e-30)
    assert error < 1.e-7, (product, check)
    summary = dict(change=change, objective=cost, gradient_dot=product, duality_error=error,
                   update_s=solve_started-started, setup_s=info["numerical_setup_seconds"],
                   worker_input_bytes=info.get("worker_input_bytes"), worker_expanded_bytes=info.get("worker_expanded_bytes"),
                   worker_send_s=info.get("worker_send_seconds"),
                   solve_s=info["seconds"], readback_s=info.get("solution_retrieval_seconds"),
                   audit_s=info["independent_acceptance_seconds"], forward_wall_s=solved-solve_started,
                   bind_s=bound-solved, objective_gradient_wall_s=reverse-started,
                   reverse_s=reverse-start_reverse, tangent_s=end-start_tangent,
                   reverse_solver_s=reverse_info.get("seconds"), tangent_solver_s=tangent_info.get("seconds"),
                   reverse_iterations=reverse_info["iterations"], tangent_iterations=tangent_info["iterations"],
                   outer=info["outer_iterations"], krylov=info["krylov_iterations"],
                   recovery=info.get("sparse_recovery_solves", 0), layout=info.get("npf_layout", "packed"),
                   relative_imbalance=info["physical_acceptance"]["relative_cell_imbalance"],
                   peak_device_bytes=info.get("peak_device_bytes"), reused=info.get("workspace_reused"))
    return op, summary, dict(head=h, tangent=tangent, **grad)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("rust", "auto", "dense", "packed", "vulkan"))
    parser.add_argument("result", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--acceptance", choices=("device", "independent"), default="device")
    args = parser.parse_args()
    profile = args.profile
    device = dict(rust="cpu", vulkan="vulkan:0").get(profile, "cuda:0")
    start = perf_counter()
    data = inputs(args.archive) if args.archive else bundled_inputs()
    decoded = perf_counter()
    model, k, thickness, build_time = build(data, device, rust=profile == "rust")
    dt = np.nan_to_num(data["transmissivity"].astype(float)) * np.random.default_rng(2026).normal(size=thickness.shape)
    dk = np.where(data["active"] > 0, dt/thickness, 0.)[None]
    rows = []
    op = None
    step = 1.e-4
    try:
        for change in (0., step, -step, 0.):
            op, row, arrays = evaluate(model, data, k, dk, op, change, profile, args.acceptance)
            rows.append(row)
    finally:
        if op is not None:
            op.close()
        model.close()
    difference = (rows[1]["objective"]-rows[2]["objective"])/(2.*step)
    error = abs(difference-rows[-1]["gradient_dot"])/abs(difference)
    assert error < 1.e-5, (difference, error)
    result = dict(profile=profile, acceptance=args.acceptance, load_s=decoded-start, build_s=build_time, warmup=rows[0],
                  evaluations=rows[1:], fd_relative_error=error,
                  process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    np.savez(args.result, **arrays)
    args.result.with_suffix(".json").write_text(json.dumps(result, indent=2, default=float)+"\n")
    print(json.dumps(result["evaluations"][-1], default=float))


if __name__ == "__main__":
    main()
