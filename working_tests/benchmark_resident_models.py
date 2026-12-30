# SPDX-License-Identifier: AGPL-3.0-or-later
"""Matched native transient and solute runs. Execute one GPU profile at a time."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np


def transient_inputs(large, acceptance):
    from .validate_npf662_confined import make_case

    shape = (3, 385, 513) if large else (3, 161, 257)
    case = make_case(shape=shape, spacing=(2., 3., 1.), variant="masked",
                     end_heads=(9.9, 9.4), contrast=(-1., 1.), source=-.02, seed=561,
                     layer_kz=(.1, .2, 3.))
    case.initial[:] = 9.65
    case.initial[case.fixed != 0] = case.values[case.fixed != 0]
    types = np.zeros(shape, dtype=np.int32)
    types[0] = 1
    options = dict(npf_final_relative_tolerance=1.e-11, acceptance_mode=acceptance,
                   unconfined=True, npf_cell_type=types, top_elevation=10., ss=1.e-5, sy=.15,
                   head_prev=case.initial, dt=[.5, 1., 2., .75], source_factors=[1., 1.5, .25, 1.])
    return case, options


def transient(profile, large, acceptance):
    from .validate_npf662_confined import make_gpu_model
    from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls

    start = perf_counter()
    case, options = transient_inputs(large, acceptance)
    shape = case.active.shape
    if profile == "packed":
        options["npf_layout"] = profile
    if profile == "mixed":
        options["npf_kcycle_controls"] = NPF662KCycleControls(
            levels=5, cached_line_factors=True, device_hierarchy_build=True,
            coarse_sweeps=2, preconditioner_precision="float32", use_cuda_graph=True)
    device = "vulkan:0" if profile == "vulkan" else "cuda:0"
    with make_gpu_model(case=case, device=device) as model:
        prep = perf_counter() - start
        for trial in range(2):
            t = perf_counter()
            heads, info = model.solve_transient_npf(**options)
            elapsed = perf_counter() - t
            rows = info["periods"]
            if not info["converged"] or len(rows) != 4:
                raise RuntimeError(rows[-1].get("stop_reason"))
            if acceptance == "independent":
                assert all(r["independent_audit_performed"] for r in rows)
            if not trial:
                cold = elapsed
    stats = dict(acceptance=acceptance, audits=sum(r["independent_audit_performed"] for r in rows),
                 prepare_s=prep, cold_s=cold, warm_s=elapsed, layout=rows[0].get("npf_layout"),
                 shape=shape, peak_device_bytes=rows[0].get("peak_device_bytes"),
                 max_relative_imbalance=max(r["physical_acceptance"]["relative_cell_imbalance"] for r in rows))
    for key in ("seconds", "numerical_setup_seconds", "solution_retrieval_seconds",
                "independent_acceptance_seconds", "outer_iterations", "krylov_iterations", "sparse_recovery_solves"):
        stats[key] = sum(r.get(key, 0.) for r in rows)
    return stats, dict(heads=heads, active=case.active)


class TimedTransport:
    """Measure trial requests with their scalar reports separately from snapshots."""
    def __init__(self, backend):
        self.backend = backend
        self.name = backend.name
        self.device = backend.device

    def reset(self, values):
        start = perf_counter()
        self.backend.reset(values)
        self.upload_s = perf_counter()-start
        self.trial_s = self.read_s = 0.

    def trial_step(self, *args, **kwargs):
        start = perf_counter()
        report = self.backend.trial_step(*args, **kwargs)
        self.trial_s += perf_counter()-start
        return report

    def sample(self, indices):
        start = perf_counter()
        result = self.backend.sample(indices)
        self.read_s += perf_counter()-start
        return result

    def to_numpy(self):
        start = perf_counter()
        result = self.backend.to_numpy()
        self.read_s += perf_counter()-start
        return result

    def accept(self):
        self.backend.accept()


def solute(profile):
    from DARCY_WARP_PACKAGE.transport import StructuredGrid3D, TransportProblem, TransportSolver

    start = perf_counter()
    grid = StructuredGrid3D(128, 128, 8)
    problem = TransportProblem(grid, .4, .1, 0., 0., dispersion=.002,
                               inflow_concentrations={"xmin": .8}, injection_rate=.001,
                               extraction_rate=.001, injection_concentration=1.2)
    values = np.random.default_rng(1947).random(grid.shape)
    prepared = perf_counter()
    controls = dict(device="vulkan:0") if profile == "vulkan" else dict(backend="warp", device="cuda:0")
    solver = TransportSolver(problem, maximum_time_step=.125, **controls)
    solver.backend = timer = TimedTransport(solver.backend)
    setup = perf_counter()-prepared
    try:
        durations = []
        for _ in range(2):
            t = perf_counter()
            result = solver.run(values, stop_time=4., output_times=[2.], observation_cells=[1, 7, 241])
            durations.append(perf_counter()-t)
        audit = perf_counter()
        final = float(np.sum(result.final_state.ravel()*problem.water_volume))
        np.testing.assert_allclose(final, result.budget.final_mass, rtol=1.e-12)
        assert abs(result.budget.relative_mass_error) < 1.e-12
        audit_s = perf_counter()-audit
        stats = dict(prepare_s=prepared-start, setup_s=setup, cold_s=durations[0], warm_s=durations[1],
                     steps=result.accepted_steps, rejected=result.rejected_steps, budget=asdict(result.budget),
                     upload_s=timer.upload_s, read_s=timer.read_s, trial_s=timer.trial_s, audit_s=audit_s,
                     solver_s=getattr(timer.backend, "seconds", None),
                     cuda_graphs=bool(getattr(timer.backend, "_graphs", {})))
    finally:
        if hasattr(timer.backend, "close"):
            timer.backend.close()
    return stats, dict(states=result.states, observations=result.observation_history, mass=result.mass_history)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["solute", "transient", "large"])
    parser.add_argument("profile", choices=["auto", "mixed", "packed", "vulkan"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--acceptance", choices=("device", "independent"), default="device")
    args = parser.parse_args()
    if args.case == "solute":
        if args.profile not in ("auto", "vulkan"):
            parser.error("Solute supports auto (CUDA) and vulkan only")
        stats, arrays = solute(args.profile)
    else:
        stats, arrays = transient(args.profile, args.case == "large", args.acceptance)
    stats.update(profile=args.profile, case=args.case, process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    np.savez(args.out, **arrays)
    args.out.with_suffix(".json").write_text(json.dumps(stats, indent=2, default=float)+"\n")
    print(stats)


if __name__ == "__main__":
    main()
