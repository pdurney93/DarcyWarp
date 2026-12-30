# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conditional regional MAP and local data worth with Model Optimizers dev.

The packaged stage-two base field already uses observations. Holdout scores
measure the incremental four-zone adjustment only. The fixed general-head
conductances, recharge, initial DEM and data errors are shared by all runs.
"""
from time import perf_counter

import numpy as np

from .benchmark_npf_canterbury import NPFLinearization, build, bundled_inputs


def _settings(device):
    settings = dict(npf_final_relative_tolerance=1.e-11, acceptance_mode="device")
    if device == "vulkan:0":
        settings["npf_vulkan_calibration"] = True
    elif device == "cpu":
        settings.update(linear_tolerance=1.e-12, max_cycles=800)
    elif device == "cuda:0":
        settings.update(npf_layout="packed", krylov_restart=10)
    else:
        raise ValueError("Choose vulkan:0, cuda:0 or cpu")
    return settings


def fit_region(device="vulkan:0", *, threads=4):
    """Fit zonal K multipliers, then predict mean head at reserved sites."""
    from model_optimizer.bayes import Gaussian, Inversion
    from model_optimizer.dsi import DataSpace, Errors, Response
    from model_optimizer.worth import Candidates, Monitoring, prior_diagonal

    start = perf_counter()
    data = bundled_inputs()
    i, j = data["obs_i"], data["obs_j"]
    observed, sigma = data["obs"], data["sigma"]
    rows, cols = np.ogrid[:data["active"].shape[0], :data["active"].shape[1]]
    zones = 2 * (rows >= np.median(i)) + (cols >= np.median(j))
    # Group duplicate measurements from the same cell before splitting.
    sites, ids = np.unique(np.ravel_multi_index((i, j), zones.shape), return_inverse=True)
    held = ids.ravel() % 5 == 0
    measured = np.flatnonzero(~held)
    variance = sigma**2
    prior_sd = .15
    prior = Gaussian.isotropic(4, prior_sd)
    settings = _settings(device)
    model, base, _, build_s = build(data, device, rust=device == "cpu", threads=threads)
    op = None
    timings = []
    initial = None
    current = None
    loaded = perf_counter()

    def precision(v):
        return np.where(held, 0., v / variance)

    class Region:
        def __init__(self, values):
            nonlocal op, initial, current
            begin = perf_counter()
            k = base * values[zones]
            model.update_K_fields(kx_field=k, ky_field=k, kz_field=k)
            head, info = model.solve(**settings)
            if not info["converged"]:
                raise RuntimeError("Canterbury forward solve failed")
            if op is None:
                options = dict(rtol=1.e-12) if device == "cuda:0" else {}
                op = NPFLinearization(model, **options)
            else:
                op.refresh(conductivity_changed=True)
            current = self
            self.predictions = head[0, i, j]
            if initial is None:
                initial = self.predictions.copy()
            timings.append(dict(solve_s=info["seconds"], setup_s=info["numerical_setup_seconds"],
                                read_s=info.get("solution_retrieval_seconds"),
                                audit_s=info["independent_acceptance_seconds"],
                                krylov=info["krylov_iterations"], recovery=info.get("sparse_recovery_solves", 0),
                                forward_bind_s=perf_counter()-begin))

        def adjoint(self, seed):
            begin = perf_counter()
            forcing = np.zeros_like(base)
            np.add.at(forcing[0], (i, j), seed)
            grad = op.vjp(forcing, fields=("conductivity",))["conductivity"]
            local = (base * grad.sum(axis=-1))[0]
            result = np.bincount(zones.ravel(), weights=local.ravel(), minlength=4)
            timings[-1].update(reverse_s=perf_counter()-begin, reverse_iterations=op.diagnostics["iterations"])
            return result

        def tangent(self, direction):
            field = base * direction[zones]
            return op.jvp(dict(conductivity=np.repeat(field[..., None], 3, axis=-1)))[0, i, j]

    problem = Inversion(Region, np.zeros(4), prior, observed, precision, log=np.ones(4, bool))
    try:
        fit = problem.fit(np.full(4, .25), np.full(4, 4.), gtol=1.e-5, ftol=1.e-11)
        fitted = perf_counter()
        if not fit.converged:
            raise RuntimeError(fit.message)
        # The optimizer restores its final evaluation even after rejected trials.
        # Project just four physical JVPs to sites and verify the reverse action.
        jacobian = np.column_stack([current.tangent(basis) for basis in np.eye(4)])
        reference = jacobian.T @ precision(fit.predictions-observed)
        physical = (fit.gradient - prior.precision(np.log10(fit.parameters))) / (np.log(10.) * fit.parameters)
        np.testing.assert_allclose(physical, reference, rtol=1.e-5, atol=1.e-5)
    finally:
        if op is not None:
            op.close()
        model.close()
    projected = perf_counter()

    class SiteResponse:
        def __init__(self, parameters):
            self.predictions = fit.predictions + jacobian @ (parameters-fit.parameters)

        def tangent(self, direction):
            return jacobian @ direction

        def adjoint(self, seed):
            return jacobian.T @ seed

    cur = Inversion(SiteResponse, problem.mean, prior, observed, precision, log=problem.log).at(fit.parameters)
    posterior = cur.posterior(max_rank=4)
    engine = DataSpace(cur, Errors(variance[measured]), measured, posterior=posterior)
    weights = held / held.sum()
    response = Response.from_state(cur, weights, "reserved mean head")
    forecast = engine.predict([response])
    np.testing.assert_allclose(forecast.covariance[0, 0], posterior.response_variance(weights),
                               rtol=1.e-6, atol=1.e-10)
    candidates = Candidates.from_state(cur)
    monitoring = Monitoring(forecast, candidates, variance)
    monitoring.analyse(prior_diagonal(engine, candidates), posterior=posterior)
    fields = monitoring.fields()
    eligible = held & fields["reliable"] & np.isfinite(fields["worth"])
    if not eligible.any():
        raise RuntimeError("No reliable held-out candidate sites")
    winner = np.argmax(np.where(eligible, fields["worth"], -np.inf))
    return dict(device=device, cells=int(np.count_nonzero(data["active"])), sites=sites.size,
                measured=measured.size, reserved=int(held.sum()), evaluations=fit.evaluations,
                iterations=fit.iterations, message=fit.message, multipliers=fit.parameters.tolist(),
                initial_phi=fit.history[0]["phi"], phi=fit.phi, prior_phi=fit.prior_phi,
                initial_rmse_m=np.sqrt(np.mean((initial[held]-observed[held])**2)),
                reserved_rmse_m=np.sqrt(np.mean((fit.predictions[held]-observed[held])**2)),
                prior_sd_m=np.sqrt(forecast.prior[0, 0]), posterior_sd_m=np.sqrt(forecast.covariance[0, 0]),
                best_cell=[int(i[winner]), int(j[winner])], worth_m2=fields["worth"][winner],
                load_and_build_s=loaded-start, build_s=build_s, fit_s=fitted-loaded,
                projection_and_close_s=projected-fitted, uncertainty_s=perf_counter()-projected,
                total_s=perf_counter()-start, timings=timings)
