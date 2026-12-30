# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conditional head calibration on the issued 250 m stream-depletion model."""
from pathlib import Path
from time import perf_counter

import numpy as np

BASEMENT_T = np.float32(89.0852306413786)
RECHARGE_SCALE = .7849781822292634
CAP = float(np.float32(.01 / 365.))


class Controls:
    """Log10 multipliers on issued T and pre-pumping recharge."""

    def __init__(self, data):
        active = data["active"] > 0
        self.rock = active & (data["transmissivity"] == BASEMENT_T)
        self.local = active & ~self.rock
        self.size = int(self.local.sum()) + 2
        self.free = active & (data["bc_mask"] == 0)
        self.area = 250.**2
        self.net = np.where(self.free, data["recharge"], 0.).astype(float)
        # Gross G, pumping P. The archive supplies U=G-P and R=sG-P
        # except where the final R was capped. Freeze those cells at R.
        self.capped = self.free & (self.net == CAP)
        self.gross = np.where(self.free & ~self.capped,
                              (data["recharge_base"] - self.net) * RECHARGE_SCALE / (1. - RECHARGE_SCALE), 0.)
        if not np.isfinite(self.gross).all() or np.any(self.gross < 0.):
            raise ValueError("Invalid gross recharge reconstruction")
        # Scaling just the shared coordinates improves L-BFGS conditioning.
        self.scale = np.ones(self.size)
        self.scale[:2] = (20., 200.)

    def bind(self, x, base):
        factors = 10.**(x / self.scale)
        k = base.copy()
        k[0, self.rock] *= factors[0]
        k[0, self.local] *= factors[2:]
        net = self.net + (factors[1] - 1.) * self.gross
        clipped = self.rock & (net >= CAP)
        net[clipped] = CAP
        source = (self.area * net)[None]
        derivative = self.area * factors[1] * self.gross
        derivative[clipped] = 0.
        return k, source, derivative, factors

    def reverse(self, k, derivative, gradient):
        cell = k[0] * gradient["conductivity"][0].sum(axis=-1)
        out = np.empty(self.size)
        out[0] = cell[self.rock].sum()
        out[1] = np.sum(derivative * gradient["source"][0])
        out[2:] = cell[self.local]
        return np.log(10.) * out / self.scale

    def tangent(self, k, derivative, direction):
        weight = np.log(10.) * direction / self.scale
        dk = np.zeros_like(k)
        dk[0, self.rock] = k[0, self.rock] * weight[0]
        dk[0, self.local] = k[0, self.local] * weight[2:]
        return dict(conductivity=np.repeat(dk[..., None], 3, axis=-1),
                    source=derivative[None] * weight[1])


def terrain_check(data, head):
    """Compare hydraulic heads with valid cell minima separately from the issued GHB test."""
    active = data["active"] > 0
    if np.shape(head) != active.shape or not np.isfinite(head[active]).all():
        raise ValueError("Expected a finite 2D head field on active cells")
    valid = active & np.isfinite(data["dem_min"])
    rock = data["transmissivity"] == BASEMENT_T
    above = valid & (head > data["dem_min"])
    ghb = data["mass_balance_ghb_valid_mask"] > 0
    exchange = data["mass_balance_ghb_conductance"] * (data["gh_head"] - head)
    violation = ghb & (np.abs(exchange) > 250. * data["gh_width"])
    return dict(valid_dem=int(valid.sum()), above_minimum=int(above.sum()),
                basement_above=int((above & rock).sum()), other_above=int((above & ~rock).sum()),
                ghb_count=int(ghb.sum()), ghb_violations=int(violation.sum()),
                ghb_violations_at_or_below_minimum=int((violation & valid & ~above).sum()))


def fit_issued(archive, device="vulkan:0", *, threads=4, max_iterations=50, output=None, progress=None):
    """Benchmark a conditional head fit with two shared controls.

    This benchmark holds GHB conductances and pumping fixed. Use the Canterbury
    project's dev/adjoint-calibration for the joint hydraulic and flux fit.
    """
    from model_optimizer.bayes import Gaussian, Inversion
    from .benchmark_npf_canterbury import NPFLinearization, build, inputs
    from .canterbury_map import _settings

    start = perf_counter()
    data = inputs(Path(archive))
    controls = Controls(data)
    if controls.rock.sum() != 412751 or controls.local.sum() != 310566:
        raise ValueError("Unexpected issued basement or active mask")
    shape = controls.rock.shape
    i, j = data["obs_i"], data["obs_j"]
    observed = data["obs"]
    sites, groups = np.unique(np.ravel_multi_index((i, j), shape), return_inverse=True)
    held = groups.ravel() % 5 == 0
    precision_weights = np.where(held, 0., 1. / data["sigma"]**2)
    settings = _settings(device)
    model, base, thickness, build_s = build(data, device, rust=device == "cpu", threads=threads)
    timings = []
    op = current = initial = None
    prior = Gaussian(.15 * controls.scale)

    def precision(residual):
        return residual * precision_weights

    class Region:
        def __init__(self, x):
            nonlocal op, current, initial
            begin = perf_counter()
            k, source, self.derivative, self.factors = controls.bind(x, base)
            self.k = k
            model.update_K_fields(kx_field=k, ky_field=k, kz_field=k)
            model.update_rhs(source)
            head, info = model.solve(**settings)
            if not info["converged"]:
                raise RuntimeError("Issued Canterbury forward solve failed")
            if op is None:
                options = dict(rtol=1.e-12) if device == "cuda:0" else {}
                op = NPFLinearization(model, **options)
            else:
                op.refresh(conductivity_changed=True)
            self.head = head[0]
            self.predictions = self.head[i, j]
            current = self
            if initial is None:
                initial = self.predictions.copy()
            timings.append(dict(forward_bind_s=perf_counter()-begin, solve_s=info["seconds"],
                                setup_s=info["numerical_setup_seconds"], krylov=info["krylov_iterations"],
                                read_s=info.get("solution_retrieval_seconds"),
                                audit_s=info["independent_acceptance_seconds"],
                                recovery=info.get("sparse_recovery_solves", 0)))

        def adjoint(self, seed):
            before = perf_counter()
            force = np.zeros_like(base)
            np.add.at(force[0], (i, j), seed)
            gradient = op.vjp(force, fields=("source", "conductivity"))
            result = controls.reverse(self.k, self.derivative, gradient)
            timings[-1].update(reverse_s=perf_counter()-before, reverse_iterations=op.diagnostics["iterations"])
            if progress is not None:
                progress(len(timings), self.factors[:2], float(seed @ (self.predictions-observed)))
            return result

        def tangent(self, direction):
            fields = controls.tangent(self.k, self.derivative, direction)
            return op.jvp(fields)[0, i, j]

    try:
        problem = Inversion(Region, np.zeros(controls.size), prior, observed, precision)
        upper = np.log10(4.) * controls.scale
        loaded = perf_counter()
        fit = problem.fit(-upper, upper, max_iterations=max_iterations, gtol=1.e-5, ftol=1.e-8)
        fitted = perf_counter()
        direction = np.random.default_rng(2026).normal(size=controls.size)
        tangent = current.tangent(direction)
        left = tangent @ precision(fit.predictions-observed)
        right = direction @ (fit.gradient - prior.precision(fit.parameters))
        np.testing.assert_allclose(left, right, rtol=1.e-5, atol=1.e-6)
        terrain = dict(issued=terrain_check(data, data["head"]), fitted=terrain_check(data, current.head))
        factors = current.factors
        np.testing.assert_allclose(factors, 10.**(fit.parameters/controls.scale))
        if output is not None:
            np.savez_compressed(output, transmissivity=np.where(data["active"] > 0, current.k[0]*thickness, np.nan),
                                multipliers=factors, predictions=fit.predictions, held=held)
    finally:
        if op is not None:
            op.close()
        model.close()

    def scores(predictions):
        residual = predictions-observed
        return dict(train_rmse_m=np.mean(residual[~held]**2)**.5, reserved_rmse_m=np.mean(residual[held]**2)**.5,
                    overall_rmse_m=np.mean(residual**2)**.5)

    return dict(device=device, terrain=terrain, parameters=controls.size, unique_cells=sites.size, measured=int((~held).sum()),
                reserved=int(held.sum()), iterations=fit.iterations, evaluations=fit.evaluations,
                converged=fit.converged, message=fit.message, initial=scores(initial), fitted=scores(fit.predictions),
                initial_phi=fit.history[0]["phi"], phi=fit.phi, prior_phi=fit.prior_phi,
                basement_factor=factors[0], basement_T=factors[0]*float(BASEMENT_T), recharge_factor=factors[1],
                recharge_scale=factors[1]*RECHARGE_SCALE,
                local_percentiles=np.percentile(factors[2:], [0, 5, 50, 95, 100]).tolist(),
                transpose_error=abs(left-right)/max(1.,abs(left)), load_and_build_s=loaded-start, build_s=build_s,
                fit_s=fitted-loaded, verification_output_close_s=perf_counter()-fitted,
                total_s=perf_counter()-start, timings=timings, history=fit.history)


def write_raster(archive, fit_file, ghb_mask, destination):
    """Save the fitted T, T ratio and K on the issued NZTM grid."""
    import rasterio

    with np.load(archive) as data, np.load(fit_file) as result, rasterio.open(ghb_mask) as ref:
        active = data["active"] > 0
        if (ref.shape != active.shape or ref.crs.to_epsg() != 2193 or ref.res != (250., 250.)
                or not np.array_equal(ref.read(1) == 1, data["gh_mask"] > 0)):
            raise ValueError("Expected the issued 250 m GHB reference grid")
        t = np.where(active, result["transmissivity"], np.nan)
        if t.shape != ref.shape or not np.isfinite(t[active]).all() or np.any(t[active] <= 0.):
            raise ValueError("Invalid fitted transmissivity")
        with rasterio.open(destination, "w", driver="GTiff", count=3, height=ref.height, width=ref.width,
                           crs=ref.crs, transform=ref.transform, dtype="float64", nodata=np.nan,
                           tiled=True, compress="deflate", predictor=3) as raster:
            raster.update_tags(study="Conditional head fit, fixed GHB conductance",
                               recharge_multiplier=float(result["multipliers"][1]))
            raster.write(t, 1)
            raster.set_band_description(1, "Transmissivity (m2/day)")
            for band, name, denominator in ((2, "T multiplier", data["transmissivity"]),
                                             (3, "Hydraulic conductivity (m/day)", data["aq_thickness"])):
                values = np.divide(t, denominator, out=np.full_like(t, np.nan), where=active)
                raster.write(values, band)
                raster.set_band_description(band, name)
