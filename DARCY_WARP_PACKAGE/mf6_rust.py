# SPDX-License-Identifier: AGPL-3.0-only
"""Adapt the packed Rust solver to the shared MF6 forcing, output and restart loop."""

from time import perf_counter

import numpy as np

from .physics.wel import signed_rate_budget

_NATIVE_OPTIONS = {
    "npf_profile",
    "npf_compensated_head",
    "npf_krylov_method",
    "linear_tolerance",
    "krylov_restart",
    "max_cycles",
    "max_outer",
    "polish_fraction",
    "npf_final_relative_tolerance",
    "npf_final_physical_tolerance",
    "npf_final_head_tolerance_m",
    "npf_layout",
    "npf_cycle_kind",
}


def _stream_limit(schedules, prepared):
    """Check routing support once, before any output is opened or replaced."""
    for package, periods, controls in schedules:
        if package.package_type != "sfr":
            continue
        if periods is None:
            continue
        for records in periods:
            simple = 0
            for row in records:
                key = str(row["sfrsetting"]).upper()
                value = row["sfrsetting_data"]
                if key == "EVAPORATION":
                    try:
                        if float(value) != 0.0:
                            return "SFR evaporation"
                    except ValueError:
                        return "SFR evaporation time series"
                if key == "STATUS":
                    if str(value).upper() == "INACTIVE":
                        return "inactive SFR reaches"
                    simple += str(value).upper() == "SIMPLE"
            if simple and controls["storage_weight"] is not None:
                return "stored SIMPLE reaches"
    if prepared is not None and prepared.schedules and not prepared.native_streams():
        return "the stored SFR status or evaporation schedule"
    return None


def incompatibility(*, precision, closure, options, schedules, prepared):
    """Return the feature requiring the full Warp API, independent of solve success."""
    if precision != "float64":
        return "mixed precision"
    if closure != "qualified":
        return "IMS head-change closure"
    other = options.keys() - _NATIVE_OPTIONS
    if other:
        return "solver options " + ", ".join(sorted(other))
    if options.get("npf_layout", "packed") not in ("packed", "auto"):
        return "the requested layout"
    if options.get("npf_cycle_kind", "v") != "v":
        return "the requested cycle"
    if options.get("npf_krylov_method") not in (None, "auto", "fgmres"):
        return "the requested Krylov method"
    has_uzf_lak = any(package.package_type in ("uzf", "lak") for package, _, _ in schedules)
    if has_uzf_lak and options.get("npf_compensated_head"):
        return "compensated heads with UZF or LAK"
    return _stream_limit(schedules, prepared)


def _stream_report(case, head, info, previous, transient):
    """Use actual native endpoint flows, conserving their original reach order."""
    parts = []
    offset = 0
    for i, pkg in enumerate(case.sfr_packages):
        count = len(pkg.inflow)
        depth, out, gain, up, storage, courant = info["streams"][
            offset : offset + count
        ].T
        offset += count
        net = pkg.network
        working = pkg.reach_status != 0
        rainfall = np.where(working, pkg.rainfall, 0.)
        runoff = np.where(working, np.maximum(pkg.lateral, -up - rainfall), 0.)
        outlet = None
        if "sfr_to_mvr" in info:
            from .mf6_mover import stream_split
            diverted, edges, outlet = stream_split(pkg, out, info["sfr_to_mvr"][offset-count:offset])
        else:
            diverted, edges = pkg.connection_rates(out)
        flow = out - up
        if transient and pkg.storage_weight is not None:
            # For Courant <= 1 the kinematic equation weights the new
            # and old flow differences. Storage is a signed release rate.
            old = previous[i] if previous else None
            if old is None:
                old = pkg.initial_state()
            weight = np.where((courant > 1.0) | (pkg.reach_status < 0), 1.0, pkg.storage_weight)
            flow = np.where(working, weight * flow + (1.0 - weight) * (old.downstream - old.upstream), 0.)
        evaporation = pkg.evaporation
        if np.any(evaporation):
            from .physics.sfr import _wetted_surface_area
            areas = np.array([_wetted_surface_area(reach=pkg.hydraulic_reach(index=j), depth=d)
                              for j, d in enumerate(depth)])
            evaporation = np.minimum(np.maximum(up+rainfall+runoff, 0.), evaporation*areas)
        residual = flow - rainfall - runoff + evaporation - gain - storage
        result = net.assemble_result(
            head_shape=head.shape,
            cells=net.groundwater_mapping(active=case.active, fixed=case.fixed),
            status=pkg.reach_status,
            depth=depth,
            upstream=up,
            outflow=out,
            outlet=outlet,
            exchange=gain,
            rainfall=rainfall,
            runoff=runoff,
            evaporation=evaporation,
            diversion=diverted,
            edge_flows=edges,
            storage=storage,
            residual=residual,
            courant=courant,
            hydraulic_reaches=[pkg.hydraulic_reach(index=j) for j in range(count)],
        )
        parts.append(result)
    if parts:
        info["sfr_results"] = parts
        info["sfr_budget"] = signed_rate_budget(rates=-info["streams"][:, 2])
        info["physical_acceptance"]["sfr_physical_acceptance"] = {
            "continuity_max": float(
                max(np.max(np.abs(x.kinematic_residual)) for x in parts)
            ),
            "independent_audit_performed": info["independent_audit_performed"],
        }


def _budget(solver, info):
    ledger = solver.budget()
    budgets = {
        pkg: signed_rate_budget(rates=-ledger[pkg])
        for pkg in ("ghb", "evt", "reducing_wel", "drn", "riv", "storage")
    }
    budgets["chd"] = signed_rate_budget(rates=ledger["chd"])
    budgets["source"] = signed_rate_budget(rates=ledger["source"])
    if "sfr_budget" in info:
        budgets["sfr"] = info["sfr_budget"]
    if "uzf_rates_into_gwf" in info:
        budgets["uzf"] = signed_rate_budget(rates=info["uzf_rates_into_gwf"])
    if "lak_rates_into_gwf" in info:
        budgets["lak"] = signed_rate_budget(rates=info["lak_rates_into_gwf"])
    info["budget"] = budgets
    for pkg in ("evt", "reducing_wel", "drn", "riv"):
        info[pkg + "_budget"] = budgets[pkg]
    metrics = info["physical_acceptance"].copy()
    if solver._case.uzf_packages or solver._case.lak_packages or solver._mvr:
        free = solver._case.active.astype(bool) & ~solver._case.fixed.astype(bool)
        local = np.abs(ledger["residual"][free])
        if local.size:
            p95, p99 = np.percentile(local, (95, 99))
            metrics.update(cell_residual_p95=float(p95), cell_residual_p99=float(p99))
        if "mvr_rates" in info:
            # The transfer ledger is internal. Groundwater stress totals above
            # include the actual withdrawal and each package exchange once.
            metrics["internal_mvr_rate"] = float(np.sum(info["mvr_rates"]))
    metrics["head_residual_rms"] = info["head_rms"]
    for name, totals in budgets.items():
        for key, value in totals.items():
            metrics[f"{name}_{key}"] = value
    info["device_final_metrics"] = metrics
    info["physical_acceptance"].update(metrics)


def solve_step(solver, controls, *, rebuilt, progress, allow_compensated_retry=False):
    """Translate verification cadence and keep native acceptance and tolerances intact."""
    from .solvers.acceptance import verification_due

    options = controls.copy()
    audit = verification_due(
        mode=options.pop("acceptance_mode"),
        interval=options.pop("acceptance_interval"),
        step=options.pop("acceptance_step"),
    )
    options["acceptance_mode"] = "independent" if audit else "native"
    progress("Solving packed Rust V-cycle", threads=solver.threads, audit=audit)
    start = perf_counter()
    previous = solver.sfr_state()
    retry = None
    while True:
        try:
            head, info = solver.solve(**options)
            break
        except RuntimeError as exc:
            # A failed native solve rolls back. Only retry a fresh steady
            # plane. Rust checks the actual stress, source and wet-start
            # conditions before taking any compensated Newton steps.
            if allow_compensated_retry and retry is None and "npf_compensated_head" not in options:
                retry = dict(reason=str(exc), seconds=perf_counter() - start)
                options.update(npf_compensated_head=True, acceptance_mode="independent")
                if options.get("max_cycles") is None:
                    options["max_cycles"] = 2000
                progress("Retrying with two-part heads", reason=str(exc))
                continue
            reason = str(exc)
            if retry is not None:
                reason = retry["reason"] + " / compensated retry: " + reason
            return None, dict(converged=False, stop_reason=reason, seconds=perf_counter() - start)
    done = perf_counter()
    if retry is not None:
        info["compensated_retry"] = retry
        info["seconds"] += retry["seconds"]
    info["physical_acceptance"].update(production_accepted=True, accepted=True)
    if info["independent_audit_performed"]:
        info["physical_acceptance"]["independent_accepted"] = info["independent_acceptance"]["independent_accepted"]
    _stream_report(solver._case, head, info, previous, options["transient"])
    _budget(solver, info)
    end = perf_counter()
    info["multigrid"].update(
        hierarchy_reused=not rebuilt,
        construction_seconds=solver._native.hierarchy_setup_seconds if rebuilt else 0.0,
    )
    info.update(
        workspace_reused=not rebuilt,
        solve_seconds=info["seconds"],
        setup_seconds=info["numerical_setup_seconds"],
        numerical_solution_seconds=info["numerical_setup_seconds"]
        + info["seconds"]
        + (end - done),
        solution_retrieval_seconds=end - done,
        public_total_seconds=end - start,
        # Native convergence tests are inside the solve timer.
        production_acceptance_seconds=None,
    )
    return head, info
