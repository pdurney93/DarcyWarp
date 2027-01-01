# SPDX-License-Identifier: AGPL-3.0-or-later
"""Translate validated DarcyWarp equations to GPU Execution's direct Vulkan plans."""
import os
from time import perf_counter

import numpy as np

from ..grid import cell_area
from ..validation.npf662_metrics import final_tolerances


def schedule_budget(solver, *, wave_reserve=False, compact=False):
    """Bound shared frames and optional scratch space independently."""
    # A compact seed never transfers unused trial slots. Large models can
    # reserve these on a known device without enlarging the input frame.
    # On first use there is no context, so the worker checks the heap.
    ceiling = (640 if wave_reserve and compact else 128) << 20
    if wave_reserve:
        requested = os.getenv("DW_VK_UZF_RESERVE_MIB")
        if requested is not None:
            if not requested.isascii() or not requested.isdecimal():
                raise ValueError("DW_VK_UZF_RESERVE_MIB must be a nonnegative integer")
            ceiling = int(requested) << 20
    holder = solver._session._npf662_workspace_holder
    if not holder or "diffusion" not in holder:
        return ceiling
    settings = holder["diffusion"][1].settings
    if not settings.get("budget_ext"):
        return ceiling
    # Keep space for the existing hierarchy and a second set of fields
    # during a layout change. The worker still checks every allocation.
    remaining = settings["initial_local_bytes"] - settings["allocated_bytes"]
    return min(ceiling, max(0, remaining // 2), settings["max_storage_range"] // 2)


def release_plan(session, *, replacing=False):
    session._npf662_workspace_holder.pop("vulkan_calibration", None)
    session._npf662_workspace_holder.pop("vulkan_linearization", None)
    cached = session._npf662_workspace_holder.pop("diffusion", None)
    if cached is not None:
        if replacing and hasattr(cached[1], "retire"):
            cached[1].retire()
        else:
            cached[1].close()


def _routing_layout(net):
    """Group independent components and keep topological order inside each."""
    neighbours = [[] for _ in net.predecessors]
    for a, b in zip(net.connection_sources, net.connection_targets, strict=True):
        neighbours[a].append(b)
        neighbours[b].append(a)
    groups = []
    component = np.full(len(neighbours), -1, dtype=int)
    for layer in net.levels:
        for i in layer:
            if component[i] < 0:
                component[i] = len(groups)
                groups.append([])
                stack = [i]
                while stack:
                    for other in neighbours[stack.pop()]:
                        if component[other] < 0:
                            component[other] = component[i]
                            stack.append(other)
            groups[component[i]].append(i)
    indices = np.concatenate(groups)
    starts = np.zeros(len(indices))
    starts[np.cumsum([0] + [len(group) for group in groups[:-1]])] = 1.
    return indices, np.argsort(indices), starts


def _channels(case, rows, dt, scheduled_splits, layouts=None):
    """Gather the native router geometry in independent, topologically sorted groups."""
    from ..physics.sfr import _wetted_surface_area

    packages = case.sfr_packages
    storing = any(pkg.storage_weight is not None for pkg in packages)
    variable = scheduled_splits or any(
        pkg.network.diversions or np.any(pkg.reach_status == 0)
        or (pkg.upstream_fraction is not None and np.any(np.bincount(pkg.network.connection_sources) > 1))
        for pkg in packages)
    if layouts is None:
        layouts = {}
    count = sum(len(pkg.inflow) for pkg in packages)
    records = np.empty((count, 10))
    surface = np.empty((count, 2))
    history = np.zeros((count, 6)) if storing else None
    order = np.empty(count, dtype=int)
    sections, connections = [], []
    allocations = [] if variable else None
    network = False
    offset = 0
    for pkg in packages:
        net = pkg.network
        # Only connectivity is invariant. Rebind all hydraulic overrides,
        # cell mappings, surface fluxes and allocation weights each period.
        if net not in layouts:
            layouts[net] = _routing_layout(net)
        indices, inverse, starts = layouts[net]
        end = offset + len(indices)
        route = order[offset:end]
        route[:] = offset + inverse
        cells = net.groundwater_mapping(active=case.active, fixed=case.fixed)[indices]
        row = np.where(cells >= 0, rows[cells], 0)
        if np.any(row < 0):
            raise ValueError("Mapped SFR reach has no free row")
        length, width, top, thickness, bed_k, slope, roughness = pkg.hydraulic_geometry()[indices].T
        if history is not None:
            history[offset:end, 0] = length
            history[offset:end, 1] = width
            history[offset:end, 2] = dt if dt is not None and pkg.storage_weight is not None else 0.
            history[offset:end, 3] = 1. if pkg.storage_weight is None else pkg.storage_weight
        if pkg.cross_sections is None:
            tables = [net.reaches[i].cross_section for i in indices]
        else:
            tables = [pkg.hydraulic_reach(index=i).cross_section for i in indices]
        sections.extend(tables)
        if any(tables):
            # The device supplies the live wetted perimeter and width.
            width[np.fromiter(map(bool, tables), dtype=bool)] = 1.
        status = pkg.reach_status[indices]
        fixed = status < 0
        inactive = status == 0
        block = records[offset:end]
        block[:, 0] = row
        block[:, 1] = starts
        block[:, 2] = top
        block[:, 3] = thickness
        block[:, 4] = np.where(cells >= 0, bed_k * length * width / thickness, 0.)
        block[:, 5] = pkg.unit_conversion * width * np.sqrt(slope) / roughness
        block[:, 6] = pkg.inflow[indices]
        block[:, 7] = (pkg.lateral + pkg.rainfall)[indices]
        block[:, 8] = pkg.depth_tolerance
        block[:, 9] = pkg.max_iterations
        block[inactive, 4:] = 0.
        evaporation = pkg.evaporation[indices]
        block[fixed, 5] = np.maximum(pkg.constant_stage[indices[fixed]] - top[fixed], 0.)
        block[fixed, 8:] = 0.
        for k in np.flatnonzero(fixed & (evaporation != 0.)):
            reach = pkg.hydraulic_reach(index=indices[k])
            block[k, 8] = evaporation[k] * _wetted_surface_area(reach=reach, depth=block[k, 5])
        surface[offset:end, 0] = np.where(status > 0, evaporation * length * width, 0.)
        surface[offset:end, 1] = pkg.max_picard
        if net.diversions:
            rules = []
            for i, (a, b, _) in enumerate(net.diversions):
                rules.append((route[a], route[b], net.diversion_priorities[i]))
                allocations.append(pkg.diversion_values[i] if pkg.reach_status[b] else -1.)
            connections.append(np.asarray(rules))
        ordinary = net.ordinary_edges
        src = route[net.connection_sources[ordinary]]
        receivers = net.connection_targets[ordinary]
        dst = route[receivers]
        weights = pkg.connection_weights()[ordinary]
        if variable:
            allocations.extend(np.where(pkg.reach_status[receivers] != 0, weights, -1.))
        connections.append(np.column_stack((src, dst, np.zeros_like(weights) if variable else weights)))
        network |= np.any(dst != src + 1) or np.any(weights != 1.)
        offset = end
    links = np.concatenate(connections) if network or allocations else None
    if not storing and not any(sections) and not np.any(surface[:, 0] > 0.):
        surface = None
    return records, order, links, surface, history, allocations, sections


def _exchanges(drain, river, well, evt, rows):
    blocks = []
    for kind, entries in enumerate((drain, river, well)):
        if entries is None:
            continue
        cells = entries.flat_cells
        zeros = np.zeros(len(cells))
        blocks.append(np.column_stack((rows[cells], entries.conductance,
                      entries.second_level if kind else entries.first_level,
                      entries.third_level if kind else zeros, zeros + kind)))
    if evt is not None:
        counts = np.diff(evt.knot_offsets)
        starts = 2*np.arange(len(evt)) + evt.knot_offsets[:-1]
        records = np.zeros((2*len(evt) + len(evt.knots), 5))
        records[:, 0] = np.repeat(rows[evt.cells], counts+2)
        records[starts, 1:4] = evt.parameters[:, :3]
        records[starts, 4] = 3
        records[starts+1, 1] = evt.parameters[:, 3]
        records[starts+1, 2] = counts
        records[starts+1, 4] = 4
        knots = records[:, 4] == 0
        records[knots, 1:3] = evt.knots
        records[knots, 4] = 5
        blocks.append(records)
    data = np.concatenate(blocks)
    if len(blocks) > 1:
        data = data[np.argsort(data[:, 0], kind="stable")]
    return data


def _bind_storage(step, case, free, dt, ss, sy):
    if dt is not None:
        scale = case.thicknesses * (cell_area(case.dx, case.dy, free.shape) / dt)
        step.update(transient=True, storage=(ss * scale)[free])
        if np.any(case.cell_types):
            step["yield_rates"] = np.where(case.cell_types != 0, sy * scale, 0.)[free]


def _source_fields(source, gross, free):
    fields = dict(source=source[free])
    if gross is not None:
        fields["gross"] = gross[free]
    return fields


def native_periods(case, times, ss, sy, sources, stream_steps):
    """Pack fixed geometry once per distinct duration and stream binding.

    Keep contiguous fields shared so the worker sends each common plane
    once. Source multipliers, scheduled recharge and wells remain live.
    """
    from dataclasses import replace

    start = perf_counter()
    free = (case.active != 0) & (case.fixed == 0)
    splits = any(pkg.upstream_fraction is not None or np.any(pkg.reach_status == 0)
                 for packages in stream_steps for pkg in packages)
    steps, orders, templates, layouts = [], [], {}, {}
    for index, duration in enumerate(times):
        packages = stream_steps[index]
        key = (float(duration), id(packages))
        source = sources.host_source(index)
        gross = sources.host_gross_source(index=index)
        if gross is not None and (not np.isfinite(gross).all() or np.any(gross < np.abs(source))):
            raise ValueError("Gross source must be finite and include every signed source")
        if key not in templates:
            inputs = replace(case, source=source, source_gross=gross, sfr_packages=packages)
            step, order = period(inputs, dt=duration, ss=ss, sy=sy, scheduled_splits=splits, layouts=layouts)
            templates[key] = step, order
        else:
            template, order = templates[key]
            step = dict(template, **_source_fields(source, gross, free))
        steps.append(step)
        orders.append(order)
    return dict(index=0, steps=steps, orders=orders, durations=times,
                packing_seconds=perf_counter()-start)


def period(case, *, dt=None, ss=None, sy=None, scheduled_splits=False, layouts=None):
    """Pack owned stresses without constructing a second physical auditor.

    Scheduled audits use the actual preceding accepted head. That head
    does not exist when preparing future steps.
    """
    from ..physics.drn_riv_3d import csr_from_boundary_field

    free = (case.active != 0) & (case.fixed == 0)
    step = _source_fields(case.source, case.source_gross, free)
    step["prescribed"] = case.values[case.fixed != 0]
    if case.ghb_conductance is not None:
        step.update(transfer=case.ghb_conductance[free], ambient=case.ghb_head[free])
    _bind_storage(step, case, free, dt, ss, sy)
    drain, river = case.drn_entries, case.riv_entries
    if drain is None and case.drn_conductance is not None:
        drain = csr_from_boundary_field(conductance=case.drn_conductance,
                                        levels=[case.drn_elevation], shape=free.shape)
    if river is None and case.riv_conductance is not None:
        river = csr_from_boundary_field(conductance=case.riv_conductance,
                                        levels=[case.riv_stage, case.riv_bottom], shape=free.shape)
    order = None
    boundaries = (drain, river, case.reducing_wel_entries, case.evt_entries)
    has_entries = any(entries is not None for entries in boundaries)
    if has_entries or case.sfr_packages or getattr(case,"lak_packages",()) or getattr(case,"uzf_packages",()):
        rows = np.full(free.size, -1, dtype=np.int32)
        rows[free.ravel()] = np.arange(free.sum())
        if getattr(case,"lak_packages",()):
            from .shared_lakes import prepare
            step.update(prepare(case,rows))
        if has_entries:
            step["exchanges"] = _exchanges(*boundaries, rows)
            if len(getattr(case,"drn_depths",())):
                entries=step["exchanges"]
                entries[entries[:,4]==0,3]=case.drn_depths
        if case.sfr_packages:
            channels, order, links, surface, history, allocations, sections = _channels(case, rows, dt, scheduled_splits, layouts)
            step["channels"] = channels
            if any(sections):
                step["channel_sections"] = sections
            if allocations:
                step["allocations"] = allocations
            if history is not None:
                step["channel_storage"] = history
            if surface is not None:
                step["channel_evaporation"] = surface
            if links is not None:
                step["connections"] = links
    if getattr(case,"uzf_packages",()) and "lake_records" not in step:
        step.update(lake_count=0,lake_records=np.empty((0,10)))
    if "lake_records" in step:
        from .shared_lakes import coupled
        order = coupled(case, step, order, rows)
    return step, order


def physical_faces(session):
    """Bind the validated positive DIS faces used by the direct worker.

    Keep a private coefficient snapshot for derivatives across later K
    updates. Session validation already checked the opposite orientation.
    """
    _, ny, nx = session.shape
    left, right, coefficients, axes = [], [], [], []
    for axis, stride, face in zip((2, 1, 0), (1, nx, nx*ny), session.faces[::2], strict=True):
        owners = np.flatnonzero(face).astype(np.int32)
        neighbours = owners + stride
        if axis == 0 and session.vertical_links is not None:
            upper, lower = session.vertical_links
            if upper.size:
                positions = np.searchsorted(owners, upper)
                if not np.array_equal(owners[positions], upper):
                    raise ValueError("Missing vertical pass-through conductance")
                neighbours[positions] = lower
        left.append(owners)
        right.append(neighbours)
        coefficients.append(np.take(face, owners))
        axes.append(np.full(owners.size, axis, dtype=np.int8))
    return tuple(np.concatenate(fields) for fields in (left, right, coefficients, axes))


def grid(model, case, free, initial, directed):
    fixed = case.fixed != 0
    state = np.where(case.active, 1 + fixed.astype(np.uint8), 0)
    if getattr(case, "pass_through", None) is not None:
        state[np.asarray(case.pass_through, dtype=bool)] = 3
    faces = model._session.faces
    inputs = dict(state=state, initial=np.where(fixed, case.values, np.where(free, initial, 0.)),
                  faces=faces[::2])
    if np.any(case.cell_types) or case.sfr_packages or case.evt_entries is not None or getattr(case,"lak_packages",()) or getattr(case,"uzf_packages",()):
        thickness = case.thicknesses
        signed = np.where(case.cell_types != 0, thickness, -thickness)
        inputs["mobility"] = tuple(np.concatenate((field[free], field[fixed]))
                                   for field in (case.bottoms, signed))
    if directed:
        principal = sum(faces)[free]
        ratio = np.asarray(case.dy).reshape(-1, 1) / np.asarray(case.dx)
        depth = thickness
        if case.drn_entries is None and case.drn_conductance is None and np.any(case.source[free] > 0.):
            wet = case.initial - case.bottoms
            if np.all(wet[free] > 0.):
                depth = np.minimum(thickness, wet)
        sample = (.5 * case.kx * ratio + .5 * case.ky / ratio) * depth
        # An isolated drain can be physically grounded with no active faces.
        # Its zero row sum never increases the continuation shift.
        scale = np.median(sample[free])
        positive = principal[principal > 0.]
        inputs["drain"] = (.08 * scale, np.median(positive) if positive.size else scale,
                           5. * np.median(thickness[free]))
    return inputs


def _prepare(model, inputs, restart, lines, pair, gradient_only=False, linearize=False, prescribed=False, routed_flow=None, allow_head_retry=False):
    from gpu_execution.finite_volume import Session, executable

    if str(model.device) != "vulkan:0":
        raise ValueError("Use vulkan:0 and select the physical adapter with DW_VK_PCI")
    binary = executable()
    if binary is None:
        raise RuntimeError("Install the GPU Execution direct release wheel or set FINITE_VOLUME_BIN")
    settings = getattr(model, "_ims_stopping", None)
    kwargs = {}
    if settings is not None:
        from ..ims import vector
        kwargs["ims"] = (*vector(settings), settings["outer_maximum"], settings["inner_maximum"])
    trial = getattr(model, "_stage_experiment", None)
    if routed_flow is not None:
        kwargs["routed_flow"] = routed_flow
    elif trial is not None:
        if not prescribed or linearize or settings is not None:
            raise ValueError("Stage experiment requires prescribed-stage forward solve")
        kwargs.update(stage_linear_tolerance=trial.linear,
                      stage_closure=(trial.head, trial.relative, trial.absolute, trial.local, trial.steady_linear or trial.linear))
    if allow_head_retry and getattr(Session, "supports_head_retry", False):
        kwargs["allow_head_retry"] = True
    key = (binary, restart, lines, pair, gradient_only, linearize, prescribed, "calibration" in inputs,
           kwargs.get("ims"), trial, routed_flow, allow_head_retry)
    # Never encode and transfer a resident soil frame for offsets that
    # cannot match. Rust still validates all data for candidate rebinds.
    periods = inputs.get("periods")
    if periods and "live_waves" in periods[0]:
        first = periods[0]
        capacity = int(first["lake_records"][first["soil_start"], 1])
        key += (first["soil_count"], first["soil_start"], capacity,
                tuple(bool(step.get("transient")) for step in periods))
    holder = model._session._npf662_workspace_holder
    cached = holder.get("diffusion")
    rejected = None
    if cached is not None and cached[0] == key:
        if hasattr(cached[1], "take_transfers"):
            cached[1].take_transfers()
        try:
            requested = perf_counter()
            cached[1].rebind(inputs)
        except RuntimeError as error:
            if not any(word in str(error) for word in ("layout", "new plan", "topology", "incompatible", "changed", "split", "period kind")):
                raise
            rejected = (str(error), perf_counter() - requested,
                        getattr(cached[1], "last_input_bytes", 0),
                        getattr(cached[1], "last_send_seconds", 0.))
        else:
            return cached[1], True
    release_plan(model._session, replacing=True)
    plan = Session(binary, inputs, restart, lines=lines, head_pair=pair, gradient_only=gradient_only,
                   tight_derivatives=True if linearize or "calibration" in inputs else None, linearize=linearize, prescribed_stage=prescribed,
                   plane_limit=2000 if pair and "drain" in inputs else None, **kwargs)
    plan.rejected_rebind = rejected
    holder["diffusion"] = (key, plan)
    return plan, False


def _device_budgets(reference, head, report, limits, head_low=None):
    """Consume the worker's final physical reduction and report package fluxes."""
    from ..physics.wel import signed_rate_budget

    case = reference.case
    free = reference.free
    metrics = np.array([report[key] for key in ("physical_rms", "head_rms", "relative", "signed")])
    rms, equivalent, relative, signed = metrics
    strict = (report.get("physical_accepted") is True and report.get("failed_local_rows") == 0
            and equivalent <= limits["head_tolerance_m"]
            and (rms <= limits["physical_tolerance"] or relative <= limits["relative_tolerance"]))
    if not ((strict or report.get("ims_closed") is True)
            and np.isfinite(metrics).all() and np.all(metrics[:3] >= 0.)
            and np.isfinite(head[free]).all() and np.all(np.abs(head[free]) < 1.e20)):
        raise RuntimeError("Direct Vulkan failed device physical acceptance")
    checks = dict(head_residual_rms=equivalent, physical_rms=rms, relative_cell_imbalance=relative,
                  signed_imbalance=signed, local_balance_valid=report["failed_local_rows"] == 0, physical_metrics_valid=True,
                  free_cells=int(free.sum()), final_acceptance_thresholds=final_tolerances(**limits))
    if "max_cell_residual" in report:
        peak = report["max_cell_residual"]
        if not np.isfinite(peak) or peak < 0.:
            raise RuntimeError("Invalid Vulkan local groundwater residual")
        checks["max_cell_residual"] = peak
    fields = {}

    def record(name, rates):
        budget = signed_rate_budget(rates=rates)
        checks[name+"_inflow"] = budget["inflow"]
        checks[name+"_outflow"] = budget["outflow"]

    archived = "storage_accumulation" in report
    if archived:
        amounts = np.array([report[key] for key in (
            "ghb_inflow", "ghb_outflow", "storage_inflow", "storage_outflow", "storage_accumulation")])
        if not np.isfinite(amounts).all() or np.any(amounts[:4] < 0.):
            raise RuntimeError("Invalid archived Vulkan flow budget")
        checks["ghb_inflow"], checks["ghb_outflow"] = amounts[:2]
    else:
        ghb = None
        if case.ghb_conductance is not None:
            selected = free & (case.ghb_conductance > 0.)
            change = case.ghb_head[selected]-head[selected]
            if head_low is not None:
                change -= head_low[selected]
            ghb = case.ghb_conductance[selected]*change
        record("ghb", ghb)
    fixed = case.fixed.astype(bool)
    rates = None
    if np.any(fixed):
        # The reservoir budget includes fixed-to-fixed connections. Only
        # evaluate face flow if a prescribed-head reservoir actually exists.
        edges = np.flatnonzero(fixed.ravel()[reference.left] | fixed.ravel()[reference.right])
        flux = reference._face_flux_subset(head=head, face_indices=edges)
        divergence = np.zeros(head.size)
        np.add.at(divergence, reference.left[edges], flux)
        np.add.at(divergence, reference.right[edges], -flux)
        rates = divergence[fixed.ravel()]-case.source[fixed]
    record("chd", rates)
    if (case.drn_entries is not None or case.drn_conductance is not None
            or case.riv_entries is not None or case.riv_conductance is not None):
        drn, drains, riv, rivers = reference.boundary_terms(head=head)
        # A directed plane has only DRN. Its matrix-free auditor returns
        # empty component totals for absent packages, with no dense field.
        if drn is None and case.drn_conductance is not None:
            drn = drains.discharge[free]
        if riv is None and case.riv_conductance is not None:
            riv = rivers.discharge[free]
        if len(getattr(case,"drn_depths",())):
            depth=np.asarray(case.drn_depths)
            rise=head.ravel()[case.drn_entries.flat_cells]-case.drn_entries.first_level
            t=np.clip(np.divide(rise,np.abs(depth),out=np.ones_like(rise),where=depth!=0.),0.,1.)
            drn=case.drn_entries.conductance*np.maximum(rise,0.)*np.where(depth>0,t*t*(2.-t),t)
        record("drn", None if drn is None else -drn)
        record("riv", None if riv is None else -riv)
    else:
        record("drn", None)
        record("riv", None)
    if case.reducing_wel_entries is not None:
        from ..physics.drn_riv_3d import _reducing_wel_rates
        entries = case.reducing_wel_entries
        realised, _ = _reducing_wel_rates(head=head.ravel()[entries.flat_cells],
            withdrawal=entries.conductance, upper=entries.second_level, lower=entries.third_level)
        record("reducing_wel", -realised)
        checks["reducing_wel_requested_outflow"] = float(np.sum(case.reducing_wel_entries.conductance))
    if case.evt_entries is not None:
        record("evt", -reference.evt_terms(head=head)[0])
    if archived and hasattr(reference, "previous"):
        checks["storage_accumulation_m3_day"] = amounts[4]
        fields["storage_budget"] = dict(inflow=amounts[2], outflow=amounts[3], net=-amounts[4])
    elif hasattr(reference, "previous"):
        from ..validation.npf662_transient_reference import storage_terms
        rate, _ = storage_terms(reference, head=head, with_tangent=False)
        fields["storage_rate"] = rate
        checks["storage_accumulation_m3_day"] = float(rate[free].sum())
    return checks, fields


def _endpoint(plan, i, report, reference, order, tolerances, verify, bulk=None):
    from ..mf6_rust import _stream_report
    from ..physics.drn_riv_3d import drain_preserving_heads

    start = perf_counter()
    case = reference.case
    head = np.where(case.fixed, case.values, case.initial).astype(np.float64)
    head[reference.free] = plan.field(i) if bulk is None else bulk["heads"][i]
    datum = getattr(plan, "_surface_datum", 0.)
    if datum:
        head[reference.free] += datum
    data = {}
    ledger = None
    if getattr(case, "uzf_packages", ()) or getattr(case, "lak_packages", ()):
        ledger = plan.channel_state(i) if bulk is None else bulk["channels"][i]
    if getattr(case, "uzf_packages", ()):
        from .shared_uzf import endpoint as soil_endpoint
        if not plan.settings.get("soils"):
            raise RuntimeError("Native Vulkan worker lacks UZF histories")
        resident = bool(plan.settings.get("soil_stride"))
        terminal = None
        if resident and i + 1 == plan.settings["steps"]:
            terminal = bulk["soil_waves"]
        result, ledger = soil_endpoint(case, ledger, datum, resident=resident, terminal=terminal)
        data.update(result)
    if getattr(case,"lak_packages",()) or getattr(case,"uzf_packages",()):
        from .shared_lakes import endpoint
        if getattr(case,"lak_packages",()) and not plan.settings.get("lakes"):
            raise RuntimeError("Native Vulkan worker lacks lake balances")
        data.update(endpoint(case, ledger))
    if plan.settings["head_pair"]:
        low = np.zeros_like(head)
        remainder = plan.low_field() if bulk is None else bulk["low"]
        low[reference.free] = remainder if np.ndim(remainder) == 1 else remainder[i]
        if not np.all(np.isfinite(low)) or np.any(np.abs(low) > .5 * np.abs(np.spacing(head))):
            raise RuntimeError("Invalid compensated head remainder")
        data["head_low"] = low
    if order is not None:
        if ledger is None:
            ledger = plan.channel_state(i) if bulk is None else bulk["channels"][i]
        routed = np.asarray(ledger).reshape(-1, 5)[order]
        streams = np.zeros((len(order), 6))
        streams[:, :4] = routed[:, [1, 3, 2, 0]]
        if plan.settings.get("mixed_storage"):
            saved = np.asarray(ledger).reshape(-1, 5)[order + 2 * len(order), :3]
            if not np.isfinite(saved).all() or np.any(saved[:, 2] < 0.):
                raise RuntimeError("Invalid stored mixed channel result")
            streams[:, 4:] = saved[:, 1:]
        elif plan.settings.get("channel_storage"):
            saved = (np.asarray(plan.channel_storage(i)).reshape(-1, 3) if bulk is None
                     else bulk["channel_storage"][i])[order]
            if not np.isfinite(saved).all() or np.any(saved[:, 2] < 0.):
                raise RuntimeError("Invalid kinematic channel result")
            streams[:, 4:] = saved[:, 1:]
        data["streams"] = streams
    audit = perf_counter()
    if "head_low" in data and plan.settings.get("directed"):
        data["rounded_head_audit"] = reference.evaluate(head=head, **tolerances)[0]
        exported, count = drain_preserving_heads(head=head, low=low, entries=reference.drn)
        data["hds_open_drain_cells"] = count
        if count:
            data["hds_head"] = exported
            data["hds_audit"] = reference.evaluate(head=exported, **tolerances)[0]
        tolerances = dict(tolerances, head_low=low)
    # The regular packed graph proves permanent anchoring on its full
    # topology. Dry convertible faces can disconnect that graph. Directed
    # planes have a live component pass and do not require this safeguard.
    # Stream plans prove restraint with all convertible horizontal faces closed.
    safeguard = None
    if "head_low" in data and plan.settings.get("directed"):
        safeguard = "compensated heads"
    elif hasattr(reference, "drn") and not hasattr(reference, "face_terms") and np.any(case.fixed):
        safeguard = "directed fixed reservoir budget"
    elif (not case.sfr_packages and hasattr(reference, "face_terms") and np.any(case.cell_types) and
          np.any((case.active != 0) & (case.cell_types != 0) & (head <= case.bottoms))):
        safeguard = "dry component grounding"
    independent = verify or safeguard is not None
    if independent:
        if "mvr_rates" in data:
            from ..mf6_mover import audit_case
            from ..validation.npf662_reference import NPF662Reference
            from ..validation.npf662_transient_reference import NPF662TransientReference
            streams = data["streams"][:, [3, 1]] if "streams" in data else np.empty((0, 2))
            audited = audit_case(case, head, case.mvr, case.drn_depths, data, streams)
            if hasattr(reference, "previous"):
                reference = NPF662TransientReference(case=audited, previous=reference.previous,
                    dt=reference.dt, ss=reference.ss, sy=reference.sy)
            else:
                reference = NPF662Reference(case=audited)
        if hasattr(reference, "previous") and getattr(reference, "preconditioner_storage", False) is None:
            # The device history shares a grid. Rebuild the previous
            # storage tangent only if the dry-component proof needs it.
            reference.refresh_storage(previous=reference.previous, dt=reference.dt,
                                      ss=reference.ss, sy=reference.sy)
        checks, fields = reference.evaluate(head=head, **tolerances)
        from ..ims import structurally_valid
        if not (checks["independent_accepted"] and checks["local_balance_valid"]
                or report.get("ims_closed") and structurally_valid(checks)):
            raise RuntimeError(f"Direct Vulkan failed independent physical acceptance: {checks}")
    else:
        checks, fields = _device_budgets(reference, head, report, tolerances, data.get("head_low"))
    if "mvr_rates" in data:
        checks["internal_mvr_rate"] = float(np.sum(data["mvr_rates"]))
    if "uzf_budget" in data:
        for key, value in data["uzf_budget"].items():
            checks["uzf_"+key]=value
    if "lak_budget" in data:
        for key, value in data["lak_budget"].items():
            checks["lak_"+key]=value
    if report.get("ims_closed"):
        checks.update(ims_closed=True, strict_device_accepted=report["physical_accepted"],
                      ims_inner_change=report["ims_inner_change"], ims_outer_change=report["ims_outer_change"],
                      ims_inner_residual=report["ims_inner_residual"])
    data.update(physical_acceptance=dict(checks, production_accepted=True, accepted=True),
                independent_acceptance=checks if independent else None, independent_audit_performed=independent,
                acceptance_safeguard=safeguard)
    if order is not None:
        _stream_report(case, head, data, tuple(pkg.previous for pkg in case.sfr_packages),
                       hasattr(reference, "previous"))
        if independent:
            for expected, output in zip(fields["sfr_results"], data["sfr_results"], strict=True):
                for name in ("depth", "upstream", "exchange", "outflow", "evaporation", "storage",
                             "diversion", "connection_flows"):
                    if not np.allclose(getattr(output, name), getattr(expected, name), rtol=1.e-8, atol=1.e-8):
                        raise RuntimeError(f"Direct Vulkan failed independent stream {name} check")
        else:
            metrics = data["physical_acceptance"]
            metrics.update(sfr_inflow=data["sfr_budget"]["inflow"], sfr_outflow=data["sfr_budget"]["outflow"])
            residual = metrics["sfr_physical_acceptance"]["continuity_max"]
            scale = float(np.max(np.abs(data["streams"][:, 1:4])))
            if not np.isfinite(residual) or residual > 1.e-8 + 1.e-12*scale:
                raise RuntimeError("Direct Vulkan failed stream continuity")
    for package in ("ghb", "chd", "drn", "riv"):
        inflow = checks[package + "_inflow"]
        outflow = checks[package + "_outflow"]
        data[package + "_budget"] = dict(inflow=inflow, outflow=outflow, net=inflow-outflow)
    if case.reducing_wel_entries is not None:
        rate = checks["reducing_wel_outflow"]
        data["reducing_wel_budget"] = dict(inflow=0., outflow=rate, net=-rate,
                                           requested_outflow=checks["reducing_wel_requested_outflow"])
    if case.evt_entries is not None:
        inflow, outflow = checks["evt_inflow"], checks["evt_outflow"]
        data["evt_budget"] = dict(inflow=inflow, outflow=outflow, net=inflow-outflow)
    if "storage_budget" in fields:
        data["storage_budget"] = fields["storage_budget"]
    elif "storage_rate" in fields:
        from ..mf6_rust import signed_rate_budget
        data["storage_budget"] = signed_rate_budget(rates=-fields["storage_rate"][reference.free])
    rule = getattr(plan, "ims", None)
    if bool(rule) != bool(report.get("ims_closed")):
        raise RuntimeError("Vulkan convergence mode mismatch")
    for block in report["linear"]:
        residual = block["residuals"][-1]
        if rule:
            from ..ims import inner_passed
            increment = block["ims_inner_change"]
            flow = block["ims_inner_residual"]
            steps = block["iterations"]
            if not (0 <= residual < np.inf and 0 <= increment < np.inf and 0 <= flow < np.inf
                    and 0 < steps <= rule[5]):
                raise RuntimeError("Invalid IMS linear evidence")
            passed = inner_passed(rule[:4], steps, increment, flow)
            if block is report["linear"][-1]:
                if not (passed and block["max_change"] <= rule[0] and block["alpha"] == 1.):
                    raise RuntimeError("Unqualified IMS endpoint")
            if passed or (rule[3] == 1 and increment <= rule[1] and flow <= rule[2]):
                continue
        if not 0 <= residual <= block["target"] < np.inf:
            raise RuntimeError("Direct Vulkan failed a true linear residual check")
    elapsed = perf_counter()-audit
    data.update(solution_retrieval_seconds=audit-start, independent_acceptance_seconds=elapsed if independent else 0.,
                production_acceptance_seconds=0. if independent else elapsed, device_final_metrics=dict(
                    head_residual_rms=report["head_rms"], physical_rms=report["physical_rms"],
                    relative_cell_imbalance=report["relative"]))
    if "max_cell_residual" in checks:
        data["device_final_metrics"].update(max_cell_residual=checks["max_cell_residual"],
                                            signed_imbalance=checks["signed_imbalance"])
    if "internal_mvr_rate" in checks:
        data["device_final_metrics"]["internal_mvr_rate"] = checks["internal_mvr_rate"]
    return head, data


def solve(model, case, reference, restart, acceptance_mode, directed, pair, lines, relative, calibration=None, series=None, prescribed=False, verify=False, forward=None):
    """Run one step. The worker always restores the supplied initial field."""
    start = perf_counter()
    if pair and not directed:
        raise ValueError("Compensated heads require a steady directed drain plane")
    holder = model._session._npf662_workspace_holder
    if getattr(model, "_paired_ghb", False):
        pair = True
    holder.pop("vulkan_calibration", None)
    holder.pop("vulkan_linearization", None)
    linearize = calibration is True
    if linearize:
        calibration = None
    trial = getattr(model, "_stage_experiment", None)
    routed_flow = None
    if forward:
        limits = dict(physical_tolerance=forward.absolute, relative_tolerance=forward.relative,
                      head_tolerance_m=forward.head)
        routed_flow = forward.worker_values()
    elif trial is not None:
        limits = dict(physical_tolerance=trial.absolute, relative_tolerance=trial.relative,
                      head_tolerance_m=trial.head)
    else:
        limits = dict(physical_tolerance=1.e-12, relative_tolerance=relative if prescribed else min(relative, 1.e-10 if directed else 1.e-11),
                      head_tolerance_m=1.e-8 if directed else 1.e-6)
    retry = None
    index = 0 if series is None else series["index"]
    if index:
        plan = holder["diffusion"][1]
        lines = plan.settings["lines"]
        reports = series["reports"]
        order = series["orders"][index]
        reused = True
        setup = 0.
    else:
        if series is None:
            storage = dict(dt=reference.dt, ss=reference.ss, sy=reference.sy) if hasattr(reference, "dt") else {}
            if getattr(case, "uzf_packages", ()):
                case._resident_soil = True
            step, order = period(case, **storage)
            steps = [step]
        else:
            steps = series["steps"]
            order = series["orders"][0]
        inputs = grid(model, case, reference.free, case.initial, directed)
        # A Picard iterate may move while the storage datum stays fixed.
        # Always reserve that slot for standalone transient rebinds.
        if steps[0].get("transient") and hasattr(reference, "previous") and (
                series is None or not np.array_equal(case.initial[reference.free], reference.previous[reference.free])):
            steps[0] = dict(steps[0], previous=reference.previous[reference.free])
        if "channel_storage" in steps[0]:
            # Carry both endpoint discharges on the GPU across the schedule.
            # Only the first step consumes an external checkpoint.
            storage = steps[0]["channel_storage"].copy()
            offset = 0
            for pkg in case.sfr_packages:
                rows = order[offset:offset+len(pkg.inflow)]
                if pkg.previous is not None:
                    storage[rows, 4] = pkg.previous.upstream
                    storage[rows, 5] = pkg.previous.downstream
                offset += len(rows)
            steps[0] = dict(steps[0], channel_storage=storage)
        if "mixed_storage" in steps[0]:
            # The packed order addresses the reach records. The third
            # block carries the previous accepted inlet and outlet.
            (pkg,) = case.sfr_packages
            if pkg.previous is not None:
                records = steps[0]["lake_records"].copy()
                positions = order + 2 * len(order)
                records[positions, 4] = pkg.previous.upstream
                records[positions, 5] = pkg.previous.downstream
                steps[0] = dict(steps[0], lake_records=records)
        inputs["periods"] = steps
        datum = 0.
        if getattr(case, "uzf_packages", ()):
            from .shared_uzf import center_elevations, seed
            if series is None or series.get("resident_soil"):
                from gpu_execution import finite_volume
                compact = hasattr(finite_volume, "live_wave_indices")
                steps[0]["live_waves" if compact else "soil_waves"] = seed(
                    case.uzf_packages[0], compact=compact)
            datum = center_elevations(inputs, case)
        gaps = getattr(case, "pass_through", None) is not None and bool(np.any(case.pass_through))
        if gaps and lines is False:
            raise ValueError("Vertical pass-through connections require line relaxation")
        if lines is None:
            # Confined steady grids can have the same strong vertical
            # coupling as transient grids. Match the packed CPU and CUDA
            # smoothers regardless of the stress period type.
            lines = gaps or case.active.shape[0] > 1
        elif not isinstance(lines, bool):
            raise ValueError("npf_vulkan_lines must be Boolean")
        rolling = False
        if calibration is not None:
            if directed:
                raise ValueError("Use npf_vulkan_calibration=True and NPFLinearization for directed drain planes")
            inputs["calibration"] = _calibration(case, reference.free, calibration)
            rolling = calibration.get("gradient_only", False)
        # Only the automatic steady drain path owns a compensated recovery.
        # An explicit one-part solve always retains its full Newton budget.
        auto_retry = (directed and pair is None and series is None and routed_flow is not None
                      and not linearize and calibration is None and getattr(model, "_ims_stopping", None) is None)
        try:
            plan, reused = _prepare(model, inputs, restart, lines, bool(pair), rolling, linearize,
                                    prescribed, routed_flow, allow_head_retry=auto_retry)
        except RuntimeError as error:
            # Speculative wave space must never make a previously fitting
            # model fail. No trial has run and the original seed is intact.
            minimal = getattr(case, "_minimal_soil", None)
            if minimal is None or not any(text in str(error) for text in (
                    "storage range unsupported", "OUT_OF_DEVICE_MEMORY", "OUT_OF_HOST_MEMORY")):
                raise
            release_plan(model._session)
            case.uzf_packages = (minimal,)
            del case._minimal_soil
            failed_setup = perf_counter() - start
            head, stats = solve(model, case, reference, restart, acceptance_mode, directed,
                                pair, lines, relative, calibration, series, prescribed, verify, forward)
            for key in ("setup_seconds", "numerical_setup_seconds", "numerical_solution_seconds"):
                stats[key] += failed_setup
            stats["wave_reservation_retry_s"] = failed_setup
            return head, stats
        if getattr(model, "_paired_ghb", False) and model._previous_low is not None:
            if steps[0].get("transient"):
                plan.initial_low(model._previous_low[reference.free])
        if "mixed_storage" in steps[0] and not plan.settings.get("mixed_storage"):
            raise RuntimeError("Vulkan worker lacks mixed channel storage")
        setup = perf_counter() - start
    download = 0.
    bulk = None
    try:
        if not index:
            try:
                reports = plan.run()
            except RuntimeError as failure:
                from .shared_uzf import retryable

                soils = getattr(case, "uzf_packages", ())
                if not soils or series is not None or not retryable(failure):
                    raise
                # Start on either side of the surface depression interval.
                # Both guesses keep the accepted storage and wave histories.
                initial = inputs["initial"]
                for saturated in (True, False):
                    guess = initial.copy()
                    for pkg in soils:
                        st = pkg.static
                        live = reference.free.ravel()[st.cell]
                        if saturated:
                            np.maximum.at(guess.ravel(), st.cell[live], st.celtop[live]-datum)
                        else:
                            np.minimum.at(guess.ravel(), st.cell[live], (st.celtop-np.maximum(st.surfdep,pkg.forcing.extdp))[live]-datum)
                    if np.array_equal(guess, initial):
                        continue
                    inputs["initial"] = guess
                    plan, reused = _prepare(model, inputs, restart, lines, bool(pair), rolling, linearize, prescribed, routed_flow)
                    setup = perf_counter() - start
                    try:
                        reports = plan.run()
                    except RuntimeError as retry_error:
                        if not retryable(retry_error):
                            raise
                        continue
                    reports[0]["uzf_retry"] = "saturated" if saturated else "unsaturated"
                    break
                else:
                    raise
            if getattr(case, "uzf_packages", ()):
                plan._surface_datum = datum
            if series is not None:
                series["reports"] = reports
        if series is not None or calibration is not None or getattr(case, "uzf_packages", ()):
            if index:
                bulk = series["bulk"]
            else:
                transfer = perf_counter()
                if (getattr(case, "_retain_live_waves", False)
                        and getattr(plan, "supports_deferred_waves", False)):
                    bulk = plan.trajectory(defer_wave_seed=True)
                else:
                    bulk = plan.trajectory()
                download = perf_counter()-transfer
                if series is not None:
                    series["bulk"] = bulk
                    del series["steps"]
        report = reports[index]
        head, info = _endpoint(plan, index, report, reference, order, limits, verify, bulk)
        if report.get("uzf_retry"):
            info["uzf_retry"] = report["uzf_retry"]
            if report.get("device_retries"):
                for field in ("device_retries", "rejected_outer", "rejected_krylov", "retry_s"):
                    info["worker_" + field] = report[field]
        info["solution_retrieval_seconds"] += download + report.get("archive_s", 0.)
    except RuntimeError as error:
        if not directed or pair is not None or series is not None:
            raise
        retry = dict(inclusive=True, reason=str(error), elapsed_seconds=perf_counter()-start)
        start = perf_counter()
        plan, reused = _prepare(model, inputs, restart, lines, True, linearize=linearize, routed_flow=routed_flow)
        setup = perf_counter() - start
        report, = plan.run()
        head, info = _endpoint(plan, 0, report, reference, order, limits, True)
    if series is not None:
        series["index"] += 1
    if calibration is not None and index+1 == plan.settings["steps"]:
        info["calibration"] = _derivatives(bulk, reference.free, reports[index+1:])
        holder["vulkan_calibration"] = (model._session.revision, plan, reference.free)
    channels = None
    if linearize and case.sfr_packages:
        from .shared_channels import ChannelMap

        channels = [] if series is None else series.setdefault("channel_maps", [])
        channels.append(ChannelMap(case, head, info["streams"], order))
        if index+1 == plan.settings["steps"]:
            plan.bind_channel_partials(np.stack([entry.operator() for entry in channels]))
    if linearize and series is not None and "durations" in series and not index:
        # The independent reference refreshes its storage arrays in each period.
        series["initial_storage"] = reference.previous, reference.preconditioner_storage
    if linearize and index+1 == plan.settings["steps"]:
        endpoint = head.copy() if index == 0 else None
        if series is not None and "initial_storage" in series:
            from .shared_adjoint import Trajectory
            endpoint = Trajectory(np.array(series["durations"]), *series["initial_storage"], bulk["heads"])
        if directed and "head_low" in info:
            reference._vulkan_head_low = info["head_low"].copy()
        holder["vulkan_linearization"] = (model._session.revision, plan, reference, endpoint, channels)
        info["linearization_ready"] = True
    # Bulk schedule transfers are charged once, to the endpoint that
    # requested them. Inline convergence reports belong to individual steps.
    if hasattr(plan, "take_transfers"):
        info.update(plan.take_transfers())
    if "download_bytes" in report:
        info["solver_report_bytes"] = report["download_bytes"]
    settings = plan.settings
    seconds = report["solve_s"]
    thresholds = final_tolerances(**limits)
    if retry:
        # No phase split is available for a rejected worker solve. Keep
        # the successful loop intact and charge recovery to setup.
        setup += retry["elapsed_seconds"]
        info["compensated_retry"] = retry
    info.update(
        converged=True, stop_reason="converged", implementation="shared_rust_vulkan",
        session_backend="gpu_execution", krylov_method="fgmres", preconditioner="vcycle",
        npf_layout="packed", layout_reason="direct Vulkan finite volumes",
        outer_iterations=report["newton"], linear_history=report["linear"],
        krylov_iterations=report["krylov"], krylov_restarts=report["restarts"],
        nonlinear_backtracks=sum(step["backtracks"] for step in report["linear"]),
        sparse_recovery_solves=0, fallback_count=0, workspace_reused=reused,
        multigrid=dict(cycle_kind="v", precision="float64", unknowns=settings["levels"],
                       hierarchy_reused=reused, smoother="vertical_lines" if lines else "red_black"),
        resident_steps=settings["steps"], resident_index=index,
        worker_period_rebinds=int(not index and getattr(plan, "last_period_rebind", False)),
        worker_device_seed_bytes=0 if index else getattr(plan, "last_device_seed_bytes", 0),
        worker_input_bytes=0 if index else getattr(plan, "last_input_bytes", None),
        worker_expanded_bytes=0 if index else getattr(plan, "last_expanded_bytes", None),
        worker_send_seconds=0. if index else getattr(plan, "last_send_seconds", None),
        adapter=settings["device"], dispatches=report["dispatches"], peak_device_bytes=settings["allocated_bytes"],
        seconds=seconds, solve_seconds=seconds, setup_seconds=setup,
        numerical_solution_seconds=setup + report["restore_s"] + seconds + info["solution_retrieval_seconds"],
        numerical_setup_seconds=setup + report["restore_s"], acceptance_mode=acceptance_mode,
        final_acceptance_thresholds=thresholds, effective_solver_settings=dict(
            backend="shared_rust_vulkan", npf_profile="prescribed_stage" if prescribed else "strict",
            shared_ghb_restraint=settings.get("shared_ghb_restraint"),
            shared_restraint=settings.get("shared_restraint"),
            require_open_faces=settings.get("require_open_faces"),
            device_wave_export=settings.get("device_wave_export"),
            compact_waves=settings.get("compact_waves"), soil_stride=settings.get("soil_stride"),
            restart=restart, lines=lines, reduction=settings["reduction"],
            z_bits=settings["z_bits"], max_outer=80 if directed else 2000, convergence=thresholds,
            krylov_budget_per_outer=400 if directed and not settings["head_pair"] else 2000))
    for counter in ("submissions", "gpu_ns", "wait_ns", "submit_ns", "encode_ns", "downloads", "kernels_ns"):
        if counter in report:
            info["worker_" + counter] = report[counter]
    if not index and not reused:
        for counter in ("topology_s", "pipelines_s", "record_s", "setup_s",
                        "pipeline_cache_read_bytes", "pipeline_cache_write_bytes", "parallel_wave"):
            if counter in settings:
                info["worker_" + counter] = settings[counter]
        rejected = getattr(plan, "rejected_rebind", None)
        if rejected:
            info["rebind_reason"], info["rebind_rejected_s"], size, duration = rejected
            info["worker_input_bytes"] += size
            info["worker_send_seconds"] += duration
    if forward:
        info["effective_solver_settings"].update(
            max_outer=forward.max_outer, krylov_budget_per_outer=forward.max_cycles,
            npf_profile=forward.name,
            routed_flow=settings["routed_flow"], linear_tolerance=settings["routed_flow"][5 if hasattr(reference, "dt") else 4])
    return head, info


def _directions(free, direction, observations):
    def packed(field):
        return np.broadcast_to(np.asarray(field, dtype=float), free.shape)[free]

    return packed(direction), [(packed(source), packed(target), packed(weight))
                               for source, target, weight in observations]


def _calibration(case, free, request):
    if case.hfb_entries is not None or case.sfr_packages:
        raise ValueError("Direct log-K calibration requires harmonic faces without streams or barriers")
    dx = np.asarray(case.dx)
    dy = np.asarray(case.dy).reshape(-1, 1)
    height = case.thicknesses[free]
    x = np.broadcast_to(dx, free.shape)[free]
    y = np.broadcast_to(dy, free.shape)[free]
    resistance = (.5*x/(y*height*case.kx[free]), .5*y/(x*height*case.ky[free]),
                  .5*height/(x*y*case.kz[free]))
    return resistance, *_directions(free, request["log_direction"], request["observations"])


def _derivatives(bulk, free, reports):
    def full(values):
        field = np.zeros(free.shape)
        field[free] = values
        return field

    result = dict(log_gradient=full(bulk["log_gradient"]), reports=reports,
                  loss=sum(r["loss"] for r in reports if r["direction"] == "vjp"),
                  seconds=sum(r["seconds"] for r in reports))
    if "pairs" in bulk:
        endpoints = bulk["pairs"]
        result.update(tangent=np.stack([full(t) for t, _ in endpoints]),
                      source_gradient=np.stack([full(g) for _, g in endpoints]))
    return result


def differentiate(model, log_direction, observations):
    """Reseed the last accepted calibration trajectory without repeating the forward solve."""
    session = model._session
    cached = session._npf662_workspace_holder.get("vulkan_calibration")
    if cached is None or cached[0] != session.revision:
        raise ValueError("Run a direct Vulkan calibration with the current physical inputs first")
    _, plan, free = cached
    reports = plan.differentiate(*_directions(free, log_direction, observations))
    return _derivatives(plan.trajectory(derivatives_only=True), free, reports)


def build_plane(owner):
    """A confined 2D transmissivity is exactly a unit-thickness NPF layer."""
    from ..factory import create_solver

    if owner.sfr_packages:
        raise ValueError("Direct SFR requires a layered model with layer, row, column reach coordinates")
    if owner.solver_type not in ("kcycle", "unconfined_picard_kcycle"):
        raise ValueError("Direct Vulkan uses packed FGMRES. Select solver='kcycle'.")
    fields = {}
    if owner.use_ghb:
        fields.update(ghb_conductance=(owner.T_field_host*owner.ghb_factor_host)[None],
                      ghb_head=owner.gh_head_host[None], ghb_mask=owner.gh_mask_host[None])
    if owner.use_drn:
        fields.update(drn_conductance=owner.drn_cond_host[None], drn_elevation=owner.drn_elev_host[None],
                      drn_mask=owner.drn_mask_host[None])
    if owner.use_riv:
        fields.update(riv_conductance=owner.riv_cond_host[None], riv_stage=owner.riv_stage_host[None],
                      riv_bottom=owner.riv_rbot_host[None], riv_mask=owner.riv_mask_host[None])
    k = owner.T_field_host[None]
    model = create_solver(dim=3, nx=owner.nx, ny=owner.ny, nz=1, dx=owner.dx, dz=1., device=owner.device_str)
    model.build_from_K_fields(kx_field=k, ky_field=k, kz_field=k, active=owner.active_host[None],
                              bc_mask=owner.bc_mask_host[None], bc_values=owner.bc_values_host[None],
                              R_field=owner._recharge_input_host, wel_entries=plane_wells(owner), **fields)
    if getattr(owner, "_vulkan_plane", None) is not None:
        owner._vulkan_plane.close()
    owner._vulkan_plane = model


def plane_wells(owner):
    entries = owner.wel_entries
    if entries is None:
        return None
    return [((0, int(row), int(col)), rate)
            for (row, col), rate in zip(entries.cells, entries.rates, strict=True)]


def solve_plane(owner, initial, previous, storage, dt, transient, options):
    if transient:
        if previous is None:
            previous = initial
        if previous is None or storage is None or dt is None:
            raise ValueError("Transient flow requires previous heads, storage_coeff and dt")
        if np.ndim(storage):
            storage = np.broadcast_to(storage, owner.T_field_host.shape)[None]
        options.update(transient=True, head_prev=np.asarray(previous)[None], dt=dt, ss=storage, sy=0.)
        if initial is None:
            initial = previous
    elif any(field is not None for field in (previous, storage, dt)):
        raise ValueError("Storage inputs require transient=True")
    model = owner._vulkan_plane
    model.update_initial_head(None if initial is None else np.asarray(initial)[None])
    head, info = model.solve(**options)
    info.update(formulation="confined", solver_backend=info["implementation"], n_iter_used=info["krylov_iterations"])
    return head[0], info
