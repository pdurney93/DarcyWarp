# SPDX-License-Identifier: AGPL-3.0-only
"""Explicit FP64 CPU backend. Rust owns all numerical solver workspaces.

The public layered array order is (layer, row, column). The independent
acceptance path deliberately uses the existing NumPy / SciPy implementation.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from ..physics.drn_riv_3d import validate_drn_fields, validate_riv_fields
from ..physics.ghb_3d import validate_ghb_fields
from ..physics.wel import validate_well_entries
from ..physics.sfr import ChannelState
from ..validation.npf662_reference import NPF662LayeredCase, NPF662Reference
from ..validation.npf662_transient_reference import NPF662TransientReference


def _array(x, shape, dtype=float):
    x = np.asarray(x)
    if x.ndim and x.shape != shape:
        raise ValueError(f"Expected {shape}, got {x.shape}")
    if dtype != float and not np.isin(x, [0, 1]).all():
        raise ValueError("Expected a binary mask")
    return np.array(np.broadcast_to(x, shape), dtype=dtype, order="C", copy=True)


def _stress(case):
    rows = []
    groups = {}
    for kind, name in enumerate(("drn", "riv", "reducing_wel", "evt")):
        start = len(rows)
        entries = getattr(case, name + "_entries")
        if entries is not None:
            if kind == 3:
                for j, i in enumerate(entries.cells):
                    a, b = entries.knot_offsets[j : j + 2]
                    rows.append(
                        (
                            int(i),
                            kind,
                            entries.parameters[j].tolist(),
                            entries.knots[a:b].tolist(),
                        )
                    )
            else:
                for j, i in enumerate(entries.flat_cells):
                    c = entries.conductance[j]
                    if kind == 0:
                        values = [c, entries.first_level[j], 0.0, 0.0]
                    elif kind == 1:
                        values = [
                            c,
                            entries.second_level[j],
                            entries.third_level[j],
                            0.0,
                        ]
                    else:
                        values = [
                            c,
                            entries.third_level[j],
                            entries.second_level[j],
                            0.0,
                        ]
                    rows.append((int(i), kind, values, []))
        elif kind < 2:
            values = (
                (case.drn_conductance, case.drn_elevation)
                if not kind
                else (case.riv_conductance, case.riv_stage, case.riv_bottom)
            )
            if values[0] is not None:
                for i in np.flatnonzero(values[0]):
                    rows.append(
                        (
                            int(i),
                            kind,
                            [v.flat[i] for v in values] + [0.0] * (4 - len(values)),
                            [],
                        )
                    )
        groups[name] = slice(start, len(rows))
    return rows, groups


def _channels(packages, active, fixed, history, dt):
    records, order, physical = [], [], []
    for p, pkg in enumerate(packages):
        net = pkg.network
        if net.diversions or np.any(pkg.reach_status != 1) or np.any(pkg.evaporation):
            raise NotImplementedError(
                "Rust routing requires active reaches without diversions or in-channel evaporation"
            )
        stored = bool(dt and pkg.storage_weight is not None)
        prev = history[p] if history else None
        if prev is None and stored:
            prev = pkg.initial_state()
        if prev is not None and prev.network_id != net.fingerprint:
            raise ValueError("Stream state belongs to another network")
        physical.append(
            replace(
                pkg, previous=prev if stored else None, timestep=dt if stored else None
            )
        )
        cells = net.groundwater_mapping(active=active, fixed=fixed)
        geometry = pkg.hydraulic_geometry()
        weights = pkg.connection_weights()
        ranks = {}
        offset = len(order)
        for level in net.levels:
            for raw in level:
                i = int(raw)
                ranks[i] = len(records)
                order.append(i + offset)
                parents = [
                    (ranks[int(parent)], float(weights[j]))
                    for j, (parent, _, _) in enumerate(
                        net.predecessors[i], int(net.connection_offsets[i])
                    )
                ]
                old = [prev.upstream[i], prev.downstream[i]] if stored else [0.0, 0.0]
                records.append(
                    (
                        int(cells[i]) if cells[i] >= 0 else None,
                        geometry[i].tolist(),
                        parents,
                        [pkg.inflow[i], pkg.lateral[i], pkg.rainfall[i]],
                        pkg.unit_conversion,
                        old,
                        dt if stored else 0.0,
                        pkg.storage_weight if stored else 1.0,
                        list(pkg.hydraulic_reach(index=i).cross_section),
                    )
                )
    return records, np.array(order, dtype=int), tuple(physical)


class RustDarcySolver3D:
    """Optional CPU solver with explicit, independent acceptance by default."""

    backend = "rust"
    device = "cpu"

    def __init__(
        self,
        *,
        nx,
        ny,
        nz,
        dx,
        dy=None,
        dz=None,
        device="cpu",
        threads=1,
        formulation="mf6_6_6_2_npf",
        implementation="fast",
        solver="kcycle",
    ):
        if (
            str(device) != "cpu"
            or formulation != "mf6_6_6_2_npf"
            or implementation != "fast"
            or solver != "kcycle"
        ):
            raise ValueError("Rust supports CPU fast layered mf6_6_6_2_npf only")
        if min(nx, ny, nz, threads) < 1 or any(
            int(n) != n for n in (nx, ny, nz, threads)
        ):
            raise ValueError("Positive integral dimensions and thread count required")
        try:
            from darcywarp_rust import Engine
        except ImportError as exc:
            raise ImportError(
                "Build the Rust backend with python -m pip install ./rust/dw-python"
            ) from exc
        self._engine_type = Engine
        self.shape = (nz, ny, nx)
        self.dx = _array(dx, (nx,))
        self.dy = _array(dx if dy is None else dy, (ny,))
        self.dz = dz
        self.threads = threads
        self._native = None
        self._epoch = 0
        self._valid = False
        self._history = ()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._native = None
        self._invalidate()

    def _invalidate(self):
        self._epoch += 1
        self._valid = False

    def build_from_layers(
        self,
        *,
        z_interfaces,
        kx_field,
        ky_field,
        kz_field,
        active,
        bc_mask,
        bc_values,
        initial_head=None,
        rhs=None,
        R_field=None,
        pass_through=None,
        wel_entries=None,
        ghb_conductance=None,
        ghb_head=None,
        ghb_mask=None,
        drn_conductance=None,
        drn_elevation=None,
        drn_mask=None,
        riv_conductance=None,
        riv_stage=None,
        riv_bottom=None,
        riv_mask=None,
        drn_entries=None,
        riv_entries=None,
        reducing_wel_entries=None,
        evt_entries=None,
        hfb_entries=None,
        sfr_packages=(),
    ):
        shape = self.shape
        nz, ny, nx = shape
        active = _array(active, shape, bool)
        fixed = _array(bc_mask, shape, bool)
        passes = None if pass_through is None else _array(pass_through, shape, bool)
        masks = dict(active=active, fixed=fixed)
        gc, gh = validate_ghb_fields(
            **masks, conductance=ghb_conductance, head=ghb_head, mask=ghb_mask
        )
        dc, de = validate_drn_fields(
            **masks, conductance=drn_conductance, elevation=drn_elevation, mask=drn_mask
        )
        rc, rs, rb = validate_riv_fields(
            **masks,
            conductance=riv_conductance,
            stage=riv_stage,
            bottom=riv_bottom,
            mask=riv_mask,
        )
        k = tuple(_array(v, shape) for v in (kx_field, ky_field, kz_field))
        case = NPF662LayeredCase(
            **masks,
            dx=self.dx,
            dy=self.dy,
            z_interfaces=_array(z_interfaces, (nz + 1, ny, nx)),
            kx=k[0],
            ky=k[1],
            kz=k[2],
            values=_array(bc_values, shape),
            initial=_array(bc_values if initial_head is None else initial_head, shape),
            source=_array(0.0 if rhs is None else rhs, shape),
            pass_through=passes,
            ghb_head=gh,
            ghb_conductance=gc,
            drn_conductance=dc,
            drn_elevation=de,
            riv_conductance=rc,
            riv_stage=rs,
            riv_bottom=rb,
            drn_entries=drn_entries,
            riv_entries=riv_entries,
            reducing_wel_entries=reducing_wel_entries,
            evt_entries=evt_entries,
            hfb_entries=hfb_entries,
            sfr_packages=tuple(sfr_packages),
        )
        case.validate()
        status = active.astype(np.int32) + fixed
        if passes is not None:
            status[passes] = -1
        barriers = [
            (
                int(np.ravel_multi_index(i, shape)),
                int(np.ravel_multi_index(j, shape)),
                v,
            )
            for i, j, v in case.hfb_entries or ()
        ]
        wells = validate_well_entries(entries=wel_entries, shape=shape, active=active)
        recharge = _array(0.0 if R_field is None else R_field, (ny, nx))
        native = self._engine_type(
            shape,
            self.dx,
            self.dy,
            case.z_interfaces.ravel(),
            status.ravel(),
            np.stack(k, axis=-1).ravel(),
            barriers,
            self.threads,
        )
        self._native, self._case = native, case
        self._wells, self._recharge = wells, recharge
        self._area = self.dy[:, None] * self.dx
        self._history = ()
        self._invalidate()

    def update_K_fields(self, *, kx_field, ky_field, kz_field):
        k = [_array(x, self.shape) for x in (kx_field, ky_field, kz_field)]
        self._native.update_k(np.stack(k, axis=-1).ravel())
        self._case = replace(self._case, kx=k[0], ky=k[1], kz=k[2])
        self._invalidate()

    def _change(self, **fields):
        case = replace(self._case, **fields)
        case.validate()
        self._case = case
        self._invalidate()

    def update_initial_head(self, *, initial_head):
        self._change(initial=_array(initial_head, self.shape))

    def update_rhs(self, *, rhs):
        self._change(source=_array(rhs, self.shape))

    def update_boundary_values(self, *, bc_values):
        self._change(values=_array(bc_values, self.shape))

    def update_drn_entries(self, *, entries):
        self._change(drn_entries=entries)

    def update_riv_entries(self, *, entries):
        self._change(riv_entries=entries)

    def update_evt_entries(self, *, entries):
        self._change(evt_entries=entries)

    def update_reducing_wel_entries(self, *, entries):
        self._change(reducing_wel_entries=entries)

    def update_sfr_packages(self, *, packages):
        self._change(sfr_packages=tuple(packages))

    def _update_rhs_and_wel(self, *, rhs, entries):
        wells = validate_well_entries(
            entries=entries, shape=self.shape, active=self._case.active
        )
        self.update_rhs(rhs=rhs)
        self._wells = wells

    def update_ghb(self, *, ghb_conductance, ghb_head, ghb_mask=None):
        c, h = validate_ghb_fields(
            conductance=ghb_conductance,
            head=ghb_head,
            mask=ghb_mask,
            active=self._case.active,
            fixed=self._case.fixed,
        )
        self._change(ghb_conductance=c, ghb_head=h)

    def restore_sfr_state(self, *, states):
        if len(states) != len(self._case.sfr_packages):
            raise ValueError("Stream state count")
        self._history = tuple(states)
        self._invalidate()

    def sfr_state(self):
        return self._history

    def _forcing(self, rhs, recharge, wells):
        active = self._case.active
        if np.any(recharge[~active.any(axis=0)] != 0):
            raise ValueError("No recharge receiver")
        top = active.argmax(axis=0)
        r = np.zeros_like(rhs)
        np.put_along_axis(r, top[None], (recharge * self._area)[None], axis=0)
        source = rhs + r
        gross = np.abs(rhs) + np.abs(r)
        if wells is not None:
            np.add.at(source, tuple(wells.cells.T), wells.rates)
            np.add.at(gross, tuple(wells.cells.T), abs(wells.rates))
        return source, np.maximum(gross, abs(source)), r

    def solve(
        self,
        *,
        transient=False,
        dt=None,
        head_prev=None,
        ss=0.0,
        sy=0.0,
        unconfined=False,
        npf_cell_type=None,
        npf_final_relative_tolerance=1e-10,
        npf_final_physical_tolerance=1e-12,
        npf_final_head_tolerance_m=1e-8,
        linear_tolerance=1e-10,
        acceptance_mode="independent",
        npf_layout="packed",
        npf_krylov_method="auto",
        max_cycles=400,
        max_outer=80,
        krylov_restart=24,
        return_info=True,
        _forcing=None,
    ):
        if self._native is None:
            raise RuntimeError("Build the model first")
        if npf_layout != "packed" or npf_krylov_method not in ("auto", "fgmres"):
            raise ValueError("Rust requires packed storage and auto or fgmres")
        if acceptance_mode not in ("independent", "native"):
            raise ValueError("Unknown acceptance mode")
        if transient and (head_prev is None or dt is None or not dt > 0.0):
            raise ValueError("Transient flow requires previous heads and positive dt")
        if not transient and (dt is not None or head_prev is not None):
            raise ValueError("Set transient=True for storage")
        start = perf_counter()
        base = self._case
        if _forcing is None:
            _forcing = (
                base.source,
                self._recharge,
                self._wells,
                base.sfr_packages,
                base.initial,
            )
        rhs, recharge, wells, packages, initial = _forcing
        duration = float(dt) if transient else 0.0
        records, order, packages = _channels(
            packages, base.active, base.fixed, self._history, duration
        )
        source, gross, r = self._forcing(rhs, recharge, wells)
        types = _array(
            int(unconfined) if npf_cell_type is None else npf_cell_type,
            self.shape,
            np.int32,
        )
        if types.any() and not unconfined:
            raise ValueError("Convertible cells require unconfined=True")
        case = replace(
            base,
            cell_type=types,
            initial=initial,
            source=source,
            source_gross=gross,
            sfr_packages=packages,
        )
        case.validate()
        stress, groups = _stress(case)
        prev = _array(head_prev, self.shape) if transient else initial
        ss, sy = _array(ss, self.shape), _array(sy, self.shape)
        empty = np.zeros(self.shape)
        args = [
            initial,
            case.values,
            source,
            case.ghb_conductance,
            case.ghb_head,
            prev,
            ss,
            sy,
        ]
        independent = acceptance_mode == "independent"
        old = self._native.checkpoint() if self._valid and independent else None
        clock = perf_counter()
        result = self._native.solve(
            [(empty if x is None else x).ravel() for x in args],
            types.ravel(),
            duration,
            stress,
            records,
            [max_outer, max_cycles, krylov_restart],
            [
                npf_final_relative_tolerance,
                npf_final_physical_tolerance,
                npf_final_head_tolerance_m,
                linear_tolerance,
            ],
            npf_krylov_method == "fgmres",
        )
        audit = perf_counter()
        head = result.pop("head").reshape(self.shape)
        streams = np.empty((len(order), 6))
        if order.size:
            streams[order] = result.pop("streams")
        checks = None
        try:
            if independent:
                ref = (
                    NPF662TransientReference(
                        case=case, previous=prev, dt=dt, ss=ss, sy=sy
                    )
                    if transient
                    else NPF662Reference(case=case)
                )
                checks, fields = ref.evaluate(
                    head=head,
                    relative_tolerance=npf_final_relative_tolerance,
                    physical_tolerance=npf_final_physical_tolerance,
                    head_tolerance_m=npf_final_head_tolerance_m,
                )
                if not checks["independent_accepted"]:
                    raise RuntimeError(
                        f"Independent residual failed, RMS {checks['physical_rms']:.5g}, relative {checks['relative_cell_imbalance']:.5g}"
                    )
            offset = 0
            history = []
            for pkg in packages:
                part = streams[offset : offset + len(pkg.inflow)]
                history.append(
                    ChannelState(
                        upstream=part[:, 3],
                        downstream=part[:, 1],
                        network_id=pkg.network.fingerprint,
                    )
                    if pkg.storage_weight is not None
                    else None
                )
                offset += len(part)
        except Exception:
            if old is not None:
                self._native.restore(old)
            else:
                self._invalidate()
            raise
        self._epoch += 1
        self._valid = True
        self._history = tuple(history)
        self._order, self._groups = order, groups
        self._last = (case, head.copy(), streams, wells, r, duration)
        result.update(
            backend="rust",
            npf_layout="packed",
            converged=True,
            stop_reason="accepted",
            seconds=audit - clock,
            numerical_setup_seconds=clock - start,
            independent_acceptance_seconds=perf_counter() - audit,
            independent_acceptance=checks,
            revision=self._epoch,
            streams=streams.copy(),
            physical_acceptance={
                k: result[k]
                for k in (
                    "physical_rms",
                    "relative_cell_imbalance",
                    "signed_imbalance",
                    "max_cell_residual",
                )
            },
        )
        return (head, result) if return_info else head

    def budget(self):
        if not self._valid:
            raise RuntimeError("No accepted solution")
        case, head, streams, wells, r, dt = self._last
        data = self._native.budget()
        flux = data["flux"].reshape(self.shape + (3,))
        residual = data["residual"].reshape(self.shape)
        ghb = (
            np.zeros_like(head)
            if case.ghb_conductance is None
            else case.ghb_conductance * (head - case.ghb_head)
        )
        return dict(
            flux=flux,
            storage=data["storage"].reshape(self.shape),
            ghb=ghb,
            source=case.source.copy(),
            recharge=r.copy(),
            streams=streams.copy(),
            chd=np.where(case.fixed, residual, 0.0),
            residual=np.where(case.fixed, 0.0, -residual),
            wel=np.empty(0) if wells is None else wells.rates.copy(),
            dt=dt,
            **{k: data["stress"][v] for k, v in self._groups.items()},
        )

    def solve_transient_npf(
        self,
        *,
        dt,
        head_prev,
        source_factors=None,
        recharge_rates=None,
        wel_rates=None,
        sfr_forcing=None,
        steps=None,
        **kwargs,
    ):
        times = np.asarray(dt, dtype=float)
        if times.ndim > 1:
            raise ValueError("Expected scalar or 1D timestep lengths")
        if times.ndim == 0:
            if steps is None:
                steps = next(
                    (
                        len(x)
                        for x in (source_factors, wel_rates, sfr_forcing)
                        if x is not None and np.ndim(x) != 0
                    ),
                    1,
                )
            times = np.full(steps, times.item())
        n = len(times)
        if not n or not np.isfinite(times).all() or np.any(times <= 0):
            raise ValueError("Invalid timestep lengths")
        factors = np.broadcast_to(
            1.0 if source_factors is None else source_factors, (n,)
        )
        rates = np.broadcast_to(
            self._recharge if recharge_rates is None else recharge_rates,
            (n, *self.shape[1:]),
        )
        wells = (
            [self._wells] * n
            if wel_rates is None
            else [
                validate_well_entries(
                    entries=x, shape=self.shape, active=self._case.active
                )
                for x in wel_rates
            ]
        )
        packages = [self._case.sfr_packages] * n if sfr_forcing is None else sfr_forcing
        if len(wells) != n or len(packages) != n:
            raise ValueError("Schedule length mismatch")
        head = _array(head_prev, self.shape)
        heads = []
        periods = []
        for j, t in enumerate(times):
            head, info = self.solve(
                transient=True,
                dt=t,
                head_prev=head,
                _forcing=(
                    self._case.source * factors[j],
                    rates[j],
                    wells[j],
                    packages[j],
                    head,
                ),
                **kwargs,
            )
            heads.append(head)
            periods.append(info)
        return np.stack(heads), dict(
            converged=True, accepted_steps=n, periods=periods, backend="rust"
        )

    def linearize(self):
        return RustLinearization(self)

    def log_k_gradient(self, observations):
        """Observations are (flat cell, target, inverse standard deviation)."""
        if not self._valid:
            raise RuntimeError("No accepted solution")
        loss, g = self._native.log_k_gradient(observations)
        return loss, g.reshape(self.shape)


class RustLinearization:
    """Actions on the last accepted physical state, or a replayed checkpoint.

    The raw action accepts 7 stream input columns (external, lateral, rain,
    bed K, roughness, previous inflow and previous outflow) and 4 output
    columns (depth, outflow, exchange and inflow). Public reach order is
    independent of the internal topological sort.
    """

    def __init__(self, solver):
        self.solver = solver
        self._replay = None
        self.diagnostics = {}
        self.refresh()

    def refresh(self, *, conductivity_changed=False):
        s = self.solver
        if s is None or not s._valid:
            raise RuntimeError("Linearization needs an accepted state")
        self._epoch = s._epoch
        self._engine = s._native
        self._order = s._order
        self._groups = s._groups
        if conductivity_changed:
            self._replay = None

    def close(self):
        self.solver = self._engine = self._replay = None

    def _check(self):
        if (
            self.solver is None
            or self._epoch != self.solver._epoch
            or not self.solver._valid
        ):
            raise RuntimeError("Stale linearization, refresh after an accepted solve")

    def checkpoint(self):
        self._check()
        return (self._engine.checkpoint(), self._order.copy(), self._groups.copy())

    def restore(self, saved):
        self._check()
        if self._replay is None:
            self._replay = self.solver._native.workspace()
        snap, order, groups = saved
        self._replay.restore(snap)
        self._engine = self._replay
        self._order, self._groups = order, groups

    def _shape(self, key, controls):
        if key in ("conductivity", "flux"):
            return (*self.solver.shape, 3)
        if key == "sfr":
            return (len(self._order), 7 if controls else 4)
        if key == "stress":
            n = self._groups["evt"].stop
            return (n, 4) if controls else (n,)
        if key == "hfb":
            return (len(self.solver._case.hfb_entries or ()),)
        return self.solver.shape

    def _result(self, data, reverse):
        self.diagnostics = dict(
            iterations=data.pop("iterations"), true_relative=data.pop("relative")
        )
        for key in data:
            data[key] = data[key].reshape(self._shape(key, reverse))
            if key == "sfr":
                data[key] = data[key][np.argsort(self._order)]
        return data

    def action(self, seeds, fields, *, reverse=False):
        self._check()
        data = {}
        for key, x in seeds.items():
            a = np.asarray(x, dtype=float)
            if a.shape != self._shape(key, not reverse):
                raise ValueError(f"Invalid {key} seed shape")
            if key == "sfr":
                a = a[self._order]
            data[key] = a.ravel()
        return self._result(self._engine.action(data, list(fields), reverse), reverse)

    def jvp(self, direction, *, face_flows=False, boundary_flows=False):
        fields = ["head"]
        if face_flows:
            fields.append("flux")
        if boundary_flows:
            fields.extend(["ghb", "stress", "sfr"])
        data = self.action(direction, fields)
        result = [data["head"]]
        if face_flows:
            result.append(data["flux"])
        if boundary_flows:
            result.append(
                dict(
                    ghb=data["ghb"],
                    sfr=data["sfr"],
                    **{key: data["stress"][sl] for key, sl in self._groups.items()},
                )
            )
        return tuple(result) if len(result) > 1 else result[0]

    def vjp(
        self,
        head_weights,
        *,
        face_forcing=None,
        boundary_forcing=None,
        fields=("conductivity", "source"),
    ):
        seeds = dict(head=head_weights)
        if face_forcing is not None:
            seeds["flux"] = face_forcing
        if boundary_forcing:
            seeds["stress"] = np.zeros(self._shape("stress", False))
            for key, v in boundary_forcing.items():
                if key in ("ghb", "sfr"):
                    seeds[key] = v
                else:
                    seeds["stress"][self._groups[key]] = v
        return self.action(seeds, fields, reverse=True)

    def objective_gradient(
        self, residual, weights, *, fields=("conductivity", "source")
    ):
        self._check()
        r, w = (_array(x, self.solver.shape).ravel() for x in (residual, weights))
        loss, result = self._engine.objective_gradient(r, w, list(fields))
        return loss, self._result(result, True)
