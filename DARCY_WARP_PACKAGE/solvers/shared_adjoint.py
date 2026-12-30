# SPDX-License-Identifier: AGPL-3.0-or-later
"""DIS control and observation maps for resident Vulkan implicit derivatives."""
from copy import copy
from dataclasses import dataclass

import numpy as np

from ..grid import cell_area
from ..physics.drn_riv_3d import _reducing_wel_rates
from ..physics.evt_3d import evt_entry_terms
from ..validation.npf662_reference import quadratic_saturation_derivative


def _accepted(model):
    session = model._session
    state = None if session is None else session._npf662_workspace_holder.get("vulkan_linearization")
    if state is None or state[0] != session.revision:
        raise RuntimeError("Solve with npf_vulkan_calibration=True for the current model first")
    return state


def _checked(field, shape):
    data = np.asarray(field, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"Expected finite values with shape {shape}")
    return data


def solve_history(model, forcing, transpose):
    return _solve_state(_accepted(model), forcing, transpose)


def _solve_state(state, forcing, transpose, checkpoint=None):
    _, plan, ref, _, _ = state
    values = _checked(forcing, (plan.settings["steps"], *ref.shape))
    options = {} if checkpoint is None else dict(checkpoint=checkpoint)
    # Contiguous free-row order is the worker ABI. Reusing the flat
    # index avoids rebuilding three coordinate arrays for every action.
    rows = getattr(ref, "_vulkan_free_rows", None)
    if rows is None:
        rows = ref._vulkan_free_rows = np.flatnonzero(ref.free)
    steps = values.shape[0]
    forcing = np.take(values.reshape(steps, -1), rows, axis=1)
    packed, reports = plan.solve_linearized(forcing, transpose=transpose, **options)
    result = np.zeros(values.shape)
    result.reshape(steps, -1)[:, rows] = packed
    return result, reports


def _records(ref, head, low):
    """Outflow derivatives with respect to head and each physical entry."""
    result = {}
    h = head.ravel()
    drn = ref.drn_csr
    if drn is not None:
        rise = h[drn.flat_cells]-drn.first_level
        if low is not None:
            rise += low.ravel()[drn.flat_cells]
        slope = drn.conductance*(rise > 0.)
        result["drn"] = drn.flat_cells, slope, np.column_stack((np.maximum(rise, 0.), -slope))
    riv = ref.riv_csr
    if riv is not None:
        local = h[riv.flat_cells]
        slope = riv.conductance*(local > riv.third_level)
        change = np.maximum(local, riv.third_level)-riv.second_level
        result["riv"] = riv.flat_cells, slope, np.column_stack((change, -riv.conductance, riv.conductance-slope))
    well = ref.case.reducing_wel_entries
    if well is not None:
        high, low = well.second_level, well.third_level
        local = h[well.flat_cells]
        t = np.clip((local-low)/(high-low), 0., 1.)
        _, slope = _reducing_wel_rates(head=local, upper=high, lower=low, withdrawal=well.conductance)
        result["reducing_wel"] = well.flat_cells, slope, np.column_stack(
            (t*t*(3.-2.*t), -t*slope, (t-1.)*slope))
    evt = ref.case.evt_entries
    if evt is not None:
        _, slope, _ = evt_entry_terms(head=head, entries=evt)
        maximum, surface, depth, top = evt.parameters.T
        distance = surface-h[evt.cells]
        at_top = distance <= 0.
        inside = (distance > 0.) & (distance < depth)
        t = np.divide(distance, depth, out=np.zeros_like(distance), where=inside)
        fraction = np.where(at_top, top, np.where(inside, 1.-t, 0.))
        surface_slope = np.where(at_top, maximum, 0.)
        for i in np.flatnonzero(inside & (np.diff(evt.knot_offsets) > 0)):
            knots = evt.knots[evt.knot_offsets[i]:evt.knot_offsets[i+1]]
            fraction[i] = np.interp(t[i], np.r_[0., knots[:, 0], 1.], np.r_[top[i], knots[:, 1], 0.])
            surface_slope[i] = maximum[i]*max(0., 1.-t[i]/knots[0, 0])
        result["evt"] = evt.cells, slope, np.column_stack((fraction, -slope, slope*t, surface_slope))
    return result


@dataclass(frozen=True)
class Trajectory:
    """Keep only the packed readback and initial storage data across actions."""
    durations: np.ndarray
    initial: np.ndarray
    initial_tangent: np.ndarray
    heads: np.ndarray


class _PhysicalMap:
    """Partial derivatives at one endpoint, excluding the implicit solve."""

    def __init__(self, ref, head, previous, dt, initial_tangent, channel):
        case = ref.case
        self.shape = ref.shape
        self.fixed = case.fixed.astype(bool)
        self.free = ref.free
        low = getattr(ref, "_vulkan_head_low", None)
        self.records = _records(ref, head, low)
        self.fields = dict.fromkeys(("source", "fixed", "ss", "sy", "previous", "ghb_conductance", "ghb_head"),
                                    self.shape)
        self.fields["conductivity"] = self.shape+(3,)
        self.channel = channel
        if channel is not None:
            self.fields.update(channel.fields)
        for name, (_, _, partials) in self.records.items():
            self.fields[name] = partials.shape
        self.ghb = ref.ghb_conductance
        self.ghb_level = head-ref.ghb_head if case.ghb_conductance is not None else np.zeros(self.shape)
        self.has_ghb = case.ghb_conductance is not None
        if low is not None and self.has_ghb:
            self.ghb_level += low
        self.left, self.right, self.axis = ref.left, ref.right, 2-ref.axes
        # DIS owns one positive and one negative face per axis per cell.
        # A vertical pass-through link replaces the absent adjacent face.
        slots = getattr(ref, "_vulkan_face_slots", None)
        if slots is None:
            slots = ref._vulkan_face_slots = (3*self.left+self.axis, 3*self.right+self.axis)
        self.left_slot, self.right_slot = slots
        if hasattr(ref, "face_partials"):
            _, self.dl, self.dr, sat, _, q = ref.face_partials(head=head, head_low=low)
        else:
            conductance, self.dl, self.dr, sat = ref.face_terms(head=head)
            q = conductance*(head.ravel()[self.left]-head.ravel()[self.right])
        self.storage = {}
        if previous is not None:
            old, _ = quadratic_saturation_derivative(head=previous, bottom=case.bottoms,
                thickness=case.thicknesses, cell_type=case.cell_types)
            scale = -case.thicknesses*cell_area(case.dx, case.dy, self.shape)/dt
            elastic = sat*(head-previous)+(sat-old)*(
                previous-case.bottoms-.5*case.thicknesses*(sat+old))
            self.storage = dict(ss=scale*elastic, sy=scale*(sat-old), previous=initial_tangent)
        self._conductivity(case, q, ref.c0)

    def retained_bytes(self):
        """Conservative array cost for another endpoint on this fixed grid."""
        arrays = [self.fixed, self.axis, self.ghb_level, self.dl, self.dr, self.dk_left, self.dk_right]
        arrays.extend(self.storage.values())
        for record in self.records.values():
            arrays.extend(record)
        if self.barriers is not None:
            arrays.extend(self.barriers)
        return sum(a.nbytes for a in arrays if a is not None)

    def _conductivity(self, case, q, full):
        dx = np.broadcast_to(case.dx, self.shape).ravel()
        dy = np.broadcast_to(np.asarray(case.dy).reshape(-1, 1), self.shape).ravel()
        dz = case.thicknesses.ravel()
        k = np.stack((case.kx, case.ky, case.kz), axis=-1).reshape(-1, 3)
        factor = q*full
        self.barriers = None
        if case.hfb_entries:
            cells, neighbours, values = zip(*case.hfb_entries, strict=True)
            b = np.asarray(values)
            owner = np.ravel_multi_index(np.asarray(cells).T, self.shape)
            axes = (np.asarray(cells)[:, 1] != np.asarray(neighbours)[:, 1]).astype(int)
            keys = 3*owner+axes
            if len(np.unique(keys)) != len(b) or np.any(b == 0.):
                raise ValueError("Zero or overlapping barriers have no unique derivative")
            table = np.full(3*dx.size, -1, dtype=int)
            table[3*self.left+self.axis] = np.arange(len(q))
            indices = table[keys]
            if np.any(indices < 0):
                raise ValueError("Missing active barrier face")
            area = np.where(axes == 0, dy[owner], dx[owner])*.5*(dz[owner]+dz[self.right[indices]])
            self.barriers = indices, np.where(b > 0., factor[indices]/(area*b*b), q[indices]/b)
            factor[indices] /= np.where(b < 0., -b, 1.)
            self.fields["hfb"] = b.shape

        square_layer = (self.shape[0] == 1 and np.ndim(case.dx) == np.ndim(case.dy) == 0
                        and case.dx == case.dy)

        def partial(rows, slots):
            component = np.take(k, slots)
            if square_layer:
                # The horizontal width squared cancels the plan area.
                return .5*factor/dz[rows]/component/component
            width = np.where(self.axis == 0, dx[rows], np.where(self.axis == 1, dy[rows], dz[rows]))
            return .5*factor*(width/component)**2/(dx[rows]*dy[rows]*dz[rows])

        self.dk_left = partial(self.left, self.left_slot)
        self.dk_right = partial(self.right, self.right_slot)

    def tangent_rhs(self, direction):
        if set(direction).difference(self.fields):
            raise ValueError("Unsupported NPF control")
        seeds = {key: _checked(v, self.fields[key]) for key, v in direction.items()}
        fixed = np.where(self.fixed, seeds.get("fixed", 0.), 0.)
        direct = np.zeros_like(self.dl)
        if "conductivity" in seeds:
            dk = seeds["conductivity"].ravel()
            direct = self.dk_left*dk[self.left_slot]+self.dk_right*dk[self.right_slot]
        if "hfb" in seeds:
            edges, partial = self.barriers
            direct[edges] += partial*seeds["hfb"]
        flow = direct
        if "fixed" in seeds:
            flow = direct + self.dl*fixed.ravel()[self.left] + self.dr*fixed.ravel()[self.right]
        ghb = self.ghb_level*seeds.get("ghb_conductance", 0.)-self.ghb*seeds.get("ghb_head", 0.)
        rhs = np.ascontiguousarray(seeds.get("source", 0.)-ghb)
        for name, partial in self.storage.items():
            if name in seeds:
                rhs += partial*seeds[name]
        np.add.at(rhs.ravel(), self.left, -flow)
        np.add.at(rhs.ravel(), self.right, flow)
        outputs = {}
        for name, (cells, _, partials) in self.records.items():
            outputs[name] = np.sum(partials*seeds.get(name, 0.), axis=1)
            np.add.at(rhs.ravel(), cells, -outputs[name])
        if self.channel is not None and self.channel.fields.keys() & seeds.keys():
            outputs.update(self.channel.tangent(None, seeds))
            np.add.at(rhs.ravel(), self.channel.cells, -outputs["sfr"][:, 2])
        return rhs, (fixed, direct, ghb, outputs)

    def tangent_output(self, response, terms, face_flows, boundary_flows):
        fixed, direct, ghb, outputs = terms
        dh = response+fixed
        result = [dh]
        if face_flows:
            dq = np.zeros(self.fields["conductivity"])
            dq.reshape(-1, 3)[self.left, self.axis] = direct+self.dl*dh.ravel()[self.left]+self.dr*dh.ravel()[self.right]
            result.append(dq)
        if boundary_flows:
            if self.channel is not None:
                for name, value in self.channel.tangent(dh, {}).items():
                    outputs[name] = outputs.get(name, 0.) + value
            if self.has_ghb:
                outputs["ghb"] = ghb+self.ghb*dh
            for name, (cells, slope, _) in self.records.items():
                outputs[name] += slope*dh.ravel()[cells]
            result.append(outputs)
        return tuple(result) if len(result) > 1 else dh

    def reverse_rhs(self, forcing, face_forcing, boundary_forcing, carry=None):
        rhs = _checked(forcing, self.shape).copy(order="C")
        flow = 0.
        if face_forcing is not None:
            dq = _checked(face_forcing, self.fields["conductivity"])
            flow = dq.reshape(-1, 3)[self.left, self.axis]
            np.add.at(rhs.ravel(), self.left, self.dl*flow)
            np.add.at(rhs.ravel(), self.right, self.dr*flow)
        boundaries = {}
        for name, values in (boundary_forcing or {}).items():
            if name == "ghb" and self.has_ghb:
                boundaries[name] = _checked(values, self.shape)
                rhs += self.ghb*boundaries[name]
            elif self.channel is not None and name in self.channel.outputs:
                boundaries[name] = _checked(values, self.channel.outputs[name])
            elif name in self.records:
                cells, slope, _ = self.records[name]
                boundaries[name] = _checked(values, slope.shape)
                np.add.at(rhs.ravel(), cells, slope*boundaries[name])
            else:
                raise ValueError("Unavailable NPF boundary flux")
        if self.channel is not None and (carry is not None or self.channel.outputs.keys() & boundaries.keys()):
            slope, _ = self.channel.reverse(boundaries, carry=carry)
            np.add.at(rhs.ravel(), self.channel.cells, slope)
        return rhs, (flow, boundaries)

    def pullback(self, adj, keys, rhs, terms, carry=None):
        flow, boundaries = terms
        jump = adj.ravel()[self.right]-adj.ravel()[self.left]
        flux_seed = flow+jump if np.ndim(flow) else jump
        gradients = {}
        if self.channel is not None and self.channel.fields.keys() & set(keys):
            _, partials = self.channel.reverse(boundaries, adj, carry)
            for name in self.channel.fields:
                if name in keys:
                    gradients[name] = partials[name]
        for key in keys:
            if key in gradients:
                continue
            if key == "source":
                gradients[key] = adj
            elif key == "fixed":
                np.add.at(rhs.ravel(), self.left, self.dl*jump)
                np.add.at(rhs.ravel(), self.right, self.dr*jump)
                gradients[key] = np.where(self.fixed, rhs, 0.)
            elif key == "conductivity":
                value = np.zeros(self.fields[key])
                value.ravel()[self.left_slot] = self.dk_left*flux_seed
                value.ravel()[self.right_slot] += self.dk_right*flux_seed
                gradients[key] = value
            elif key == "hfb":
                edges, partial = self.barriers
                gradients[key] = flux_seed[edges]*partial
            elif key in self.records:
                cells, _, partials = self.records[key]
                gradients[key] = partials*(boundaries.get(key, 0.)-adj.ravel()[cells])[:, None]
            elif key in ("ghb_head", "ghb_conductance"):
                partial = self.ghb_level if key == "ghb_conductance" else -self.ghb
                gradients[key] = (boundaries.get("ghb", 0.)-adj)*partial
            else:
                gradients[key] = np.where(self.free, adj*self.storage.get(key, 0.), 0.)
        return gradients

class _FieldShape(tuple):
    """DIS dimensions usable as either an array shape or a field descriptor."""

    @property
    def shape(self):
        return tuple(self)


@dataclass(frozen=True, eq=False)
class _Checkpoint:
    """Device fields plus the accepted host control map at fixed geometry."""
    token: object
    revision: int
    state: tuple
    device: object

    @property
    def memory_bytes(self):
        return self.device.memory_bytes

    def close(self):
        self.device.close()


class VulkanLinearization:
    """Matrix-free DIS actions on the last accepted solve or native history.

    History heads, fluxes and additive source perturbations have a leading
    time axis. Conductivity, fixed heads, storage and package controls are
    shared. The previous-head control acts only on the initial condition.
    The resident solver propagates the storage coupling in both directions.
    """

    def __init__(self, solver):
        self.solver = solver
        self.closed = False
        self.refresh()

    def _current(self):
        """Return the current accepted workspace for fixed-grid replay."""
        if self.closed:
            raise RuntimeError("Linearization closed")
        return _accepted(self.solver)[1]

    def refresh(self, *, conductivity_changed=True):
        if self.closed:
            raise RuntimeError("Linearization closed")
        accepted = _accepted(self.solver)
        revision = self.solver._session.face_revision
        if not conductivity_changed and self.face_revision != revision:
            raise RuntimeError("Face conductances changed. Refresh with conductivity_changed=True")
        if conductivity_changed:
            self._token = object()
        self.face_revision = revision
        self.current = accepted
        self.w = accepted[1]
        self._bind(accepted, None)

    def _bind(self, state, checkpoint):
        self.state = state
        self._checkpoint = checkpoint
        _, plan, ref, endpoint, _ = state
        if endpoint is None:
            raise ValueError("Use the native history driver for physical trajectory derivatives")
        self.history = isinstance(endpoint, Trajectory)
        self.steps = plan.settings["steps"]
        self.shape = (self.steps, *ref.shape) if self.history else ref.shape
        self._cached_maps = {}
        self.first = self._map(0)
        # Short repeated calibration sweeps can reuse all physical partials.
        # Keep streaming long trajectories with one scratch endpoint.
        self._retain_maps = self.history and (self.steps-1)*self.first.retained_bytes() <= 64 << 20
        self.fields = {name: _FieldShape(shape) for name, shape in self.first.fields.items()}
        self.fields["source"] = _FieldShape(self.shape)
        self.diagnostics = {}

    def checkpoint(self):
        """Capture the current linearization without downloading a trajectory."""
        self._check((), False)
        if self._checkpoint is not None:
            raise RuntimeError("Refresh before capturing the current accepted step")
        revision, plan, ref, endpoint, channels = self.state
        # The reference refreshes package and storage attributes by
        # reassignment. Retain their bindings and share immutable geometry.
        state = (revision, plan, copy(ref), endpoint, channels)
        return _Checkpoint(self._token, self.face_revision, state, plan.checkpoint_linearized())

    def restore(self, state):
        """Select a saved Jacobian for actions without rolling back the model."""
        self._check((), False)
        if (not isinstance(state, _Checkpoint) or state.token is not self._token
                or state.revision != self.face_revision or state.device.slot is None):
            raise RuntimeError("Incompatible NPF checkpoint")
        self._bind(state.state, state.device)

    def _map(self, index):
        _, _, ref, endpoint, channels = self.state
        channel = channels[index] if channels is not None else None
        if not self.history:
            return _PhysicalMap(ref, endpoint, getattr(ref, "previous", None),
                                getattr(ref, "dt", None), getattr(ref, "preconditioner_storage", None), channel)
        head = np.where(ref.case.fixed, ref.case.values, endpoint.initial)
        head[ref.free] = endpoint.heads[index]
        previous = endpoint.initial
        if index:
            previous = previous.copy()
            previous[ref.free] = endpoint.heads[index-1]
        return _PhysicalMap(ref, head, previous, endpoint.durations[index], endpoint.initial_tangent, channel)

    def _maps(self, reverse=False):
        indices = range(self.steps-1, -1, -1) if reverse else range(self.steps)
        for index in indices:
            if not index:
                mapping = self.first
            elif index in self._cached_maps:
                mapping = self._cached_maps[index]
            else:
                mapping = self._map(index)
                if self._retain_maps:
                    self._cached_maps[index] = mapping
            yield index, mapping

    def _check(self, keys, device):
        if device:
            raise ValueError("Vulkan returns NumPy fields across the worker boundary")
        if self.closed or self.current is not _accepted(self.solver):
            raise RuntimeError("Refresh the linearization after a new solve")
        if set(keys).difference(self.fields):
            raise ValueError("Unsupported NPF control")

    def _solve(self, rhs, transpose):
        transfers = getattr(self.state[1], "take_transfers", None)
        if transfers is not None:
            transfers()
        result, reports = _solve_state(self.state, rhs, transpose, self._checkpoint)
        if self.history:
            self.diagnostics = dict(periods=reports, iterations=sum(r["iterations"] for r in reports),
                                    seconds=sum(r["seconds"] for r in reports))
        else:
            self.diagnostics = reports[0]
        if transfers is not None:
            self.diagnostics.update(transfers())
        return result

    def jvp(self, direction, *, face_flows=False, boundary_flows=False, device=False):
        self._check(direction, device)
        if not self.history:
            if set(direction) == {"source"} and not face_flows and not boundary_flows:
                source = _checked(direction["source"], self.shape)
                return self._solve(source[None], False)[0]
            rhs, terms = self.first.tangent_rhs(direction)
            return self.first.tangent_output(self._solve(rhs[None], False)[0], terms, face_flows, boundary_flows)
        seeds = dict(direction)
        source = None
        if "source" in seeds:
            source = _checked(seeds.pop("source"), self.shape)
        if source is not None and not seeds and not face_flows and not boundary_flows:
            return self._solve(source, False)
        # Before the solve only controls propagate through the routing law.
        # The device applies head-dependent history inside the linear solve.
        prior = None
        rhs = np.empty(self.shape)
        for index, mapping in self._maps():
            if index:
                seeds.pop("previous", None)
                seeds.pop("sfr_previous_depth", None)
                seeds.pop("sfr_previous", None)
                if prior is not None:
                    seeds["sfr_previous"] = prior
            if source is not None:
                seeds["source"] = source[index]
            rhs[index], terms = mapping.tangent_rhs(seeds)
            prior = terms[-1].get("sfr_state")
        result = self._solve(rhs, False)
        if not face_flows and not boundary_flows:
            if "fixed" in direction:
                result += np.where(self.first.fixed, direction["fixed"], 0.)
            return result
        # Apply the optional observation maps one endpoint at a time.
        faces = np.empty((*self.shape, 3)) if face_flows else None
        boundaries = {}
        seeds = dict(direction)
        seeds.pop("source", None)
        prior = None
        for index, mapping in self._maps():
            if index:
                seeds.pop("previous", None)
                seeds.pop("sfr_previous_depth", None)
                seeds.pop("sfr_previous", None)
                if prior is not None:
                    seeds["sfr_previous"] = prior
            _, terms = mapping.tangent_rhs(seeds)
            outputs = mapping.tangent_output(result[index], terms, face_flows, boundary_flows)
            result[index] = outputs[0]
            if face_flows:
                faces[index] = outputs[1]
            if boundary_flows:
                prior = outputs[-1].get("sfr_state")
                for name, values in outputs[-1].items():
                    if not index:
                        boundaries[name] = np.empty((self.steps, *values.shape))
                    boundaries[name][index] = values
        return (result,) + ((faces,) if face_flows else ()) + ((boundaries,) if boundary_flows else ())

    def vjp(self, forcing, *, face_forcing=None, boundary_forcing=None, fields=None, device=False):
        keys = self.fields if fields is None else tuple(dict.fromkeys(fields))
        self._check(keys, device)
        if not self.history:
            if keys == ("source",) and face_forcing is None and not boundary_forcing:
                seed = _checked(forcing, self.shape)
                return dict(source=self._solve(seed[None], True)[0])
            rhs, terms = self.first.reverse_rhs(forcing, face_forcing, boundary_forcing)
            return self.first.pullback(self._solve(rhs[None], True)[0], keys, rhs, terms)
        rhs = _checked(forcing, self.shape).copy(order="C")
        if face_forcing is not None:
            face_forcing = _checked(face_forcing, (*self.shape, 3))
        boundaries = {}
        for name, field in (boundary_forcing or {}).items():
            if name == "ghb" and self.first.has_ghb:
                shape = self.shape
            elif self.first.channel is not None and name in self.first.channel.outputs:
                shape = (self.steps, *self.first.channel.outputs[name])
            elif name in self.first.records:
                shape = (self.steps, len(self.first.records[name][0]))
            else:
                raise ValueError("Unavailable NPF boundary flux")
            boundaries[name] = _checked(field, shape)
        carry = np.zeros(self.fields["sfr_previous"]) if "sfr_previous" in self.fields else None
        if face_forcing is not None or boundaries:
            for index, mapping in self._maps(reverse=carry is not None):
                face = None if face_forcing is None else face_forcing[index]
                rates = {name: field[index] for name, field in boundaries.items()}
                rhs[index], _ = mapping.reverse_rhs(rhs[index], face, rates, carry)
        adj = self._solve(rhs, True)
        gradient = {}
        if "source" in keys:
            gradient["source"] = adj
        shared = [key for key in keys if key != "source"]
        if not shared:
            return gradient
        if carry is not None:
            carry.fill(0.)
        for index, mapping in self._maps(reverse=carry is not None):
            flow = 0.
            if face_forcing is not None:
                flow = face_forcing[index].reshape(-1, 3)[mapping.left, mapping.axis]
            rates = {name: field[index] for name, field in boundaries.items()}
            for name, value in mapping.pullback(adj[index], shared, rhs[index], (flow, rates), carry).items():
                if index and name in ("previous", "sfr_previous", "sfr_previous_depth"):
                    continue
                if name not in gradient:
                    gradient[name] = value
                else:
                    gradient[name] += value
        return gradient

    def objective_gradient(self, residual, weights, *, fields=None, device=False, cutoff=None):
        from .npf662_adjoint import observation_loss
        values = _checked(residual, self.shape)
        weights = _checked(weights, self.shape if np.ndim(weights) else ())
        cost, seed = observation_loss(weights*values, cutoff=cutoff)
        return cost, self.vjp(weights*seed, fields=fields, device=device)

    def close(self):
        self.closed = True
        self.state = self.current = self._checkpoint = self.w = None
        self._token = None
        self.first = None
        self._cached_maps.clear()
