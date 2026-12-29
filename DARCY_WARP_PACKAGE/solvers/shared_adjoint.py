# SPDX-License-Identifier: AGPL-3.0-or-later
"""DIS control and observation maps for resident Vulkan implicit derivatives."""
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
    _, plan, ref, _ = _accepted(model)
    values = _checked(forcing, (plan.settings["steps"], *ref.shape))
    packed, reports = plan.solve_linearized(values[:, ref.free], transpose=transpose)
    result = np.zeros_like(values)
    result[:, ref.free] = packed
    return result, reports


def _records(ref, head):
    """Outflow derivatives with respect to head and each physical entry."""
    result = {}
    h = head.ravel()
    drn = ref.drn_csr
    if drn is not None:
        rise = h[drn.flat_cells]-drn.first_level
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


class VulkanLinearization:
    """Use one physical Jacobian solve per action. Host maps use accepted DIS fields."""

    def __init__(self, solver):
        self.solver = solver
        self.closed = False
        self.refresh()

    def refresh(self, *, conductivity_changed=True):
        if self.closed:
            raise RuntimeError("Linearization closed")
        self.state = _accepted(self.solver)
        _, plan, ref, head = self.state
        if head is None:
            raise ValueError("Use solve_linearized_vulkan for a trajectory")
        case = ref.case
        self.shape = ref.shape
        self.fixed = case.fixed.astype(bool)
        self.free = ref.free
        self.records = _records(ref, head)
        self.fields = dict.fromkeys(("source", "fixed", "ss", "sy", "previous", "ghb_conductance", "ghb_head"),
                                    self.shape)
        self.fields["conductivity"] = self.shape+(3,)
        for name, (_, _, partials) in self.records.items():
            self.fields[name] = partials.shape
        self.ghb = ref.ghb_conductance
        self.ghb_level = head-ref.ghb_head if case.ghb_conductance is not None else np.zeros(self.shape)
        self.has_ghb = case.ghb_conductance is not None
        self.left, self.right, self.axis = ref.left, ref.right, 2-ref.axes
        conductance, self.dl, self.dr, sat = ref.face_terms(head=head)
        self.storage = {}
        if hasattr(ref, "previous"):
            old, _ = quadratic_saturation_derivative(head=ref.previous, bottom=case.bottoms,
                thickness=case.thicknesses, cell_type=case.cell_types)
            scale = -case.thicknesses*cell_area(case.dx, case.dy, self.shape)/ref.dt
            elastic = sat*(head-ref.previous)+(sat-old)*(
                ref.previous-case.bottoms-.5*case.thicknesses*(sat+old))
            self.storage = dict(ss=scale*elastic, sy=scale*(sat-old), previous=ref.preconditioner_storage)
        q = conductance*(head.ravel()[self.left]-head.ravel()[self.right])
        self._conductivity(case, q, ref.c0)
        self.diagnostics = {}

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

        def partial(rows):
            width = np.where(self.axis == 0, dx[rows], np.where(self.axis == 1, dy[rows], dz[rows]))
            return .5*factor*(width/k[rows, self.axis])**2/(dx[rows]*dy[rows]*dz[rows])

        self.dk_left = partial(self.left)
        self.dk_right = partial(self.right)

    def _solve(self, rhs, transpose, device):
        if device:
            raise ValueError("Vulkan returns NumPy fields across the worker boundary")
        if self.closed or self.state is not _accepted(self.solver):
            raise RuntimeError("Refresh the linearization after a new solve")
        result, reports = solve_history(self.solver, rhs[None], transpose)
        self.diagnostics = reports[0]
        return result[0]

    def jvp(self, direction, *, face_flows=False, boundary_flows=False, device=False):
        if set(direction).difference(self.fields):
            raise ValueError("Unsupported NPF control")
        seeds = {key: _checked(v, self.fields[key]) for key, v in direction.items()}
        fixed = np.where(self.fixed, seeds.get("fixed", 0.), 0.)
        direct = np.zeros_like(self.dl)
        if "conductivity" in seeds:
            dk = seeds["conductivity"].reshape(-1, 3)
            direct += self.dk_left*dk[self.left, self.axis]+self.dk_right*dk[self.right, self.axis]
        if "hfb" in seeds:
            edges, partial = self.barriers
            direct[edges] += partial*seeds["hfb"]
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
        dh = self._solve(rhs, False, device)+fixed
        result = [dh]
        if face_flows:
            dq = np.zeros(self.fields["conductivity"])
            dq.reshape(-1, 3)[self.left, self.axis] = direct+self.dl*dh.ravel()[self.left]+self.dr*dh.ravel()[self.right]
            result.append(dq)
        if boundary_flows:
            if self.has_ghb:
                outputs["ghb"] = ghb+self.ghb*dh
            for name, (cells, slope, _) in self.records.items():
                outputs[name] += slope*dh.ravel()[cells]
            result.append(outputs)
        return tuple(result) if len(result) > 1 else dh

    def vjp(self, forcing, *, face_forcing=None, boundary_forcing=None, fields=None, device=False):
        keys = self.fields if fields is None else tuple(dict.fromkeys(fields))
        if set(keys).difference(self.fields):
            raise ValueError("Unsupported NPF control")
        rhs = _checked(forcing, self.shape).copy(order="C")
        flow = np.zeros_like(self.dl)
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
            elif name in self.records:
                cells, slope, _ = self.records[name]
                boundaries[name] = _checked(values, slope.shape)
                np.add.at(rhs.ravel(), cells, slope*boundaries[name])
            else:
                raise ValueError("Unavailable NPF boundary flux")
        adj = self._solve(rhs, True, device)
        jump = adj.ravel()[self.right]-adj.ravel()[self.left]
        gradients = {}
        for key in keys:
            if key == "source":
                gradients[key] = adj
            elif key == "fixed":
                np.add.at(rhs.ravel(), self.left, self.dl*jump)
                np.add.at(rhs.ravel(), self.right, self.dr*jump)
                gradients[key] = np.where(self.fixed, rhs, 0.)
            elif key == "conductivity":
                value = np.zeros(self.fields[key])
                np.add.at(value.reshape(-1, 3), (self.left, self.axis), self.dk_left*(flow+jump))
                np.add.at(value.reshape(-1, 3), (self.right, self.axis), self.dk_right*(flow+jump))
                gradients[key] = value
            elif key == "hfb":
                edges, partial = self.barriers
                gradients[key] = (flow[edges]+jump[edges])*partial
            elif key in self.records:
                cells, _, partials = self.records[key]
                gradients[key] = partials*(boundaries.get(key, 0.)-adj.ravel()[cells])[:, None]
            elif key in ("ghb_head", "ghb_conductance"):
                partial = self.ghb_level if key == "ghb_conductance" else -self.ghb
                gradients[key] = (boundaries.get("ghb", 0.)-adj)*partial
            else:
                gradients[key] = np.where(self.free, adj*self.storage.get(key, 0.), 0.)
        return gradients

    def objective_gradient(self, residual, weights, *, fields=None, device=False, cutoff=None):
        from .npf662_adjoint import observation_loss
        values = _checked(residual, self.shape)
        weights = _checked(weights, self.shape if np.ndim(weights) else ())
        cost, seed = observation_loss(weights*values, cutoff=cutoff)
        return cost, self.vjp(weights*seed, fields=fields, device=device)

    def close(self):
        self.closed = True
        self.state = None
