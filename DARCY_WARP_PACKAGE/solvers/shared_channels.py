# SPDX-License-Identifier: AGPL-3.0-or-later
"""Map native rectangular SFR controls and observations to the routed GPU action."""

import numpy as np

from ..physics.sfr import _wetted_surface_area, channel_smoothing


def _surface_slope(depth):
    # Same distinct top-width interpolation as npf662_sfr_adjoint.
    threshold = 1.0e-5
    interval = threshold * 1.0e-5
    if depth <= 0.0 or depth >= threshold:
        return 0.0
    if interval <= depth < threshold - interval:
        return 1.0 / threshold
    x = min(depth, threshold - depth) / interval
    return x * (4.0 - 3.0 * x)


def _local(pkg, i, head, state, connected, restricted):
    """Rows are depth, downstream flow and exchange into the stream.

    Columns follow native StreamActions. Eliminate the depth from the
    Manning relation before the Krylov sweep, holding the inlet fixed.
    """
    if pkg.reach_status[i] == 0:
        return np.zeros((3, 12))
    depth, outlet, _, inlet = state[:4]
    reach = pkg.hydraulic_reach(index=i)
    fixed = pkg.reach_status[i] < 0
    transient = not fixed and pkg.timestep is not None
    if not fixed and (depth == 0.0 or transient) and inlet == 0.0:
        restricted[0] = True
    if not fixed and depth == 0.0:
        if inlet != 0.0 or outlet != 0.0:
            raise ValueError("Nonzero discharge on a dry active reach")
        restricted[1] = pkg.lateral[i] + pkg.rainfall[i] == 0.0
        if not transient:
            return np.zeros((3, 12))
    area = _wetted_surface_area(reach=reach, depth=depth)
    supply = max(inlet + pkg.lateral[i] + pkg.rainfall[i], 0.0)
    exhausted = supply <= pkg.evaporation[i] * area
    wet = channel_smoothing(depth)
    wet_d = 0.0 if depth > 1.0e-5 - 1.0e-14 else 2.0e5 * (1.0 - depth / 1.0e-5)
    plan_area = reach.length * reach.width
    lateral_d = 0.0 if exhausted else -pkg.evaporation[i] * plan_area * _surface_slope(depth)
    bed = reach.bed_k * plan_area / reach.bed_thickness if connected else 0.0
    drop = max(head, reach.bed_top - reach.bed_thickness) - reach.bed_top - depth
    capped = (fixed and depth == 0.0 and pkg.constant_stage[i] > reach.bed_top) or wet * bed * drop < -(
        supply - min(supply, pkg.evaporation[i] * area)
    )
    # Head, inflow, lateral, rain, bed K, Manning n, evaporation, stage
    # and the previous pair of discharges and depths.
    du = np.zeros(12)
    du[1] = float(not restricted[0])
    lateral = np.zeros(12)
    lateral[2:4] = 1.0
    lateral[6] = -area
    if exhausted:
        lateral = -du
    gain = np.zeros(12)
    gain_d = 0.0
    if capped:
        gain = -du - lateral
        gain_d = -lateral_d
    elif depth > 0.0 and connected:
        gain[0] = wet * bed if head > reach.bed_top - reach.bed_thickness else 0.0
        gain[4] = wet * plan_area * drop / reach.bed_thickness
        gain_d = bed * (wet_d * drop - wet)
    coupled = gain_d + lateral_d
    source = lateral + gain
    dd = np.zeros(12)
    if fixed:
        dd[7] = float(depth > 0.0)
    elif pkg.timestep is not None:
        # Differentiate the active kinematic branch in volumetric units.
        # The branch selector itself is discrete. Manning depth in a
        # rectangular reach varies as (discharge * roughness)**0.6.
        rough = reach.manning_n
        old_in, old_out = pkg.previous.upstream[i], pkg.previous.downstream[i]
        fast = state[5] > 1.0
        restricted[2] = old_in == 0.0
        restricted[3] = not fast and old_out == 0.0
        scale = reach.length * reach.width / pkg.timestep
        weight = 1.0 if fast else pkg.storage_weight
        if not fast:
            scale *= 0.5
        coefficient = rough / (pkg.unit_conversion * reach.width * np.sqrt(reach.slope))
        da, db, dc, de = (coefficient * np.array([old_in, old_out, inlet, outlet])) ** 0.6
        ai = 0.6 * da / old_in if old_in else 0.0
        ci = 0.6 * dc / inlet if inlet else 0.0
        co = 0.6 * de / outlet if outlet else 0.0
        # Solve a dry outlet in depth coordinates. Its discharge
        # derivative vanishes while the area derivative is finite.
        di, do = 0.5 * ci, 0.5 * co if outlet else 0.5
        dd = di * du
        dd[5] = 0.3 * (dc + de) / rough
        rhs = source + (weight - scale * ci) * du
        rhs[8] = 1.0 - weight + scale * ai
        rhs[10] = rhs[8] / ai if ai else scale
        coefficient_n = dc - da
        denominator = weight - do * coupled
        if not fast:
            bo = 0.6 * db / old_out if old_out else 0.0
            denominator += scale * co
            coefficient_n += de - db
            rhs[9] = weight - 1.0 + scale * bo
            rhs[11] = rhs[9] / bo if bo else scale
        if not outlet:
            if depth == 0.0 and (fast or (bed > 0.0 and head > reach.bed_top)):
                restricted[4] = True
                return np.zeros((3, 12))
            denominator = (0.0 if fast else scale) - do * coupled
        rhs[5] -= 0.6 * scale * coefficient_n / rough
        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ValueError("Singular kinematic reach derivative")
        dq = (rhs + coupled * dd) / denominator
        dd += do * dq
        if not outlet:
            dq.fill(0.0)
        return np.stack((dd, dq, gain + gain_d * dd))
    else:
        flow = (
            pkg.unit_conversion * reach.width * np.sqrt(reach.slope) * depth ** (5.0 / 3.0) / reach.manning_n
        )
        slope = (5.0 / 3.0) * flow / depth
        if bed > 0.0 and not capped:
            slope = wet * slope + wet_d * flow
            flow *= wet
        denominator = slope - 0.5 * coupled
        if (
            not np.isfinite(denominator)
            or denominator <= 0.0
            or abs(flow - 0.5 * (inlet + outlet)) > 4.0 * denominator * pkg.depth_tolerance + 1.0e-12
        ):
            raise ValueError("SFR derivatives require a converged, nonsingular depth root")
        dd = du + 0.5 * source
        dd[5] += flow / reach.manning_n
        dd /= denominator
    return np.stack((dd, du + source + coupled * dd, gain + gain_d * dd))


class ChannelMap:
    """Local partials in package order and the topological routing permutation."""

    def __init__(self, case, head, streams, order):
        n = len(order)
        self.partial = np.empty((n, 3, 12))
        # Fixed inlet, zero lateral supply, dry previous inlet and
        # outlet, and dormant depth. Match StreamActions restrictions.
        self.restricted = np.zeros((n, 5), dtype=bool)
        self.storing = np.zeros(n, dtype=bool)
        self.advance = np.zeros(n, dtype=bool)
        self.cells = np.empty(n, dtype=np.intp)
        self.children = [[] for _ in range(n)]
        self.diversions = [[] for _ in range(n)]
        diversion_count = 0
        self.route = np.argsort(order)
        self.fields = dict(sfr=(n, 5), sfr_evaporation=(n,))
        offset = 0
        for pkg in case.sfr_packages:
            net = pkg.network
            cells = net.groundwater_mapping(active=case.active, fixed=case.fixed)
            if pkg.storage_weight is not None:
                segment = slice(offset, offset + len(cells))
                self.storing[segment] = True
                if pkg.timestep is not None:
                    self.advance[segment] = pkg.reach_status == 1
            if np.any(pkg.reach_status < 0):
                self.fields["sfr_stage"] = (n,)
            for a, b, weight, ordinary in zip(
                net.connection_sources,
                net.connection_targets,
                pkg.connection_weights(),
                net.ordinary_edges,
                strict=True,
            ):
                if ordinary:
                    self.children[offset + a].append((offset + b, weight))
            if net.diversions:
                outflow = streams[offset : offset + len(cells), 1]
                for a, b, _, slope, control in pkg.diversion_partials(outflow):
                    self.diversions[offset + a].append((offset + b, diversion_count, slope, control))
                    diversion_count += 1
            for i, cell in enumerate(cells):
                j = offset + i
                self.cells[j] = max(cell, 0)
                self.partial[j] = _local(
                    pkg, i, head.flat[self.cells[j]], streams[j], cell >= 0, self.restricted[j]
                )
            offset += len(cells)
        if diversion_count:
            self.fields["sfr_diversion"] = (diversion_count,)
        self.has_dry = self.restricted.any()
        self.outputs = dict(sfr=(n, 3))
        count = int(self.storing.sum())
        if count:
            self.fields["sfr_previous"] = (count, 2)
            self.outputs["sfr_state"] = (count, 2)
            if np.any(self.advance):
                self.fields["sfr_previous_depth"] = (count, 2)

    def operator(self):
        # Only the exchange and outlet slopes enter a Krylov product.
        local = self.partial[self.route, 2:0:-1, :2].reshape(-1, 4)
        if not np.any(self.storing):
            return local
        prior = self.partial[self.route, 2:0:-1, 8:10].reshape(-1, 4)
        return np.column_stack((local, prior, self.advance[self.route]))

    def tangent(self, head, controls):
        inputs = np.zeros((len(self.cells), 12))
        if head is not None:
            inputs[:, 0] = head.ravel()[self.cells]
        inputs[:, 1:6] = controls.get("sfr", 0.0)
        inputs[:, 6] = controls.get("sfr_evaporation", 0.0)
        inputs[:, 7] = controls.get("sfr_stage", 0.0)
        inputs[self.storing, 8:10] = controls.get("sfr_previous", 0.0)
        inputs[self.storing, 10:12] = controls.get("sfr_previous_depth", 0.0)
        result = np.einsum("ijk,ik->ij", self.partial, inputs)
        requested = controls.get("sfr_diversion")
        for i in self.route:
            remaining = result[i, 1]
            for child, j, slope, control in self.diversions[i]:
                take = slope * remaining
                if requested is not None:
                    take += control * requested[j]
                inputs[child, 1] += take
                result[child] += self.partial[child, :, 1] * take
                remaining -= take
            for child, weight in self.children[i]:
                inflow = weight * remaining
                inputs[child, 1] += inflow
                result[child] += self.partial[child, :, 1] * inflow
        if self.has_dry and controls:
            invalid = (
                (self.restricted[:, 0] & (inputs[:, 1] != 0.0))
                | (self.restricted[:, 1] & (inputs[:, 2] + inputs[:, 3] != 0.0))
                | (self.restricted[:, 2] & (inputs[:, 8] != 0.0))
                | (self.restricted[:, 3] & (inputs[:, 9] != 0.0))
                | (self.restricted[:, 4] & np.any(inputs[:, 10:12] != 0.0, axis=1))
            )
            if invalid.any():
                raise ValueError(f"Cannot perturb dry SFR history at reach {np.flatnonzero(invalid)[0]}")
        output = dict(sfr=result)
        if "sfr_state" in self.outputs:
            incoming = np.where(self.advance, inputs[:, 1], inputs[:, 8])
            output["sfr_state"] = np.column_stack((incoming, result[:, 1]))[self.storing]
        return output

    def reverse(self, outputs, adjoint=None, carry=None):
        forcing = np.zeros((len(self.cells), 3))
        forcing[:] = outputs.get("sfr", 0.0)
        inlet = np.zeros(len(self.cells))
        if "sfr_state" in outputs:
            endpoint = outputs["sfr_state"]
            inlet[self.storing] = endpoint[:, 0]
            forcing[self.storing, 1] += endpoint[:, 1]
        if carry is not None:
            inlet[self.storing] += carry[:, 0]
            forcing[self.storing, 1] += carry[:, 1]
        if adjoint is not None:
            forcing[:, 2] -= adjoint.ravel()[self.cells]
        rates = np.zeros(len(self.cells))
        diverted = np.zeros(self.fields.get("sfr_diversion", (0,)))
        for i in self.route[::-1]:
            remaining = 0.0
            for child, weight in self.children[i]:
                remaining += weight * rates[child]
            for child, j, slope, control in reversed(self.diversions[i]):
                difference = rates[child] - remaining
                diverted[j] = control * difference
                remaining += slope * difference
            forcing[i, 1] += remaining
            rates[i] = self.partial[i, :, 1] @ forcing[i]
            if self.advance[i] and not self.restricted[i, 0]:
                rates[i] += inlet[i]
        partial = np.einsum("ijk,ij->ik", self.partial, forcing)
        partial[self.advance, 1] += inlet[self.advance]
        partial[self.restricted[:, 0], 1] = 0.0
        partial[~self.advance, 8] += inlet[~self.advance]
        if carry is not None:
            carry[:] = partial[self.storing, 8:10]
        return partial[:, 0], dict(
            sfr=partial[:, 1:6],
            sfr_diversion=diverted,
            sfr_evaporation=partial[:, 6],
            sfr_stage=partial[:, 7],
            sfr_previous=partial[self.storing, 8:10],
            sfr_previous_depth=partial[self.storing, 10:12],
        )
