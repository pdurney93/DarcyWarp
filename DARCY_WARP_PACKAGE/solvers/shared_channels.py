# SPDX-License-Identifier: AGPL-3.0-or-later
"""Map native SFR controls and observations to the routed GPU action."""

import numpy as np

from ..physics.sfr import (
    _surface_wetting,
    _tabular_geometry,
    _wetted_surface_area,
    channel_smoothing,
    manning_depth,
)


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


def _section(reach, depth, units):
    """Wetted geometry, its depth slopes and the unsmoothed rating law."""
    if not reach.cross_section:
        flow = units * reach.width * np.sqrt(reach.slope) * depth ** (5.0 / 3.0) / reach.manning_n
        slope = (5.0 / 3.0) * flow / depth if depth else 0.0
        return reach.width, reach.width, 0.0, 0.0, flow, slope
    widths, areas, faces = _tabular_geometry(depth=depth, table=reach.cross_section)
    station, height, roughness = np.asarray(reach.cross_section).T
    lower = np.minimum(height[:-1], height[1:])
    upper = np.maximum(height[:-1], height[1:])
    partial = (lower < depth) & (depth < upper)
    dw = np.divide(np.diff(station), upper - lower, out=np.zeros_like(widths), where=partial)
    df = np.where(partial, np.hypot(dw, 1.0), 0.0)
    walls = np.diff(station) == 0.0
    df[1:] += walls[:-1] & (height[:-2] > height[1:-1]) & (depth < height[:-2])
    df[:-1] += walls[1:] & (height[2:] > height[1:-1]) & (depth < height[2:])
    radius = np.divide(areas, faces, out=np.zeros_like(areas), where=(faces > 0.0) & (areas > 0.0))
    k = units * np.sqrt(reach.slope) / reach.manning_n * radius ** (2.0 / 3.0) / roughness[:-1]
    return (
        widths.sum(),
        faces.sum(),
        dw.sum(),
        df.sum(),
        k @ areas,
        k @ ((5.0 * widths - 2.0 * radius * df) / 3.0),
    )


def _endpoint(pkg, reach, flow):
    """Endpoint depth derivatives in flow and roughness, plus area slope."""
    if flow == 0.0:
        width = reach.width
        if reach.cross_section:
            x, z, _ = np.asarray(reach.cross_section).T
            width = np.diff(x)[(z[:-1] == 0.0) & (z[1:] == 0.0)].sum()
        return 0.0, 0.0, width
    depth = manning_depth(
        flow,
        reach,
        pkg.unit_conversion,
        depth_tolerance=pkg.depth_tolerance,
        max_iterations=pkg.max_iterations,
    )
    if not reach.cross_section:
        return 0.6 * depth / flow, 0.6 * depth / reach.manning_n, reach.width
    width, _, _, _, q, slope = _section(reach, depth, pkg.unit_conversion)
    if depth <= 1.0e-5:
        slope = channel_smoothing(depth) * slope + 2.0e5 * (1.0 - depth / 1.0e-5) * q
    if not np.isfinite(slope) or slope <= 0.0:
        raise ValueError("Singular channel rating at discharge endpoint")
    return 1.0 / slope, flow / (slope * reach.manning_n), width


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
    width, perimeter, dw, dp, flow, slope = _section(reach, depth, pkg.unit_conversion)
    plan_area = reach.length * perimeter
    surface_d = reach.length * (width * _surface_slope(depth) + dw * _surface_wetting(depth=depth))
    lateral_d = 0.0 if exhausted else -pkg.evaporation[i] * surface_d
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
        gain_d = (
            bed * (wet_d * drop - wet) + reach.length * reach.bed_k / reach.bed_thickness * dp * wet * drop
        )
    coupled = gain_d + lateral_d
    source = lateral + gain
    dd = np.zeros(12)
    if fixed:
        dd[7] = float(depth > 0.0)
    elif pkg.timestep is not None:
        # Differentiate the active kinematic branch in volumetric units.
        # The branch selector itself is discrete. Width is the right
        # derivative of wetted area on the active section.
        old_in, old_out = pkg.previous.upstream[i], pkg.previous.downstream[i]
        fast = state[5] > 1.0
        restricted[2] = old_in == 0.0
        restricted[3] = not fast and old_out == 0.0
        scale = reach.length / pkg.timestep * (1.0 if fast else 0.5)
        weight = 1.0 if fast else pkg.storage_weight
        ai, an, wa = _endpoint(pkg, reach, old_in)
        ci, cn, wc = _endpoint(pkg, reach, inlet)
        co, en, we = _endpoint(pkg, reach, outlet)
        do = 0.5 * co if outlet else 0.5
        dd = 0.5 * ci * du
        dd[5] = 0.5 * (cn + en)
        rhs = source + (weight - scale * wc * ci) * du
        rhs[8] = 1.0 - weight + scale * wa * ai
        rhs[10] = rhs[8] / ai if ai else scale * wa
        coefficient_n = wc * cn - wa * an
        denominator = weight - do * coupled
        if not fast:
            bo, bn, wb = _endpoint(pkg, reach, old_out)
            denominator += scale * we * co
            coefficient_n += we * en - wb * bn
            rhs[9] = weight - 1.0 + scale * wb * bo
            rhs[11] = rhs[9] / bo if bo else scale * wb
        if not outlet:
            if depth == 0.0 and (
                fast or we == 0.0 or (connected and reach.bed_k > 0.0 and head > reach.bed_top)
            ):
                restricted[4] = True
                return np.zeros((3, 12))
            denominator = (0.0 if fast else scale * we) - do * coupled
        rhs[5] -= scale * coefficient_n
        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ValueError("Singular kinematic reach derivative")
        dq = (rhs + coupled * dd) / denominator
        dd += do * dq
        if not outlet:
            dq.fill(0.0)
        return np.stack((dd, dq, gain + gain_d * dd))
    else:
        if reach.cross_section or (bed > 0.0 and not capped):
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
                for k, (a, b, _, slope, control) in enumerate(pkg.diversion_partials(outflow)):
                    priority = net.diversion_priorities[k]
                    factor = priority == 6 and slope == 0. and pkg.reach_status[a] and pkg.reach_status[b]
                    if factor:
                        slope = pkg.diversion_values[k]
                    self.diversions[offset + a].append(
                        (offset + b, diversion_count, slope, control, priority <= 4, factor))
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
            available = remaining
            for child, j, slope, control, prior, factor in self.diversions[i]:
                take = slope * (available if factor else remaining)
                if requested is not None:
                    take += control * requested[j]
                inputs[child, 1] += take
                result[child] += self.partial[child, :, 1] * take
                remaining -= take
                if prior:
                    available = remaining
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
            available = 0.
            for child, j, slope, control, prior, factor in reversed(self.diversions[i]):
                if prior:
                    remaining += available
                    available = 0.
                difference = rates[child] - remaining
                diverted[j] = control * difference
                if factor:
                    available += slope * difference
                else:
                    remaining += slope * difference
            forcing[i, 1] += remaining + available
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
