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


def _local(pkg, i, head, state):
    """Rows are depth, downstream flow and exchange into the stream.

    Columns follow native StreamActions. Eliminate the depth from the
    Manning relation before the Krylov sweep, holding the inlet fixed.
    """
    depth, outlet, _, inlet = state[:4]
    reach = pkg.hydraulic_reach(index=i)
    fixed = pkg.reach_status[i] < 0
    if depth <= 0.0 and not fixed:
        raise ValueError("A dry active reach needs restricted inlet perturbations")
    area = _wetted_surface_area(reach=reach, depth=depth)
    supply = max(inlet + pkg.lateral[i] + pkg.rainfall[i], 0.0)
    exhausted = supply <= pkg.evaporation[i] * area
    wet = channel_smoothing(depth)
    wet_d = 0.0 if depth > 1.0e-5 - 1.0e-14 else 2.0e5 * (1.0 - depth / 1.0e-5)
    plan_area = reach.length * reach.width
    lateral_d = 0.0 if exhausted else -pkg.evaporation[i] * plan_area * _surface_slope(depth)
    bed = reach.bed_k * plan_area / reach.bed_thickness
    drop = max(head, reach.bed_top - reach.bed_thickness) - reach.bed_top - depth
    capped = (fixed and depth == 0.0 and pkg.constant_stage[i] > reach.bed_top) or wet * bed * drop < -(
        supply - min(supply, pkg.evaporation[i] * area)
    )
    # Head, inflow, lateral, rain, bed K, Manning n, evaporation and stage.
    du = np.zeros(8)
    du[1] = 1.0
    lateral = np.zeros(8)
    lateral[2:4] = 1.0
    lateral[6] = -area
    if exhausted:
        lateral = -du
    gain = np.zeros(8)
    gain_d = 0.0
    if capped:
        gain = -du - lateral
        gain_d = -lateral_d
    elif depth > 0.0:
        gain[0] = wet * bed if head > reach.bed_top - reach.bed_thickness else 0.0
        gain[4] = wet * plan_area * drop / reach.bed_thickness
        gain_d = bed * (wet_d * drop - wet)
    coupled = gain_d + lateral_d
    source = lateral + gain
    dd = np.zeros(8)
    if fixed:
        dd[7] = float(depth > 0.0)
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
        self.partial = np.empty((n, 3, 8))
        self.cells = np.empty(n, dtype=np.intp)
        self.parents = [[] for _ in range(n)]
        self.route = np.argsort(order)
        self.fields = dict(sfr=(n, 5), sfr_evaporation=(n,))
        offset = 0
        for pkg in case.sfr_packages:
            net = pkg.network
            cells = net.groundwater_mapping(active=case.active, fixed=case.fixed)
            if np.any(pkg.reach_status < 0):
                self.fields["sfr_stage"] = (n,)
            for a, b, weight in zip(
                net.connection_sources, net.connection_targets, pkg.connection_weights(), strict=True
            ):
                self.parents[offset + b].append((offset + a, weight))
            for i, cell in enumerate(cells):
                j = offset + i
                self.cells[j] = cell
                self.partial[j] = _local(pkg, i, head.flat[cell], streams[j])
            offset += len(cells)

    def operator(self):
        # Only the exchange and outlet slopes enter a Krylov product.
        return self.partial[self.route, 2:0:-1, :2].reshape(-1, 4)

    def tangent(self, head, controls):
        inputs = np.zeros((len(self.cells), 8))
        if head is not None:
            inputs[:, 0] = head.ravel()[self.cells]
        inputs[:, 1:6] = controls.get("sfr", 0.0)
        inputs[:, 6] = controls.get("sfr_evaporation", 0.0)
        inputs[:, 7] = controls.get("sfr_stage", 0.0)
        result = np.einsum("ijk,ik->ij", self.partial, inputs)
        for i in self.route:
            for parent, weight in self.parents[i]:
                result[i] += self.partial[i, :, 1] * (weight * result[parent, 1])
        return result

    def reverse(self, flux, adjoint=None):
        forcing = np.zeros((len(self.cells), 3))
        if flux is not None:
            forcing[:] = flux
        if adjoint is not None:
            forcing[:, 2] -= adjoint.ravel()[self.cells]
        for i in self.route[::-1]:
            for parent, weight in self.parents[i]:
                forcing[parent, 1] += weight * (self.partial[i, :, 1] @ forcing[i])
        partial = np.einsum("ijk,ij->ik", self.partial, forcing)
        return partial[:, 0], dict(
            sfr=partial[:, 1:6], sfr_evaporation=partial[:, 6], sfr_stage=partial[:, 7]
        )
