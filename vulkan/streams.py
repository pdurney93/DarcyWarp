# SPDX-License-Identifier: AGPL-3.0-only
"""Encode rectangular SFR chains in downstream order for DWVK0007."""
import numpy as np


def stream_table(case, free):
    """Return packed reaches and their original indices for endpoint audits."""
    if len(case.sfr_packages) != 1:
        raise ValueError('Expected one routed stream package')
    package, = case.sfr_packages
    net = package.network
    if (net.diversions or package.storage_weight is not None or package.previous is not None
            or package.timestep is not None or package.cross_sections is not None
            or any(r.cross_section for r in net.reaches)
            or np.any(package.reach_status != 1) or np.any(package.upstream_fraction != 1.)
            or np.any(package.evaporation) or np.any(package.rainfall)):
        raise ValueError('Expected active rectangular reaches without channel storage or surface fluxes')
    n = len(net.reaches)
    cells = net.groundwater_mapping(active=case.active, fixed=case.fixed)
    if n == 0 or np.any(cells < 0) or np.unique(cells).size != n or not free.ravel()[cells].all():
        raise ValueError('Each reach requires a unique free groundwater cell')
    rows = np.cumsum(free.ravel(), dtype=np.int64)[cells]-1
    successor = {}
    for child, incoming in enumerate(net.predecessors):
        if not incoming:
            continue
        parent, fraction, diversion = incoming[0]
        if len(incoming) != 1 or parent in successor or fraction != 1. or diversion != -1:
            raise ValueError('Expected independent chains without branches or diversions')
        successor[parent] = child
    order = []
    start = np.zeros(n)
    for root, incoming in enumerate(net.predecessors):
        if incoming:
            continue
        start[root] = 1.
        i = root
        while i is not None:
            order.append(i)
            i = successor.get(i)
    if len(order) != n:
        raise ValueError('Stream network is not a collection of chains')
    length, width, top, thickness, bed_k, slope, roughness = net.geometry.T
    if package.bed_k_values is not None:
        bed_k = package.bed_k_values
    if package.manning_values is not None:
        roughness = package.manning_values
    bed = (bed_k * length / thickness) * width
    manning = (package.unit_conversion * np.sqrt(slope) / roughness) * width
    result = np.column_stack((rows, start, top, thickness, bed, manning,
                              package.inflow, package.lateral, np.full(n, package.depth_tolerance),
                              np.full(n, package.max_iterations)))
    return np.ascontiguousarray(result[order], dtype='<f8'), np.asarray(order)
