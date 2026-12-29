# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inspect the assembled initial CUDA hierarchy before any Newton iteration."""
import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.solvers import npf662_packed
from working_tests.benchmark_cuda_regional import run, SUITE
from working_tests.cuda_receipt import receipt


class ProbeComplete(Exception):
    """Stop before entering any fallback or numerical solve."""


def inspect(workspace, hierarchy):
    result = dict(environment=receipt(wp), shape=workspace.shape,
                  invalid=hierarchy.invalid_count, levels=[], rows=[])
    for level in hierarchy.levels:
        diagonal = level.diag.numpy()
        valid = diagonal[np.isfinite(diagonal) & (diagonal > 0)]
        result['levels'].append(dict(
            shape=level.shape, count=level.n, nonpositive=int((diagonal <= 0).sum()),
            nonfinite=int((~np.isfinite(diagonal)).sum()),
            minimum_positive=float(valid.min()) if valid.size else None))
    level = hierarchy.levels[0]
    diagonal = level.diag.numpy()
    if level.stencil.size:
        diagonal = diagonal[level.stencil.numpy()]
    invalid = hierarchy.rows.numpy()[(diagonal <= 0) | ~np.isfinite(diagonal)]
    if invalid.size:
        samples = invalid[:20]
        for i in samples:
            result['rows'].append(dict(cell=(np.array(np.unravel_index(i, workspace.shape)) + 1).tolist()))
        for name in ('head', 'source', 'principal', 'previous_operator_tangent'):
            values = getattr(workspace, name).numpy()
            for i, row in zip(samples, result['rows'], strict=True):
                row['restraint' if name == 'previous_operator_tangent' else name] = float(values[i])
        if workspace.drn_offsets is not None:
            offsets = workspace.drn_offsets.numpy()
            elevations = workspace.drn_entry_elev.numpy()
            rates = workspace.drn_entry_c.numpy()
            for i, row in zip(samples, result['rows'], strict=True):
                entries = slice(offsets[i], offsets[i + 1])
                row.update(drain_level=elevations[entries].tolist(), drain_conductance=rates[entries].tolist())
    return result


def probe(args, record):
    prepare = npf662_packed.prepare_hierarchy

    def capture(workspace, controls, method):
        hierarchy, _ = prepare(workspace, controls, method)
        data = inspect(workspace, hierarchy)
        path = args.work / args.label / (record['model'] + '.json')
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        raise ProbeComplete()

    with patch.object(npf662_packed, 'prepare_hierarchy', capture):
        try:
            run(args, record)
        except ProbeComplete:
            return
    raise RuntimeError('Packed hierarchy was never constructed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('model')
    parser.add_argument('--label', default='probe')
    parser.set_defaults(stage='solve', profile='packed', allow_sparse=False, forward_only=False)
    args = parser.parse_args()
    if args.label in ('', '.', '..', 'native', 'tight') or Path(args.label).name != args.label:
        parser.error('Use a separate run name')
    with (SUITE / 'dem_qualification.csv').open() as stream:
        cases = {row['model'].split('_')[0]: row for row in csv.DictReader(stream)}
    probe(args, cases[args.model])
