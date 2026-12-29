# SPDX-License-Identifier: AGPL-3.0-only
"""Prepare the same masked DarcyWarp input as benchmark_cuda_packed and audit heads."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from working_tests.validate_npf662_confined import make_case, make_gpu_model, NPF662Reference


def problem(grid, contrast):
    return make_case(shape=(3, *grid), spacing=(2., 3., 1.), variant='masked', end_heads=(12., 9.),
                     contrast=(-contrast, contrast), source=-.2, seed=561, layer_kz=(.1, .2, 3.))


def export(case, path):
    # No solution, preconditioner, residual or Krylov data is exported.
    state = np.where(case.active, 1 + case.fixed, 0)
    initial = np.where(case.fixed, case.values, case.initial)
    with make_gpu_model(case=case, device='cpu') as model, path.open('wb') as target:
        target.write(b'DWVK0001')
        np.asarray(case.active.shape[::-1], dtype='<u4').tofile(target)
        np.asarray(state, dtype='u1').tofile(target)
        faces = model._session.faces
        for field in (initial, case.source, sum(faces), *faces[::2]):
            np.asarray(field, dtype='<f8').tofile(target)


def verify(case, path, reference):
    free = (case.active != 0) & (case.fixed == 0)
    head = np.where(case.fixed, case.values, case.initial)
    values = np.fromfile(path, dtype='<f8')
    if values.shape != (int(free.sum()),):
        raise ValueError('Incorrect free head count')
    head[free] = values
    checks, _ = NPF662Reference(case=case).evaluate(head=head, physical_tolerance=1.e-12,
                                                 relative_tolerance=1.e-11)
    result = {key: float(checks[key]) for key in (
        'physical_rms', 'physical_max', 'acceptance_head_residual_rms', 'signed_imbalance',
        'gross_throughput', 'relative_cell_imbalance', 'boundary_inflow', 'boundary_outflow')}
    result['independent_accepted'] = bool(checks['independent_accepted'])
    result['local_balance_valid'] = bool(checks['local_balance_valid'])
    if reference:
        expected = np.load(reference)
        actual = head[case.active != 0]
        result['max_head_difference'] = float(np.max(np.abs(expected - actual)))
        np.testing.assert_allclose(actual, expected, atol=1.e-8, rtol=0., equal_nan=False)
    if not result['independent_accepted']:
        raise RuntimeError(result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['export', 'verify'])
    parser.add_argument('path', type=Path)
    parser.add_argument('--grid', type=int, nargs=2, default=(385, 513))
    parser.add_argument('--contrast', type=float, default=1.)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    start = perf_counter()
    model_case = problem(args.grid, args.contrast)
    if args.action == 'export':
        export(model_case, args.path)
        record = {}
    else:
        record = verify(model_case, args.path, args.reference)
    record['elapsed_s'] = perf_counter() - start
    print(json.dumps(record, allow_nan=False))
