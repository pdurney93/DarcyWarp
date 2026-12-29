# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure accepted forward and reverse calls and check independent perturbations."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

# An exported baseline may also contain an older working_tests package.
if __package__:
    from .cuda_receipt import receipt
else:
    from cuda_receipt import receipt


import numpy as np
import warp as wp

from working_tests.npf_adjoint import run


def measure(options):
    runs = []
    for _ in range(3):
        record = {}
        _, tangent = run(**options, device='cuda:0', gradients=True, measurements=record)
        if record['sparse_solves']:
            raise RuntimeError('Unexpected direct solve in derivative comparison')
        runs.append(record)
    step = 1.e-4
    plus = run(**options, device='cuda:0', perturb=step)
    minus = run(**options, device='cuda:0', perturb=-step)
    fd = (plus - minus) / (2. * step)
    relative = float(np.linalg.norm(fd - tangent) / np.linalg.norm(fd))
    if options.get('streams'):
        # Six reaches with depth, outflow, exchange and both stored rates.
        stream_error = float(np.linalg.norm((fd - tangent)[-30:]) / np.linalg.norm(fd[-30:]))
        if not stream_error < 1.e-5:
            raise ArithmeticError((options, stream_error))
    if not relative < 1.e-5:
        raise ArithmeticError((options, relative))
    return dict(options=options, runs=runs, perturbation=step, relative_fd_error=relative,
                stream_relative_error=stream_error if options.get('streams') else None,
                process_peak_bytes=wp.get_mempool_used_mem_high('cuda:0'))


def alternate():
    """Alternate independent seeds on one accepted nonlinear linearization."""
    from working_tests.benchmark_npf_packed import build
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

    shape = (1, 352, 512)
    model, _, free, _, _, _, layer = build(shape, .35, 'cuda:0')
    try:
        _, info = model.solve(npf_layout='packed', npf_preconditioner='kcycle',
                              npf_final_relative_tolerance=1.e-10, acceptance_mode='independent',
                              unconfined=True, npf_cell_type=(layer == 0).astype(int), krylov_restart=10)
        if not (info['converged'] and info['independent_acceptance']['independent_accepted']
                and info['npf_layout'] == 'packed' and not info['sparse_recovery_solves']):
            raise RuntimeError(info['stop_reason'])
        op = NPFLinearization(model, restart=10)
        try:
            rng = np.random.default_rng(732)
            pairs = []
            for _ in range(5):
                source = rng.normal(size=shape) * free * .002
                weight = rng.normal(size=shape) * free
                wp.synchronize_device('cuda:0')
                with patch.object(wp, 'ScopedCapture', wraps=wp.ScopedCapture) as capture:
                    start = perf_counter()
                    tangent = op.jvp(dict(source=source))
                    middle = perf_counter()
                    forward = op.diagnostics
                    reverse = op.vjp(weight, fields=('source',))['source']
                    end = perf_counter()
                lhs, rhs = np.sum(weight*tangent), np.sum(reverse*source)
                np.testing.assert_allclose(lhs, rhs, atol=2.e-9, rtol=5.e-9)
                pairs.append(dict(jvp=middle-start, vjp=end-middle, captures=capture.call_count,
                                  tangent_iterations=forward['iterations'],
                                  reverse_iterations=op.diagnostics['iterations'],
                                  transpose_error=float(abs(lhs-rhs))))
            return dict(shape=shape, free=int(free.sum()), pairs=pairs,
                        live_bytes=wp.get_mempool_used_mem_current('cuda:0'))
        finally:
            op.close()
    finally:
        model.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--legacy-pascal', action='store_true')
    parser.add_argument('--cases', nargs='+', choices=('alternating', 'confined', 'convertible',
                                                         'packages', 'streams'))
    parser.add_argument('--archive-revision', help='Full commit SHA for an exported solver')
    args = parser.parse_args()
    if args.legacy_pascal:
        # Leave the implicit objective and sensitivity kernels enabled.
        from DARCY_WARP_PACKAGE.solvers import npf662_kernels
        wp.set_module_options({'enable_backward': False}, module=npf662_kernels)
    cases = dict(confined=dict(nx=64, ny=32, layout='packed', convertible=False, transient=False),
                 convertible=dict(nx=64, ny=32, layout='packed'),
                 packages=dict(packages=True, restore=True),
                 streams=dict(streams=True, storage=True, structures=True))
    records = {'environment': receipt(wp, archive_revision=args.archive_revision)}
    with patch('DARCY_WARP_PACKAGE.solvers.npf662_newton.assign_sparse_correction',
               side_effect=AssertionError('Unexpected direct correction')):
        for key in args.cases or ['alternating', *cases]:
            records[key] = alternate() if key == 'alternating' else measure(cases[key])
            args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + '\n')
