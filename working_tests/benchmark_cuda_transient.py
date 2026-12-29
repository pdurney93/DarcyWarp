# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run two independent copies of a prepared transition with the same starts."""
import argparse
from pathlib import Path
from unittest.mock import patch

# An exported baseline may also contain an older working_tests package.
if __package__:
    from .cuda_receipt import save_receipt
else:
    from cuda_receipt import save_receipt


import warp as wp


ROOT = Path(__file__).resolve().parents[1]


def run(args):
    if args.forward_only:
        wp.config.enable_backward = False
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    output = args.output.resolve()
    output.mkdir(parents=True)
    save_receipt(wp, output, args)
    if args.freyberg:
        from freyberg.baseline import compare
        from freyberg.design import HDS
        reference = args.freyberg.resolve() / HDS
        setup = ROOT / 'benchmark_results/freyberg/results/freyberg.dw'
    else:
        fixtures = ROOT / 'tests/fixtures/prepared'
        reference = fixtures / 'confined-four-steps.mf6-heads'
        setup = fixtures / 'confined-four-steps.dw'
    expected = 25 if args.freyberg else 4
    tolerance = .001 if args.freyberg else 1.e-7
    for label in ('cold', 'dw'):
        with patch('DARCY_WARP_PACKAGE.solvers.npf662_newton.assign_sparse_correction',
                   side_effect=AssertionError('Unexpected direct correction')):
            report = run_mf6_model(setup, output / label, device='cuda:0', backend='warp', verbose=False,
                                   precision='float64' if args.packed else None,
                                   solver_options={'npf_layout': 'packed'} if args.packed else None,
                                   acceptance_mode='independent', reference_head_file=reference)
        steps, heads = report['steps'], report['head_comparison']
        if report['accepted_steps'] != expected or len(steps) != expected or len(heads) != expected:
            raise RuntimeError('Incomplete time series')
        if not all(row['independent_audit_performed'] and not row['sparse_recovery_solves'] for row in steps):
            raise RuntimeError('Expected independently verified iterative solves')
        if args.packed and any(row['npf_layout'] != 'packed' for row in steps):
            raise RuntimeError('Packed path unavailable')
        if not all(row['max_abs'] < tolerance for row in heads):
            raise RuntimeError('Native head mismatch')
        print(label, report['precision_profile'], report['run_seconds'],
              sum(row['solve_seconds'] for row in steps), max(row['max_abs'] for row in heads))
    if args.freyberg:
        compare(reference.parent, output / 'dw', output / 'parity.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--freyberg', type=Path, help='Pinned Freyberg directory after native MF6')
    parser.add_argument('--packed', action='store_true')
    parser.add_argument('--forward-only', action='store_true', help='Pascal control for the original revision')
    parser.add_argument("--archive-revision", help="Full commit SHA for an exported solver")
    run(parser.parse_args())
