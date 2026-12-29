# SPDX-License-Identifier: AGPL-3.0-only
"""Audit a partly saturated top layer against independent CPU physics and MF6."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from benchmark import capture, digest, timed
from fixture import problem
from scheduled import write_steps
from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference
from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import NPF662TransientReference
from DARCY_WARP_PACKAGE.validation.npf662_mf6 import run_reference_mf6
from DARCY_WARP_PACKAGE.validation.npf662_transient_mf6 import run_transient_mf6

DT = 7.
SS = 1.e-5
SY = .15
FACTORS = (1., 1.5, .25, 1.)


def make_case(grid, dry):
    case = problem(grid, 1)
    types = np.zeros_like(case.active)
    types[0] = 1
    initial = case.initial.copy()
    if dry:
        initial[0, 2:-2, 2:-2] = 7.75
    return replace(case, cell_type=types, initial=initial, top=13., dz=5.)


def steps(case, transient):
    forcing = dict(drn_entries=None, riv_entries=None)
    if transient:
        for factor in FACTORS:
            yield replace(case, source=case.source*factor), DT, forcing
    else:
        yield case, None, forcing


def reference(case, workspace, mf6, transient):
    if transient:
        arrays, report = run_transient_mf6(case=case, directory=workspace, executable=mf6,
            source_factors=FACTORS, dt=DT, ss=SS, sy=SY, executable_sha256=None,
            head_tolerance=1.e-12, residual_tolerance=1.e-12)
        return arrays['heads'], report['passed']
    head, report, _ = run_reference_mf6(case=case, directory=workspace, executable=mf6,
        head_tolerance_m=1.e-12)
    return [head], report['independent_conservation']


def audit(case, transient, path, expected):
    free = (case.active != 0) & (case.fixed == 0)
    previous = case.initial.copy()
    results = []
    with path.open('rb') as src:
        for i, (row, dt, _) in enumerate(steps(case, transient)):
            head = np.where(case.fixed, case.values, previous)
            head[free] = np.fromfile(src, dtype='<f8', count=int(free.sum()))
            check = NPF662Reference(case=row) if dt is None else NPF662TransientReference(
                case=row, previous=previous, dt=dt, ss=SS, sy=SY)
            metrics, _ = check.evaluate(head=head, physical_tolerance=1.e-12, relative_tolerance=1.e-11)
            if not metrics['independent_accepted'] or not metrics['local_balance_valid']:
                raise RuntimeError(metrics)
            info = {k: float(metrics[k]) for k in ('physical_rms', 'physical_max',
                'acceptance_head_residual_rms', 'signed_imbalance', 'relative_cell_imbalance')}
            if expected is not None:
                difference = float(np.max(np.abs(head[free]-expected[i][free])))
                if not difference < 1.e-7:
                    raise RuntimeError(f'MF6 step {i} differs by {difference} m')
                info['max_mf6_difference_m'] = difference
            info['rewet'] = int(np.sum(free[0] & (previous[0] <= 8.) & (head[0] > 8.)))
            results.append(info)
            previous = head
        if src.read(1):
            raise RuntimeError('unexpected additional steps')
    return results


def run(args, directory):
    start = perf_counter()
    case = make_case(args.grid, args.dry)
    n = len(FACTORS) if args.transient else 1
    inputs = directory / 'grid'
    write_steps(case, steps(case, args.transient), n, SS, SY, inputs)
    export_s = perf_counter() - start
    heads = directory / 'heads'
    log = directory / 'native'
    timings = timed([args.binary, inputs, heads, '24', str(args.repeat)], log)
    settings, *runs = [json.loads(line) for line in log.read_text().splitlines()]
    if len(runs) != (args.repeat+1)*n or not settings['convertible']:
        raise RuntimeError('invalid native solve history')
    for row in runs:
        if any(block['residuals'][-1] > block['target'] for block in row['linear']):
            raise RuntimeError('true residual failed')
    start = perf_counter()
    expected = None
    if args.mf6:
        expected, passed = reference(case, directory/'mf6', args.mf6, args.transient)
        if not passed:
            raise RuntimeError('MF6 comparison failed its independent checks')
    checks = audit(case, args.transient, heads, expected)
    report = dict(revision=capture('git', 'rev-parse', 'HEAD'),
        changes=capture('git', 'status', '--porcelain', '--', 'vulkan', 'DARCY_WARP_PACKAGE'),
        grid=args.grid, dry_start=args.dry, seed=561, steps=n, dt=DT if args.transient else None,
        ss=SS, sy=SY, export_s=export_s, settings=settings, runs=runs, checks=checks,
        verification_s=perf_counter()-start, input_sha256=digest(inputs), binary_sha256=digest(args.binary),
        mf6_sha256=digest(args.mf6) if args.mf6 else None, heads_sha256=digest(heads), **timings)
    args.output.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    print(checks)
    print('Warm numerical seconds', [sum(row['solve_s'] for row in runs if row['run'] == i)
                                     for i in range(1, args.repeat+1)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--grid', nargs=2, type=int, default=[11, 17])
    parser.add_argument('--mf6', type=Path)
    parser.add_argument('--dry', action='store_true')
    parser.add_argument('--transient', action='store_true')
    parser.add_argument('--repeat', type=int, default=2)
    options = parser.parse_args()
    if min(options.grid) < 7 or options.repeat < 1:
        parser.error('use a grid at least 7 by 7 with at least one warm repeat')
    options.binary = options.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as work:
        run(options, Path(work))
