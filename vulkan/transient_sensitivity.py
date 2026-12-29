# SPDX-License-Identifier: AGPL-3.0-only
"""Audit chronological tangents and reverse adjoints against an independent time series."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from benchmark import digest, metadata, timed
from fixture import problem
from scheduled import (FIXTURES, NPF662Reference, NPF662TransientReference, PreparedSetup,
                       inputs, write_steps)
from sensitivity import directions


def experiment(grid, convertible=False):
    if grid is None:
        setup = PreparedSetup(path=FIXTURES/'confined-four-steps.dw')
        return list(inputs(setup)), setup.model.ss, setup.model.sy
    if convertible:
        from convertible import make_case
        base = make_case(grid, dry=True)
    else:
        base = problem(grid, 1)
    records = []
    for dt, strength, shift in [(None, 1., 0.), (1., 1.2, .1), (2., -.5, -.1), (1., .7, 0.)]:
        case = replace(base, values=base.values+shift, source=base.source*strength)
        records.append((case, dt, None))
    return records, .001, .15 if convertible else 0.


def reference(case, previous, dt, ss, sy):
    if dt is None:
        return NPF662Reference(case=case)
    return NPF662TransientReference(case=case, previous=previous, dt=dt, ss=ss, sy=sy)


def perturb(records, ss, sy, seeds, step, free):
    previous = records[0][0].initial
    heads = []
    for (case, dt, _), (log_k, source, _, _) in zip(records, seeds, strict=True):
        factor = np.exp(step*log_k)
        load = case.source + step*source
        gross = None if case.source_gross is None else np.maximum(np.abs(load), case.source_gross+abs(step)*np.abs(source))
        trial = replace(case, kx=case.kx*factor, ky=case.ky*factor, kz=case.kz*factor,
                        source=load, source_gross=gross, initial=previous)
        solver = reference(trial, previous, dt, ss, sy)
        head, audit, _ = solver.solve_newton(max_outer=200)
        if not audit['independent_accepted'] or not audit['local_balance_valid']:
            raise ArithmeticError('independent perturbed trajectory failed')
        heads.append(head[free])
        previous = head
    return np.asarray(heads)


def verify(records, ss, sy, seeds, heads, runs, fd, mf6, shared_k):
    first = records[0][0]
    free = (first.active != 0) & (first.fixed == 0)
    count = len(records)
    values = np.fromfile(heads, dtype='<f8').reshape(3*count+1 if shared_k else 4*count, int(free.sum()))
    if not np.isfinite(values).all():
        raise ArithmeticError('nonfinite result')
    forward = values[:count]
    if shared_k:
        tangent, adjoint = values[count:-1].reshape(count, 2, -1).transpose(1, 0, 2)
        gradient = values[-1]
    else:
        tangent, adjoint, gradient = values[count:].reshape(count, 3, -1).transpose(1, 0, 2)
    fields = np.asarray([[field[free] for field in slot] for slot in seeds])
    log_k, source, observations, weights = fields.transpose(1, 0, 2)
    previous = first.initial
    report = []
    expected = None
    if mf6:
        import flopy
        with flopy.utils.HeadFile(FIXTURES/'confined-four-steps.mf6-heads', precision='double') as f:
            expected = f.get_alldata()
        if len(expected) != count:
            raise ValueError('unexpected MF6 trajectory length')
    for i, (case, dt, _) in enumerate(records):
        head = np.where(case.fixed, case.values, previous)
        head[free] = forward[i]
        solver = reference(case, previous, dt, ss, sy)
        audit, _ = solver.evaluate(head=head, physical_tolerance=1.e-12, relative_tolerance=1.e-11)
        if not audit['independent_accepted'] or not audit['local_balance_valid']:
            raise ArithmeticError('independent physical check failed')
        item = {k: float(audit[k]) for k in ('physical_rms', 'signed_imbalance', 'relative_cell_imbalance')}
        if expected is not None:
            active = case.active != 0
            item['max_mf6_m'] = float(np.max(np.abs(head[active]-expected[i][active])))
            if not item['max_mf6_m'] < 1.e-7:
                raise ArithmeticError(item)
        report.append(item)
        previous = head
    loss = .5*np.sum((weights*(forward-observations))**2, axis=1)
    for run in runs:
        if run.get('direction') == 'vjp':
            np.testing.assert_allclose(run['loss'], loss[run['step']], rtol=1.e-12, atol=1.e-12)
    lhs = np.sum(weights**2*(forward-observations)*tangent)
    rhs = np.sum(source*adjoint) + np.sum((log_k[0] if shared_k else log_k)*gradient)
    np.testing.assert_allclose(lhs, rhs, atol=2.e-9, rtol=5.e-9)
    result = dict(endpoints=report, loss=float(loss.sum()), directional=float(rhs), transpose_error=float(abs(lhs-rhs)))
    if fd:
        step = 1.e-4
        plus = perturb(records, ss, sy, seeds, step, free)
        minus = perturb(records, ss, sy, seeds, -step, free)
        estimate = (plus-minus)/(2*step)
        errors = np.linalg.norm(tangent-estimate, axis=1)/np.linalg.norm(estimate, axis=1)
        objective = .5*np.sum(weights**2*(plus+minus-2*observations)*estimate)
        if not np.all(errors < 1.e-5):
            raise ArithmeticError(errors)
        np.testing.assert_allclose(rhs, objective, atol=1.e-7, rtol=1.e-5)
        result.update(epsilon=step, relative_fd_errors=errors.tolist(), loss_fd_error=float(abs(rhs-objective)))
    return result


def execute(args, data, heads, log, gradient_only):
    trial = timed([args.binary, data, heads, '24', str(args.repeat)], log,
                  {'DW_VK_GRADIENT_ONLY': '1' if gradient_only else '0'})
    settings, *runs = [json.loads(row) for row in log.read_text().splitlines()]
    steps = settings['steps']
    first = [('forward', i) for i in range(steps)]
    if not gradient_only:
        first.extend(('jvp', i) for i in range(steps))
    first.extend(('vjp', i) for i in reversed(range(steps)))
    expected = [(r, kind, i) for r in range(args.repeat + 1) for kind, i in first]
    actual = [(r['run'], r.get('direction', 'forward'), r['step']) for r in runs]
    if actual != expected or settings.get('gradient_only', False) != gradient_only:
        raise RuntimeError('unexpected derivative sweep order')
    for run in runs:
        for row in run.get('linear', [run]):
            if not row['residuals'][-1] <= row['target']:
                raise ArithmeticError('true residual failed')
    return dict(settings=settings, runs=runs, output_sha256=digest(heads), **trial)


def compare_gradient(args, data, heads, full, steps):
    # Run as a separate process to account for the smaller allocation and
    # keep the full endpoint, loss and transpose verification independent.
    output = heads.with_name('gradient')
    trial = execute(args, data, output, heads.with_name('gradient.log'), True)
    n = full['settings']['levels'][0]
    original = np.memmap(heads, mode='r', dtype='<u8', shape=(3*steps+1, n))
    actual = np.fromfile(output, dtype='<u8').reshape(steps+1, n)
    np.testing.assert_array_equal(actual[:steps], original[:steps])
    np.testing.assert_array_equal(actual[-1], original[-1])
    losses = [r['loss'] for r in full['runs'] if r.get('direction') == 'vjp']
    np.testing.assert_array_equal([r['loss'] for r in trial['runs'] if r.get('direction') == 'vjp'], losses)
    trial.update(bitwise_heads_and_gradient=True, matched_losses=len(losses))
    return trial


def benchmark(args, directory):
    report = metadata(args.binary)
    start = perf_counter()
    records, ss, sy = experiment(args.grid, args.convertible)
    first = records[0][0]
    seeds = list(directions(first, len(records)))
    # A single static log-K parameter field, with distinct forcing directions.
    seeds = [(seeds[0][0], q, observed, w) for _, q, observed, w in seeds]
    data, heads, log = directory/'inputs', directory/'heads', directory/'native.log'
    write_steps(first, records, len(records), ss, sy, data, derivatives=seeds, shared_k=args.shared_k)
    export_s = perf_counter()-start
    trial = execute(args, data, heads, log, False)
    if args.compare_gradient_only:
        report['gradient_only'] = compare_gradient(args, data, heads, trial, len(records))
    start = perf_counter()
    runs = trial['runs']
    checks = verify(records, ss, sy, seeds, heads, runs, args.fd or not args.grid, not args.grid, args.shared_k)
    verification_s = perf_counter()-start
    report.update(grid=first.active.shape, seed=732, derivative_rtol=1.e-11, export_s=export_s,
                  verification_s=verification_s, input_sha256=digest(data), checks=checks, **trial)
    args.output.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print(checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--grid', nargs=2, type=int, help='use synthetic masked three-layer case')
    parser.add_argument('--convertible', action='store_true', help='include a dry start and specific yield on the synthetic top layer')
    parser.add_argument('--shared-k', action='store_true', help='accumulate one static gradient on the GPU')
    parser.add_argument('--compare-gradient-only', action='store_true',
                        help='also verify the rolling adjoint against all full-sweep gradient entries')
    parser.add_argument('--fd', action='store_true', help='include independent finite differences on synthetic grids')
    parser.add_argument('--repeat', type=int, default=2)
    args = parser.parse_args()
    if args.compare_gradient_only and not args.shared_k:
        parser.error('--compare-gradient-only requires --shared-k')
    if args.convertible and not args.grid:
        parser.error('--convertible requires a synthetic grid')
    if args.repeat < 1:
        parser.error('need at least one warm run')
    args.binary = args.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as temp:
        benchmark(args, Path(temp))
