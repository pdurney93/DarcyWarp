# SPDX-License-Identifier: AGPL-3.0-only
"""Benchmark the pinned Freyberg transition against existing MF6 output."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter

import flopy
import numpy as np

from benchmark import ROOT, digest, metadata, timed
from scheduled import inputs, write_schedule
from streams import stream_table
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference
from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import NPF662TransientReference

SETUP = ROOT / 'benchmark_results/freyberg/results/freyberg.dw'


def audit(setup, path, reference, budget, count, reaches):
    """Check every GPU reach and step, including the local shifted derivative."""
    m = setup.model
    previous = m.initial.copy()
    n = int(np.count_nonzero(m.active))
    values = np.fromfile(path, dtype='<f8')
    if not np.isfinite(values).all() or values.size != count*(n+5*reaches):
        raise ValueError('Invalid output series')
    heads = values[:n*count].reshape(count, n)
    streams = values[n*count:].reshape(count, reaches, 5)
    records = []
    with flopy.utils.HeadFile(reference, precision='double') as hf, flopy.utils.CellBudgetFile(budget) as bf:
        keys = hf.get_kstpkper()
        if keys != [(0, i) for i in range(count)] or keys != bf.get_kstpkper():
            raise ValueError('Mismatched period indices')
        for i, (case, dt, _) in enumerate(inputs(setup)):
            active = case.active != 0
            if np.any(case.fixed):
                raise ValueError('Expected the unmodified Freyberg fixture')
            head = previous.copy()
            head[active] = heads[i]
            package, = case.sfr_packages
            routed = package.evaluate(head=head, active=case.active, fixed=case.fixed,
                                      device='cpu', linearize=True)
            table, order = stream_table(case, active)
            target = np.column_stack([routed.upstream, routed.depth, routed.exchange,
                                      routed.outflow, routed.tangent])[order]
            actual = streams[i]
            np.testing.assert_allclose(actual[:, :4], target[:, :4], rtol=1.e-11, atol=1.e-10)
            np.testing.assert_allclose(actual[:, 4], target[:, 4], rtol=1.e-8, atol=1.e-8)
            lateral = np.maximum(table[:, 7], -actual[:, 0])
            imbalance = actual[:, 0]+lateral+actual[:, 2]-actual[:, 3]
            np.testing.assert_allclose(imbalance, 0., rtol=0., atol=1.e-10)

            op = NPF662Reference(case=case) if dt is None else NPF662TransientReference(
                case=case, previous=previous, dt=dt, ss=m.ss, sy=m.sy)
            checks, _ = op.evaluate(head=head, physical_tolerance=1.e-12, relative_tolerance=1.e-11)
            if not checks['independent_accepted'] or not checks['local_balance_valid']:
                raise RuntimeError(f'Independent audit failed on step {i}')
            mf6 = hf.get_data(kstpkper=keys[i])
            np.testing.assert_array_equal(np.abs(mf6) < 1.e10, active)
            diff = head[active]-mf6[active]
            # Same sign and gates as freyberg.baseline.compare.
            net = -float(actual[:, 2].sum())
            expected = float(bf.get_data(text='SFR', kstpkper=keys[i])[0]['q'].sum())
            np.testing.assert_allclose(expected, net, rtol=.001, atol=.001)
            if not np.max(abs(diff)) < .001:
                raise RuntimeError(f'Head discrepancy exceeds 1 mm on step {i}')
            row = dict(step=i, dt=dt, head_max_m=float(abs(diff).max()), head_rmse_m=float(np.sqrt((diff**2).mean())),
                       mf6_net=expected, sfr_net=net, reach_balance_max=float(abs(imbalance).max()),
                       reach_max_abs=np.max(abs(actual-target), axis=0).tolist())
            for key in ('physical_rms', 'physical_max', 'acceptance_head_residual_rms', 'signed_imbalance',
                        'relative_cell_imbalance'):
                row[key] = float(checks[key])
            records.append(row)
            previous = head
    if len(records) != count:
        raise ValueError('Incomplete series')
    return records


def run(args, scratch):
    report = metadata(args.binary)
    reference = args.model / 'freyberg6_freyberg.hds'
    budget = args.model / 'freyberg6_freyberg.cbc'
    start = perf_counter()
    setup = PreparedSetup(path=SETUP)
    source, output, log = scratch/'input', scratch/'series', scratch/'log'
    write_schedule(setup, source)
    export_s = perf_counter()-start
    trial = timed([args.binary, source, output, '8', str(args.repeat)], log,
                  {'DW_VK_LINES': '0' if args.point else '1'})
    settings, *steps = [json.loads(line) for line in log.read_text().splitlines()]
    count = settings['steps']
    if count != 25 or settings['reaches'] != 40 or len(steps) != count*(args.repeat+1):
        raise RuntimeError('Expected a complete Freyberg run')
    totals = []
    for run_id in range(args.repeat+1):
        rows = steps[count*run_id:count*(run_id+1)]
        for index, row in enumerate(rows):
            if (row['run'], row['step']) != (run_id, index):
                raise RuntimeError('Unexpected native step')
            if any(block['residuals'][-1] > block['target'] for block in row['linear']):
                raise RuntimeError('Missed a true residual target')
        totals.append({key: sum(row[key] for row in rows) for key in (
            'solve_s', 'linear_s', 'restore_s', 'archive_s', 'gpu_ns', 'submit_ns', 'wait_ns',
            'dispatches', 'submissions', 'downloads', 'download_bytes', 'newton', 'krylov', 'restarts')})
    start = perf_counter()
    checks = audit(setup, output, reference, budget, count, settings['reaches'])
    verify_s = perf_counter()-start
    report.update(setup_sha256=digest(SETUP), input_sha256=digest(source), output_sha256=digest(output),
                  mf6_heads_sha256=digest(reference), mf6_budget_sha256=digest(budget),
                  relative_tolerance=1.e-11, physical_tolerance=1.e-12, steady_forcing=1.e-5,
                  transient_forcing=1.e-8, settings=settings, steps=steps, totals=totals, checks=checks,
                  export_s=export_s, verification_s=verify_s, **trial)
    if args.cuda:
        cuda = timed([sys.executable, ROOT/'vulkan/routed_cuda.py', args.model.resolve(), SETUP,
                      scratch, str(args.repeat)], scratch/'cuda')
        control = json.loads((scratch/'cuda.json').read_text())
        with flopy.utils.HeadFile(scratch/f'cuda-{args.repeat}'/'darcywarp.hds', precision='double') as hf:
            active = setup.model.active != 0
            final = np.fromfile(output, dtype='<f8', count=count*int(active.sum())).reshape(count, -1)
            control['max_native_difference_m'] = max(float(np.max(np.abs(hf.get_data(kstpkper=(0, i))[active]-h)))
                                                     for i, h in enumerate(final))
        if not control['max_native_difference_m'] < 1.e-7:
            raise RuntimeError('Native and CUDA heads differ by 1e-7 m or more')
        report['cuda'] = dict(**control, **cuda)
    args.output.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    print(totals[-1], 'max head difference (m)', max(row['head_max_m'] for row in checks))
    if args.repeat:
        print('Warm median (s)', median(row['solve_s'] for row in totals[1:]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='pinned Freyberg directory after running MF6')
    parser.add_argument('output', type=Path)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--cuda', action='store_true', help='also run the independent graph CUDA control')
    parser.add_argument('--point', action='store_true', help='diagnose the saturated point preconditioner')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(args, Path(tmp))
