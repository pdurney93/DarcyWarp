# SPDX-License-Identifier: AGPL-3.0-only
"""Run a DEM-start drain plane and the independent regional qualification."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from benchmark import digest, metadata, timed
from scheduled import write_schedule
from DARCY_WARP_PACKAGE.mf6_import import _write_heads
from DARCY_WARP_PACKAGE.physics.drn_riv_3d import drain_preserving_heads
from DARCY_WARP_PACKAGE.validation.npf662_matrix_free import NPF662MatrixFreeReference
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup, prepare_mf6_setup
from working_tests.benchmark_cuda_regional import check_start, SUITE
from working_tests.benchmark_regional_mf6 import audit
from working_tests.run_usgs_full_suite import compare_tight


def summary(path):
    result = json.loads((path / 'solution.json').read_text())
    gates = result['gates']
    cpu = result['cpu']
    return dict(passed=result['gates_passed'], gate_count=len(gates),
                failed={k: v for k, v in gates.items() if not v['passed']},
                physical={k: cpu[k] for k in ('physical_rms', 'head_residual_rms', 'relative_cell_imbalance',
                          'signed_imbalance', 'independent_accepted', 'ungrounded_current_components',
                          'exact_dry_zero_rows')},
                heads_m=result['head_difference'], aligned_m=result['datum_aligned_head_difference'],
                thresholds=result['physical_acceptance_thresholds'])


def check_balance(case, head):
    strict, _ = NPF662MatrixFreeReference(case=case).evaluate(
        head=head, physical_tolerance=1.e-12, relative_tolerance=1.e-10, head_tolerance_m=1.e-8)
    return {k: strict[k] for k in ('physical_rms', 'relative_cell_imbalance', 'signed_imbalance',
            'acceptance_head_residual_rms', 'independent_accepted', 'local_balance_valid',
            'final_acceptance_thresholds')}


def verify(work, archive, model, heads, scratch, case, paired):
    output = scratch / archive.name
    output.mkdir()
    values = np.fromfile(heads, dtype='<f8')
    free = model.active & ~case.fixed
    if values.size != (2 if paired else 1)*np.count_nonzero(free) or not np.all(np.isfinite(values)):
        raise ValueError('Invalid native output')
    head = np.where(case.fixed, case.values, model.initial)
    raw = values.reshape(2 if paired else 1, -1)
    head[free] = raw[0]
    results = {}
    if paired:
        if np.finfo(np.longdouble).nmant <= 52:
            raise RuntimeError('Independent paired-head check needs extended precision')
        if np.any(np.abs(raw[1]) > 0.5*np.abs(np.spacing(raw[0]))):
            raise ValueError('Unnormalised compensated heads')
        # Evaluate both the HDS projection and the actual solver iterate.
        # The unmodified MF6 comparison below always reads FP64 HDS.
        results['rounded_strict'] = check_balance(case, head)
        precise = head.astype(np.longdouble)
        precise[free] += raw[1]
        strict = check_balance(case, precise)
        results['max_tail_m'] = float(np.abs(raw[1]).max())
        results['audit_mantissa_bits'] = np.finfo(np.longdouble).nmant + 1
        del precise
        low = np.zeros_like(head)
        low[free] = raw[1]
        head, changed = drain_preserving_heads(head=head, low=low, entries=case.drn_entries)
        results['hds_open_drain_cells'] = changed
        results['hds_strict'] = check_balance(case, head) if changed else results['rounded_strict']
        del low
    else:
        strict = check_balance(case, head)
    if not strict['independent_accepted'] or not strict['local_balance_valid']:
        return dict(**results, strict=strict, rejection='Failed strict matrix-free balance check')
    dt = float(model.periods[0][1][0])
    with (output / 'darcywarp.hds').open('wb') as stream:
        _write_heads(stream, head, model.active, 1, 1, dt, dt)
    try:
        audit(archive=archive, directory=work/'native'/archive.name, output=output,
              device='cpu', use_darcywarp_heads=True, write_maps=False)
    except RuntimeError as error:
        # Keep every original gate. Only the existing head-only exception
        # can admit a comparison with a previously run, tight reference.
        original = summary(output)
        status = compare_tight(archive=archive, output=output, references=[work/'tight'], tolerances={})
        checks = dict(**results, strict=strict, original=original)
        if status is not None:
            checks['tight'] = summary(scratch/'tight_references'/archive.name/'solution')
        if status != 'passed':
            checks['rejection'] = status or str(error)
        return checks
    return dict(**results, strict=strict, original=summary(output))


def run(args, scratch):
    report = metadata(args.binary)
    with (SUITE / 'dem_qualification.csv').open() as stream:
        record = next(row for row in csv.DictReader(stream) if row['model'].split('_')[0] == args.model)
    archive = args.work / record['model']
    initial_sha = check_start(archive, record)
    start = perf_counter()
    path = args.setup
    if not path:
        path = scratch / 'model.dw'
        prepare_mf6_setup(model_directory=archive, setup_file=path)
    setup = PreparedSetup(path=path)
    model = setup.model
    initial = np.where(model.active, model.initial, 0.).astype('<f8')
    if hashlib.sha256(initial.tobytes()).hexdigest() != initial_sha:
        raise ValueError('The prepared model has different starting heads')
    if model.length_units.lower() != 'meters':
        raise ValueError('Regional head gates require metres')
    inputs = scratch / 'input'
    case, suppressed = write_schedule(setup, inputs, directed=True)
    export_s = perf_counter()-start
    log = scratch / 'native'
    heads = scratch / 'heads'
    trial = timed([args.binary, inputs, heads, '24', str(args.repeat)], log)
    settings, *runs = [json.loads(line) for line in log.read_text().splitlines()]
    if len(runs) != args.repeat+1 or not settings['directed'] or settings['steps'] != 1:
        raise RuntimeError('Unexpected native run count or configuration')
    for row in runs:
        if any(block['residuals'][-1] > block['target'] for block in row['linear']):
            raise RuntimeError('A correction missed the true residual target')
        print(row['run'], row['solve_s'], row['newton'], row['krylov'], row['restarts'], flush=True)
    start = perf_counter()
    checks = verify(args.work, archive, model, heads, scratch, case, settings["head_pair"])
    verification_s = perf_counter()-start
    report.update(model=archive.name, prescribed_cells=int(np.count_nonzero(case.fixed)),
                  chd_suppressed=suppressed,
                  initial_head_sha256=initial_sha, input_sha256=digest(inputs), heads_sha256=digest(heads),
                  prepared=bool(args.setup), export_s=export_s,
                  verification_s=verification_s, checks=checks, settings=settings, runs=runs, **trial)
    args.output.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    if 'rejection' in checks:
        raise RuntimeError(f"Regional verification failed, see {args.output}. {checks['rejection']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='prepared archive, native and tight folders from benchmark_cuda_regional.py')
    parser.add_argument('model', help='four-digit code from dem_qualification.csv')
    parser.add_argument('output', type=Path)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--setup', type=Path, help='optional prepared setup for this same archive')
    parser.add_argument('--repeat', type=int, default=1)
    options = parser.parse_args()
    if options.repeat < 1:
        parser.error('at least one warm run is required')
    options.binary = options.binary.resolve(strict=True)
    options.work = options.work.resolve(strict=True)
    with tempfile.TemporaryDirectory() as folder:
        run(options, Path(folder))
