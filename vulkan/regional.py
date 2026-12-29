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


def verify(work, archive, model, heads, scratch, case, paired, *, defer_comparison=False):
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
    if defer_comparison:
        return dict(**results, strict=strict)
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


def restore(folder, expected):
    """Reuse a completed numerical trial only for byte-identical inputs."""
    result = json.loads((folder / 'unverified.json').read_text())
    for key in ('model', 'binary_sha256', 'input_sha256', 'initial_head_sha256', 'environment'):
        if result[key] != expected[key]:
            raise ValueError(f'Regional checkpoint mismatch for {key}')
    if digest(folder / 'heads') != result['heads_sha256']:
        raise ValueError('Regional checkpoint heads changed')
    return result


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
    heads = (args.checkpoint or scratch) / 'heads'
    report.update(model=archive.name, prescribed_cells=int(np.count_nonzero(case.fixed)),
                  chd_suppressed=suppressed, initial_head_sha256=initial_sha,
                  input_sha256=digest(inputs), prepared=bool(args.setup), export_s=export_s)
    resumed = args.checkpoint is not None and args.checkpoint.exists()
    if resumed:
        original = restore(args.checkpoint, report)
        original['audit_revision'] = report['revision']
        original['audit_changes'] = report['changes']
        report = original
    else:
        if args.checkpoint:
            args.checkpoint.mkdir()
        trial = timed([args.binary, inputs, heads, '24', str(args.repeat)], log)
        settings, *runs = [json.loads(line) for line in log.read_text().splitlines()]
        report.update(heads_sha256=digest(heads), settings=settings, runs=runs, **trial)
    settings, runs = report['settings'], report['runs']
    if len(runs) != args.repeat+1 or not settings['directed'] or settings['steps'] != 1:
        raise RuntimeError('Unexpected native run count or configuration')
    for row in runs:
        if any(block['residuals'][-1] > block['target'] for block in row['linear']):
            raise RuntimeError('A correction missed the true residual target')
        print(row['run'], row['solve_s'], row['newton'], row['krylov'], row['restarts'], flush=True)
    if args.checkpoint and not resumed:
        with (args.checkpoint / 'unverified.json').open('x') as stream:
            json.dump(report, stream, separators=(',', ':'), allow_nan=False)
        print('Saved numerical trial. Independent verification pending.', flush=True)
    if (args.checkpoint and not args.defer_comparison and
            not (args.work / 'native' / archive.name / 'native_run.json').is_file()):
        raise RuntimeError('Original MF6 run incomplete. Repeat this command after MF6 finishes.')
    start = perf_counter()
    checks = verify(args.work, archive, model, heads, scratch, case, settings["head_pair"],
                    defer_comparison=args.defer_comparison)
    if args.defer_comparison:
        report.update(mf6_comparison='pending', qualified=False)
        print('MF6 comparison deferred. This receipt cannot establish qualification.', flush=True)
    report.update(verification_s=perf_counter()-start, checks=checks, resumed=resumed)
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
    parser.add_argument('--checkpoint', type=Path,
                        help='save or resume the numerical trial in this private directory')
    parser.add_argument('--defer-comparison', action='store_true',
                        help='verify physical balance now and compare the checkpoint against MF6 later')
    options = parser.parse_args()
    if options.defer_comparison and not options.checkpoint:
        parser.error('--defer-comparison requires --checkpoint')
    if options.repeat < 1:
        parser.error('at least one warm run is required')
    options.binary = options.binary.resolve(strict=True)
    options.work = options.work.resolve(strict=True)
    if options.checkpoint:
        options.checkpoint = options.checkpoint.resolve()
        if options.output.resolve() in {options.checkpoint / 'heads', options.checkpoint / 'unverified.json'}:
            parser.error('Keep the audit output separate from the checkpoint files')
    with tempfile.TemporaryDirectory() as folder:
        run(options, Path(folder))
