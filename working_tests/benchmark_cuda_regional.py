# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce a DEM-start subset of the existing Zell–Sanford qualification.

Stages use separate folders under a private work directory. Supply original
models.NN.zip archives in --archives. See docs/cuda_reference.md for commands.
"""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import shutil
from unittest.mock import patch
from zipfile import ZipFile

# An exported baseline may also contain an older working_tests package.
if __package__:
    from .cuda_receipt import save_receipt
else:
    from cuda_receipt import save_receipt


import numpy as np

from working_tests.benchmark_regional_mf6 import audit, prepare_native_workspace, run_native_workspace
from working_tests.run_usgs_full_suite import compare_tight


SUITE = Path(__file__).resolve().parents[1] / 'benchmark_results/usgs_full_suite_dem_4036cb8_cached_01'


def prepare(archives, folder, record):
    """Extract one flat MF6 input folder and replace only the starting heads."""
    name = folder.name
    with ZipFile(archives / f'models.{name[:2]}.zip') as archive:
        folder.mkdir(parents=True, exist_ok=False)
        for entry in archive.namelist():
            path = Path(entry)
            if path.parent == Path(name) and path.suffix.lower() != '.bat' and path.name != '..':
                with archive.open(entry) as source, (folder / path.name).open('xb') as dest:
                    shutil.copyfileobj(source, dest)
    top = np.fromfile(folder / f'{name}.top', sep=' ')
    active = np.fromfile(folder / f'{name}.idomain', sep=' ') > 0
    grid = (int(record['rows']), int(record['columns']))
    heads = np.where(active.reshape(grid), top.reshape(grid), 0.)
    start = folder / f'{name}.startheads'
    chd = folder / f'{name}.chd'
    if chd.exists():
        # These one-layer archives list CHDs inline for the single steady
        # period. Only free rows start at the DEM. Preserve the archived
        # initial value at each fixed row, even when it differs from the CHD value.
        archived = np.fromfile(start, sep=' ').reshape(grid)
        in_period = False
        for line in chd.read_text().splitlines():
            fields = line.partition('#')[0].upper().split()
            if fields == ['BEGIN', 'PERIOD', '1']:
                in_period = True
            elif fields[:2] == ['END', 'PERIOD']:
                break
            elif in_period and fields:
                k, i, j = map(int, fields[:3])
                if k != 1 or not (1 <= i <= grid[0] and 1 <= j <= grid[1]):
                    raise ValueError(f'Invalid regional CHD cell in {chd}')
                heads[i - 1, j - 1] = archived[i - 1, j - 1]
    np.savetxt(start, heads, fmt='%.17g')


def check_start(folder, record):
    start = folder / f'{folder.name}.startheads'
    if start.name not in start.with_suffix('.ic').read_text().split():
        raise ValueError(f'Check STRT in {folder}')
    heads = np.fromfile(start, sep=' ')
    digest = hashlib.sha256(heads.astype('<f8', copy=False).tobytes()).hexdigest()
    if digest != record['initial_head_sha256']:
        raise ValueError(f'DEM receipt mismatch in {folder}')
    return digest


def reference_heads(native, defer):
    """Use the original HDS only for the optional post-solve comparison."""
    if defer:
        return None
    files = list(native.glob('*.hds'))
    if len(files) != 1 or files[0].stat().st_size == 0:
        raise FileNotFoundError(f'Expected one populated MF6 HDS in {native}. '
                                'Finish the native stage or use --defer-comparison and audit later.')
    return files[0]


def run(args, record):
    folder = args.work / record['model']
    native = args.work / 'native' / folder.name
    output = args.work / args.label / folder.name
    if args.stage == 'prepare':
        prepare(args.archives, folder, record)
    digest = check_start(folder, record)
    print(folder.name, digest, flush=True)
    if args.stage == 'prepare':
        (folder / 'dem_start.json').write_text(json.dumps(dict(initial_head_sha256=digest)))
    elif args.stage in ('native', 'tight'):
        tolerance = 1.e-6 if args.stage == 'tight' else None
        directory = args.work / args.stage / folder.name
        prepare_native_workspace(archive=folder, directory=directory, save_saturation=True,
                                 ims_dvclose=tolerance, profile=False)
        run_native_workspace(directory=directory, executable=args.mf6, ims_dvclose=tolerance, profile=False)
    elif args.stage == 'solve':
        import warp as wp
        if args.forward_only:
            wp.config.enable_backward = False
        from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
        if output.exists():
            raise FileExistsError(output)
        rust = args.profile in ('rust', 'rust-pair')
        packed = args.profile == 'packed'
        guard = nullcontext()
        if not (args.allow_sparse or rust):
            # Abort before any direct factorization. Production recovery is
            # unchanged outside this iterative-only benchmark.
            guard = patch('DARCY_WARP_PACKAGE.solvers.npf662_newton.assign_sparse_correction',
                          side_effect=AssertionError('Direct correction requested on iterative-only run'))
        hierarchy = nullcontext()
        if packed:
            # An invalid packed diagonal normally selects dense multigrid.
            # Record the ineligible case before timing a different algorithm.
            hierarchy = patch('DARCY_WARP_PACKAGE.solvers.npf662_kcycle.NPF662KCycleWorkspace.__init__',
                              side_effect=AssertionError('Dense hierarchy requested on packed-only run'))
        options = {'npf_layout': 'packed'} if packed else None
        if args.profile == 'rust-pair':
            options = {'npf_compensated_head': True}
        if args.rust_max_cycles is not None:
            options = dict(options or {}, max_cycles=args.rust_max_cycles)
        with guard, hierarchy:
            report = run_mf6_model(folder, output, device='cpu' if rust else 'cuda:0',
                                   backend='rust' if rust else 'warp', threads=1 if rust else None,
                                   precision='mixed_fast' if args.profile == 'mixed' else 'float64',
                                   solver_options=options,
                                   verbose=True, reference_head_file=reference_heads(native, args.defer_comparison),
                                   acceptance_mode='independent')
        save_receipt(wp, output, args)
        step = report['steps'][0]
        if report['accepted_steps'] != 1 or not step['independent_audit_performed']:
            raise RuntimeError(f'Incomplete independent run in {output}')
        if not args.allow_sparse and step.get('sparse_recovery_solves', 0):
            raise RuntimeError(f'Direct solve in {output}')
        if (packed or rust) and step['npf_layout'] != 'packed':
            raise RuntimeError(f'Packed layout unavailable in {output}')
        if packed and (step['krylov_method'] != 'FGMRES' or step['multigrid_cycle'] != 'v'):
            raise RuntimeError(f'Unexpected iterative solver in {output}')
        comparison = 'MF6 comparison pending' if args.defer_comparison else report['head_comparison']
        print(comparison, step['solve_seconds'],
              None if rust else wp.get_mempool_used_mem_high('cuda:0'), flush=True)
    elif args.stage == 'audit':
        checks = dict(archive=folder, directory=native, output=output, device='cpu', write_maps=False)
        audit(**checks)
        try:
            audit(**checks, use_darcywarp_heads=True)
        except RuntimeError as error:
            # The suite permits a diagnostic reference only for head-only
            # misses after independent acceptance. Preserve both receipts.
            print(error, flush=True)
            if compare_tight(archive=folder, output=output, references=[args.work / 'tight'],
                             tolerances={}) != 'passed':
                raise
            print('Passed with tight reference', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'native', 'tight', 'solve', 'audit'))
    parser.add_argument('work', type=Path)
    parser.add_argument('models', nargs='+', help='Four-digit model identifiers')
    parser.add_argument('--archives', type=Path, default=Path.cwd())
    parser.add_argument('--mf6', default='mf6')
    parser.add_argument('--profile', choices=('rust', 'rust-pair', 'packed', 'mixed'), default='packed')
    parser.add_argument('--rust-max-cycles', type=int,
                        help='Override only the per-correction Rust Krylov work limit')
    parser.add_argument('--allow-sparse', action='store_true', help='Separate production recovery control')
    parser.add_argument('--label', default='candidate')
    parser.add_argument('--defer-comparison', action='store_true',
                        help='Solve independently while MF6 runs. Complete the audit stage for qualification.')
    parser.add_argument('--forward-only', action='store_true', help='Pascal control for the original revision')
    parser.add_argument('--archive-revision', help='Full commit SHA for an exported solver')
    args = parser.parse_args()
    if args.rust_max_cycles is not None and (args.stage != 'solve' or args.profile not in ('rust', 'rust-pair')
                                             or args.rust_max_cycles < 1):
        parser.error('--rust-max-cycles requires a Rust solve and a positive column budget')
    if args.defer_comparison and args.stage != 'solve':
        parser.error('--defer-comparison only applies to solve')
    if args.label in ('.', '..', 'native', 'tight') or not args.label or Path(args.label).name != args.label:
        parser.error('Use a separate run name')
    with (SUITE / 'dem_qualification.csv').open() as stream:
        inventory = {row['model'].split('_')[0]: row for row in csv.DictReader(stream)}
    for model in args.models:
        run(args, inventory[model])
