# SPDX-License-Identifier: AGPL-3.0-only
"""Run paired, sequential CUDA and direct Vulkan trials with one independently checked fixture."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

from fixture import export, problem, verify

ROOT = Path(__file__).resolve().parents[1]
CASES = {'small': ((15, 23), 1, 3), 'primary': ((385, 513), 1, 24),
         'restart': ((161, 257), 2, 16), 'million': ((513, 641), 1, 24),
         'large': ((961, 1025), 1, 24), 'capacity': ((1361, 1441), 1, 24),
         'extended': ((1601, 1729), 1, 24)}
GPU_FIELDS = ('timestamp,temperature.gpu,clocks.current.graphics,clocks.current.memory,memory.used,'
              'clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown')


def capture(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metadata(binary):
    """Record source and preparation choices before starting any timers."""
    from DARCY_WARP_PACKAGE._rust.prepare import backend
    native = backend()
    return dict(start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                revision=capture('git', 'rev-parse', 'HEAD'),
                changes=capture('git', 'status', '--porcelain', '--', 'vulkan',
                                'DARCY_WARP_PACKAGE', 'working_tests'),
                platform=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, binary_sha256=digest(binary), gpu_fields=GPU_FIELDS,
                prep_policy=os.environ.get('DARCYWARP_PREP', 'auto'),
                rust_prep_sha256=digest(Path(native.__file__)) if native else None,
                environment={k: v for k, v in os.environ.items() if k.startswith('DW_VK_')})


def cpu_sample():
    thermal = Path('/sys/class/thermal')
    clock = Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq')
    temperatures = {}
    for folder in thermal.glob('thermal_zone*'):
        try:
            temperatures[(folder / 'type').read_text().strip()] = int((folder / 'temp').read_text()) / 1000
        except OSError:
            pass
    return dict(temp_c=temperatures, cpu0_khz=int(clock.read_text()) if clock.exists() else None)


def timed(command, log, overrides=None):
    telemetry = None
    with log.open('w') as output, log.with_suffix('.csv').open('w') as samples:
        if shutil.which('nvidia-smi'):
            telemetry = subprocess.Popen(['nvidia-smi', '--query-gpu=' + GPU_FIELDS,
                                          '--format=csv,noheader,nounits', '-lms', '250'], stdout=samples)
        try:
            before = cpu_sample()
            start = perf_counter()
            environment = os.environ.copy()
            environment.update(overrides or {})
            subprocess.run(command, cwd=ROOT, check=True, stdout=output, env=environment)
            duration = perf_counter() - start
            after = cpu_sample()
        finally:
            if telemetry:
                telemetry.terminate()
                telemetry.wait()
    return dict(process_s=duration, cpu_before=before, cpu_after=after,
                gpu_samples=log.with_suffix('.csv').read_text().splitlines())


def run(args, directory):
    report = metadata(args.binary)
    grid, contrast, restart = CASES[args.case]
    start = perf_counter()
    case = problem(grid, contrast)
    inputs = directory / 'fixture'
    export(case, inputs)
    elapsed = perf_counter() - start
    report.update(fixture_sha256=digest(inputs), export_s=elapsed,
                  case=args.case, seed=561, grid=grid, contrast=contrast, restart=restart, fp64=True,
                  physical_tolerance=1.e-12, relative_tolerance=1.e-11, trials=[])
    reference = args.reference or directory / 'heads.npy'
    if args.independent_only:
        reference = None
    heads = directory / 'packed'
    log = directory / 'log'
    if reference and not args.reference and args.order[0] != 'cuda':
        raise ValueError('Start with cuda or provide --reference')
    variants = {
        'direct': {'DW_VK_BATCH': '1'},
        'segments': {'DW_VK_LINES': '1', 'DW_VK_PLANES': '0'},
        'lines': {'DW_VK_LINES': '1'},
        'compact': {'DW_VK_Z_BITS': '32'},
        'lazy': {'DW_VK_BASIS': 'lazy'},
        'lazycompact': {'DW_VK_BASIS': 'lazy', 'DW_VK_Z_BITS': '32'},
        'restart_block': {'DW_VK_BATCH': str(restart)},
        'encode': {'DW_VK_REENCODE': '1'},
        'persistent': {'DW_VK_REUSE': '1'},
        'gather': {'DW_VK_SPLIT': '0'},
        'separate': {'DW_VK_COARSE': '0'},
    }
    for name in args.order:
        if name == 'cuda':
            output = directory / 'cuda.json'
            command = [sys.executable, 'working_tests/benchmark_cuda_packed.py', output,
                       '--grid', *map(str, grid), '--contrast', str(contrast),
                       '--restart', str(restart), '--repeat', str(args.repeat),
                       '--reference' if reference.exists() else '--save', reference]
            trial = timed(command, log)
            raw = json.loads(output.read_text())
            times = [r['numerical_solution_seconds'] for r in raw['runs'][1:]]
        else:
            mode = 'auto' if name in variants else name
            trial = timed([args.binary, inputs, heads, str(restart), str(args.repeat), mode], log,
                          variants.get(name))
            settings, *runs = [json.loads(line) for line in log.read_text().splitlines()]
            times = [r['solve_s'] for r in runs[1:]]
            for row in runs:
                if any(block['residuals'][-1] > block['target'] for block in row['linear']):
                    raise RuntimeError('true residual failed')
            start = perf_counter()
            checks = verify(case, heads, reference)
            trial.update(verification_s=perf_counter() - start, checks=checks, heads_sha256=digest(heads))
            trial['peak_allocated_bytes'] = max(
                r.get('committed_bytes', settings['allocated_bytes']) for r in runs)
            raw = dict(settings=settings, runs=runs)
        if len(times) != args.repeat:
            raise RuntimeError('incomplete measurements')
        report['reference_sha256'] = digest(reference) if reference else None
        median = statistics.median(times)
        report['trials'].append(dict(name=name, median_s=median, **trial, raw=raw))
        args.output.write_text(json.dumps(report, allow_nan=False, separators=(',', ':')) + '\n')
        print(args.case, name, times, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--case', choices=CASES, default='primary')
    parser.add_argument('--order', nargs='+', default=['cuda', 'auto', 'auto', 'cuda'])
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--independent-only', action='store_true',
                        help='Audit physical residuals and balance without a CUDA head comparison')
    parser.add_argument('--repeat', type=int, default=2)
    options = parser.parse_args()
    if options.independent_only and (options.reference or 'cuda' in options.order):
        parser.error('independent-only requires native runs with no reference')
    if options.repeat < 1:
        parser.error('at least one warm solve is required')
    options.binary = options.binary.resolve(strict=True)
    if options.reference:
        options.reference = options.reference.resolve(strict=True)
    with tempfile.TemporaryDirectory() as workspace:
        run(options, Path(workspace))
