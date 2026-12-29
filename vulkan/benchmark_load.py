# SPDX-License-Identifier: AGPL-3.0-only
"""Compare process setup on one previously verified confined fixture, in ABBA order."""
import argparse
import json
from pathlib import Path
import tempfile

from benchmark import digest, metadata, timed


def compare(args, folder):
    control = json.loads(args.receipt.read_text())
    trial = next(t for t in control['trials'] if t['name'] == 'auto')
    if not trial['checks']['independent_accepted'] or not trial['checks']['local_balance_valid']:
        raise ValueError('The reference needs independent acceptance and valid local balance')
    if digest(args.fixture) != control['fixture_sha256'] or digest(args.original) != control['binary_sha256']:
        raise ValueError('Reference executable or input checksum mismatch')
    log, heads, memory = folder / 'log', folder / 'heads', folder / 'rss'
    result = metadata(args.candidate)
    result.update(fixture_sha256=control['fixture_sha256'], heads_sha256=trial['heads_sha256'],
                  original_revision=control['revision'], original_binary_sha256=control['binary_sha256'],
                  restart=control['restart'], runs=[])
    for name in ('original', 'candidate', 'candidate', 'original'):
        command = ['/usr/bin/time', '-o', memory, '-f', '%M', getattr(args, name),
                   args.fixture, heads, str(control['restart']), '0']
        measurement = timed(command, log)
        settings, row = [json.loads(line) for line in log.read_text().splitlines()]
        if digest(heads) != trial['heads_sha256']:
            raise RuntimeError('Head bytes differ from the independently verified result')
        for key in ('levels', 'z_bits', 'batch', 'lines', 'reduction', 'lazy_basis'):
            if settings[key] != trial['raw']['settings'][key]:
                raise RuntimeError(f'Execution setting changed: {key}')
        if any(b['residuals'][-1] > b['target'] for b in row['linear']):
            raise RuntimeError('True residual failed')
        for key in ('newton', 'krylov', 'restarts'):
            if row[key] != trial['raw']['runs'][0][key]:
                raise RuntimeError(f'Convergence history changed: {key}')
        rss = int(memory.read_text()) * 1024
        result['runs'].append(dict(name=name, process_peak_rss_bytes=rss, settings=settings,
                                   solve=row, **measurement))
        print(name, settings['topology_s'], settings['setup_s'], measurement['process_s'], rss, flush=True)
    args.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('receipt', 'fixture', 'original', 'candidate', 'output'):
        parser.add_argument(field, type=Path)
    options = parser.parse_args()
    for field in ('fixture', 'original', 'candidate'):
        setattr(options, field, getattr(options, field).resolve(strict=True))
    with tempfile.TemporaryDirectory() as workspace:
        compare(options, Path(workspace))
