# SPDX-License-Identifier: AGPL-3.0-or-later
"""Identify the imported solver separately from the driver, even for git archives."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np


def source_revision(directory, *, archive_revision=None):
    root = Path(directory).resolve()
    checkout = root.parent
    if (checkout / '.git').exists():
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=checkout, text=True).strip()
        dirty = subprocess.check_output(['git', 'status', '--porcelain', '--', root.name],
                                        cwd=checkout, text=True)
        if archive_revision is not None and archive_revision != revision:
            raise ValueError('Supplied revision disagrees with the imported checkout')
        return dict(revision=revision, dirty=bool(dirty))
    if archive_revision is None:
        raise ValueError('Supply --archive-revision with the full SHA for an exported solver')
    if len(archive_revision) != 40 or not all(c in '0123456789abcdef' for c in archive_revision):
        raise ValueError('Expected a full lowercase commit SHA')
    return dict(revision=archive_revision, archive=True)


def receipt(wp, *, archive_revision=None, rust=False):
    import DARCY_WARP_PACKAGE
    package = Path(DARCY_WARP_PACKAGE.__file__).resolve().parent
    driver = Path(__file__).resolve().parent
    solver = source_revision(package, archive_revision=archive_revision)
    digest = hashlib.sha256()
    for path in sorted(package.rglob('*.py')):
        digest.update(path.relative_to(package).as_posix().encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    solver['python_sha256'] = digest.hexdigest()
    base = dict(solver=solver, driver=source_revision(driver), python=platform.python_version(),
                numpy=np.__version__, warp=wp.__version__)
    if rust:
        import darcywarp_rust
        # Checkout and extension can differ. Record both, including wheels
        # imported from another build directory or Python environment.
        binary = Path(darcywarp_rust.__file__)
        cpu = platform.processor() or platform.machine()
        if Path('/proc/cpuinfo').is_file():
            for line in Path('/proc/cpuinfo').read_text().splitlines():
                if line.startswith('model name'):
                    cpu = line.partition(':')[2].strip()
                    break
        return dict(base, cpu=cpu, rust=source_revision(package.parent / 'rust', archive_revision=archive_revision),
                    binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    device = wp.get_device('cuda:0')
    return dict(base, gpu=device.name, arch=device.arch, cuda_driver=wp.get_cuda_driver_version(),
                cuda_toolkit=wp.get_cuda_toolkit_version(), memory_bytes=device.total_memory)


def save_receipt(wp, directory, args):
    config = vars(args)
    metadata = receipt(wp, archive_revision=args.archive_revision, rust=config.get('profile') in ('rust', 'rust-pair'))
    metadata['arguments'] = config
    (directory / 'benchmark_environment.json').write_text(json.dumps(metadata, indent=2, default=str) + '\n')
