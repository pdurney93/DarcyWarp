# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compile the Warp modules to CUDA PTX. A CUDA driver is optional for compilation."""

import argparse
from hashlib import sha256
from pathlib import Path

import warp as wp

from DARCY_WARP_PACKAGE.solvers import (
    npf662_columns,
    npf662_fgmres,
    npf662_kernels,
    npf662_packed,
)


def check(out, arch):
    wp.init()
    out.mkdir(exist_ok=False, parents=True)
    for module in (npf662_columns, npf662_packed, npf662_fgmres, npf662_kernels):
        files = wp.compile_aot_module(
            module, arch=arch, module_dir=str(out), use_ptx=True
        )
        for path in files:
            data = path.read_bytes()
            count = data.count(b".visible .entry")
            if not count or not path.name.endswith(f".sm{arch}.ptx"):
                raise RuntimeError(path.name)
            print(
                module.__name__,
                path.name,
                count,
                "entries",
                sha256(data).hexdigest(),
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--arch", type=int, default=80)
    args = cli.parse_args()
    check(args.out, args.arch)
