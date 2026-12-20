# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a pinned, fresh process and keep its trace, diagnostics and state digests."""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "arnoldi"))
import measure
from verify_results import pinned, record


def run(args):
    work = args.work.resolve()
    out = work / "results"
    if args.name == "rust":
        for key in ("DARCYWARP_CPU_BACKEND", "DARCYWARP_CPU_THREADS", "DARCYWARP_PREP"):
            os.environ.pop(key, None)
        pinned.run(
            SimpleNamespace(
                wheel=args.wheel.resolve(),
                sources=work / "sources",
                inputs=args.inputs.resolve(),
                results=out,
                pair=False,
                cpu=args.cpu,
            ),
            "rust",
        )
        return
    source = work / ("baseline" if args.name == "baseline" else "after")
    if args.name == "planes":
        measure.DRIVER = Path(__file__).resolve().with_name("planes.py")
    # Keep unexpected output available for investigation. Only dispose of
    # these temporary arrays once they match the existing complete archive.
    raw = Path(tempfile.mkdtemp(dir=work))
    measure.run(
        SimpleNamespace(
            name=args.name,
            source=source,
            output=out,
            inputs=args.inputs,
            raw=raw,
            cpu=args.cpu,
            library=args.library,
        )
    )
    if not args.library:
        record(raw / args.name, out / args.name, compare_arrays=not args.hosted)
    if args.name == "planes":
        shutil.copyfile(
            raw / "planes/submissions.json", out / "planes/submissions.json"
        )
    shutil.rmtree(raw)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=["baseline", "after", "checked", "planes", "rust"])
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--hosted", action="store_true")
    cli.add_argument("--library", type=Path)
    cli.add_argument("--wheel", type=Path)
    run(cli.parse_args())
