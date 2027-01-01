# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check an installation, prepare an MF6 workspace or run a groundwater model."""

import argparse
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

from . import __version__


def _device(value):
    if value in ("cuda", "vulkan"):
        return value + ":0"
    if value in ("cpu", "vulkan:0") or value.startswith("cuda:") and value[5:].isdigit():
        return value
    raise argparse.ArgumentTypeError("choose cpu, cuda:N or vulkan:0")


def _check(args):
    if args.plot and find_spec("matplotlib") is None:
        raise ValueError("--plot needs Matplotlib. Install DarcyWarp[plot].")
    from .steady_recharge import main as solve

    solve(device=args.device, output_dir=args.output_dir, make_plot=args.plot)


def _prepare(args):
    from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup

    result = prepare_mf6_setup(model_directory=args.model, setup_file=args.output,
                               overwrite=args.overwrite, ignore_inactive_boundaries=args.ignore_inactive_boundaries)
    print(f"Prepared {result['setup_file']} in {result['compilation_seconds']:.3f} s")


def _print_timings(report, steps):
    """Summarize the newly accepted steps using available backend counters."""
    print(f"Model preparation {report['model_construction_seconds']:.3f} s")
    phases = (
        ("Numerical setup", "numerical_setup_seconds"),
        ("solve", "solve_seconds"),
        ("retrieval", "solution_retrieval_seconds"),
        ("production checks", "production_acceptance_seconds"),
        ("independent verification", "independent_acceptance_seconds"),
    )
    measured = []
    for label, key in phases:
        if all(row.get(key) is not None for row in steps):
            measured.append(f"{label} {sum(row[key] for row in steps):.3f} s")
    if measured:
        print(", ".join(measured))
    if all(row.get("bulk_upload_seconds") is not None and row.get("bulk_download_seconds") is not None
           for row in steps):
        upload = sum(row["bulk_upload_seconds"] for row in steps)
        download = sum(row["bulk_download_seconds"] for row in steps)
        print(f"Staged GPU transfers within those phases, upload {upload:.6f} s, download {download:.6f} s")
    if all(row.get("outer_iterations") is not None and row.get("krylov_iterations") is not None
           for row in steps):
        outer = sum(row["outer_iterations"] for row in steps)
        krylov = sum(row["krylov_iterations"] for row in steps)
        print(f"Outer iterations {outer}, Krylov iterations {krylov}")
    retries = sum(row.get("compensated_retry") is not None for row in steps)
    sparse = sum(row.get("sparse_recovery_solves") or 0 for row in steps)
    if retries or sparse:
        print(f"Compensated retries {retries}, sparse recovery solves {sparse}")


def _run(args):
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    output = args.output or args.output_dir
    options = {}
    if args.device == "vulkan:0":
        options["npf_vulkan"] = "shared"
    report = run_mf6_model(
        args.model, output, device=args.device, backend=args.backend, threads=args.threads,
        precision=args.precision, solver_options=options, verbose=not args.quiet,
        convergence_mode=args.profile,
        reference_head_file=args.reference_head_file, existing_heads=args.existing_heads,
        overwrite=args.overwrite, resume=args.resume, acceptance_mode=args.acceptance_mode,
        checkpoint_interval=args.checkpoint_interval, head_output_interval=args.head_output_interval,
        resident_history=args.resident_history, use_cuda_graphs=args.cuda_graphs,
        ignore_inactive_boundaries=args.ignore_inactive_boundaries,
    )
    print(f"Forward profile {report['convergence_mode']}")
    steps = report["steps"][report["recovered_step_count"]:]
    print(f"{report['backend']} on {report['device']} accepted {report['accepted_steps']} steps "
          f"({len(steps)} new) in {report['run_seconds']:.3f} s")
    if steps:
        _print_timings(report, steps)
    print(report["head_file"])
    print(Path(report["head_file"]).with_name("darcywarp_report.json"))


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and str(argv[0]).lower().endswith((".npz", ".npz.lzma", ".npz.xz")):
        native = Path(__file__).with_name("_native_dw.exe" if os.name == "nt" else "_native_dw")
        try:
            return subprocess.call([native, *argv])
        except OSError as error:
            print(f"dw: {error}. Install the DarcyWarp wheel to run native archives.", file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(
        prog="darcywarp", description=__doc__,
        epilog="For native 2D CPU archives use dw MODEL.npz[.lzma] --check [--output heads.npy].",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(required=True)
    check = commands.add_parser("check", help="Verify analytical heads and water balance.")
    check.set_defaults(action=_check)
    check.add_argument("--output-dir", type=Path, default=Path("outputs/steady_recharge"))
    check.add_argument("--plot", action="store_true", help="Also write PNG and SVG figures.")
    prepare = commands.add_parser("prepare", help="Compile an MF6 workspace into a .dw file.")
    prepare.set_defaults(action=_prepare)
    prepare.add_argument("model", type=Path)
    prepare.add_argument("output", type=Path, help="Destination .dw file")
    prepare.add_argument("--overwrite", action="store_true")
    prepare.add_argument("--ignore-inactive-boundaries", action="store_true")
    run = commands.add_parser("run", help="Run an MF6 workspace or prepared .dw file.")
    run.set_defaults(action=_run)
    run.add_argument("model", type=Path)
    run.add_argument("output", nargs="?", type=Path, help="Separate output directory")
    run.add_argument("--output-dir", "-o", type=Path)
    from DARCY_WARP_PACKAGE.solver_profiles import DEFAULT_FLOW_PROFILE, FLOW_PROFILES
    run.add_argument("--profile", choices=FLOW_PROFILES, default=DEFAULT_FLOW_PROFILE,
                     help="Shared MF6 forward settings (default %(default)s)")
    run.add_argument("--backend", choices=("rust", "warp"))
    run.add_argument("--threads", type=int, help="Rust CPU worker count")
    run.add_argument("--precision", choices=("float64", "mixed_fast"))
    run.add_argument("--acceptance-mode", choices=("device", "independent"), default="device")
    run.add_argument("--resident-history", action=argparse.BooleanOptionalAction, default=None)
    run.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--checkpoint-interval", type=int)
    run.add_argument("--head-output-interval", type=int, default=1)
    run.add_argument("--reference-head-file", type=Path)
    run.add_argument("--ignore-inactive-boundaries", action="store_true", default=None)
    run.add_argument("--quiet", action="store_true")
    recovery = run.add_mutually_exclusive_group()
    recovery.add_argument("--resume", action="store_true")
    recovery.add_argument("--existing-heads", type=Path)
    recovery.add_argument("--overwrite", action="store_true")
    for command in (run, check):
        command.add_argument("--device", type=_device, default="cpu", help="cpu, cuda:N or vulkan:0")
    args = parser.parse_args(argv)
    if args.action is _run and (args.output is None) == (args.output_dir is None):
        run.error("provide one output directory, either positional or with --output-dir")
    os.environ.setdefault("DARCY_FLOAT", "float64")
    try:
        args.action(args)
    except (OSError, ImportError, RuntimeError, ArithmeticError, ValueError, AssertionError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
