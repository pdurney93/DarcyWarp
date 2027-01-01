"""Compile or execute one official example and keep translation outside timings."""

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compile", type=Path, metavar="WORKSPACE")
    mode.add_argument("--execute", type=Path, metavar="OUTPUT")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--initial-steady-only", action="store_true")
    parser.add_argument(
        "--stage-settings",
        type=Path,
        help="JSON receipt with stage experiment settings",
    )
    parser.add_argument(
        "--relative", type=float, help="Set the final local relative flow tolerance"
    )
    parser.add_argument("--convergence-mode", choices=("jrel", "strict", "mf6"))
    parser.add_argument("--checkpoint-interval", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", default="rust")
    args = parser.parse_args()
    if args.compile:
        result = prepare_mf6_setup(model_directory=args.compile, setup_file=args.setup)
        result.pop("setup_file")
    else:
        trial = None
        if args.stage_settings:
            from DARCY_WARP_PACKAGE.solvers.stage_experiment import StageExperiment

            settings = json.loads(args.stage_settings.read_text())
            trial = StageExperiment(**settings["settings"])
        rust_batches = args.backend == "rust"
        interval = args.checkpoint_interval if rust_batches or args.device.startswith(("cuda", "vulkan")) else None
        started = perf_counter()
        info = run_mf6_model(
            args.setup,
            args.execute,
            device=args.device,
            initial_steady_only=args.initial_steady_only,
            stage_experiment=trial,
            convergence_mode=args.convergence_mode,
            backend=args.backend,
            threads=4 if args.backend == "rust" else None,
            precision="float64",
            solver_options={"npf_final_relative_tolerance": args.relative}
            if args.relative is not None
            else None,
            acceptance_mode="independent" if args.audit else "device",
            resident_history=True if rust_batches else None,
            checkpoint_interval=interval,
            verbose=False,
            detailed_diagnostics=True,
        )
        prepared = perf_counter() - started
        result = {
            "prepared_seconds": prepared,
            "checkpoint_interval": interval,
            "solve_seconds": sum(s["solve_seconds"] for s in info["steps"]),
            "backend": info["backend"],
            "convergence_mode": info["convergence_mode"],
            "requested_relative_tolerance": args.relative,
            "steps": len(info["steps"]),
            "physical_model_id": info["physical_model_id"],
            "numerical_seconds": sum(
                s["numerical_solution_seconds"] for s in info["steps"]
            ),
            "checkpoint_bytes": Path(info["checkpoint_file"]).stat().st_size
            if info["checkpoint_file"]
            else 0,
        }
    result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
