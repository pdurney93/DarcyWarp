"""Replay archived Hāwea jrel or USGS inputs to detect unrelated changes."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.solvers.stage_experiment import StageExperiment


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(base, name, target):
    dry = base / "runs/dry27"
    if name == "hawea":
        trial = json.loads((dry / "screens/dw-vulkan-long-jrel.json").read_text())[
            "settings"
        ]
        opts = {
            "stage_experiment": StageExperiment(**trial),
            "device": "vulkan:0",
            "backend": "warp",
            "checkpoint_interval": 4,
        }
        src = dry / "prepared-ims/hawea/model.dw"
    else:
        opts = {"device": "cpu", "backend": "rust", "threads": 4}
        src = next((dry / "prepared").glob("0104*/model.dw"))
    start = time.perf_counter()
    r = run_mf6_model(
        src,
        target / ("reg-" + name),
        **opts,
        acceptance_mode="device",
        detailed_diagnostics=True,
        verbose=False,
        overwrite=True,
    )
    metrics = {
        "elapsed": time.perf_counter() - start,
        "setup": digest(src),
        "head_sha256": digest(r["head_file"]),
        "steps": len(r["steps"]),
        "backend": r["backend"],
        "profile": r["convergence_mode"],
        "loop_seconds": sum(x["solve_seconds"] for x in r["steps"]),
        "setup_seconds": sum(x.get("numerical_setup_seconds", 0.0) for x in r["steps"]),
        "retrieval_seconds": sum(
            x.get("solution_retrieval_seconds", 0.0) for x in r["steps"]
        ),
        "retries": sum(
            bool(x.get("compensated_retry") or x.get("physical_krylov_retry"))
            for x in r["steps"]
        ),
        "first_step_controls": r["steps"][0]["effective_solver_settings"],
        "numerical_seconds": sum(x["numerical_solution_seconds"] for x in r["steps"]),
        "outer": sum(x["outer_iterations"] for x in r["steps"]),
        "krylov": sum(x["krylov_iterations"] for x in r["steps"]),
    }
    if name == "hawea":
        ref = json.loads(
            (base / "results/dry27/accuracy/repeat-jrel-dw-vulkan.json").read_text()
        )["hawea"]["observations"][0]
        metrics["jrel"] = trial
        metrics["match"] = {
            key: metrics[key] == ref[key]
            for key in ("steps", "head_sha256", "outer", "krylov")
        }
    else:
        import flopy
        import numpy as np

        stock = next((dry / "tight").glob("0104*/cache/stock.hds"))
        x = flopy.utils.HeadFile(r["head_file"]).get_data()
        y = flopy.utils.HeadFile(stock).get_data()
        valid = (abs(x) < 1e20) & (abs(y) < 1e20)
        if not np.array_equal(abs(x) < 1e20, abs(y) < 1e20):
            raise ValueError("USGS active masks differ")
        error = x[valid] - y[valid]
        metrics.update(
            head_rms=float(np.sqrt(np.mean(error**2))),
            head_max=float(np.max(abs(error))),
            count=int(valid.sum()),
        )
    print(json.dumps(metrics), flush=True)
    (target / (name + "-regression.json")).write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    if name == "hawea" and not all(metrics["match"].values()):
        raise RuntimeError("Archived Hāwea jrel work or heads changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "base",
        type=Path,
        help="GroundwaterBenchmarks checkout with retained dry27 runs",
    )
    parser.add_argument("name", choices=("hawea", "usgs"))
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    run(args.base, args.name, args.target)
