"""Reproduce the initial Sagehen comparison using existing .dw and MF6 results."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import flopy
import numpy as np
from mf6_surface_compare import compare

HERE = Path(__file__).resolve().parent
BACKENDS = {
    "vulkan": ("warp", "vulkan:0"),
    "rust": ("rust", "cpu"),
    "warp_cpu": ("warp", "cpu"),
    "warp_cuda": ("warp", "cuda:0"),
}


def execute(args, run, name, profile):
    backend, device = BACKENDS[name]
    command = [
        sys.executable,
        HERE / "mf6_surface_monitor.py",
        run.with_suffix(".memory.json"),
        "taskset",
        "-c",
        "0-3",
        sys.executable,
        HERE / "mf6_surface_prepared.py",
        args.setup,
        "--execute",
        run,
        "--initial-steady-only",
        "--convergence-mode",
        profile,
        "--backend",
        backend,
        "--device",
        device,
    ]
    if profile == "jrel":
        command.extend(["--stage-settings", args.jrel])
    env = dict(os.environ, DW_VK_TRACE="0", DARCY_FLOAT="float64")
    with run.with_suffix(".log").open("x") as log:
        subprocess.run(
            command, check=True, stdout=log, stderr=subprocess.STDOUT, env=env
        )


def differences(a, b):
    delta = np.asarray(a) - np.asarray(b)
    return {
        "rms": float(np.sqrt(np.mean(delta**2))),
        "maximum": float(np.max(abs(delta))),
    }


def read_receipt(run, report):
    row = report["steps"][0]
    log = run.with_suffix(".log").read_text()
    prepared = json.loads(log[log.rfind("\n{") + 1 :])["prepared_seconds"]
    settings = row["effective_solver_settings"]
    nonlinear = settings.get("nonlinear", {})
    limits = settings.get("convergence", {})
    diagnostics = row["physical_acceptance"]
    history = row.get("linear_history", [])
    forcing = settings.get("linear_tolerance", nonlinear.get("inner_forcing"))
    result = {
        "physical_model_id": report["physical_model_id"],
        "layout": row["npf_layout"],
        "cycle": row["multigrid_cycle"],
        "krylov_method": row["krylov_method"],
        "steady_linear": forcing,
        "relative": limits.get(
            "relative_cell_imbalance", settings.get("npf_final_relative_tolerance")
        ),
        "head": limits.get(
            "head_equivalent_rms_m", settings.get("npf_final_head_tolerance_m")
        ),
        "absolute": limits.get(
            "physical_rms_m3_day", settings.get("npf_final_physical_tolerance")
        ),
        "restart": settings.get("restart", settings.get("krylov_restart")),
        "max_outer": settings["max_outer"],
        "max_cycles": settings.get(
            "krylov_budget_per_outer", settings.get("max_cycles")
        ),
        "newton": row["outer_iterations"],
        "krylov": row["krylov_iterations"],
        "restarts": row.get("krylov_restarts"),
        "retry": row.get("uzf_retry"),
        "hierarchy_graph_replays": row.get("hierarchy_graph_replays"),
        "sparse_recovery_solves": row.get("sparse_recovery_solves"),
        "prepared_seconds": prepared,
        "memory": json.loads(run.with_suffix(".memory.json").read_text()),
        "checkpoint_bytes": (run / "darcywarp_checkpoint.npz").stat().st_size,
        "uzf_volume": sum(row["uzf_storage_volume"]),
        "mvr_total": sum(row["mvr_rates"]),
        "mvr_count": len(row["mvr_rates"]),
    }
    for key in [
        "solve_seconds",
        "numerical_solution_seconds",
        "numerical_setup_seconds",
        "solution_retrieval_seconds",
        "production_acceptance_seconds",
    ]:
        result[key] = row.get(key)
    for key in [
        "physical_rms",
        "head_residual_rms",
        "relative_cell_imbalance",
        "max_cell_residual",
        "signed_imbalance",
        "cell_residual_p95",
        "cell_residual_p99",
    ]:
        result[key] = diagnostics.get(key)
    if history and "residuals" in history[0]:
        result["max_true_norm_over_target"] = max(
            h["residuals"][-1] / h["target"] for h in history
        )
        result["backtracks"] = sum(h["backtracks"] for h in history)
        result["max_inner_iterations"] = max(h["iterations"] for h in history)
    return result


def collect(args, profile):
    runs = {}
    fields = {}
    for name in BACKENDS:
        run = args.output / f"{profile}-{name}"
        report = json.loads((run / "darcywarp_report.json").read_text())
        row = report["steps"][0]
        receipt = read_receipt(run, report)
        for control in ("stock", "tight"):
            cache = run.with_suffix(f".{control}.json")
            if not args.collect:
                data = compare(getattr(args, control), run, initial_steady_only=True)
                cache.write_text(json.dumps(data, allow_nan=False))
            receipt[control] = json.loads(cache.read_text())
        heads = flopy.utils.HeadFile(run / "darcywarp.hds").get_data()
        (stream,) = row["sfr_reaches"].values()
        fields[name] = {
            "heads": heads[abs(heads) < 1.0e20],
            "exchange": stream["exchange"],
            "outflow": stream["outflow"],
            "recharge": row["uzf_recharge"],
            "moisture": row["uzf_next_wcold"],
            "mvr": row["mvr_rates"],
        }
        runs[name] = receipt
    for name in BACKENDS:
        if name != "rust":
            runs[name]["against_rust"] = {
                k: differences(v, fields["rust"][k]) for k, v in fields[name].items()
            }
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("setup", "stock", "tight", "jrel", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--collect", action="store_true", help="Summarize saved runs and comparisons"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.collect:
        for name in BACKENDS:
            for profile in ("strict", "jrel"):
                execute(args, args.output / f"{profile}-{name}", name, profile)
    results = {p: collect(args, p) for p in ("strict", "jrel")}
    (args.output / "sagehen-steady.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
