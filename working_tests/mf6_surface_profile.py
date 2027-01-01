"""Summarize an existing surface journal without rerunning a solver."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

FIELDS = (
    "outer_iterations",
    "krylov_iterations",
    "krylov_restarts",
    "numerical_solution_seconds",
    "solve_seconds",
    "numerical_setup_seconds",
    "solution_retrieval_seconds",
    "production_acceptance_seconds",
    "independent_acceptance_seconds",
    "worker_send_seconds",
    "worker_topology_s",
    "worker_pipelines_s",
    "worker_record_s",
    "worker_setup_s",
    "rebind_rejected_s",
    "dispatches",
    "worker_submissions",
    "worker_gpu_ns",
    "worker_wait_ns",
    "worker_submit_ns",
    "worker_encode_ns",
    "worker_downloads",
    "worker_input_bytes",
    "worker_expanded_bytes",
    "worker_period_rebinds",
    "worker_device_seed_bytes",
    "surface_endpoint_reused", "worker_device_retries",
    "worker_rejected_outer",
    "worker_rejected_krylov",
    "worker_retry_s",
    "bulk_upload_bytes",
    "bulk_download_bytes",
    "bulk_upload_seconds",
    "bulk_download_seconds", "worker_mapped_bytes", "worker_trajectory_bytes",
    "solver_report_bytes",
    "krylov_scalar_readbacks",
    "compact_krylov_solves",
    "rejected_updates",
    "sparse_recovery_solves",
    "uzf_rejected_seconds",
    "hierarchy_graph_replays",
    "fgmres_graph_solves",
)


def aggregate(rows):
    result = {
        field: sum(row.get(field) or 0 for row in rows)
        for field in FIELDS
        if any(field in row for row in rows)
    }
    for name in ("physical_rms", "relative_cell_imbalance", "head_residual_rms"):
        values = [r["final_metrics"].get(name) for r in rows]
        if all(x is not None for x in values):
            result[name + "_p50_p95_max"] = np.percentile(
                values, [50, 95, 100]
            ).tolist()
    return result


def cost(row):
    return row["numerical_solution_seconds"]


def check_forward(row, expected):
    """Check actual endpoint settings, including per-step linear forcing."""
    settings = row["effective_solver_settings"]
    limits = settings.get("convergence", {})
    actual = {
        "head": limits.get(
            "head_equivalent_rms_m", settings.get("npf_final_head_tolerance_m")
        ),
        "absolute": limits.get(
            "physical_rms_m3_day", settings.get("npf_final_physical_tolerance")
        ),
        "relative": limits.get(
            "relative_cell_imbalance", settings.get("npf_final_relative_tolerance")
        ),
        "max_outer": settings["max_outer"],
        "max_cycles": settings.get(
            "krylov_budget_per_outer", settings.get("max_cycles")
        ),
        "restart": settings.get("restart", settings.get("krylov_restart")),
        "linear" if row["transient"] else "steady_linear": settings.get(
            "linear_tolerance", settings.get("nonlinear", {}).get("inner_forcing")
        ),
    }
    for key, value in actual.items():
        if value != getattr(expected, key):
            raise ValueError(
                f"Period {row['kper']} step {row['kstp']} used {key}={value}"
            )
    if "routed_flow" in settings and settings["routed_flow"] != list(
        expected.worker_values()
    ):
        raise ValueError("Worker used different flow controls")
    if (row["npf_layout"], row["multigrid_cycle"], row["krylov_method"].lower()) != (
        "packed",
        "v",
        "fgmres",
    ):
        raise ValueError("Expected packed V-cycle FGMRES")


def summarize(path, expected=None):
    rows = []
    groups = Counter()
    retries = []
    kernels = Counter()
    rebinds = Counter()
    for line in (path / "darcywarp_steps.jsonl").open():
        # Discard per-cell output immediately, retaining only scalar diagnostics.
        r = json.loads(line)
        if not r["converged"]:
            raise ValueError("Rejected endpoint in accepted journal")
        if expected is not None:
            check_forward(r, expected)
        if r.get("rebind_reason"):
            rebinds[r["rebind_reason"]] += 1
        kernels.update(r.get("worker_kernels_ns", {}))
        if r.get("resident_index") == 0:
            groups[r["resident_steps"]] += 1
        if r.get("uzf_retry") or r.get("uzf_batch_retry"):
            retries.append(
                [r["kper"], r["kstp"], r.get("uzf_retry"), r.get("uzf_batch_retry")]
            )
        settings = r["effective_solver_settings"]
        row = {
            key: r[key]
            for key in (
                *FIELDS,
                "kper",
                "kstp",
                "transient",
                "final_metrics",
                "workspace_reused",
                "peak_device_bytes",
            )
            if key in r
        }
        row["restart"] = settings.get("restart", settings.get("krylov_restart"))
        row["preconditioner"] = r.get("preconditioner")
        rows.append(row)
    result = {
        "steps": len(rows),
        "all": aggregate(rows),
        "first": aggregate(rows[:1]),
        "resident_batches": dict(groups),
        "worker_kernels_ns": dict(kernels),
        "rejected_rebinds": dict(rebinds),
        "retries": retries,
    }
    if expected is not None:
        result["verified_controls"] = vars(expected)
    for label, transient in [("steady", False), ("transient", True)]:
        sample = [r for r in rows if r["transient"] == transient]
        if sample:
            result[label] = aggregate(sample)
            result[label]["restart"] = sample[0]["restart"]
            result[label]["preconditioner"] = sample[0]["preconditioner"]
    result["expensive"] = [
        {
            k: r.get(k)
            for k in (
                "kper",
                "kstp",
                "outer_iterations",
                "krylov_iterations",
                "numerical_solution_seconds",
                "numerical_setup_seconds",
                "solve_seconds",
                "solution_retrieval_seconds",
                "worker_input_bytes",
                "workspace_reused",
            )
        }
        for r in sorted(rows, key=cost, reverse=True)[:10]
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--profile", choices=("jrel", "strict"))
    parser.add_argument("--timing", type=Path, help="Log from mf6_surface_prepared.py")
    parser.add_argument("--memory", type=Path, help="JSON from mf6_surface_monitor.py")
    parser.add_argument("--stock", type=Path, help="Saved stock comparison JSON")
    parser.add_argument("--tight", type=Path, help="Saved tight comparison JSON")
    args = parser.parse_args()
    expected = None
    if args.profile:
        from DARCY_WARP_PACKAGE.solvers.flow_profiles import forward_controls

        expected = forward_controls(args.profile)
    report = summarize(args.directory, expected)
    if args.timing:
        raw = args.timing.read_text()
        timing = json.loads(raw[raw.rfind("\n{") + 1 :])
        if timing["steps"] != report["steps"] or not np.isclose(
            timing["numerical_seconds"], report["all"]["numerical_solution_seconds"]
        ):
            raise ValueError("Journal does not match timing log")
        report["timing"] = timing
        report["outside_numerical_seconds"] = (
            timing["prepared_seconds"] - timing["numerical_seconds"]
        )
    if args.memory:
        report["memory"] = json.loads(args.memory.read_text())
    for label, path in (("stock", args.stock), ("tight", args.tight)):
        if path:
            comparison = json.loads(path.read_text())
            if comparison["steps"] != report["steps"] or not np.isclose(
                comparison["totals"]["numerical_solution_seconds"],
                report["all"]["numerical_solution_seconds"],
            ):
                raise ValueError("Comparison does not match journal")
            report[label] = comparison
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
