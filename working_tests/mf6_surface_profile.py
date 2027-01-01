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
    "worker_input_bytes",
    "bulk_upload_bytes",
    "bulk_download_bytes",
    "bulk_upload_seconds",
    "bulk_download_seconds",
    "solver_report_bytes",
    "krylov_scalar_readbacks",
    "compact_krylov_solves",
    "rejected_updates",
    "sparse_recovery_solves",
    "uzf_rejected_seconds",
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


def summarize(path):
    rows = []
    groups = Counter()
    retries = []
    for line in (path / "darcywarp_steps.jsonl").open():
        # Discard per-cell output immediately, retaining only scalar diagnostics.
        r = json.loads(line)
        if not r["converged"]:
            raise ValueError("Rejected endpoint in accepted journal")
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
        "retries": retries,
    }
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
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
