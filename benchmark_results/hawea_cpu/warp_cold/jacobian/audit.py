# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute timing, contention and exact trajectory checks from saved evidence."""
import argparse
import csv
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vertical_lines"))
from verify_results import check, read, require, write

SOURCES = {
    "baseline": "51d33c174e3a890b7b159028005e67b9bf404b4ee4559ea5eadce9420176d192",
    "after": "c65c25aa03d8292e1b1c29188c07dcf3bd429d22dfe5ab4ac2fd1ff9f02a7464",
}
ROWS = {"flat": 6432, "two": 31375, "gaps": 34405, "deep": 115995, "hawea": 32436}


def audit_kernels(root):
    data, pre = read(root / "jacobian.json"), read(root / "pre.json")
    require(data["source_sha256"] == SOURCES, "Jacobian sources")
    require(all(data[k] == pre[k] for k in ("vcpu", "model")), "Jacobian CPU")
    require({k: v["rows"] for k, v in data["operators"].items()} == ROWS, "Grid sizes")
    require(len(data["samples"]) == 32*len(ROWS), "Incomplete microbenchmark")
    summary = {}
    for case, size in ROWS.items():
        hashes = data["operators"][case]["sha256"]
        require(hashes["baseline"] == hashes["after"], (case, "different FP64 results"))
        stages = summary[case] = {}
        for stage, batch in (("action", 4), ("refresh", 1)):
            rows = [r for r in data["samples"] if r["case"] == case and r["stage"] == stage]
            require([r["name"] for r in rows] == ["baseline", "after", "after", "baseline"] * 4,
                    (case, stage, "order"))
            calls = max(8, 2400000//size)*batch
            require(all(r["calls"] == calls and r["wall_s"] > 0 and r["runqueue_wait_ns"] >= 0
                        and 0 <= r["steal_s"] <= r["wall_s"] + .01 for r in rows),
                    (case, stage, "call count or CPU counters"))
            stages[stage] = {
                name: median(r["wall_s"]*1.e6/calls for r in rows if r["name"] == name)
                for name in SOURCES
            }
    return summary


def audit(root):
    result = check(root, revisions=tuple(SOURCES.values()))
    if (root / "jacobian.json").is_file():
        result["jacobian_median_us"] = audit_kernels(root)
    for name, digest in SOURCES.items():
        path = root / ("profile-" + name)
        if path.is_dir():
            require(read(path / "process.json")["source_sha256"] == digest, "Profile source")
            with (path / "profile/samples.csv").open() as f:
                result[name]["profile"]["jacobian_samples"] = {
                    row["symbol"]: int(row["samples"]) for row in csv.DictReader(f)
                    if row["symbol"] in {"_pack_jacobian", "_row_action"} and row["module"] == "warp-kernel"
                }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    summary = audit(args.root)
    path = args.root / "summary.json"
    if args.save:
        write(path, summary)
    else:
        require(read(path) == summary, "Changed summary")
    print(summary["reduction_pct"])
    if "jacobian_median_us" in summary:
        print(summary["jacobian_median_us"])
