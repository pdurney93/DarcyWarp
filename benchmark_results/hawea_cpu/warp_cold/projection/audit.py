# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute the timing, CPU contention and exact trajectory checks offline."""
import argparse
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vertical_lines"))
from verify_results import check, read, require, write

SOURCES = {
    "baseline": "f3773170f2376970d9f58e94d3856d6e5ee673b48067f3db0e45afa749d13bcd",
    "after": "51d33c174e3a890b7b159028005e67b9bf404b4ee4559ea5eadce9420176d192",
}


def audit(root):
    result = check(root, revisions=tuple(SOURCES.values()))
    if (root / "projection.json").is_file():
        stats, pre = read(root / "projection.json"), read(root / "pre.json")
        require(stats["source_sha256"] == SOURCES, "Projection sources")
        require((stats["rows"], stats["columns"]) == (32436, 16), "Shape")
        require(all(stats[k] == pre[k] for k in ("vcpu", "model")), "Projection CPU")
        result["projection_median_us"] = {}
        for stage in ("two_pass", "selective"):
            hashes = stats["sha256"][stage]
            require(hashes["baseline"] == hashes["after"], (stage, "different FP64 results"))
            rows = [r for r in stats["samples"] if r["stage"] == stage]
            require([r["name"] for r in rows] == ["baseline", "after", "after", "baseline"] * 4,
                    "Alternating order")
            require(all(r["calls"] == 64 and 0 <= r["steal_s"] <= r["wall_s"] for r in rows),
                    "Replay count or CPU counters")
            result["projection_median_us"][stage] = {
                name: median(r["wall_s"]*1.e6/r["calls"] for r in rows if r["name"] == name)
                for name in SOURCES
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
    if "projection_median_us" in summary:
        print(summary["projection_median_us"])
