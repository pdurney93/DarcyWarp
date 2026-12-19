# SPDX-License-Identifier: AGPL-3.0-or-later
"""Log a running Linux process and its last scheduled CPUs once a second.

This is the spot check used for results/after/late-vcpu.csv. Migrations
make these readings approximate. For controlled measurements use pinned.sh.
"""

import argparse
import csv
import time
from pathlib import Path


def cpus():
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if not line.startswith("cpu"):
            break
        name, *values = line.split()
        if name != "cpu":
            result[int(name[3:])] = list(map(int, values[:8]))
    return result


def tasks(pid):
    try:
        for task in Path(f"/proc/{pid}/task").iterdir():
            stats = (task / "stat").read_text().rsplit(")", 1)[-1].split()
            # The fields after the command name start at field 3.
            yield int(task.name), int(stats[36]), int(stats[11]) + int(stats[12])
    except FileNotFoundError:
        return


def observe(pid, output):
    before, previous = cpus(), {}
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "timestamp",
                "tid",
                "last_vcpu",
                "task_ticks",
                "vcpu_busy_ticks",
                "vcpu_idle_ticks",
                "vcpu_steal_ticks",
            ]
        )
        while rows := list(tasks(pid)):
            now = cpus()
            for tid, core, ut in rows:
                d = [x - y for x, y in zip(now[core], before[core], strict=True)]
                if tid in previous:
                    writer.writerow(
                        [
                            time.time(),
                            tid,
                            core,
                            ut - previous[tid],
                            sum(d[:3] + d[5:7]),
                            d[3] + d[4],
                            d[7],
                        ]
                    )
                previous[tid] = ut
            f.flush()
            before = now
            time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    observe(args.pid, args.output)
