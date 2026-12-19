# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure one Linux process, including imports and output, with no other test jobs."""

import datetime
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path


def run(log, command):
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    start = time.perf_counter()
    peak = 0
    per_thread = {}
    hz = os.sysconf("SC_CLK_TCK")
    with log.with_suffix(".log").open("x") as out:
        proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
        while True:
            try:
                proc.wait(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                try:
                    tasks = list(Path(f"/proc/{proc.pid}/task").iterdir())
                    peak = max(peak, len(tasks))
                    for task in tasks:
                        fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
                        per_thread[task.name] = (int(fields[11]) + int(fields[12])) / hz
                except FileNotFoundError:
                    pass
    wall = time.perf_counter() - start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = usage.ru_utime + usage.ru_stime
    record = {
        "start_utc": started,
        "exit_code": proc.returncode,
        "wall_s": wall,
        "cpu_s": cpu,
        "mean_cores": cpu / wall,
        "peak_rss_kib": usage.ru_maxrss,
        "max_process_threads_sampled": peak,
        "sampled_thread_cpu_s": sorted(per_thread.values(), reverse=True),
    }
    log.with_suffix(".time.json").write_text(json.dumps(record, indent=2) + "\n")
    print(log.name, record, flush=True)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), sys.argv[2:]))
