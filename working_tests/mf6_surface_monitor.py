"""Run a single prepared benchmark and sample GPU memory separately on Linux."""

import argparse
import json
import subprocess
import time
from pathlib import Path


def sample(query, fields):
    command = [
        "nvidia-smi",
        f"--query-{query}={fields}",
        "--format=csv,noheader,nounits",
        "-i",
        "0",
    ]
    return subprocess.check_output(command, text=True).strip().splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("provide the benchmark command after the output path")
    gpu = sample("gpu", "name")[0]
    readings = []
    start = time.monotonic()
    with subprocess.Popen(args.command) as process:
        while process.poll() is None:
            memory = 0
            for row in sample("compute-apps", "pid,used_gpu_memory"):
                pid, mib = map(int, row.split(","))
                if pid == process.pid:
                    memory += mib
            board, temp = map(
                int, sample("gpu", "memory.used,temperature.gpu")[0].split(",")
            )
            readings.append((time.monotonic() - start, memory, board, temp))
            time.sleep(0.1)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, args.command)
    result = {
        "gpu": gpu,
        "samples": len(readings),
        "elapsed_s": time.monotonic() - start,
        "peak_process_mib": max(r[1] for r in readings) or None,
        "peak_board_mib": max(r[2] for r in readings),
        "max_gpu_c": max(r[3] for r in readings),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
