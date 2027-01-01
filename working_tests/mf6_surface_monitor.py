"""Sample a Linux run and its native worker, including graphics allocations."""

import argparse
import json
import subprocess
import time
from pathlib import Path
from xml.etree import ElementTree


def process_tree(root):
    """Include the direct Vulkan worker, which runs outside the Python PID."""
    pending = [root]
    seen = set()
    rss = 0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        task = Path("/proc") / str(pid)
        try:
            for line in (task / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss += int(line.split()[1])
                    break
            children = task / "task" / str(pid) / "children"
            pending.extend(map(int, children.read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return seen, rss


def dashboard():
    raw = subprocess.check_output(["nvidia-smi", "-q", "-x", "-i", "0"])
    return ElementTree.fromstring(raw).find("gpu")


def sample(pid):
    gpu = dashboard()
    processes, rss = process_tree(pid)
    allocations = {}
    for record in gpu.findall("processes/process_info"):
        child = int(record.findtext("pid"))
        if child in processes:
            value = record.findtext("used_memory", "N/A").split()[0]
            if value.isdigit():
                allocations[child] = int(value)
    used = int(gpu.findtext("fb_memory_usage/used").split()[0])
    temp = int(gpu.findtext("temperature/gpu_temp").split()[0])
    thermal = [
        item.text for item in gpu.iter() if item.tag.endswith("_thermal_slowdown")
    ]
    return (
        sum(allocations.values()),
        used,
        temp,
        rss,
        ("Active" in thermal if thermal else None),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("provide the benchmark command after the output path")
    gpu = dashboard().findtext("product_name")
    readings = []
    start = time.monotonic()
    with subprocess.Popen(args.command) as process:
        while process.poll() is None:
            readings.append(sample(process.pid))
            try:
                process.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                continue
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, args.command)
    thermal = [r[4] for r in readings if r[4] is not None]
    result = {
        "gpu": gpu,
        "samples": len(readings),
        "elapsed_s": time.monotonic() - start,
        "peak_process_mib": max((r[0] for r in readings), default=0) or None,
        "peak_board_mib": max((r[1] for r in readings), default=None),
        "max_gpu_c": max((r[2] for r in readings), default=None),
        "peak_tree_rss_kib": max((r[3] for r in readings), default=0) or None,
        "thermal_slowdown_samples": sum(thermal) if thermal else None,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
