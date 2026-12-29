# SPDX-License-Identifier: AGPL-3.0-only
"""Alternate two bench_layered release executables and check all numerical fingerprints."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
from time import perf_counter


def cpu_sample():
    """Read available Linux telemetry outside all measured phases."""
    sample = {}
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (zone / "type").read_text().strip() == "x86_pkg_temp":
                sample["package_c"] = int((zone / "temp").read_text()) / 1000
                break
        except (ValueError, OSError):
            continue
    try:
        path = Path("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count")
        sample["package_throttles"] = int(path.read_text())
    except (ValueError, OSError):
        pass
    return sample


def measure(binary, side, threads, case):
    args = [str(binary.resolve()), str(side), str(threads), case]
    start = perf_counter()
    result = subprocess.run(["/usr/bin/time", "-f", "%M", *args], check=True, text=True, capture_output=True)
    elapsed = perf_counter() - start
    fields = result.stdout.strip().split(maxsplit=7)
    if fields[:3] != [case, str(side), str(threads)]:
        raise ValueError(result.stdout)
    times = dict(zip(("setup", "update_k", "forward", "adjoint"), map(float, fields[3:7]), strict=True))
    times["total"] = sum(times.values())
    times["process"] = elapsed
    times["peak_kib"] = int(result.stderr.strip().splitlines()[-1])
    return times, fields[7]


def compare(binaries, side, threads, case, repeats):
    samples = []
    telemetry = [cpu_sample()]
    reference = None
    for iteration in range(repeats):
        pair = {}
        for label in (["baseline", "candidate"] if iteration % 2 == 0 else ["candidate", "baseline"]):
            pair[label], fingerprint = measure(binaries[label], side, threads, case)
            telemetry.append(cpu_sample())
            if reference is None:
                reference = fingerprint
            if fingerprint != reference:
                raise ArithmeticError((case, side, threads, iteration, label, reference, fingerprint))
        samples.append(pair)
    medians = {}
    for name in samples[0]["baseline"]:
        medians[name] = [statistics.median(row[label][name] for row in samples) for label in binaries]
    print(case, side, threads, medians, flush=True)
    return dict(side=side, workers=threads, case=case, shared_fingerprint=reference,
                medians=medians, samples=samples, telemetry=telemetry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", type=int, default=192)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cases", nargs="+", choices=["steady", "confined", "fgmres", "mixed"],
                        default=["steady", "confined", "mixed"])
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Positive repeat count required")
    binaries = dict(baseline=args.baseline, candidate=args.candidate)
    report = dict(sha256={label: hashlib.sha256(path.read_bytes()).hexdigest()
                          for label, path in binaries.items()}, runs=[])
    for case in args.cases:
        report["runs"].append(compare(binaries, args.side, args.threads, case, args.repeats))
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
