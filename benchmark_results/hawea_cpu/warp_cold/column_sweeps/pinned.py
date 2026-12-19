# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure complete, serial Hāwea cold runs with fixed Linux CPU affinity."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from compare import HERE, binary_digest, check_rust, profile, read, require, verify

AUDIT = HERE.parents[2] / "rust_cpu/hawea/audit"
DRIVER = HERE.parents[1] / "run_warp_v.py"
OLD_RUST = "54d38662f780a3d79e7cda6f218faba837f28e83"
OLD_WARP = "0d361d03c482d3404c6bd0b87b60be45e07c95f1"
CURRENT = "e0e1bd104983b64e9ba52a61ecca1e5c3b9a67c1"
ORDER = (
    "rust-before-1",
    "rust-after-1",
    "rust-after-2",
    "rust-before-2",
    "warp-before",
    "warp-after",
)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def counters(cpu):
    with open("/proc/stat") as source:
        line = next(line for line in source if line.startswith(f"cpu{cpu} "))
    # user, nice, system, idle, iowait, irq, softirq, steal
    return list(map(int, line.split()[1:9]))


def measure(command, dest, cpu, env):
    """Sample the pinned vCPU and verify affinity of every observed thread."""
    maximum_threads = 0
    with (
        (dest / "output.log").open("x") as output,
        (dest / "vcpu.csv").open("x") as trace,
    ):
        writer = csv.writer(trace, lineterminator="\n")
        writer.writerow(
            [
                "elapsed_s",
                "user",
                "nice",
                "system",
                "idle",
                "iowait",
                "irq",
                "softirq",
                "steal",
            ]
        )
        start = time.monotonic()
        writer.writerow([0, *counters(cpu)])
        with subprocess.Popen(
            ["taskset", "-c", str(cpu), *command],
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as proc:
            while True:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        tids = list(Path(f"/proc/{proc.pid}/task").iterdir())
                        for task in tids:
                            require(
                                os.sched_getaffinity(int(task.name)) == {cpu},
                                "Worker left pinned CPU",
                            )
                        maximum_threads = max(maximum_threads, len(tids))
                    except (ProcessLookupError, FileNotFoundError):
                        pass
                writer.writerow([time.monotonic() - start, *counters(cpu)])
                trace.flush()
                if proc.returncode is not None:
                    break
    require(proc.returncode == 0, ("Child failed", dest))
    require(maximum_threads > 0, "Affinity never observed")
    log = dest / "output.log"
    text = log.read_text()
    if env.get("WARP_CACHE_PATH"):
        text = text.replace(env["WARP_CACHE_PATH"], "<warp-cache>")
    (dest / "output.log.gz").write_bytes(gzip.compress(text.encode(), mtime=0))
    return {
        "exit_code": proc.returncode,
        "vcpu": cpu,
        "ticks_per_s": os.sysconf("SC_CLK_TCK"),
        "max_threads_verified": maximum_threads,
        "model": cpu_model(),
    }


def cpu_model():
    with open("/proc/cpuinfo") as f:
        return next(
            line.split(":", 1)[1].strip() for line in f if line.startswith("model name")
        )


def hash_warp(raw):
    import numpy as np

    heads, flow = hashlib.sha256(), hashlib.sha256()
    for p, s in verify.archive._steps(verify.archive.RESULTS):
        heads.update(np.load(raw / f"t{p:03}_{s}.npy").tobytes())
        flow.update(np.load(raw / f"q{p:03}_{s}.npy").tobytes())
    return {
        "active_heads": heads.hexdigest(),
        "signed_reach_exchange": flow.hexdigest(),
    }


def run(args, label):
    dest = args.results / label
    dest.mkdir()
    before, rust = "before" in label, label.startswith("rust")
    expected = (OLD_RUST if rust else OLD_WARP) if before else CURRENT
    source = (
        args.sources / ("rust-before" if rust else "warp-before")
        if before
        else args.sources / "current"
    )
    revision = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "HEAD"], text=True
    ).strip()
    require(revision == expected, (label, revision))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source)
    with tempfile.TemporaryDirectory(dir=args.results) as scratch:
        raw = Path(scratch) / "raw"
        if rust:
            env["PYTHONPATH"] += os.pathsep + str(args.wheel)
            command = [
                sys.executable,
                "-u",
                AUDIT / "native.py",
                "--profile",
                "defaults",
                "--start",
                "cold",
                "--tree",
                source,
                "--wheel",
                args.wheel,
            ]
        else:
            env.update(DARCYWARP_CPU_BACKEND="warp", DARCYWARP_PREP="numpy")
            command = [sys.executable, "-u", DRIVER, "--all-steps"]
            # Warm compilation in another process, with an independent output directory.
            subprocess.run(
                [
                    "taskset",
                    "-c",
                    str(args.cpu),
                    *command,
                    "--stop",
                    "0",
                    "--inputs",
                    args.inputs,
                    "--out",
                    Path(scratch) / "compile",
                ],
                check=True,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )
        process = measure(
            [*command, "--inputs", args.inputs, "--out", raw], dest, args.cpu, env
        )
        process["revision"] = revision
        (dest / "steps.csv.gz").write_bytes(
            gzip.compress((raw / "steps.csv").read_bytes(), mtime=0)
        )
        if rust:
            write(dest / "rust.time.json", process)
            write(dest / "run.json", read(raw / "run.json"))
        else:
            process["sha256"] = hash_warp(raw)
            write(dest / "after.time.json", process)
            write(dest / "warp.json", read(raw / "warp.json"))
        print(label, "process finished", process, flush=True)
        if not args.pair:
            print(label, check(dest, binary_digest(args.wheel)), flush=True)


def check(dest, binary_sha256):
    rust = dest.name.startswith("rust")
    proc = read(dest / ("rust.time.json" if rust else "after.time.json"))
    expected = (OLD_RUST if rust else OLD_WARP) if "before" in dest.name else CURRENT
    require(
        proc["revision"] == expected and proc["exit_code"] == 0,
        "Wrong revision or failed run",
    )
    if rust:
        driver = check_rust(dest, binary_sha256)
        require(read(dest / "run.json")["revision"] == expected, "Rust revision")
    else:
        warp = read(dest / "warp.json")
        require(
            warp["backend"] == "warp"
            and warp["initial_head"] == "model.initial"
            and warp["device"] == "cpu"
            and warp["save_all_steps"],
            "Wrong Warp path",
        )
        verify.diagnostics(dest)
        require(
            proc["sha256"]
            == read(verify.archive.RESULTS / "result.json")["runs"]["after"]["sha256"],
            "Warp trajectory changed",
        )
        driver = warp["elapsed_s"]
    with (dest / "vcpu.csv").open() as f:
        samples = list(csv.DictReader(f))
    require(
        proc["max_threads_verified"] > 0 and len(samples) >= 2,
        "Missing CPU observations",
    )
    require(
        all(
            float(x["elapsed_s"]) < float(y["elapsed_s"])
            and int(x["steal"]) <= int(y["steal"])
            for x, y in itertools.pairwise(samples)
        ),
        "Counter discontinuity",
    )
    wall = float(samples[-1]["elapsed_s"])
    stolen = (int(samples[-1]["steal"]) - int(samples[0]["steal"])) / proc[
        "ticks_per_s"
    ]
    require(0 <= stolen < wall and wall >= driver, "Invalid timing")
    return {
        "cpu": proc["vcpu"],
        "driver_s": driver,
        "process_wall_s": wall,
        "vcpu_steal_s": stolen,
        "vcpu_steal_fraction": stolen / wall,
        "process_wall_less_steal_s": wall - stolen,
    }


def compare_blocks(root, before, after):
    """Match six groups of 43 periods. These are observations within one run."""

    def durations(label):
        rows = verify.steps(root / label / "steps.csv.gz")
        require(len(rows) == 1 + 6 * 301, "Unexpected number of steps")
        totals = []
        for i in range(6):
            block = rows[1 + i * 301 : 1 + (i + 1) * 301]
            require(
                all(
                    int(r["period"]) == 43 * i + 1 + j // 7 for j, r in enumerate(block)
                ),
                "Period mismatch",
            )
            totals.append(sum(float(r["seconds"]) for r in block))
        return totals

    a, b = durations(before), durations(after)
    return {
        "before_s": a,
        "after_s": b,
        "fraction_saved": [1 - y / x for x, y in zip(a, b, strict=True)],
    }


def check_hosted(root, binary_sha256, *, profiles_only):
    if profiles_only:
        timing = read(root / "before.json")
    else:
        timing = read(root / "rust-before-1/rust.time.json")
    require(timing["model"] in (root / "environment.txt").read_text(), "Runner model")
    for label in ("before", "after"):
        probe = read(root / f"{label}.json")
        require(
            probe["vcpu"] == timing["vcpu"] and probe["model"] == timing["model"],
            "Probe CPU",
        )
        durations = [r["wall_s"] for r in probe["samples"]]
        require(len(durations) == 7 and min(durations) > 0, "Probe samples")
        print(f"FP64 probe {label}, median {statistics.median(durations):.6f} s")
    if profiles_only or (root / "profiles").is_dir():
        for label in ("before", "after", "rust"):
            engine = "rust" if label == "rust" else "warp"
            data = profile(
                root / "profiles" / label,
                engine,
                binary_sha256=binary_sha256,
            )
            if engine == "warp":
                require(
                    data["preparation"] == "numpy", "Unexpected Warp input preparation"
                )
            reference = read(HERE / "results" / label / "profile.json")
            for field in (
                "heads_sha256_including_steady",
                "flow_sha256_including_steady",
                "fgmres",
                "newton",
            ):
                require(
                    data[field] == reference[field],
                    ("Profile trajectory", label, field),
                )
            print(f"{label} profile, CPU {data['process_cpu_s']:.3f} s")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=HERE / "pinned")
    cli.add_argument("--measure", action="store_true")
    cli.add_argument(
        "--profiles-only", action="store_true", help="Verify standalone runner profiles"
    )
    cli.add_argument(
        "--pair",
        action="store_true",
        help="One complete run of each revision per backend",
    )
    cli.add_argument(
        "--reverse",
        action="store_true",
        help="Run the new revision first for each pair",
    )
    cli.add_argument("--cpu", type=int)
    cli.add_argument(
        "--build-log",
        type=Path,
        help="Verify a saved runner build against its sha256sum output",
    )
    for key in ("inputs", "wheel", "sources"):
        cli.add_argument("--" + key, type=Path)
    args = cli.parse_args()
    order = tuple(k for k in ORDER if not args.pair or not k.endswith("-2"))
    if args.reverse:
        if not args.pair:
            cli.error("--reverse needs --pair")
        order = (order[1], order[0], order[3], order[2])
    if args.build_log:
        if args.measure or args.wheel is not None:
            cli.error("--build-log is only for offline verification without a wheel")
        (binary_sha256,) = (
            line.split()[0]
            for line in args.build_log.read_text().splitlines()
            if "  wheel/darcywarp_rust/" in line and line.endswith(".so")
        )
    else:
        binary_sha256 = binary_digest(args.wheel)
    if args.profiles_only:
        if not args.build_log:
            cli.error("--profiles-only needs the recorded --build-log")
        check_hosted(args.results, binary_sha256, profiles_only=True)
        return
    if args.measure:
        if args.cpu is None or any(
            x is None for x in (args.inputs, args.wheel, args.sources)
        ):
            cli.error("--measure requires --cpu --inputs --wheel --sources")
        require(
            verify.archive._hash(args.inputs / "model.dw")
            == read(verify.archive.RESULTS / "result.json")["model_sha256"],
            "Input mismatch",
        )
        require(args.cpu in os.sched_getaffinity(0), "CPU unavailable")
        args.results.mkdir()
        for label in order:
            run(args, label)
    data = {k: check(args.results / k, binary_sha256) for k in order}
    require(len({d["cpu"] for d in data.values()}) == 1, "Changed CPU affinity")
    if args.measure:
        write(args.results / "summary.json", data)
    else:
        saved = read(args.results / "summary.json")
        require(
            data == saved and list(data) == list(saved), "Summary or order mismatch"
        )
        if args.build_log:
            check_hosted(args.results, binary_sha256, profiles_only=False)
    print(json.dumps(data, indent=2))
    for before, after in [
        ("rust-before-1", "rust-after-1"),
        ("rust-before-2", "rust-after-2"),
        ("warp-before", "warp-after"),
    ]:
        if before in data:
            print(
                before,
                after,
                json.dumps(compare_blocks(args.results, before, after), indent=2),
            )


if __name__ == "__main__":
    main()
