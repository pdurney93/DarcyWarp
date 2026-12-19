# SPDX-License-Identifier: AGPL-3.0-only
"""Interleave two checkouts and release extensions, verifying every paired result."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

CASES = {
    "strip": ((1, 352, 512), 1),
    "mixed": ((3, 80, 128), 1),
    "history": ((3, 32, 48), 1),
    "regional": ((1, 1424, 1458), 2),
}
SCRIPT = Path(__file__).resolve()


def digest(values):
    # Keep ordering, shape, precision, signed zeros and the full contents of arrays.
    def encode(value):
        if isinstance(value, np.ndarray):
            return [
                value.shape,
                value.dtype.str,
                hashlib.sha256(value.tobytes()).hexdigest(),
            ]
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))

    return hashlib.sha256(
        json.dumps(values, sort_keys=True, default=encode).encode()
    ).hexdigest()


def step(model, data, options, i, history):
    free, target, weights, k = data
    v = k * (1 + 0.01 * np.sin(i))
    ky, kz = v * 0.7, v * 0.15
    start = perf_counter()
    model.update_K_fields(kx_field=v, ky_field=ky, kz_field=kz)
    updated = perf_counter()
    head, info = model.solve(**options)
    solved = perf_counter()
    if history:
        result = model.history_gradient(*history, block=4)
        end = perf_counter()
        output = result["cost"], result["simulated"], result["gradient"]
        iterations = {"replayed": result["replayed"]}
    else:
        op = model.linearize()
        output = op.objective_gradient(
            np.where(free, head - target, 0.0),
            weights,
            fields=("conductivity", "source", "ghb_conductance"),
        )
        end = perf_counter()
        output = output, op.diagnostics
        iterations = {"adjoint": op.diagnostics["iterations"]}

    checks = info["independent_acceptance"]
    if not info["converged"] or not checks["independent_accepted"]:
        raise RuntimeError(checks)
    return {
        "seconds": {
            "update": updated - start,
            "forward": info["seconds"],
            "audit": info["independent_acceptance_seconds"],
            "history_or_reverse": end - solved,
            "total": end - start,
        },
        "counts": dict(forward=info["krylov_iterations"], **iterations),
        "hashes": {
            "head": digest(head),
            "objective_and_gradients": digest(output),
            "budget": digest(model.budget()),
            "physical": digest(info["physical_acceptance"]),
            "independent": digest(checks),
        },
    }


def worker(name, threads):
    from darcywarp_rust import darcywarp_rust as native

    from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D
    from working_tests.benchmark_npf_packed import build

    binary = Path(native.__file__).resolve()
    if not binary.is_relative_to(os.environ["DW_EXTENSION_ROOT"]):
        raise RuntimeError("Unexpected Rust extension location")
    if (
        not Path(sys.modules[RustDarcySolver3D.__module__].__file__)
        .resolve()
        .is_relative_to(Path.cwd())
    ):
        raise RuntimeError("Unexpected Python source checkout")
    shape, _ = CASES[name]
    model, _, free, target, _, k, z = build(
        shape, 0.35, "cpu", solver_class=partial(RustDarcySolver3D, threads=threads)
    )
    mixed = name == "mixed"
    weights = np.random.default_rng(732).normal(size=shape) * free
    options = {
        "npf_cell_type": (z == 0) * int(mixed),
        "unconfined": mixed,
        "acceptance_mode": "independent",
        "krylov_restart": 10,
    }
    history = None
    if name == "history":
        options.update(transient=True, head_prev=target, ss=0.001, dt=0.25)
        cell = int(np.flatnonzero(free)[free.sum() // 2])
        history = (
            [(0.25, 1 + 0.2 * np.cos(t)) for t in range(12)],
            [(t, cell, 12.4, 1.0) for t in range(12)],
        )
    try:
        print(
            "DWREADY",
            json.dumps(
                [int(free.sum()), hashlib.sha256(binary.read_bytes()).hexdigest()]
            ),
            flush=True,
        )
        for line in sys.stdin:
            result = step(
                model, (free, target, weights, k), options, int(line), history
            )
            print("DWRESULT", json.dumps(result), flush=True)
    finally:
        model.close()


def read_worker(process, prefix):
    for line in process.stdout:
        if line.startswith(prefix):
            return json.loads(line[len(prefix) :])
    raise RuntimeError(f"Worker exited before {prefix} with status {process.wait()}")


def compare(name, variants, repeats, thread_counts):
    shape, default_threads = CASES[name]
    threads = (
        dict.fromkeys(variants, default_threads)
        if thread_counts is None
        else dict(zip(variants, thread_counts, strict=True))
    )
    processes = {}
    pairs = []
    cells = set()
    binaries = {}
    try:
        for key, (root, extension) in variants.items():
            paths = [
                extension,
                root,
                root / "tests",
                root / "working_tests",
                root / "benchmark_results",
            ]
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join(map(str, paths)),
                DW_EXTENSION_ROOT=str(extension),
                DARCY_FLOAT="float64",
                OPENBLAS_NUM_THREADS="1",
                DARCYWARP_TEST_CPU_ONLY="1",
            )
            processes[key] = subprocess.Popen(
                [
                    sys.executable,
                    SCRIPT,
                    "--worker",
                    name,
                    "--worker-threads",
                    str(threads[key]),
                ],
                cwd=root,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            free, binaries[key] = read_worker(processes[key], "DWREADY ")
            cells.add(free)
        if len(cells) != 1:
            raise RuntimeError("Different numbers of free cells")
        for i in range(repeats + 1):
            order = list(processes)
            if i % 2:
                order.reverse()
            row = {}
            for key in order:
                process = processes[key]
                print(i, file=process.stdin, flush=True)
                row[key] = read_worker(process, "DWRESULT ")
            a, b = row["baseline"], row["candidate"]
            for field in ("counts", "hashes"):
                if a[field] != b[field]:
                    raise ValueError(
                        f"{name} step {i}: {field} differ {a[field]} {b[field]}"
                    )
            pairs.append(
                {
                    "i": i,
                    "first": order[0],
                    "baseline": a["seconds"],
                    "candidate": b["seconds"],
                    "counts": a["counts"],
                    "shared_sha256": digest(a["hashes"]),
                }
            )
    finally:
        for process in processes.values():
            process.stdin.close()
            process.wait()
            process.stdout.close()

    rng = np.random.default_rng(732)
    stats = {}
    for phase in pairs[0]["baseline"]:
        a, b = (np.array([p[key][phase] for p in pairs[1:]]) for key in variants)
        ratios = a / b
        boot = np.median(rng.choice(ratios, (10000, repeats)), axis=1)
        stats[phase] = {
            "baseline_s": float(np.median(a)),
            "candidate_s": float(np.median(b)),
            "paired_speedup": float(np.median(ratios)),
            "bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    print(name, stats["total"], flush=True)
    return {
        "shape": shape,
        "extension_sha256": binaries,
        "free": cells.pop(),
        "threads": threads,
        "warm": stats,
        "pairs": pairs,
    }


def main():
    import scipy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--worker-threads", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--threads",
        type=int,
        nargs=2,
        metavar=("BASE", "CANDIDATE"),
        help="Override the default per-case thread count for each worker",
    )
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--baseline-extension", type=Path)
    parser.add_argument("--candidate-extension", type=Path)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.worker_threads)
    if not (
        args.baseline_root
        and args.baseline_extension
        and args.candidate_extension
        and args.output
        and args.repeats > 0
    ):
        parser.error(
            "Supply both extension directories, --baseline-root, --output and positive repeats"
        )
    variants = {
        "baseline": (args.baseline_root.resolve(), args.baseline_extension.resolve()),
        "candidate": (SCRIPT.parents[1], args.candidate_extension.resolve()),
    }
    revisions = {
        key: subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        for key, (root, _) in variants.items()
    }
    results = {
        "revisions": revisions,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "warm_repeats": args.repeats,
        "cases": {},
    }
    for name in args.cases:
        results["cases"][name] = compare(name, variants, args.repeats, args.threads)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
