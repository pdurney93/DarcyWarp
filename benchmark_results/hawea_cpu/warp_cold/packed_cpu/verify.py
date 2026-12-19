# SPDX-License-Identifier: AGPL-3.0-or-later
"""Record one production measurement or verify saved evidence without solving."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import archive


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def steps(path):
    with gzip.open(path, "rt") as f:
        return list(csv.DictReader(f))


def capture(folder, inputs, results):
    require(
        archive._hash(inputs / "model.dw")
        == read(archive.RESULTS / "result.json")["model_sha256"],
        "model.dw",
    )
    results.mkdir(exist_ok=False)
    steps_file = folder / "after/steps.csv"
    (results / "steps.csv.gz").write_bytes(
        gzip.compress(steps_file.read_bytes(), mtime=0)
    )
    log = (folder / "after.log").read_text()
    if os.environ.get("WARP_CACHE_PATH"):
        log = log.replace(os.environ["WARP_CACHE_PATH"], "<warp-cache>")
    (results / "run.log.gz").write_bytes(gzip.compress(log.encode(), mtime=0))
    for src in [
        "after/warp.json",
        "after.time.json",
        "rows20/profile.json",
        "rows20/samples.csv",
    ]:
        shutil.copyfile(folder / src, results / Path(src).name)


def diagnostics(results):
    current = steps(results / "steps.csv.gz")
    saved = steps(archive.RESULTS / "after.csv.gz")
    audited = steps(archive.RESULTS / "checked.csv.gz")
    require(len(current) == 1807, "Incomplete trajectory")
    for i, (a, b, c) in enumerate(zip(current, saved, audited, strict=True)):
        require(a.keys() == b.keys(), "Unexpected step schema")
        for key in b:
            if key != "seconds":
                require(a[key] == b[key], (i, key, a[key], b[key]))
        require(
            c["independent_accepted"] == "True" and float(c["audit_imbalance"]) <= 2e-6,
            (i, "audit"),
        )
        require(
            a["linear_misses"] == a["sparse_solves"] == "0"
            and a["graph_failed"] == "False",
            (i, "solver"),
        )
        require(
            float(a["head_residual_m"]) <= 1e-6
            and float(a["relative_imbalance"]) <= 2e-6,
            (i, "limits"),
        )
    return current


def verify_trajectory(folder, results, rows):
    root = archive.RESULTS
    index = read(root / "states/index.json")
    keys = archive._steps(root)
    reference = {key: vals for key, *vals in archive._reference(root, index)}
    digests = [hashlib.sha256(), hashlib.sha256()]
    profile = read(results / "profile.json")
    if folder:
        np.testing.assert_array_equal(
            np.load(folder / "active.npy"), archive._mask(root, index)
        )
    errors = []
    snapshots = 0
    count = 0
    for chunk in index["chunks"]:
        _, stored = next(archive._decode(root, chunk, ["after"]))
        if folder:
            actual = archive._raw(folder, keys[count : count + len(stored)])
            require(
                np.array_equal(actual, stored.view("<u8")),
                ("Different FP64 bits", chunk["file"]),
            )
        for row in stored:
            p, s = keys[count]
            heads, q = row[: archive.NHEAD], row[archive.NHEAD :]
            for h, data in zip(digests, (heads, q), strict=True):
                h.update(data.tobytes())
            require(q.sum() == float(rows[count]["net_exchange"]), (p, s, "exchange"))
            for label, step in (("p", 4 if p else 0), ("end", 6 if p else 0)):
                if s == step:
                    snapshots += 1
                    if folder:
                        require(
                            heads.tobytes()
                            == np.load(folder / f"{label}{p:03}.npy").tobytes(),
                            (label, p),
                        )
            if (p, s) in reference:
                head, flow, bottom, convertible = reference[p, s]
                dh, dq = heads - head, q - flow
                flips = convertible & ((heads <= bottom) != (head <= bottom))
                errors.append(
                    (
                        np.sum(dh * dh),
                        abs(dh).max(),
                        flips.sum(),
                        np.sum(dq * dq),
                        abs(dq).max(),
                    )
                )
            count += 1
            if count == 141:
                for digest, field in zip(digests, ("heads", "flow"), strict=True):
                    require(
                        digest.hexdigest()
                        == profile[f"{field}_sha256_including_steady"],
                        field,
                    )
    require(count == 1807 and snapshots == 518 and len(errors) == 259, "Missing output")
    hashes = dict(
        zip(
            ("active_heads", "signed_reach_exchange"),
            (h.hexdigest() for h in digests),
            strict=True,
        )
    )
    saved = read(root / "result.json")["runs"]
    require(
        hashes == saved["after"]["sha256"] == saved["checked"]["sha256"],
        "Archived checksums",
    )
    hh, peak, flips, qq, qpeak = np.array(errors).T
    require(flips.sum() == 0, "Wet/dry disagreement")
    return {
        "sha256": hashes,
        "steps": count,
        "heads": count * archive.NHEAD,
        "exchanges": count * archive.NRATE,
        "snapshots": snapshots,
        "mf6_heads": len(errors) * archive.NHEAD,
        "head_rms_mm": 1000 * np.sqrt(hh.sum() / (len(errors) * archive.NHEAD)),
        "head_max_mm": 1000 * peak.max(),
        "wet_dry_disagreements": int(flips.sum()),
        "reach_rms_m3_d": np.sqrt(qq.sum() / (len(errors) * archive.NRATE)),
        "reach_max_m3_d": qpeak.max(),
    }


def verify(results, folder=None, *, previous=None):
    run = read(results / "warp.json")
    process = read(results / "after.time.json")
    require(
        run["backend"] == "warp"
        and run["device"] == "cpu"
        and run["initial_head"] == "model.initial"
        and run["save_all_steps"],
        "Wrong workload",
    )
    require(process["exit_code"] == 0 and run["periods"] == 259, "Run failed")
    baseline = (read(archive.RESULTS / "result.json")["runs"]["after"]["solver"]
                if previous is None else read(previous / "warp.json"))
    rows = diagnostics(results)
    stats = verify_trajectory(folder, results, rows)
    stats.update(
        {
            k: sum(int(r[k]) for r in rows)
            for k in [
                "newton",
                "fgmres",
                "graph_solves",
                "linear_misses",
                "sparse_solves",
            ]
        }
    )
    stats.update(
        max_relative_imbalance=max(float(r["relative_imbalance"]) for r in rows),
        max_head_residual_m=max(float(r["head_residual_m"]) for r in rows),
        elapsed_s=run["elapsed_s"],
        baseline_s=baseline["elapsed_s"],
        time_reduction=1 - run["elapsed_s"] / baseline["elapsed_s"],
    )
    profile = read(results / "profile.json")
    with (results / "samples.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    require(
        sum(int(r["samples"]) for r in samples) == profile["samples"],
        "Incomplete profile",
    )
    require(profile["matched_saved_iterations_and_imbalance"] == 141, "Profile changed")
    sweep = "_short_lines" if any(r["symbol"] == "_short_lines" for r in samples) else "_sweep_rows"
    for name in ("_project_groups", sweep, "_row_action"):
        n = sum(int(r["samples"]) for r in samples if r["symbol"] == name)
        require(n > 0, ("Missing hot kernel", name))
        stats[name + "_estimated_cpu_s"] = (
            n * profile["process_cpu_s"] / profile["samples"]
        )
    if folder:
        (results / "result.json").write_text(
            json.dumps(stats, indent=2, allow_nan=False) + "\n"
        )
    else:
        recorded = read(results / "result.json")
        require(stats.pop("sha256") == recorded.pop("sha256"), "Run digest mismatch")
        for key, value in stats.items():
            np.testing.assert_allclose(value, recorded[key], rtol=1e-12, atol=0)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=HERE / "results")
    cli.add_argument("--record", type=Path)
    cli.add_argument("--inputs", type=Path)
    args = cli.parse_args()
    if args.record:
        if not args.inputs:
            cli.error("--record needs --inputs")
        capture(args.record, args.inputs, args.results)
    verify(args.results, args.record / "after" if args.record else None)
