# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check complete, unseeded, single-worker Rust replays of the Hāwea model."""

import argparse
from pathlib import Path

from verify import (
    check_run,
    command,
    file_hash,
    mf6_observations,
    read_csv,
    read_json,
    require,
    same_steps,
    timetable,
    write_json,
)

from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evidence = Path(__file__).with_name("results")
    expected_inputs = read_json(evidence / "environment.json")["inputs"]
    for name in ("model.dw", "results/rust_cpu/native_4_steps.csv"):
        require(file_hash(args.inputs / name) == expected_inputs[name]["sha256"], name)
    model = PreparedSetup(path=(args.inputs / "model.dw").resolve()).model
    schedule = timetable(model)
    heads, gains, budget, _, _ = mf6_observations(model, schedule, Path("model"))
    archive = evidence / "dev_published_cold_1_checked"
    audited = read_json(archive / "result.json")
    old_steps = read_csv(archive / "steps.csv.gz")
    (binary,) = Path("dev-whl/darcywarp_rust").glob("*.so")
    version = {
        "dev": command("git", "-C", "dev", "rev-parse", "HEAD"),
        "dev_binary": file_hash(binary),
    }
    for mode in ("native", "independent"):
        label = "dev_defaults_cold_0" + ("_checked" if mode == "independent" else "")
        result = check_run(
            label,
            args.inputs,
            args.out,
            model,
            schedule,
            (heads, gains, budget),
            version,
        )
        run = result["solver"]
        overrides = {} if mode == "native" else {"acceptance_mode": mode}
        require(
            run["accepted"]
            and run["completed_steps"] == 1807
            and run["start"] == "cold"
            and run["profile"] == "defaults"
            and run["workers_requested"] is None
            and run["workers"] == 1
            and run["env"]["DARCYWARP_CPU_THREADS"] is None
            and run["overrides"] == overrides
            and run["mapped_from_wheel"],
            f"Not a default cold replay in {mode} mode",
        )
        expected = dict(audited["solver"]["controls"])
        expected.update(acceptance_mode=mode, npf_profile="prescribed_stage")
        require(run["controls"] == expected, "Unexpected numerical settings")
        for key in ("all_heads", "all_reaches"):
            require(run[key] == audited["solver"][key], f"Different {key}")
        require(result["head_sha256"] == audited["head_sha256"], "Saved head mismatch")
        require(result["mf6"]["wet_dry_disagreements"] == 0, "MF6 wet/dry mismatch")
        require(
            result["archive_both"] == audited["archive_both"],
            "Different upstream archive",
        )
        steps = read_csv(Path("runs") / label / "steps.csv")
        keys = [k for k in steps if k != "seconds" and not k.endswith("_s")]
        matches = same_steps(steps, old_steps, keys)
        require(matches == 1807, "Mismatch against the audited cold trajectory")
        stats = result["diagnostics"]
        if mode == "independent":
            require(
                stats["independently_accepted"] == 1807, "Missing independent checks"
            )
        # Historical comparisons refer to the strict pre-profile defaults.
        for key in list(stats):
            if "production" in key:
                stats[key.replace("production", "strict")] = stats.pop(key)
        stats["exact_steps_vs_audited_cold"] = matches
        write_json(args.out / label / "result.json", result)
        print(label, run["workflow_s"], matches, result["mf6"])


if __name__ == "__main__":
    main()
