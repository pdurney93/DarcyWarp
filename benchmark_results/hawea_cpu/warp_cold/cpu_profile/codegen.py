# SPDX-License-Identifier: AGPL-3.0-or-later
"""Count static x86 instructions in the projection symbols used in this test."""

import argparse
import hashlib
import json
import platform
import re
import subprocess
from collections import Counter
from pathlib import Path

from native_samples import symbols


def inspect(binary, pattern, rust=False):
    (match,) = [s for s in symbols(binary, rust) if re.fullmatch(pattern, s[2])]
    start, size, name = match
    code = subprocess.check_output(
        [
            "objdump",
            "-d",
            "--no-show-raw-insn",
            f"--start-address={start}",
            f"--stop-address={start + size}",
            binary,
        ],
        text=True,
    )
    instructions = Counter(re.findall(r"^\s*[0-9a-f]+:\s+(\w+)", code, re.MULTILINE))
    assert instructions
    return {
        "file": binary.name,
        "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "symbol": name,
        "size": size,
        "instructions": dict(sorted(instructions.items())),
    }


def kernel(cache, log, module, name):
    (digest,) = set(
        re.findall(
            r"^Module " + re.escape(module) + r" (\w+) load on device 'cpu'",
            log.read_text(),
            re.MULTILINE,
        )
    )
    (obj,) = (cache / f"wp_{module}_{digest}").glob("*.o")
    return inspect(obj, r"_Z\d+" + name + r"_\w{8}_cpu_kernel_forward.*")


def run(root, cache, wheel):
    prof = json.loads((root / "warp20/profile.json").read_text())
    cache = cache / prof["warp_version"]
    (binary,) = (wheel / "darcywarp_rust").glob("darcywarp_rust.*.so")
    cpu = Path("/proc/cpuinfo").read_text()
    results = {
        "cpu": re.search(r"model name\s*:\s*(.*)", cpu).group(1),
        "python": platform.python_version(),
        "gcc": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
        "warp": kernel(
            cache,
            root / "warp20.log",
            "DARCY_WARP_PACKAGE.solvers.npf662_fgmres",
            "project_and_dot",
        ),
        "grouped": kernel(cache, root / "vector20.log", "grouped", "grouped_cpu"),
        "rust": inspect(binary, r"dw_core::linear::project::\{closure#0\}", True),
    }
    assert (
        results["rust"]["sha256"]
        == json.loads((root / "rust20/profile.json").read_text())["binary_sha256"]
    )
    (root / "codegen.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "wheel"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
