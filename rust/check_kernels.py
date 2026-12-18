# SPDX-License-Identifier: AGPL-3.0-or-later
"""Type-check every DarcyWarp kernel using rustc, including dormant paths."""

import ast
import importlib
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import warp as wp

from DARCY_WARP_PACKAGE._rust.lower import Module
from DARCY_WARP_PACKAGE._rust.runtime import kernels_in, toolchain


def inventory():
    root = Path(__file__).resolve().parents[1] / "DARCY_WARP_PACKAGE"
    for path in sorted(root.rglob("*.py")):
        if "_rust" in path.parts:
            continue
        source = path.read_text(encoding="utf8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) in (
                "wp.launch",
                "wp.launch_tiled",
                "wp.capture_launch",
            ):
                raise RuntimeError(
                    f"{path}:{node.lineno} bypasses the DarcyWarp CPU kernel dispatcher"
                )
        if "@wp.kernel" not in source:
            continue
        expected = {
            fn.name
            for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            and any(ast.unparse(d).startswith("wp.kernel") for d in fn.decorator_list)
        }
        module = importlib.import_module(
            ".".join(path.relative_to(root.parent).with_suffix("").parts)
        )
        kernels = list(kernels_in(module))
        missing = expected.difference(k.func.__name__ for k in kernels)
        if missing:
            raise RuntimeError(f"{path} has unchecked kernels {missing}")
        yield module, kernels


def check():
    compiler, _ = toolchain()
    count = 0
    plans = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        for namespace, kernels in inventory():
            code = Module()
            # Representative generic overload. Production launches specialize
            # on each actual array including mixed storage / accumulation.
            mixed = namespace.__name__.endswith(
                ("mixed_fast_kernels", "mixed_transient_f32")
            )
            dtype = wp.float32 if mixed else wp.float64
            for kernel in kernels:
                types = [a.type for a in kernel.adj.args]
                code.kernel(
                    kernel,
                    [
                        wp.array(dtype=dtype, ndim=t.ndim)
                        if isinstance(t, wp.array) and t.dtype is Any
                        else t
                        for t in types
                    ],
                )
                count += 1
                plans[code.plans[kernel]] += 1
            path = Path(tmp) / (namespace.__name__ + ".rs")
            path.write_text(code.source(), encoding="utf8")
            subprocess.run(
                [
                    compiler,
                    "--edition=2021",
                    "--crate-name=dw_check",
                    "--crate-type=lib",
                    "--emit=metadata",
                    str(path),
                    "--out-dir",
                    tmp,
                ],
                check=True,
            )
    print(f"Rust type-checked {count} DarcyWarp kernel specializations")
    print("Forward scheduling plans", dict(plans))


if __name__ == "__main__":
    check()
