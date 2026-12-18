# SPDX-License-Identifier: AGPL-3.0-or-later
"""Select numerical kernels per context without modifying Warp's global state."""

import inspect
import os
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, wraps

_scope = ContextVar("darcywarp_cpu", default=None)
_default = os.environ.get("DARCYWARP_CPU_BACKEND", "warp")


@contextmanager
def rust_cpu():
    """Execute DarcyWarp CPU kernels in Rust and report launches by kernel."""
    counts = Counter()
    token = _scope.set(counts)
    try:
        yield counts
    finally:
        _scope.reset(token)


def launch(kernel, dim, inputs=(), outputs=(), *, device=None, **options):
    import warp as wp

    counts = _scope.get()
    if _default not in ("warp", "rust"):
        raise ValueError("DARCYWARP_CPU_BACKEND must be 'warp' or 'rust'")
    if (counts is None and _default == "warp") or not wp.get_device(device).is_cpu:
        return wp.launch(
            kernel, dim=dim, inputs=inputs, outputs=outputs, device=device, **options
        )
    if not kernel.func.__module__.startswith("DARCY_WARP_PACKAGE."):
        # Third-party solvers own their internal kernels.
        return wp.launch(
            kernel, dim=dim, inputs=inputs, outputs=outputs, device=device, **options
        )
    if wp._src.context.runtime.tape is not None:
        raise NotImplementedError(
            "Rust kernels support DarcyWarp's explicit adjoints, not Warp Tape"
        )
    from .runtime import Command

    adjoints = None
    if options.get("adjoint"):
        adjoints = (*options.get("adj_inputs", ()), *options.get("adj_outputs", ()))
    cmd = Command(kernel, dim, (*inputs, *outputs), adjoints)
    if counts is not None:
        counts[f"{kernel.func.__module__}.{kernel.func.__name__}"] += 1
    if options.get("record_cmd"):
        return cmd
    cmd.launch()


def _bind(method):
    @wraps(method)
    def call(*args, **kwargs):
        if _scope.get() is not None:
            return method(*args, **kwargs)
        with rust_cpu():
            return method(*args, **kwargs)

    return call


@cache
def cpu_class(base):
    """Bind public calls on one CPU model, without changing other instances.

    Keep the actual solver type in the MRO, including its descriptors, accepted
    state and context manager. Downstream objects can use the enclosing
    rust_cpu() scope for a workflow spanning multiple models.
    """
    methods = {"kernel_backend": "rust", "__module__": base.__module__}
    if getattr(base, "name", None) == "warp":
        methods["name"] = "rust"
    for name in dir(base):
        if name.startswith("_") and name not in ("__init__", "__enter__", "__exit__"):
            continue
        method = inspect.getattr_static(base, name)
        if inspect.isfunction(method):
            methods[name] = _bind(method)
    return type("Rust" + base.__name__.removeprefix("Warp"), (base,), methods)


def transport_class(base, backend, device):
    if backend != "rust":
        return base
    if str(device) != "cpu":
        raise ValueError("Rust requires device='cpu'")
    return cpu_class(base)


def capture_launch(graph):
    """Propagate errors across Warp's void-returning CPU replay ABI."""
    import warp as wp

    wp.capture_launch(graph)
    for entry in getattr(graph, "module_execs", ()):
        if hasattr(entry, "rust_failed") and entry.rust_failed():
            raise RuntimeError("Rust kernel failed during graph replay")


def preload(*, module, device, **options):
    """Prepare an in-memory replay without compiling a second CPU implementation."""
    import warp as wp

    if (_scope.get() is None and _default == "warp") or not wp.get_device(
        device
    ).is_cpu:
        return wp.load_module(module=module, device=device, **options)
    from .runtime import compile_group

    compile_group(module, None)
