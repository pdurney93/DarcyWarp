# SPDX-License-Identifier: AGPL-3.0-only
"""Run in the prepared Freyberg working directory with the model and frey.dw."""

import json
import time

import numpy as np
from freyberg.adjoint import Inverse
from freyberg.design import MONTHS, SIGMA


def validate():
    model = Inverse(backend="rust", regional=True)
    warp = Inverse(regional=True)
    d = model.d
    ix = d.select(10)
    targets = (ix, model.ref[MONTHS][:, ix])
    z = np.r_[d.prior[0], np.zeros(4)]
    timings = {}
    for inv in (warp, model):
        t = time.perf_counter()
        f, g = inv.solve(z, targets)
        timings[inv.backend] = time.perf_counter() - t
        if inv is warp:
            base, gradient = f, g
            reference = inv.solve(z)
    error = np.max(abs(model.solve(z) - reference))
    grad_err = np.linalg.norm(g - gradient) / np.linalg.norm(gradient)
    print("Forward, loss and gradient errors", error, f - base, grad_err, flush=True)
    assert error < 1.0e-6 and grad_err < 1.0e-5 and abs(f - base) < 1e-5 * base
    rng = np.random.default_rng(75)
    errors = []
    for block in range(4):
        v = np.zeros_like(z)
        if block < 3:
            v[block * d.n : (block + 1) * d.n] = rng.normal(size=d.n)
        else:
            v[-1] = 1.0

        def cost(x):
            return 0.5 * np.sum(
                ((model.solve(x)[MONTHS][:, ix] - targets[1]) / SIGMA) ** 2
            )

        diffs = []
        for eps in (1e-4, 1e-5):
            fd = (cost(z + eps * v) - cost(z - eps * v)) / (2 * eps)
            diffs.append(float(abs(g @ v - fd) / max(abs(fd), 1.0e-10)))
        errors.append(diffs)
        print(block, diffs, flush=True)
        assert max(diffs) < 1.0e-5
    return {
        "backend_seconds": timings,
        "objective": f,
        "head_max_m": error,
        "relative_gradient": grad_err,
        "relative_fd": errors,
    }


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
