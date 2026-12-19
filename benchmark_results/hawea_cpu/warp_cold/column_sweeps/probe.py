# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sample fixed FP64 work and the selected vCPU before a Hāwea run."""

import json
import os
import time

import numpy as np

from pinned import counters, cpu_model


def sample(cpu, x, y):
    before = counters(cpu)
    start = time.monotonic()
    for _ in range(20000):
        np.add(x, y, out=x)
    elapsed = time.monotonic() - start
    after = counters(cpu)
    return {
        "wall_s": elapsed,
        "steal_s": (after[7] - before[7]) / os.sysconf("SC_CLK_TCK"),
    }


if __name__ == "__main__":
    (cpu,) = os.sched_getaffinity(0)
    x = np.zeros(65536)
    y = np.ones_like(x)
    samples = [sample(cpu, x, y) for _ in range(7)]
    if not np.all(x == 140000):
        raise RuntimeError("FP64 addition failed")
    print(json.dumps({"model": cpu_model(), "vcpu": cpu, "samples": samples}, indent=2))
