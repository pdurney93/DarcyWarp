# SPDX-License-Identifier: AGPL-3.0-or-later
"""Attribute CPU-clock samples in the profiled process to ELF and Warp JIT symbols."""

import bisect
import ctypes as ct
import os
import re
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


class Record(ct.Structure):
    _fields_ = [("ip", ct.c_size_t), ("thread", ct.c_int), ("stage", ct.c_int)]


def symbols(file, demangle=False):
    lines = subprocess.check_output(
        ["nm", "-nCS" if demangle else "-nS", file], text=True
    ).splitlines()
    for line in lines:
        fields = line.split(maxsplit=3)
        if len(fields) == 4 and fields[2] in ("t", "T"):
            yield int(fields[0], 16), int(fields[1], 16), fields[3]


def warp_symbols():
    import warp as wp
    from warp._src import context

    cache = Path(wp.config.kernel_cache_dir)
    for module in list(context.user_modules.values()):
        if not (
            module.name.startswith("DARCY_WARP_PACKAGE.") or module.name == "grouped"
        ):
            continue
        for exe in module.execs.values():
            if not exe.device.is_cpu or not exe.kernel_hooks:
                continue
            directory = cache / ("wp_" + module.name + "_" + exe.module_hash.hex()[:7])
            (obj,) = directory.glob("*.o")
            bases = set()
            table = list(symbols(obj))
            for offset, size, name in table:
                if name.endswith("_cpu_forward"):
                    ptr = context.runtime.llvm.wp_lookup(
                        exe.handle.encode(), name.encode()
                    )
                    if ptr:
                        bases.add(ptr - offset)
            if len(bases) != 1:
                raise ValueError((obj.name, "ambiguous ELF relocation"))
            base = bases.pop()
            for offset, size, name in table:
                label = re.sub(r"^_Z\d+", "", name)
                label = re.sub(
                    r"_[a-f0-9]{8}_cpu_(kernel_)?(forward|backward).*", "", label
                )
                yield base + offset, size, "warp-kernel", label


def resolver(engine):
    ranges = []
    maps = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        loc, flags, offset, _, _, *path = line.split()
        if "x" not in flags:
            continue
        lo, hi = (int(s, 16) for s in loc.split("-"))
        obj = path[0] if path else "anonymous"
        maps.append((lo, hi, Path(obj).name))
        if "darcywarp_rust." in obj and obj.endswith(".so"):
            # pyelftools is unnecessary. Locate .text with objdump, then translate
            # from ELF virtual addresses through the executable file mapping.
            text = subprocess.check_output(["objdump", "-h", obj], text=True)
            (section,) = [row.split() for row in text.splitlines() if " .text " in row]
            base = lo - int(offset, 16) + int(section[5], 16) - int(section[3], 16)
            for addr, size, name in symbols(obj, True):
                ranges.append((base + addr, size, "rust-binary", name))
    if engine == "warp":
        ranges.extend(warp_symbols())
    if not ranges:
        raise RuntimeError("No compiled symbols")
    ranges.sort()
    starts = [row[0] for row in ranges]
    mapped = [row[0] for row in maps]

    def find(ip):
        slot = bisect.bisect_right(starts, ip) - 1
        address, size, group, name = ranges[slot]
        if slot >= 0 and ip < address + size:
            return group, name
        idx = bisect.bisect_right(mapped, ip) - 1
        if idx >= 0 and ip < maps[idx][1]:
            return "library", maps[idx][2]
        return "library", "unmapped"

    return find


class Profile:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library.resolve()))
        self.lib.stage.restype = None
        self.phase = 0
        self.names = ["driver"]
        self.calls = Counter()
        self.cpu = Counter()
        self.running = False

    def start(self):
        self.tids = sorted(int(f.name) for f in Path("/proc/self/task").iterdir())
        assert self.tids[0] == os.getpid()
        n = len(self.tids)
        owners = (ct.c_int * n)(*self.tids)
        err = self.lib.begin(owners, n, 1013000)
        if err:
            raise OSError(err, os.strerror(err))
        self.running = True
        self.start_clock = self.tick = time.process_time_ns()
        self.wall = time.perf_counter()

    def switch(self, phase):
        now = time.process_time_ns()
        self.cpu[self.names[self.phase]] += now - self.tick
        self.tick, self.phase = now, phase
        self.lib.stage(phase)

    @contextmanager
    def measure(self, name):
        if not self.running:
            yield
            return
        if name not in self.names:
            self.names.append(name)
        prev = self.phase
        self.calls[name] += 1
        self.switch(self.names.index(name))
        try:
            yield
        finally:
            self.switch(prev)

    def time_method(self, stack, obj, method, phase):
        original = getattr(obj, method)

        def timed(*args, **kwargs):
            with self.measure(phase):
                return original(*args, **kwargs)

        stack.enter_context(patch.object(obj, method, timed))

    def stop(self, engine):
        self.switch(0)
        wall = time.perf_counter() - self.wall
        cpu = (self.tick - self.start_clock) * 1.0e-9
        self.running = False
        n = self.lib.finish(len(self.tids))
        if n <= 0:
            raise ValueError("No usable CPU samples")
        find = resolver(engine)
        counts = Counter()
        for sample in (Record * n).in_dll(self.lib, "samples"):
            group, label = find(sample.ip)
            counts[(self.names[sample.stage], sample.thread, group, label)] += 1
        return {
            "process_cpu_s": cpu,
            "wall_s": wall,
            "samples": n,
            "threads": len(self.tids),
            "exclusive_cpu_s": {key: ns * 1.0e-9 for key, ns in self.cpu.items()},
            "calls": dict(self.calls),
        }, counts
