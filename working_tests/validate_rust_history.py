# SPDX-License-Identifier: AGPL-3.0-only
"""Qualify 20 weekly storage steps on the standard NPF layered models."""

import argparse
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.validation.npf662_benchmark_cases import generate_case
from DARCY_WARP_PACKAGE.validation.npf662_transient_mf6 import run_transient_mf6
from working_tests.benchmark_npf662_vs_mf6 import suite_settings


def run(size, variant, threads=1, mf6=None, output=None):
    spec = suite_settings(sizes=[size], variants=[variant])[0]
    settings = dict(spec["geology"], layer_k=np.array(spec["geology"]["layer_k"]))
    c = generate_case(settings=settings, convertible=spec["convertible"])
    nz, ny, nx = c.active.shape
    factors = np.repeat([1.0, 1.5, 0.25, 1.0], 5)
    controls = {"dt": 7.0, "ss": 1.0e-5, "sy": 0.15}
    options = {
        "unconfined": bool(spec["convertible"]),
        "npf_cell_type": c.cell_types,
        "npf_final_relative_tolerance": 1e-8,
        "npf_final_head_tolerance_m": 1.0e-6,
        "max_cycles": 800,
        "krylov_restart": 16,
    }
    times = []
    heads = []
    with create_solver(
        backend="rust",
        threads=threads,
        dim=3,
        nx=nx,
        ny=ny,
        nz=nz,
        dx=c.dx,
        dy=c.dy,
        device="cpu",
    ) as m:
        m.build_from_layers(
            z_interfaces=c.z_interfaces,
            kx_field=c.kx,
            ky_field=c.ky,
            kz_field=c.kz,
            initial_head=c.initial,
            bc_mask=c.fixed,
            bc_values=c.values,
            active=c.active,
            rhs=c.source,
        )
        old = c.initial
        for t, f in enumerate(factors):
            start = time.perf_counter()
            m.update_rhs(rhs=c.source * f)
            m.update_initial_head(initial_head=old)
            old, info = m.solve(
                transient=True,
                head_prev=old,
                **controls,
                **options,
            )
            times.append(time.perf_counter() - start)
            assert info["independent_acceptance"]["independent_accepted"]
            print(
                variant,
                size,
                t,
                round(times[-1], 3),
                info["relative_cell_imbalance"],
                info["krylov_iterations"],
                flush=True,
            )
            heads.append(old)
        # Supply unscaled inputs to the separate native schedule path.
        m.update_rhs(rhs=c.source)
        batch, info = m.solve_transient_npf(
            head_prev=c.initial,
            source_factors=factors,
            acceptance_mode="native",
            **controls,
            **options,
        )
        assert info["accepted_steps"] == len(factors)
        np.testing.assert_array_equal(batch, np.asarray(heads))
        print("Native schedule matched all checked heads", flush=True)
    print("Accepted", len(times), "in", sum(times), flush=True)
    if mf6 is not None:
        executable = Path(mf6).resolve()
        native, report = run_transient_mf6(
            case=c,
            directory=Path(output) / variant,
            executable=executable,
            source_factors=factors,
            executable_sha256=sha256(executable.read_bytes()).hexdigest(),
            **controls,
        )
        maximum = float(np.max(abs(np.asarray(heads) - native["heads"])))
        print("MF6 maximum error (m)", maximum, report["passed"], flush=True)
        assert report["passed"] and maximum < 1.0e-5


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--mf6")
    p.add_argument("--output", default="rust_history")
    p.add_argument("--variant", choices=("confined", "convertible"))
    args = p.parse_args()
    for name in [args.variant] if args.variant else ["confined", "convertible"]:
        run(args.size, name, args.threads, args.mf6, args.output)
