# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate the published histories with no reference solver installed."""

import numpy as np
import pytest


def test_transient_inputs_without_executable(tmp_path):
    flopy = pytest.importorskip("flopy")
    from DARCY_WARP_PACKAGE.validation.npf662_benchmark_cases import generate_case
    from DARCY_WARP_PACKAGE.validation.npf662_transient_mf6 import (
        write_transient_workspace,
    )
    from working_tests.benchmark_npf662_vs_mf6 import suite_settings

    spec = suite_settings(sizes=[9], variants=["convertible"])[0]
    geology = spec["geology"]
    case = generate_case(
        settings=dict(geology, layer_k=np.asarray(geology["layer_k"])),
        convertible=spec["convertible"],
    )
    steps = [1.0, 1.5, 0.25]
    dest = tmp_path / "inputs"
    write_transient_workspace(
        case=case,
        directory=dest,
        source_factors=steps,
        dt=7.0,
        ss=1.0e-5,
        sy=0.15,
        source_package="rch",
        executable=tmp_path / "no-executable",
    )
    simulation = flopy.mf6.MFSimulation.load(sim_ws=dest, verbosity_level=0)
    model = simulation.get_model()
    np.testing.assert_array_equal(model.ic.strt.array, case.initial[:, ::-1])
    np.testing.assert_array_equal(model.npf.icelltype.array, case.cell_types[:, ::-1])
    for i, factor in enumerate(steps):
        recharge = model.rcha.recharge.get_data(key=i)
        np.testing.assert_allclose(
            recharge * case.dx * case.dy,
            case.source[0, ::-1] * factor,
            atol=0.0,
            rtol=1.0e-14,
        )
