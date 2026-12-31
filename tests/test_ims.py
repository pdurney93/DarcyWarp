"""IMS controls and device diagnostics on an existing transient flow fixture."""
import numpy as np
import pytest

from DARCY_WARP_PACKAGE.ims import inner_passed, read, resolve, vector


@pytest.mark.parametrize("complexity,dv,outer,inner", [
    ("SIMPLE", .001, 25, 50), ("MODERATE", .01, 50, 100), ("COMPLEX", .1, 100, 500)])
def test_presets(complexity, dv, outer, inner):
    settings = resolve({"COMPLEXITY": [complexity]})
    assert vector(settings) == (dv, dv, .1, 0)
    assert (settings["outer_maximum"], settings["inner_maximum"]) == (outer, inner)
    assert len(settings["inherited"]) == 5


def test_partial_overrides(tmp_path):
    from test_mf6_import import make_simulation
    from DARCY_WARP_PACKAGE.mf6_import import load_mf6_workspace
    make_simulation(tmp_path)
    path, = tmp_path.glob("*.ims")
    lines = []
    for line in path.read_text().splitlines():
        if "inner_dvclose" in line.lower():
            continue
        if "inner_rclose" in line.lower():
            line = "  INNER_RCLOSE 5.0D-1 STRICT"
        lines.append(line)
    path.write_text("\n".join(lines)+"\n")
    settings = read(load_mf6_workspace(directory=tmp_path))
    assert vector(settings) == (1.e-10, .1, .5, 1)
    assert "inner_dvclose" in settings["inherited"]


def test_inner_change_and_flow_are_distinct():
    for change, residual, ok in [(.0002, .4, False), (.0001, .5, True),
                                 (.00001, .51, False), (np.nan, 0., False)]:
        assert inner_passed((.001, .0001, .5, 0), 2, change, residual) == ok
    assert not inner_passed((.001, .0001, .5, 1), 2, .00001, .001)
    assert inner_passed((.001, .0001, .5, 1), 1, .00001, .001)
    assert inner_passed((.001, .0001, .5, 2), 3, .001, .4)
    assert not inner_passed((.001, .0001, .5, 3), 3, .001, .4)


@pytest.mark.parametrize("device", ["cpu", "cuda:0", "vulkan:0"])
def test_imported_stopping(tmp_path, device):
    import os
    if device == "cpu":
        pytest.importorskip("darcywarp_rust")
    elif device == "cuda:0":
        if not pytest.importorskip("warp").is_cuda_available():
            pytest.skip("CUDA required")
    elif not os.environ.get("FINITE_VOLUME_BIN"):
        pytest.skip("Release Vulkan worker required")
    from test_mf6_import import make_simulation
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
    from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup
    source = tmp_path / "model"
    make_simulation(source, convertible=True)
    path, = source.glob("*.ims")
    text = []
    for line in path.read_text().splitlines():
        for name, value in (("inner_dvclose", "0.0001"), ("outer_dvclose", "0.001"), ("inner_rclose", "0.5")):
            if name in line.lower():
                line = f"  {name} {value}"
        text.append(line)
    path.write_text("\n".join(text)+"\n")
    setup = tmp_path / "input.dw"
    prepare_mf6_setup(model_directory=source, setup_file=setup)
    result = run_mf6_model(setup, tmp_path / "out", device=device,
                           backend="rust" if device == "cpu" else "warp",
                           convergence_mode="mf6", verbose=False)
    assert vector(result["ims_stopping"]) == (.001, .0001, .5, 0)
    assert len(result["steps"]) == 4
    for step in result["steps"]:
        checks = step["physical_acceptance"]
        assert checks["ims_closed"]
        assert 0 <= checks["ims_outer_change"] <= .001
        assert 0 <= checks["ims_inner_change"] <= .0001
        assert 0 <= checks["ims_inner_residual"] <= .5


def test_device_increment_and_unscaled_residual():
    wp = pytest.importorskip("warp")
    from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import RestartState, ims_weights, ims_increment, ims_reduce
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    with wp.ScopedDevice(device):
        state = RestartState()
        state.columns = wp.array([2], dtype=wp.int32)
        state.hessenberg = wp.array([[2., 1.], [0., 3.]], dtype=wp.float64)
        state.residual = wp.array([1., 6.], dtype=wp.float64)
        state.weights = wp.zeros(2, dtype=wp.float64)
        state.report = wp.zeros(10, dtype=wp.float64)
        basis = wp.array([[1., -3.], [2., 2.]], dtype=wp.float64)
        residual = wp.array([.1, -.2], dtype=wp.float64)
        scale = wp.array([20., 1000., 30.], dtype=wp.float64)
        index = wp.array([2, 0], dtype=wp.int32)
        # Increment coefficients [-1, 2] and unscaled compact residual [3, -4].
        for l2 in (False, True):
            wp.launch(ims_weights, dim=1, inputs=[state])
            wp.launch(ims_increment, dim=2, inputs=[state, basis, wp.zeros(0, dtype=wp.int32)])
            wp.launch(ims_reduce, dim=2, inputs=[state, residual, scale, index, True, l2])
            inc, reduced = state.report.numpy()[-3:-1]
            # As in the production report reader, take the root once after reduction.
            np.testing.assert_allclose([inc, np.sqrt(reduced) if l2 else reduced], [7., 5. if l2 else 4.])
