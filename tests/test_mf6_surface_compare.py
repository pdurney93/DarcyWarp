"""Independent budget checks for the saved MODFLOW surface examples."""

import numpy as np
import pytest

pytest.importorskip("flopy")
from working_tests.mf6_surface_compare import Errors, soil_budget


def test_soil_budget_internal_routing():
    def rates(a, b):
        return np.array([(a,), (b,)], dtype=[("q", float)])

    budget = {
        "INFILTRATION": rates(10, 0),
        "FROM-MVR": rates(1, 0),
        "REJ-INF": rates(-2, 0),
        "REJ-INF-TO-MVR": rates(-3, 0),
        "FLOW-JA-FACE": np.array(
            [(1, -4), (2, 4)], dtype=[("node", int), ("q", float)]
        ),
        "GWF": rates(0, -3),
        "UZET": rates(-1, -1),
        "STORAGE": rates(-1, 0),
    }
    discharge = np.array([(2, -3), (1, -2)], dtype=[("node2", int), ("q", float)])
    model = {"UZF-GWD": discharge, "UZF-GWD TO-MVR": discharge}
    step = {
        "uzf_applied": [11, 0],
        "uzf_rejected": [5, 0],
        "uzf_infiltration": [6, 4],
        "uzf_percolation": [4, 0],
        "uzf_uzet": [1, 1],
        "uzf_gwd": [2, 3],
        "uzf_qsto": [1, 0],
        "uzf_recharge": [0, 3],
    }
    errors = Errors()
    dw, stock = soil_budget(errors, step, budget, model, 2)
    np.testing.assert_equal(dw, [0, 0])
    np.testing.assert_equal(stock, [0, 0])
    assert all(item["maximum"] == 0 for item in errors.summary().values())
    assert errors.summary()["uzf_gwd"]["integrated_dw"] == 10
    step["uzf_qsto"][0] += 0.25
    dw, stock = soil_budget(Errors(), step, budget, model, 2)
    np.testing.assert_equal(dw, [-0.25, 0])
    np.testing.assert_equal(stock, [0, 0])
