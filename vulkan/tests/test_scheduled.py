# SPDX-License-Identifier: AGPL-3.0-only
"""Run from vulkan with the repository root on PYTHONPATH."""
from types import SimpleNamespace
import unittest

import numpy as np

from DARCY_WARP_PACKAGE.physics.drn_riv_3d import validate_boundary_entries
from scheduled import boundary_table


class BoundaryPacking(unittest.TestCase):
    def test_mixed_duplicates_with_holes(self):
        active = np.array([[[1, 1, 0, 1, 1, 1, 1]]], dtype=bool)
        fixed = np.array([[[1, 0, 0, 0, 0, 1, 0]]], dtype=bool)
        masks = dict(active=active, fixed=fixed, shape=active.shape)
        a, b, c = (0, 0, 1), (0, 0, 4), (0, 0, 6)
        drn = validate_boundary_entries(package='DRN', **masks,
                                        entries=[(b, 5., 8.), (a, 1., 2.), (b, 4., 6.)])
        riv = validate_boundary_entries(package='RIV', **masks,
                                        entries=[(c, 9., 8., 6.), (b, 7., 5., 3.)])
        case = SimpleNamespace(drn_entries=drn, riv_entries=riv)
        ends, data = boundary_table(case, active & ~fixed)
        np.testing.assert_array_equal(ends, [0, 1, 1, 4, 5])
        np.testing.assert_array_equal(data, [[1, 2, 0, 0], [5, 8, 0, 0], [4, 6, 0, 0],
                                             [7, 5, 3, 1], [9, 8, 6, 1]])
