# SPDX-License-Identifier: AGPL-3.0-only
"""Prepared DRN input remains a lossless view of the ordered workspace rows."""

from contextlib import closing
import sqlite3

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.mf6_setup import _SetupValues, _drain_columns
from DARCY_WARP_PACKAGE.physics.drn_riv_3d import validate_boundary_entries


def test_prepared_drain_columns_keep_duplicates_order_and_checksums():
    rows = [((0, 0, 1), .01111111111111111, -0.), ((0, 0, 1), 1., 23.), ((0, 1, 0), 4., -2.)]
    shape = (1, 2, 3)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE values_by_digest (digest BLOB PRIMARY KEY, kind TEXT, payload BLOB)")
        key = _SetupValues(database=db).write(value=rows)
        values = _SetupValues(database=db)
        columns = values.read(digest=key, drain_shape=shape)
        assert list(columns) == rows
        assert values.read(digest=key) == tuple(rows)
        assert np.signbit(columns.first_level[0])
        np.testing.assert_array_equal(columns.offsets, [0, 0, 2, 2, 3, 3, 3])
        assert not columns.cells.flags.writeable
        db.execute("UPDATE values_by_digest SET kind = 'array'")
        with pytest.raises(ValueError, match="checksum"):
            _SetupValues(database=db).read(digest=key, drain_shape=shape)

    fixed = np.zeros(shape, dtype=bool)
    args = dict(shape=shape, package="DRN", active=~fixed, fixed=fixed)
    validated = validate_boundary_entries(entries=columns, **args)
    assert list(validated) == rows
    assert not np.shares_memory(validated.cells, columns.cells)
    fixed[0, 0, 1] = True
    with pytest.raises(ValueError, match="prescribed"):
        validate_boundary_entries(entries=columns, **args)


def test_drain_columns_leave_unordered_records_to_the_stable_sort():
    shape = (1, 1, 3)
    assert _drain_columns([], shape) is None
    assert _drain_columns([((0, 0, 2), 1., 2.), ((0, 0, 0), 2., 1.)], shape) is None
    for k in (True, 0., -1, 1):
        with pytest.raises(ValueError):
            _drain_columns([((k, 0, 0), 3., 4.)], shape)
