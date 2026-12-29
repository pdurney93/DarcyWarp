# SPDX-License-Identifier: AGPL-3.0-only
"""Regression tests for the independent physical balance checks."""

import math

import numpy as np

from DARCY_WARP_PACKAGE.physics.ghb_3d import (
    _component_anchor_from_labels,
    npf_ghb_component_anchor,
    permanent_face_partition,
)
from DARCY_WARP_PACKAGE.validation.npf662_metrics import stable_sum


def test_budget_sum_preserves_scaled_fsum():
    for values in (
        np.array([]),
        np.zeros(3),
        np.array([1e30, 1.25, -1e30, -0.5]),
        np.array([1e308, -1e308, 1e308]),
        np.arange(32, dtype=">f8").reshape(4, 8)[:, ::-2],
        np.array([1e-312, 2e-312, -1e-312]),
    ):
        flat = np.asarray(values, dtype=float).ravel()
        scale = float(np.max(np.abs(flat), initial=0.0))
        expected = scale * math.fsum(flat / scale) if scale else 0.0
        assert stable_sum(values=values).hex() == float(expected).hex()
    for bad in (np.inf, -np.inf, np.nan):
        assert math.isnan(stable_sum(values=[0.0, bad]))


def test_current_face_labels_keep_zero_component_and_isolate_dry_faces():
    # The first component has only a GHB. A dry face separates the CHD.
    active = np.array([[[1, 1, 1, 1, 0, 1]]], dtype=bool)
    fixed = np.array([[[0, 0, 0, 1, 0, 0]]], dtype=bool)
    ghb = np.array([[[8.0, 0.0, 3.0, 0.0, 0.0, 2.0]]])
    anchor, labels, weights = npf_ghb_component_anchor(
        conductance=ghb,
        active=active,
        fixed=fixed,
        left=np.arange(3),
        right=np.arange(1, 4),
        face_conductance=[1.0, 0.0, 1.0],
        return_layout=True,
    )
    np.testing.assert_array_equal(weights.ravel(), [0.5, 0.5, 0.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(anchor.ravel(), [4.0, 4.0, 0.0, 0.0, 0.0, 2.0])
    reused = _component_anchor_from_labels(
        conductance=ghb,
        active_grid=active,
        fixed_grid=fixed,
        labels=labels,
        component_count=int(labels.max()) + 1,
    )
    np.testing.assert_array_equal(reused, anchor)


def test_permanent_faces_must_connect_every_possible_edge():
    # A convertible top pair has a fixed detour through two confined rows
    # connected by a pass-through face. Removing one link breaks the proof.
    left = np.array([0, 0, 1, 4])
    right = np.array([1, 4, 5, 5])
    faces = np.ones(4)
    types = np.array([1, 1, 0, 0, 0, 0])

    def proven():
        return permanent_face_partition(left=left, right=right, conductance=faces,
                                        vertical=np.array([False, True, True, False]), types=types)

    assert proven()
    faces[3] = 0.
    assert not proven()
    faces[3] = 1.
    types[4] = 1
    assert not proven()
    types[4] = 0
    faces[1] = np.nan
    assert not proven()


def test_confined_audit_owns_its_reports_and_dry_faces_split_cached_components():
    from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Case, NPF662Reference

    k = np.ones((1, 1, 3), dtype=np.float32)
    fixed = np.array([1, 0, 0]).reshape(k.shape)
    zero = np.zeros(k.shape)
    case = NPF662Case(kx=k, ky=k, kz=k, active=np.ones_like(fixed), fixed=fixed,
                      values=zero, source=zero, initial=zero, dx=1., dy=1., dz=1.)
    reference = NPF662Reference(case=case)
    reference.check_components()
    checks, fields = reference.evaluate(head=zero)
    assert checks["independent_accepted"]
    fields["conductance"].fill(0.)
    np.testing.assert_array_equal(fields["dflux_left"], [1., 1.])
    np.testing.assert_array_equal(fields["dflux_right"], [-1., -1.])
    np.testing.assert_array_equal(reference.c0, [1., 1.])

    case.cell_type = 1
    dry = np.full(k.shape, -1.)
    case.values = dry.copy()
    case.source = np.array([0., 0., 1.]).reshape(k.shape)
    convertible = NPF662Reference(case=case)
    convertible.check_components()
    checks, fields = convertible.evaluate(head=dry)
    np.testing.assert_array_equal(fields["conductance"], [0., 0.])
    assert not checks["independent_accepted"]
    assert checks["ungrounded_current_components"] > 0
