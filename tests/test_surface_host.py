# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host-side preparation must preserve the full accepted state."""

import json
from types import SimpleNamespace

import numpy as np

from DARCY_WARP_PACKAGE import mf6_checkpoint
from DARCY_WARP_PACKAGE.physics.uzf6 import _column_water_contents, initial_uzf6_state
from DARCY_WARP_PACKAGE.solvers.shared_uzf import resident_capacity, steps_available


def test_reservation_obeys_checkpoint_and_wave_budget():
    static = SimpleNamespace(n=50000, capacity=180, ntrail=7)
    state = SimpleNamespace(dp=np.empty((1, 20)), nwav=np.ones(1, dtype=int))
    session = SimpleNamespace(
        uzf_packages=(SimpleNamespace(static=static),), uzf_states=(state,)
    )
    budget = 128 << 20
    assert steps_available(session, budget, 4) == 1
    static.n = 3000
    assert steps_available(session, budget, 4) == 4
    assert steps_available(session, budget, 2) == 2
    assert steps_available(session, budget, 1) == 1
    capacity = resident_capacity(static, state, 4)
    assert capacity == 39
    state.dp = np.empty((1, capacity + 8))
    assert steps_available(session, 1, 4) == 4
    static.capacity = 40
    state.nwav[:] = 32
    assert resident_capacity(static, state, 4) == 40


def test_compact_wave_reservation_keeps_frame_and_memory_bounds(monkeypatch):
    import pytest
    from DARCY_WARP_PACKAGE.solvers.shared_diffusion import schedule_budget
    from DARCY_WARP_PACKAGE.solvers.shared_uzf import initial_trial_capacity

    holder = {}
    model = SimpleNamespace(_session=SimpleNamespace(_npf662_workspace_holder=holder))
    static = SimpleNamespace(n=500000, capacity=180, ntrail=4)
    state = SimpleNamespace(dp=np.empty((1, 17)), nwav=np.array([1]))
    monkeypatch.delenv("DW_VK_UZF_RESERVE_MIB", raising=False)
    monkeypatch.delenv("DW_VK_SCHEDULE_MIB", raising=False)
    assert schedule_budget(model, wave_reserve=True) == 128 << 20
    assert schedule_budget(model, compact=True) == 128 << 20
    compact = schedule_budget(model, wave_reserve=True, compact=True)
    assert compact == 640 << 20
    assert initial_trial_capacity(static, state, compact) == 18
    monkeypatch.setenv("DW_VK_UZF_RESERVE_MIB", "640")
    assert schedule_budget(model) == 128 << 20
    budget = schedule_budget(model, wave_reserve=True)
    assert initial_trial_capacity(static, state, budget) == 18
    settings = dict(budget_ext=True, initial_local_bytes=1024 << 20,
                    allocated_bytes=600 << 20, max_storage_range=2048 << 20)
    monkeypatch.setenv("DW_VK_SCHEDULE_MIB", "-1")
    with pytest.raises(ValueError, match="DW_VK_SCHEDULE_MIB"):
        schedule_budget(model)
    monkeypatch.setenv("DW_VK_SCHEDULE_MIB", "320")
    assert schedule_budget(model) == 320 << 20
    assert schedule_budget(model, wave_reserve=True) == 640 << 20
    holder["diffusion"] = (None, SimpleNamespace(settings=settings))
    assert schedule_budget(model) == 212 << 20
    assert schedule_budget(model, wave_reserve=True) == 212 << 20
    monkeypatch.setenv("DW_VK_UZF_RESERVE_MIB", "0")
    assert schedule_budget(model, wave_reserve=True) == 0
    monkeypatch.setenv("DW_VK_UZF_RESERVE_MIB", "-1")
    with pytest.raises(ValueError, match="DW_VK_UZF_RESERVE_MIB"):
        schedule_budget(model, wave_reserve=True)


def test_first_transient_reservation_does_not_repeatedly_double():
    from DARCY_WARP_PACKAGE.solvers.shared_uzf import initial_trial_capacity

    static = SimpleNamespace(n=50000, capacity=180, ntrail=4)
    state = SimpleNamespace(dp=np.empty((1, 17)), nwav=np.array([1]))
    budget = 128 << 20
    assert initial_trial_capacity(static, state, budget) == 18
    assert initial_trial_capacity(static, state, 1) is None
    static.n = 500000
    assert initial_trial_capacity(static, state, budget) is None
    static.n = 50000
    state.dp = np.empty((1, 26))
    state.nwav[:] = 5
    assert initial_trial_capacity(static, state, budget) is None


def test_initial_wave_matches_scalar_storage():
    rng = np.random.default_rng(5)
    n = 128
    residual = rng.uniform(0.03, 0.1, n)
    initial = rng.uniform(0.01, 0.35, n)
    top = rng.uniform(1.0, 3.0, n)
    static = SimpleNamespace(
        n=n,
        capacity=10,
        thtr=residual,
        thti=initial,
        celtop=top,
        celbot=np.zeros(n),
        cell=np.arange(n),
        vks=rng.uniform(0.1, 2.0, n),
        eps=rng.uniform(2.0, 5.0, n),
        thts=rng.uniform(0.4, 0.6, n),
    )
    heads = rng.uniform(-0.5, 4.0, n)
    heads[0] = top[0]
    state = initial_uzf6_state(static, heads)
    storage = _column_water_contents(
        static, state.dp, state.th, state.nwav, state.watabold
    )
    np.testing.assert_array_equal(state.wcold, storage)
    for i in range(n):
        unsaturated = heads[i] < top[i]
        theta = max(initial[i], residual[i]) if unsaturated else residual[i]
        assert state.th[i, 1] == theta
        ratio = (theta - residual[i]) / (static.thts[i] - residual[i])
        assert state.fl[i, 1] == static.vks[i] * ratio ** static.eps[i]
        assert state.dp[i, 1] == max(0.0, top[i] - max(heads[i], 0.0))


def test_journal_roundtrip(monkeypatch):
    history = [
        0.0,
        -0.0,
        np.float64(1.0e-200),
        1.7976931348623157e308,
        float("nan"),
        float("inf"),
    ]
    records = [
        dict(history=history, count=np.int64(129)),
        {1: history},
        dict(count=2**80),
    ]
    actual = [json.loads(mf6_checkpoint.encode_step(row)) for row in records]
    monkeypatch.setattr(mf6_checkpoint, "orjson", None)
    expected = [json.loads(mf6_checkpoint.encode_step(row)) for row in records]
    assert actual == expected
    assert np.signbit(actual[0]["history"][1])


def test_lossless_wave_checkpoint_padding_and_signed_zero():
    rows = 1200
    data = np.zeros((rows, 48))
    data[:, 7:] = np.arange(rows)[:, None]
    data[:, 4] = -0.0
    stored = {}
    key = "uzf_0_th"
    assert mf6_checkpoint._store_wave_plane(stored, key, data, 5)
    assert stored[key].shape == (rows, 8)
    restored = mf6_checkpoint._restore_wave_plane(
        stored[key], stored["width_" + key], 5
    )
    np.testing.assert_array_equal(restored.view(np.uint64), data.view(np.uint64))
    data[0, -1] = -0.0
    fallback = {}
    assert not mf6_checkpoint._store_wave_plane(fallback, key, data, 5)
    assert fallback[key] is data
    assert len(fallback) == 1


def test_packed_checkpoint_recovers_full_capacity_and_discards_partial_trial(tmp_path):
    from DARCY_WARP_PACKAGE.physics.uzf6 import Uzf6State

    rows = 512
    head = np.ones((1, 1, rows))
    counts = np.full(rows, 5, dtype=np.int64)
    plane = np.zeros((rows, 48))
    plane[:, :7] = np.arange(7)
    plane[0, 0] = -0.0
    plane[:, 7:] = np.linspace(0.05, 0.15, rows)[:, None]
    flux = plane.copy()
    flux[0, -1] = 1.0
    rates = np.zeros(rows)
    state = Uzf6State(plane, plane, flux, plane, counts, rates, rates, rates, rates)
    model = SimpleNamespace(
        active=head > 0,
        shape=head.shape,
        initial=head,
        packages=[SimpleNamespace(package_type="uzf")],
        periods=[(True, [1.0, 2.0])],
    )
    checkpoint = mf6_checkpoint.RunCheckpoint(
        output=tmp_path,
        model=model,
        physical_id="fixture",
        stream_settings=[],
        head_interval=2,
    )
    step = dict(converged=True, transient=True, kper=1, kstp=1, dt=1.0, totim=1.0)
    checkpoint.surface_states = ((state,), ())
    with (
        (tmp_path / "heads").open("w+b") as stream,
        checkpoint.journal.open("w+b") as journal,
    ):
        checkpoint.save(
            stream=stream, journal=journal, record=step, head=head, channel_states=()
        )
        with np.load(checkpoint.path) as raw:
            assert json.loads(raw["metadata"].item())["version"] == 3
            assert raw["uzf_0_dp"].shape == (rows, 8)
            assert raw["uzf_0_fl"].shape == flux.shape
        end = journal.tell()
        checkpoint.surface_states = None
        stream.write(b"partial head")
        journal.write(b"partial step")
        records, result, _ = checkpoint.load(stream=stream, journal=journal)
        assert stream.tell() == 0
        assert journal.tell() == end
        assert stream.read() == journal.read() == b""
        assert records == [step]
        np.testing.assert_array_equal(result, head)
        restored = checkpoint.surface_states[0][0]
        for name, expected in vars(state).items():
            np.testing.assert_array_equal(
                getattr(restored, name).view(np.uint64), expected.view(np.uint64)
            )


def test_vulkan_live_history_rebind_and_reordered_snapshot():
    from DARCY_WARP_PACKAGE.solvers.shared_uzf import PackedWaves, seed

    st = SimpleNamespace(n=3, capacity=9, thtr=np.array([.05, .07, .08]),
                         below=np.array([-1, 0, -1]), landflag=np.array([0, 1, 1]),
                         area=np.ones(3))
    order = np.array([1, 0, 2])
    live = np.arange(48, dtype=float).reshape(12, 4)
    history = PackedWaves(st, order, live, np.full(3, 2), *np.ones((4, 3)))
    package = SimpleNamespace(static=st, state=history)
    assert seed(package, compact=True) is history.packed
    full = history.snapshot()
    np.testing.assert_array_equal(full.dp[:, :4], live[:, 0].reshape(3, 4)[order])
    np.testing.assert_array_equal(full.th[:, 4:], np.broadcast_to(st.thtr[:, None], (3, 13)))
    full.dp[:] = -7.
    full.nwav[:] = 1
    np.testing.assert_array_equal(seed(package, compact=True), live)
    # Preserve the object IDs if the next binding has a different routing order.
    st.below = np.full(3, -1)
    st.landflag.fill(1)
    reordered = live.reshape(3, 4, 4)[order].reshape(12, 4)
    np.testing.assert_array_equal(seed(package, compact=True), reordered)


def test_live_checkpoint_matches_full_wave_planes():
    from DARCY_WARP_PACKAGE.solvers.shared_uzf import PackedWaves

    counts = np.array([3, 1, 2])
    order = np.array([2, 0, 1])
    live = np.arange(48, dtype=float).reshape(12, 4)
    live[0, 0] = -0.0
    st = SimpleNamespace(n=3, capacity=40, thtr=np.array([0.2, 0.3, 0.4]))
    state = PackedWaves(st, order, live, counts, *np.ones((4, 3)))
    compact, width = state.checkpoint_snapshot()
    full = state.snapshot()
    for name in ("dp", "th", "fl", "sp"):
        restored = mf6_checkpoint._restore_wave_plane(
            getattr(compact, name), np.array([width], dtype=np.int64), 3
        )
        np.testing.assert_array_equal(
            restored.view(np.uint64), getattr(full, name).view(np.uint64)
        )


def test_dedicated_wave_reply_is_immutable_and_independent():
    from DARCY_WARP_PACKAGE.solvers.shared_uzf import PackedWaves

    st = SimpleNamespace(n=2, capacity=9, thtr=np.array([.04, .03]))
    order = np.arange(2)
    count = np.ones(2, dtype=int)
    source = np.arange(24, dtype=float).reshape(6, 4)
    wire = np.frombuffer(source.tobytes(), dtype=float).reshape(6, 4)
    direct = PackedWaves(st, order, wire, count, *np.ones((4, 2)))
    assert direct.packed is wire
    mixed = np.frombuffer(source.tobytes() + bytes(4096), dtype=float, count=24).reshape(6, 4)
    copied = PackedWaves(st, order, mixed, count, *np.ones((4, 2)))
    assert not np.shares_memory(copied.packed, mixed)
    owned = PackedWaves(st, order, source, count, *np.ones((4, 2)))
    source[:] = -1.
    np.testing.assert_array_equal(owned.packed, direct.packed)


def test_uniform_wave_reply_preserves_checkpoint_bytes_in_both_orders():
    from DARCY_WARP_PACKAGE.solvers.shared_uzf import PackedWaves

    st = SimpleNamespace(n=3, capacity=10, thtr=np.array([0.2, 0.3, 0.4]))
    live = np.arange(48, dtype=float).reshape(12, 4)
    live[3, 2] = -0.0

    class Columns:
        shape = live.shape
        soils = 3
        width = 16

        def fill_component(self, index, out):
            out[:] = live[:, index].reshape(3, 4)

    reply = Columns()
    args = (np.full(3, 2), *np.ones((4, 3)))
    for order in (np.arange(3), np.array([2, 0, 1])):
        expected = PackedWaves(st, order, live, *args)
        state = PackedWaves(st, order, reply, *args)
        assert state.packed is reply
        compact, width = state.checkpoint_snapshot()
        full = expected.snapshot()
        for field in ("dp", "th", "fl", "sp"):
            restored = mf6_checkpoint._restore_wave_plane(
                getattr(compact, field), np.array([width], dtype=np.int64), 2
            )
            assert restored.tobytes() == getattr(full, field).tobytes()
            assert getattr(state.snapshot(), field).tobytes() == restored.tobytes()

    with np.testing.assert_raises_regex(RuntimeError, "uniform UZF wave counts"):
        PackedWaves(st, order, reply, np.array([1, 2, 3]), *args[1:])
