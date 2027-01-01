# SPDX-License-Identifier: AGPL-3.0-only
"""Native FP64 CPU backend. Rust owns all numerical solver workspaces.

The public layered array order is (layer, row, column). The independent
acceptance path deliberately uses the existing NumPy / SciPy implementation.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from .._rust.executor import width
from ..physics.drn_riv_3d import _entry_records, drain_preserving_heads
from ..physics.evt_3d import validate_evt_entries
from ..physics.hfb_3d import validate_hfb_entries
from ..physics.lak6 import Lak6Package, Lak6State, initial_lak6_state
from ..physics.sfr import ChannelState
from ..physics.uzf6 import Uzf6Package, Uzf6State, initial_uzf6_state
from ..physics.wel import signed_rate_budget, validate_well_entries
from ..validation.npf662_matrix_free import NPF662MatrixFreeReference
from ..validation.npf662_reference import NPF662LayeredCase
from ..validation.npf662_transient_reference import NPF662TransientReference

from .flow_profiles import _default_flow_profile, _PROFILES, _STRICT_RMS


def _array(x, shape, dtype=float):
    x = np.asarray(x)
    if x.ndim and x.shape != shape:
        raise ValueError(f"Expected {shape}, got {x.shape}")
    if x.dtype.kind not in "buif":
        raise ValueError("Expected real numeric input")
    if dtype != float and x.dtype.kind != "b" and not ((x == 0) | (x == 1)).all():
        raise ValueError("Expected a binary mask")
    return np.array(np.broadcast_to(x, shape), dtype=dtype, order="C", copy=True)


def _parameter(value, shape, dtype=float):
    """Retain scalar storage and cell-type inputs until native preparation."""
    return _array(value, shape if np.ndim(value) else (), dtype)


def _dense(native, name, shape, mask, *fields):
    if mask is None and all(x is None for x in fields):
        return (None,) * len(fields)
    arrays = []
    for x in fields:
        a = np.asarray(x)
        if a.dtype.kind not in "buif" or (a.ndim and a.shape != shape):
            raise ValueError(f"{name} requires scalar or full-grid numeric fields")
        arrays.append(np.ascontiguousarray(a, dtype=float).ravel())
    if mask is not None:
        if np.shape(mask) != shape:
            raise ValueError(f"Expected {shape} for {name} mask")
        mask = _array(mask, shape, bool).ravel()
    return tuple(
        v.reshape(shape)
        for v in native.boundary(name, arrays, np.ndim(fields[0]) == 0, mask)
    )


def _indices(x):
    return np.ascontiguousarray(x, dtype=np.int64).ravel()


def _well_data(wells, rates=None):
    if wells is None:
        return None
    return _indices(wells.cells), np.ascontiguousarray(
        wells.rates if rates is None else rates, dtype=float
    )


def _prepare_stresses(native, case):
    """Normalise public entry formats once. Rust compiles the CSR columns."""
    args = {"shape": case.active.shape, "active": case.active, "fixed": case.fixed}
    names = ("drn", "riv", "reducing_wel", "evt")
    columns = []
    for name, package in zip(names, ("DRN", "RIV", "WEL", "EVT"), strict=True):
        key = name + "_entries"
        raw = getattr(case, key)
        if name == "evt":
            entries = validate_evt_entries(entries=raw, **args)
        elif raw is None:
            entries = None
        else:
            # Own the Python input records for the independent audit.
            # Native compilation validates and sorts its own copy.
            levels = 1 if name == "drn" else 2
            entries = tuple(_entry_records(raw, case.active.shape, levels)) or None
            if entries and any(len(row) != levels + 2 for row in entries):
                raise ValueError(f"Wrong number of {package} levels")
        setattr(case, key, entries)
        dense = None
        if name == "drn" and case.drn_conductance is not None:
            dense = [case.drn_conductance, case.drn_elevation]
        if name == "riv" and case.riv_conductance is not None:
            dense = [case.riv_conductance, case.riv_stage, case.riv_bottom]
        if dense is not None:
            if entries is not None:
                raise ValueError(f"Both dense and sparse {package} supplied")
            columns.append((None, [x.ravel() for x in dense], None))
        elif entries is None:
            columns.append(None)
        elif name == "evt":
            columns.append(
                (
                    _indices(entries.cells),
                    [entries.parameters.ravel(), entries.knots.ravel()],
                    _indices(entries.knot_offsets),
                )
            )
        else:
            cells, *values = zip(*entries, strict=True)
            columns.append(
                (_indices(cells), [np.asarray(v, dtype=float) for v in values], None)
            )
    ends = native.prepare_stresses(columns)
    return {
        name: slice(start, stop)
        for name, start, stop in zip(names, [0, *ends[:-1]], ends, strict=True)
    }



def _farr(x):
    return np.ascontiguousarray(x, dtype=np.float64).ravel()


def _iarr(x):
    return np.ascontiguousarray(x, dtype=np.int64).ravel()


def _wave_capacity(static, nwav):
    # One falling water table wave, one surface front (or NTRAILWAVES
    # trailing fronts), and at most one ET split can be added in a trial.
    # Reserve space for all three and the strict upper bound in trailwav.
    return min(static.capacity, int(nwav) + static.ntrail + 4)


def _initial_waves(static, head):
    small = replace(static, capacity=_wave_capacity(static, 1))
    return initial_uzf6_state(small, head)


def _trial_waves(static, state):
    """Grow committed rows only when the next front can exceed their capacity."""
    used = int(state.nwav.max())
    available = state.dp.shape[1] - 8
    required = _wave_capacity(static, used)
    if required > available:
        available = min(static.capacity, max(required, 2*available))
        arrays = {}
        for name in ("dp", "th", "fl", "sp"):
            old = getattr(state, name)
            new = np.zeros((static.n, available+8))
            new[:, :old.shape[1]] = old
            if name == "th":
                new[:, old.shape[1]:] = static.thtr[:, None]
            arrays[name] = new
        state = replace(state, **arrays)
    return replace(static, capacity=available), state


def _uzf_native_dicts(packages, states):
    records = []
    for pkg, st in zip(packages, states, strict=True):
        c = pkg.static
        f = pkg.forcing
        records.append({
            "cell": _iarr(c.cell), "landflag": _iarr(c.landflag), "below": _iarr(c.below),
            "surfdep": _farr(c.surfdep), "vks": _farr(c.vks), "thtr": _farr(c.thtr),
            "thts": _farr(c.thts), "thti": _farr(c.thti), "eps": _farr(c.eps),
            "area": _farr(c.area), "celtop": _farr(c.celtop), "celbot": _farr(c.celbot),
            "ntrail": int(c.ntrail), "capacity": int(c.capacity),
            "stride": int(c.capacity) + 8,
            "finf": _farr(f.finf), "pet": _farr(f.pet), "extdp": _farr(f.extdp),
            "extwc": _farr(f.extwc), "ha": _farr(f.ha), "hroot": _farr(f.hroot),
            "rootact": _farr(f.rootact), "ietflag": int(f.ietflag),
            "igwetflag": int(f.igwetflag), "iseepflag": int(f.iseepflag),
            "steady": bool(f.steady), "reset_waves": bool(f.reset_waves),
            "dt": float(f.dt), "feps1": float(f.feps1), "feps2": float(f.feps2),
            "dp": _farr(st.dp), "th": _farr(st.th), "fl": _farr(st.fl),
            "sp": _farr(st.sp), "nwav": _iarr(st.nwav), "watabold": _farr(st.watabold),
            "wcold": _farr(st.wcold), "landtop": _farr(st.landtop), "petmax": _farr(st.petmax),
        })
    return records


def _uzf_states_from_native(result, packages):
    offset_vec = offset_wave = 0
    states = []
    for pkg in packages:
        n = pkg.static.n
        size = n * (pkg.static.capacity + 8)
        states.append(Uzf6State(
            dp=result["uzf_next_dp"][offset_wave:offset_wave + size].reshape(n, -1).copy(),
            th=result["uzf_next_th"][offset_wave:offset_wave + size].reshape(n, -1).copy(),
            fl=result["uzf_next_fl"][offset_wave:offset_wave + size].reshape(n, -1).copy(),
            sp=result["uzf_next_sp"][offset_wave:offset_wave + size].reshape(n, -1).copy(),
            nwav=result["uzf_next_nwav"][offset_vec:offset_vec + n].astype(np.int64).copy(),
            watabold=result["uzf_next_watabold"][offset_vec:offset_vec + n].copy(),
            wcold=result["uzf_next_wcold"][offset_vec:offset_vec + n].copy(),
            landtop=result["uzf_next_landtop"][offset_vec:offset_vec + n].copy(),
            petmax=result["uzf_next_petmax"][offset_vec:offset_vec + n].copy(),
        ))
        offset_vec += n
        offset_wave += size
    return tuple(states)


def _lak_native_dicts(packages, states):
    records = []
    for pkg, st in zip(packages, states, strict=True):
        c = pkg.static
        f = pkg.forcing
        records.append({
            "nlakes": int(c.nlakes), "noutlets": int(c.noutlets),
            "conn_lake": _iarr(c.conn_lake), "conn_cell": _iarr(c.conn_cell),
            "conn_offsets": _iarr(c.conn_offsets), "ictype": _iarr(c.ictype),
            "telev": _farr(c.telev), "belev": _farr(c.belev),
            "warea0": _farr(c.warea0), "sarea0": _farr(c.sarea0), "satcond": _farr(c.satcond),
            "icelltype": _iarr(c.icelltype), "lakebot": _farr(c.lakebot),
            "laketop": _farr(c.laketop), "sareamax": _farr(c.sareamax),
            "tab_offsets": _iarr(c.tab_offsets), "tabstage": _farr(c.tabstage),
            "tabvolume": _farr(c.tabvolume), "tabsarea": _farr(c.tabsarea),
            "tabwarea": _farr(c.tabwarea), "lakein": _iarr(c.lakein),
            "lakeout": _iarr(c.lakeout), "iouttype": _iarr(c.iouttype),
            "convlength": float(c.convlength), "convtime": float(c.convtime),
            "outdmax": float(c.outdmax), "igwhcopt": int(c.igwhcopt),
            "inewton": int(c.inewton), "maxlakit": int(c.maxlakit),
            "dmaxchg": float(c.dmaxchg), "delh": float(c.delh),
            "layer_stride": int(c.layer_stride), "ncells": int(c.ncells),
            "iboundpak": _iarr(f.iboundpak), "stage_spec": _farr(f.stage_spec),
            "rainfall": _farr(f.rainfall), "evaporation": _farr(f.evaporation),
            "runoff": _farr(f.runoff), "inflow": _farr(f.inflow),
            "withdrawal": _farr(f.withdrawal), "outrate": _farr(f.outrate),
            "outinvert": _farr(f.outinvert), "outwidth": _farr(f.outwidth),
            "outrough": _farr(f.outrough), "outslope": _farr(f.outslope),
            "gwfiss": int(f.gwfiss), "dt": float(f.dt), "stage": _farr(st.stage),
        })
    return records


def _lak_states_from_native(result, packages):
    offset = 0
    states = []
    for pkg in packages:
        nl = pkg.static.nlakes
        states.append(Lak6State(stage=result["lak_next_stage"][offset:offset + nl].copy()))
        offset += nl
    return tuple(states)


def _channels(packages, history, dt, independent):
    if history and len(history) != len(packages):
        raise ValueError(
            "Stream schedule and accepted state have different package counts"
        )
    records, physical = [], []
    for p, pkg in enumerate(packages):
        net = pkg.network
        prescribed = np.any(pkg.reach_status == -1) and pkg.storage_weight is None
        if (np.any(pkg.reach_status == 0) or np.any(pkg.evaporation)
                or (not prescribed and np.any(pkg.reach_status != 1))):
            raise NotImplementedError(
                "Rust routing requires active reaches or a fixed-stage package "
                "without storage or in-channel evaporation"
            )
        stored = bool(dt and pkg.storage_weight is not None)
        prev = history[p] if history else None
        if prev is None and stored:
            prev = pkg.initial_state()
        if prev is not None and prev.network_id != net.fingerprint:
            raise ValueError("Stream state belongs to another network")
        physical.append(
            replace(
                pkg, previous=prev if stored else None, timestep=dt if stored else None
            )
            if independent
            else pkg
        )
        axes = net._cell_axes if net._mapped_reaches.size else ((), (), ())
        if axes is None or len(axes) != 3:
            raise ValueError("SFR cell outside head grid")
        points, offsets = pkg.packed_sections()
        integer = [
            net._mapped_reaches,
            *axes,
            net.connection_offsets,
            net.connection_sources,
            offsets,
        ]
        fields = [
            pkg.hydraulic_geometry(),
            points,
            pkg.connection_weights() if net.diversions else net.connection_fractions,
            pkg.inflow,
            pkg.lateral,
            pkg.rainfall,
        ]
        if net.diversions:
            # Mover and diversion edges are allocated by the trial ledger.
            # Only ordinary edges participate in the Rust stream CSR.
            ordinary = net.ordinary_edges
            integer[4] = np.r_[0, np.cumsum(np.bincount(
                net.connection_targets[ordinary], minlength=len(pkg.inflow)))]
            integer[5] = net.connection_sources[ordinary]
            fields[2] = fields[2][ordinary]
        if prescribed:
            fields.append(np.where(pkg.reach_status == -1, pkg.constant_stage, np.nan))
        records.append(
            (
                [_indices(v) for v in integer],
                [np.ascontiguousarray(v, dtype=float).ravel() for v in fields],
                None if net.diversions else pkg.upstream_fraction,
                [prev.upstream, prev.downstream] if stored else None,
                [
                    pkg.unit_conversion,
                    dt if stored else 0.0,
                    pkg.storage_weight if stored else 1.0,
                    pkg.depth_tolerance,
                ],
            )
        )
    return records, tuple(physical)


class RustDarcySolver3D:
    """Layered CPU solver with native convergence checks and optional independent verification."""

    backend = "rust"
    device = "cpu"

    def __init__(
        self,
        *,
        nx,
        ny,
        nz,
        dx,
        dy=None,
        dz=None,
        device="cpu",
        threads=None,
        formulation="mf6_6_6_2_npf",
        implementation="fast",
        solver="kcycle",
    ):
        if (
            str(device) != "cpu"
            or formulation != "mf6_6_6_2_npf"
            or implementation != "fast"
            or solver != "kcycle"
        ):
            raise ValueError("Rust supports CPU fast layered mf6_6_6_2_npf only")
        threads = width(threads)
        if min(nx, ny, nz) < 1 or any(int(n) != n for n in (nx, ny, nz)):
            raise ValueError("Positive integral dimensions required")
        try:
            from darcywarp_rust import PACKED_VERTICAL_LINES, Engine
            if not PACKED_VERTICAL_LINES:
                raise ImportError("Outdated DarcyWarp extension")
        except ImportError as exc:
            raise ImportError(
                "Install the current packed solver with python -m pip install . "
                "from the DarcyWarp checkout. Remove any older standalone "
                "darcywarp-rust installation first, or select backend='warp'."
            ) from exc
        self._engine_type = Engine
        self.shape = (nz, ny, nx)
        self.nz, self.ny, self.nx = self.shape
        self.dx = _array(dx, (nx,))
        self.dy = _array(dx if dy is None else dy, (ny,))
        self.dz = None if dz is None else float(dz)
        if self.dz is not None and (not np.isfinite(self.dz) or self.dz <= 0):
            raise ValueError("dz must be finite and positive")
        self.threads = threads
        self._native = None
        self._epoch = 0
        self._valid = False
        self._history = ()
        self._uzf_states = ()
        self._lak_states = ()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._native = None
        self._invalidate()

    def _invalidate(self):
        self._epoch += 1
        self._valid = False
        self._accepted_info = None

    def build_from_K_fields(
        self, kx_field, ky_field, kz_field, active, bc_mask, bc_values,
        rhs=None, initial_head=None, *, top_elevation=0.0, **fields,
    ):
        """Construct a flat grid with constant dz, using the same packed engine."""
        if self.dz is None:
            raise ValueError("Specify dz for a uniform grid or use build_from_layers")
        interfaces = float(top_elevation) - np.arange(self.nz + 1) * self.dz
        self.build_from_layers(
            z_interfaces=np.broadcast_to(interfaces[:, None, None], (self.nz + 1, self.ny, self.nx)),
            kx_field=kx_field, ky_field=ky_field, kz_field=kz_field, active=active,
            bc_mask=bc_mask, bc_values=bc_values, rhs=rhs, initial_head=initial_head, **fields,
        )
        return self

    def build_from_layers(
        self,
        *,
        z_interfaces,
        kx_field,
        ky_field,
        kz_field,
        active,
        bc_mask,
        bc_values,
        initial_head=None,
        rhs=None,
        R_field=None,
        pass_through=None,
        wel_entries=None,
        ghb_conductance=None,
        ghb_head=None,
        ghb_mask=None,
        drn_conductance=None,
        drn_elevation=None,
        drn_mask=None,
        riv_conductance=None,
        riv_stage=None,
        riv_bottom=None,
        riv_mask=None,
        drn_entries=None,
        riv_entries=None,
        reducing_wel_entries=None,
        evt_entries=None,
        hfb_entries=None,
        sfr_packages=(),
        uzf_packages=(),
        lak_packages=(),
        mvr=(),
        drn_depths=(),
        amt_hmk=False,
    ):
        shape = self.shape
        nz, ny, nx = shape
        active = _array(active, shape, bool)
        fixed = _array(bc_mask, shape, bool)
        passes = None if pass_through is None else _array(pass_through, shape, bool)
        masks = {"active": active, "fixed": fixed}
        k = tuple(_array(v, shape) for v in (kx_field, ky_field, kz_field))
        z = _array(z_interfaces, (nz + 1, ny, nx))
        barriers = validate_hfb_entries(entries=hfb_entries, active=active)
        grid_masks = [active.ravel(), fixed.ravel()]
        if passes is not None:
            grid_masks.append(passes.ravel())
        native = self._engine_type(
            shape,
            self.dx,
            self.dy,
            z.ravel(),
            grid_masks,
            [a.ravel() for a in k],
            list(barriers or ()),
            self.threads,
            amt_hmk,
        )
        gc, gh = _dense(native, "ghb", shape, ghb_mask, ghb_conductance, ghb_head)
        dc, de = _dense(native, "drn", shape, drn_mask, drn_conductance, drn_elevation)
        rc, rs, rb = _dense(
            native, "riv", shape, riv_mask, riv_conductance, riv_stage, riv_bottom
        )
        case = NPF662LayeredCase(
            **masks,
            dx=self.dx,
            dy=self.dy,
            z_interfaces=z,
            kx=k[0],
            ky=k[1],
            kz=k[2],
            values=_array(bc_values, shape),
            initial=_array(bc_values if initial_head is None else initial_head, shape),
            source=_array(0.0 if rhs is None else rhs, shape),
            pass_through=passes,
            ghb_head=gh,
            ghb_conductance=gc,
            drn_conductance=dc,
            drn_elevation=de,
            riv_conductance=rc,
            riv_stage=rs,
            riv_bottom=rb,
            drn_entries=drn_entries,
            riv_entries=riv_entries,
            reducing_wel_entries=reducing_wel_entries,
            evt_entries=evt_entries,
            hfb_entries=barriers,
            sfr_packages=tuple(sfr_packages),
            uzf_packages=tuple(uzf_packages),
            lak_packages=tuple(lak_packages),
            amt_hmk=amt_hmk,
        )
        for name in ("initial", "values", "source"):
            native.check_field(name, getattr(case, name).ravel())
        wells = validate_well_entries(entries=wel_entries, shape=shape, active=active)
        recharge = _array(0.0 if R_field is None else R_field, (ny, nx))
        native.check_field("recharge", recharge.ravel())
        groups = _prepare_stresses(native, case)
        self._prepared_groups = groups
        self._native, self._case = native, case
        self._wells, self._recharge = wells, recharge
        self._history = ()
        self.update_mover(mvr, drn_depths)
        self._uzf_states = tuple(
            p.state if p.state is not None else _initial_waves(p.static, case.initial.ravel())
            for p in case.uzf_packages
        )
        self._lak_states = tuple(
            p.state if p.state is not None else initial_lak6_state(p.static)
            for p in case.lak_packages
        )
        self._invalidate()
        return self

    def update_K_fields(self, *, kx_field, ky_field, kz_field):
        k = [_array(x, self.shape) for x in (kx_field, ky_field, kz_field)]
        lakes = tuple(replace(pkg, static=pkg.static.with_conductivity(k[0], k[2]))
                      for pkg in self._case.lak_packages)
        self._native.update_k([v.ravel() for v in k])
        self._case = replace(self._case, kx=k[0], ky=k[1], kz=k[2], lak_packages=lakes)
        self._invalidate()

    def _change(self, **fields):
        case = replace(self._case, **fields)
        for name in ("initial", "values", "source"):
            if name in fields:
                self._native.check_field(name, fields[name].ravel())
        if any(name.endswith("_entries") for name in fields):
            self._prepared_groups = _prepare_stresses(self._native, case)
        self._case = case
        self._invalidate()

    def update_initial_head(self, initial_head):
        self._change(initial=_array(initial_head, self.shape))

    def update_recharge(self, *, R_field):
        recharge = _array(R_field, self.shape[1:])
        self._native.check_field("recharge", recharge.ravel())
        self._recharge = recharge
        self._invalidate()

    def update_wel_entries(self, *, entries):
        self._wells = validate_well_entries(
            entries=entries, shape=self.shape, active=self._case.active
        )
        self._invalidate()

    def update_rhs(self, rhs):
        self._change(source=_array(rhs, self.shape))

    def update_boundary_values(self, bc_values):
        self._change(values=_array(bc_values, self.shape))

    def update_drn_entries(self, entries):
        self._change(drn_entries=entries)

    def update_riv_entries(self, entries):
        self._change(riv_entries=entries)

    def update_evt_entries(self, *, entries):
        self._change(evt_entries=entries)

    def update_reducing_wel_entries(self, *, entries):
        self._change(reducing_wel_entries=entries)

    def update_sfr_packages(self, *, packages):
        self._change(sfr_packages=tuple(packages))

    def update_mover(self, transfers, depths):
        self._mvr = tuple(map(tuple, transfers))
        self._drn_depths = tuple(depths)
        self._invalidate()

    def update_uzf_packages(self, *, packages):
        packages = tuple(packages)
        if self._case.uzf_packages and len(packages) != len(self._case.uzf_packages):
            raise ValueError("UZF package count cannot change without rebuilding")
        self._change(uzf_packages=packages)

    def update_lak_packages(self, *, packages):
        packages = tuple(packages)
        if self._case.lak_packages and len(packages) != len(self._case.lak_packages):
            raise ValueError("LAK package count cannot change without rebuilding")
        rebound = tuple(replace(pkg, static=pkg.static.with_conductivity(self._case.kx, self._case.kz))
                        for pkg in packages)
        self._change(lak_packages=rebound)

    def uzf_lak_state(self):
        return self._uzf_states, self._lak_states

    def restore_uzf_lak_state(self, *, uzf_states, lak_states):
        uzf_states, lak_states = tuple(uzf_states), tuple(lak_states)
        if len(uzf_states) != len(self._case.uzf_packages) or len(lak_states) != len(self._case.lak_packages):
            raise ValueError("UZF/LAK state package counts")
        previous = self._uzf_states + self._lak_states
        for index, (old, new) in enumerate(zip(previous, uzf_states + lak_states, strict=True)):
            if type(old) is not type(new):
                raise ValueError("Incorrect surface state type")
            for name, expected in vars(old).items():
                value = getattr(new, name)
                shape = expected.shape
                if isinstance(new, Uzf6State) and expected.ndim == 2:
                    static = self._case.uzf_packages[index].static
                    if new.dp.ndim != 2 or not 9 <= new.dp.shape[1] <= static.capacity+8:
                        raise ValueError("Invalid UZF checkpoint wave capacity")
                    shape = (static.n, new.dp.shape[1])
                if value.shape != shape or value.dtype != expected.dtype or not np.isfinite(value).all():
                    raise ValueError(f"Invalid surface state field {name}")
            if isinstance(new, Uzf6State) and np.any((new.nwav < 1) | (new.nwav > new.dp.shape[1] - 8)):
                raise ValueError("Invalid UZF wave count")
        self._uzf_states = uzf_states
        self._lak_states = lak_states
        self._invalidate()

    def _update_rhs_and_wel(self, *, rhs, entries):
        wells = validate_well_entries(
            entries=entries, shape=self.shape, active=self._case.active
        )
        self.update_rhs(rhs=rhs)
        self._wells = wells

    def update_ghb(self, *, ghb_conductance, ghb_head, ghb_mask=None):
        c, h = _dense(
            self._native, "ghb", self.shape, ghb_mask, ghb_conductance, ghb_head
        )
        self._change(ghb_conductance=c, ghb_head=h)

    def restore_sfr_state(self, *, states):
        if len(states) != len(self._case.sfr_packages):
            raise ValueError("Stream state count")
        self._history = tuple(states)
        self._invalidate()

    def sfr_state(self):
        return self._history

    def _audit_forcing(self, rhs, recharge, wells):
        """Reassemble from original fields for the independent physical audit."""
        active = self._case.active
        if np.any(recharge[~active.any(axis=0)] != 0):
            raise ValueError("No recharge receiver")
        top = active.argmax(axis=0)
        r = np.zeros_like(rhs)
        np.put_along_axis(
            r, top[None], (recharge * (self.dy[:, None] * self.dx))[None], axis=0
        )
        r[self._case.fixed] = 0.0
        source = rhs + r
        gross = np.abs(rhs) + np.abs(r)
        if wells is not None:
            np.add.at(source, tuple(wells.cells.T), wells.rates)
            np.add.at(gross, tuple(wells.cells.T), abs(wells.rates))
        return source, np.maximum(gross, abs(source)), r

    def solve(
        self,
        *,
        transient=False,
        dt=None,
        head_prev=None,
        ss=0.0,
        sy=0.0,
        unconfined=False,
        npf_cell_type=None,
        npf_profile="auto",
        npf_compensated_head=False,
        npf_final_relative_tolerance=None,
        npf_final_physical_tolerance=_STRICT_RMS,
        npf_final_head_tolerance_m=None,
        linear_tolerance=None,
        polish_fraction=0.9,
        acceptance_mode="native",
        npf_layout="packed",
        npf_krylov_method=None,
        linear_acceleration=None,
        max_cycles=None,
        max_outer=80,
        krylov_restart=None,
        return_info=True,
        _forcing=None,
        _factor=1.0,
        _schedule=None,
        surface_dt=None,
        surface_first_step=True,
    ):
        """Solve with model-dependent defaults or select npf_profile='strict'.

        Explicit numerical keywords override the selected profile. Independent
        acceptance rechecks the same thresholds. A failure never changes them.
        For an experimental compensated steady plane, request
        npf_compensated_head=True and retain info["head_low"] with the
        returned head. The independent audit uses both parts.
        """
        if self._native is None:
            raise RuntimeError("Build the model first")
        if linear_acceleration is not None:
            # Uniform K-field callers also use the Cartesian spelling.
            method = str(linear_acceleration).strip().lower()
            if npf_krylov_method not in (None, method):
                raise ValueError("Conflicting linear solver settings")
            npf_krylov_method = method
        if npf_layout not in ("packed", "auto") or npf_krylov_method not in (None, "auto", "fgmres"):
            raise ValueError("Rust requires packed storage and auto or fgmres")
        if acceptance_mode == "device":
            acceptance_mode = "native"
        if acceptance_mode not in ("independent", "native"):
            raise ValueError("Unknown acceptance mode")
        if transient and (head_prev is None or dt is None or not dt > 0.0):
            raise ValueError("Transient flow requires previous heads and positive dt")
        if not transient and (dt is not None or head_prev is not None):
            raise ValueError("Set transient=True for storage")
        base = self._case
        has_uzf = bool(base.uzf_packages)
        has_lak = bool(base.lak_packages)
        if has_uzf or has_lak:
            if npf_compensated_head or _schedule is not None:
                raise ValueError("UZF and LAK require ordinary Rust solves without schedules")
            if surface_dt is not None and not float(surface_dt) > 0.0:
                raise ValueError("surface_dt must be positive")
        uzf_eff, uzf_states_in, lak_eff, lak_states_in = [], [], [], []
        for p, st in zip(base.uzf_packages, self._uzf_states, strict=True):
            f = p.forcing
            if surface_dt is not None:
                f = replace(f, dt=float(surface_dt))
            if not surface_first_step and f.reset_waves:
                f = replace(f, reset_waves=False)
            static, st = _trial_waves(p.static, st)
            uzf_eff.append(Uzf6Package(static, f, st))
            uzf_states_in.append(st)
        for p, st in zip(base.lak_packages, self._lak_states, strict=True):
            f = p.forcing
            if surface_dt is not None:
                f = replace(f, dt=float(surface_dt))
            lak_eff.append(Lak6Package(p.static, f, st))
            lak_states_in.append(st)
        uzf_dicts = _uzf_native_dicts(uzf_eff, uzf_states_in) if has_uzf else None
        lak_dicts = _lak_native_dicts(lak_eff, lak_states_in) if has_lak else None
        start = perf_counter()
        if _forcing is None:
            _forcing = (
                base.source,
                self._recharge,
                self._wells,
                base.sfr_packages,
                base.initial,
            )
        rhs, recharge, wells, packages, initial = _forcing
        duration = float(dt) if transient else 0.0
        independent = acceptance_mode == "independent"
        if npf_compensated_head:
            if transient or _schedule is not None or not independent or not return_info:
                raise ValueError("Compensated heads require one steady solve with independent acceptance and return_info")
        records, packages = _channels(packages, self._history, duration, independent)
        types = _parameter(
            int(unconfined) if npf_cell_type is None else npf_cell_type,
            self.shape,
            np.int32,
        )
        if types.any() and not unconfined:
            raise ValueError("Convertible cells require unconfined=True")
        if npf_profile == "auto":
            npf_profile = _default_flow_profile(base, types, packages)
        if npf_profile not in _PROFILES:
            raise ValueError("npf_profile must be auto, strict or prescribed_stage")
        settings = {
            "npf_profile": npf_profile,
            "npf_krylov_method": npf_krylov_method,
            "linear_tolerance": linear_tolerance,
            "krylov_restart": krylov_restart,
            "max_cycles": max_cycles,
            "max_outer": max_outer,
            "polish_fraction": polish_fraction,
            "npf_final_relative_tolerance": npf_final_relative_tolerance,
            "npf_final_physical_tolerance": npf_final_physical_tolerance,
            "npf_final_head_tolerance_m": npf_final_head_tolerance_m,
        }
        for key, default in _PROFILES[npf_profile].items():
            if settings[key] is None:
                settings[key] = default
        groups = self._prepared_groups
        prev = _array(head_prev, self.shape) if transient else None
        ss, sy = _parameter(ss, self.shape), _parameter(sy, self.shape)
        empty = np.empty(0)
        args = [
            initial,
            base.values,
            rhs,
            base.ghb_conductance,
            base.ghb_head,
            prev,
            ss,
            sy,
        ]
        old = self._native.checkpoint() if self._valid and independent else None
        clock = perf_counter()
        extra = {"compensated": True} if npf_compensated_head else {}
        from ..mf6_mover import bind_wells, diversions
        rights = diversions(base.sfr_packages)
        transfers = bind_wells(self._mvr, wells)
        if rights or transfers:
            extra["mvr"] = rights + transfers
        if self._drn_depths:
            extra["drn_depths"] = self._drn_depths
        if has_uzf:
            extra["uzf"] = uzf_dicts
        if has_lak:
            extra["lak"] = lak_dicts
        if linear_tolerance is not None:
            extra["forward_tol"] = linear_tolerance
        stopping = getattr(self, "_ims_stopping", None)
        if stopping:
            from ..ims import vector
            extra["ims"] = vector(stopping)
            max_outer = stopping["outer_maximum"]
            settings["max_cycles"] = stopping["inner_maximum"]
        result = self._native.solve(
            [(empty if x is None else x).ravel() for x in args],
            types.ravel(),
            duration,
            (
                _factor,
                np.ascontiguousarray(recharge, dtype=float).ravel(),
                _well_data(wells),
            ),
            records,
            [max_outer, settings["max_cycles"], settings["krylov_restart"]],
            [
                settings["npf_final_relative_tolerance"],
                npf_final_physical_tolerance,
                settings["npf_final_head_tolerance_m"],
                settings["linear_tolerance"],
                polish_fraction,
            ],
            settings["npf_krylov_method"] == "fgmres",
            independent,
            None if _schedule is None else _schedule[0],
            **extra,
        )
        audit = perf_counter()
        head = result.pop("head").reshape(
            self.shape if _schedule is None else (-1, *self.shape)
        )
        r = result.pop("recharge").reshape(self.shape)
        order = result.pop("order")
        if _schedule is None:
            periods = [result]
            result["seconds"] = audit - clock
        else:
            periods = result["periods"]
            result = periods[-1]
            _, duration, wells = _schedule
        if rights:
            result["sfr_diversion"] = result["mvr_rates"][:len(rights)]
            result["mvr_rates"] = result["mvr_rates"][len(rights):]
        streams = np.empty((len(order), 6))
        streams[order] = result.pop("streams").reshape(-1, 6)
        if self._mvr:
            sent = np.zeros(len(streams))
            for row, q in zip(self._mvr, result["mvr_rates"], strict=True):
                if row[0] == 0:
                    sent[row[2]] += q
            result["sfr_to_mvr"] = sent
        checks = None
        try:
            if independent:
                source, gross, audit_recharge = self._audit_forcing(
                    rhs * _factor, recharge, wells
                )
                if not (
                    np.array_equal(r, audit_recharge)
                    and np.array_equal(source.ravel(), result.pop("source"))
                    and np.array_equal(gross.ravel(), result.pop("gross"))
                ):
                    raise RuntimeError(
                        "Native sources disagree with independent assembly"
                    )
                case = replace(
                    base,
                    cell_type=types,
                    initial=initial,
                    source=source,
                    source_gross=gross,
                    sfr_packages=packages,
                    uzf_packages=tuple(uzf_eff),
                    lak_packages=tuple(lak_eff),
                )
                if self._mvr or self._drn_depths:
                    from ..mf6_mover import audit_case
                    case = audit_case(case, head, transfers, self._drn_depths, result, streams)
                ref = (
                    NPF662TransientReference(
                        case=case, previous=prev, dt=dt, ss=ss, sy=sy
                    )
                    if transient
                    else NPF662MatrixFreeReference(case=case)
                )
                low = None
                if npf_compensated_head:
                    low = result["head_low"].reshape(self.shape)
                    if not np.all(np.isfinite(low)) or np.any(np.abs(low) > 0.5 * np.abs(np.spacing(head))):
                        raise RuntimeError("Invalid compensated head remainder")
                    result["head_low"] = low
                    settings["npf_compensated_head"] = True
                thresholds = dict(
                    relative_tolerance=settings["npf_final_relative_tolerance"],
                    physical_tolerance=npf_final_physical_tolerance,
                    head_tolerance_m=settings["npf_final_head_tolerance_m"],
                )
                if npf_compensated_head:
                    rounded, fields = ref.evaluate(head=head, **thresholds)
                    del fields
                    result["rounded_head_audit"] = rounded
                    exported, count = drain_preserving_heads(head=head, low=low, entries=ref.drn)
                    result["hds_open_drain_cells"] = count
                    if count:
                        result["hds_head"] = exported
                        projected, fields = ref.evaluate(head=exported, **thresholds)
                        del fields
                        result["hds_audit"] = projected
                    thresholds["head_low"] = low
                checks, _fields = ref.evaluate(head=head, **thresholds)
                from ..ims import structurally_valid
                if not checks["independent_accepted"] and not (stopping and structurally_valid(checks)):
                    raise RuntimeError(
                        f"Independent residual failed, RMS {checks['physical_rms']:.5g}, relative {checks['relative_cell_imbalance']:.5g}"
                    )
            offset = 0
            history = []
            for pkg in packages:
                part = streams[offset : offset + len(pkg.inflow)]
                history.append(
                    ChannelState(
                        upstream=part[:, 3],
                        downstream=part[:, 1],
                        network_id=pkg.network.fingerprint,
                    )
                    if pkg.storage_weight is not None
                    else None
                )
                offset += len(part)
        except Exception:
            if old is not None:
                self._native.restore(old)
            else:
                self._invalidate()
            raise
        self._valid = True
        self._history = tuple(history)
        if has_uzf:
            self._uzf_states = _uzf_states_from_native(result, uzf_eff)
            uzf_in_grid = np.zeros(base.active.size, dtype=np.float64)
            offset = 0
            for p in base.uzf_packages:
                n = p.static.n
                vals = result["uzf_outflow_gw"][offset:offset + n]
                np.add.at(uzf_in_grid, p.static.cell, -vals)
                offset += n
            result["uzf_rates_into_gwf"] = uzf_in_grid.reshape(base.active.shape)
        if has_lak:
            self._lak_states = _lak_states_from_native(result, lak_eff)
            lak_in_grid = np.zeros(base.active.size, dtype=np.float64)
            offset = 0
            for p in base.lak_packages:
                nc = p.static.nconn
                vals = result["lak_outflow_gw"][offset:offset + nc]
                cells = result["lak_conn_cell"][offset:offset + nc]
                np.add.at(lak_in_grid, cells, -vals)
                offset += nc
            result["lak_rates_into_gwf"] = lak_in_grid.reshape(base.active.shape)
        self._order, self._groups = order, groups
        self._last = (streams, wells, r, duration)
        for j, period in enumerate(periods):
            self._epoch += 1
            public = np.empty_like(streams)
            if period is result:
                public[:] = streams
            else:
                public[order] = period.pop("streams").reshape(-1, 6)
            period.update(
                backend="rust",
                threads=self.threads,
                effective_solver_settings={
                    **settings,
                    "linear_tolerance": period["forward_linear_tolerance"],
                    "sensitivity_linear_tolerance": settings["linear_tolerance"],
                },
                acceptance_mode=acceptance_mode,
                independent_audit_performed=independent,
                npf_layout="packed",
                layout_reason="native packed Rust",
                precision="float64",
                multigrid={"cycle_kind": "v", "precision": "float64"},
                converged=True,
                stop_reason="accepted",
                numerical_setup_seconds=clock - start if not j else 0.0,
                independent_acceptance_seconds=perf_counter() - audit
                if independent
                else 0.0,
                independent_acceptance=checks,
                revision=self._epoch,
                streams=public,
                physical_acceptance={
                    k: period[k]
                    for k in (
                        "physical_rms",
                        "relative_cell_imbalance",
                        "signed_imbalance",
                        "max_cell_residual",
                    )
                },
            )
            if stopping:
                if not period.get("ims_closed"):
                    raise RuntimeError("Missing native IMS closure diagnostics")
                for key in ("ims_closed", "ims_outer_change", "ims_inner_change", "ims_inner_residual",
                            "strict_device_accepted", "local_balance_valid"):
                    period["physical_acceptance"][key] = period[key]
                period["stop_reason"] = "ims_closed"
        self._accepted_info = result
        if _schedule is not None:
            return head, {
                "converged": True,
                "accepted_steps": len(periods),
                "periods": periods,
                "backend": "rust",
            }
        if return_info:
            result["source_budgets"] = {
                "wel": signed_rate_budget(rates=None if wells is None else wells.rates),
                "volumetric": signed_rate_budget(rates=rhs if _factor == 1.0 else _factor * rhs),
                "recharge": signed_rate_budget(rates=r),
            }
            return head, result
        return head

    def _check_accepted(self, head, info):
        if not self._valid or info is not self._accepted_info:
            raise RuntimeError("Expected metadata from the latest accepted solve")
        if info.get("revision") != self._epoch or not info.get("converged"):
            raise ValueError("Invalid accepted solve metadata")
        if np.shape(head) != self.shape or not self._native.matches_head(
            np.ascontiguousarray(head, dtype=float).ravel()
        ):
            raise ValueError("Head does not match the latest accepted solve")

    def _rates(self, package, head, info, per_cell):
        self._check_accepted(head, info)
        name = str(package).lower()
        if name not in self._groups:
            raise ValueError("Expected DRN, RIV, REDUCING_WEL or EVT")
        group = self._groups[name]
        if group.start == group.stop:
            raise RuntimeError(f"No active {package} entries")
        kind = tuple(self._groups).index(name)
        rates = self._native.stress_rates(kind, per_cell)
        return rates.reshape(self.shape) if per_cell else rates

    def accepted_boundary_entry_rates(self, *, package, head, info):
        """Return outward discharges in stable cell order for the latest step."""
        return self._rates(package, head, info, False)

    def accepted_riv_discharge(self, *, head, info):
        """Signed groundwater discharge to rivers, summed by cell."""
        return self._rates("riv", head, info, True)

    def accepted_drn_discharge(self, *, head, info):
        """Groundwater discharge to drains, summed by cell."""
        return self._rates("drn", head, info, True)

    def accepted_wel_rates(self, *, head, info):
        """Return the original signed well rates from the latest step."""
        self._check_accepted(head, info)
        wells = self._last[1]
        return np.empty(0) if wells is None else wells.rates.copy()

    def _coupled_budget(self):
        """Water ledger for a recharge, pumping and stream trial."""
        if not self._valid:
            raise RuntimeError("No accepted solution")
        _, wells, recharge, _ = self._last
        data = self._native.coupled_budget(recharge.ravel(), _well_data(wells))
        return dict(
            **{k: v.reshape(self.shape) for k, v in data.items()},
            recharge=recharge,
            wel=np.empty(0) if wells is None else wells.rates,
        )

    def budget(self):
        if not self._valid:
            raise RuntimeError("No accepted solution")
        streams, wells, r, dt = self._last
        data = self._native.budget()
        return dict(
            **{
                k: data[k].reshape(self.shape)
                for k in ("storage", "ghb", "source", "chd", "residual")
            },
            flux=data["flux"].reshape(self.shape + (3,)),
            recharge=r.copy(),
            streams=streams.copy(),
            wel=np.empty(0) if wells is None else wells.rates.copy(),
            dt=dt,
            **{k: data["stress"][v] for k, v in self._groups.items()},
        )

    def solve_transient_npf(
        self,
        *,
        dt,
        head_prev,
        source_factors=None,
        recharge_rates=None,
        wel_rates=None,
        sfr_forcing=None,
        steps=None,
        **kwargs,
    ):
        times = np.asarray(dt, dtype=float)
        if times.ndim > 1:
            raise ValueError("Expected scalar or 1D timestep lengths")
        if steps is not None and (
            not isinstance(steps, (int, np.integer)) or steps < 1
        ):
            raise ValueError("Expected a positive integer number of steps")
        if times.ndim == 0:
            if steps is None:
                if source_factors is not None and np.ndim(source_factors):
                    steps = len(source_factors)
                elif np.ndim(recharge_rates) == 3:
                    steps = len(recharge_rates)
                elif wel_rates is not None:
                    steps = len(wel_rates)
                elif sfr_forcing is not None:
                    steps = len(sfr_forcing)
                else:
                    steps = 1
            times = np.full(steps, times.item())
        n = len(times)
        if steps is not None and steps != n:
            raise ValueError("Schedule length mismatch")
        if kwargs.get("return_info", True) is not True:
            raise ValueError("The history driver requires return_info=True")
        if not n or not np.isfinite(times).all() or np.any(times <= 0):
            raise ValueError("Invalid timestep lengths")
        factors = np.broadcast_to(
            1.0 if source_factors is None else source_factors, (n,)
        )
        rates = np.asarray(self._recharge if recharge_rates is None else recharge_rates)
        if rates.dtype.kind not in "buif":
            raise ValueError("Expected real numeric recharge rates")
        # Convert before broadcasting to preserve the zero-stride constant schedule.
        rates = np.broadcast_to(rates.astype(float, copy=False), (n, *self.shape[1:]))
        if not np.isfinite(factors).all() or not np.isfinite(rates).all():
            raise ValueError("Nonfinite schedule")
        wells = (
            [self._wells] * n
            if wel_rates is None
            else [
                validate_well_entries(
                    entries=x, shape=self.shape, active=self._case.active
                )
                for x in wel_rates
            ]
        )
        packages = [self._case.sfr_packages] * n if sfr_forcing is None else sfr_forcing
        if len(wells) != n or len(packages) != n:
            raise ValueError("Schedule length mismatch")
        head = _array(head_prev, self.shape)
        # Independent acceptance needs a callback after every physical state.
        # A varying SFR package can also change the network between steps.
        if sfr_forcing is None and kwargs.get("acceptance_mode", "native") == "native":
            depths = (
                np.empty(0)
                if rates.strides[0] == 0
                else np.ascontiguousarray(rates).ravel()
            )
            schedule = (
                [
                    np.ascontiguousarray(times),
                    np.ascontiguousarray(factors, dtype=float),
                    depths,
                ],
                None if wel_rates is None else [_well_data(w) for w in wells],
            )
            return self.solve(
                transient=True,
                dt=times[0],
                head_prev=head,
                _forcing=(self._case.source, rates[0], wells[0], packages[0], head),
                _schedule=(schedule, float(times[-1]), wells[-1]),
                **kwargs,
            )
        heads = []
        periods = []
        for j, t in enumerate(times):
            head, info = self.solve(
                transient=True,
                dt=t,
                _factor=factors[j],
                head_prev=head,
                _forcing=(
                    self._case.source,
                    rates[j],
                    wells[j],
                    packages[j],
                    head,
                ),
                **kwargs,
            )
            heads.append(head)
            periods.append(info)
        return np.stack(heads), {
            "converged": True,
            "accepted_steps": n,
            "periods": periods,
            "backend": "rust",
        }

    def linearize(self):
        return RustLinearization(self)

    def history_gradient(self, periods, observations, *, block=None):
        """Differentiate a transient template from its original previous head.

        Each (dt, factor) scales the entire prescribed source, including WEL
        and recharge. Observations are (step, flat cell, target, inverse SD).
        This uses native residual checks on replay and leaves live state alone.
        """
        if not self._valid or self._last[-1] <= 0:
            raise RuntimeError("Solve a transient template first")
        periods = [tuple(row) for row in periods]
        if block is None:
            block = max(1, int(np.ceil(np.sqrt(len(periods)))))
        if not isinstance(block, (int, np.integer)) or block < 1:
            raise ValueError("A positive checkpoint block length is required")
        result = self._native.history_gradient(
            periods, [tuple(row) for row in observations], block
        )
        op = self.linearize()
        g = result["gradient"]
        for key in g:
            if key == "source_factors":
                continue
            shape = (
                (len(self._order), 2)
                if key == "initial_stream"
                else op._shape(key, True)
            )
            g[key] = g[key].reshape(shape)
            if key in ("initial_stream", "sfr"):
                g[key] = g[key][np.argsort(self._order)]
        return result

    def log_k_objective(self, control, observations, *, prior_weight=0.0, **options):
        """Evaluate one log multiplier per cell, relative to the last build.

        A zero-centred independent Gaussian prior uses inverse standard
        deviations in prior_weight. This is a steady, stateless calibration
        map so repeated line-search evaluations start with identical heads.
        """
        if self._native is None:
            raise RuntimeError("Build the model first")
        if options.get("transient") or not options.get("return_info", True):
            raise ValueError("Use a steady solve with return_info=True")
        z, w = (_parameter(x, self.shape) for x in (control, prior_weight))
        scaled, prior = self._native.log_update(z.ravel(), w.ravel())
        kx, ky, kz = (v.reshape(self.shape) for v in scaled)
        self._case = replace(self._case, kx=kx, ky=ky, kz=kz)
        self._invalidate()
        head, info = self.solve(**options)
        loss, g = self._native.log_k_gradient(
            [tuple(row) for row in observations], prior
        )
        return loss, g.reshape(self.shape), head, info

    def log_k_gradient(self, observations):
        """Observations are (flat cell, target, inverse standard deviation)."""
        if not self._valid:
            raise RuntimeError("No accepted solution")
        loss, g = self._native.log_k_gradient([tuple(row) for row in observations])
        return loss, g.reshape(self.shape)


class RustLinearization:
    """Actions on the last accepted physical state, or a replayed checkpoint.

    The raw action accepts 7 stream input columns (external, lateral, rain,
    bed K, roughness, previous inflow and previous outflow) and 4 output
    columns (depth, outflow, exchange and inflow). Public reach order is
    independent of the internal topological sort.
    """

    def __init__(self, solver):
        self.solver = solver
        self._replay = None
        self.diagnostics = {}
        self.refresh()

    def refresh(self, *, conductivity_changed=False):
        s = self.solver
        if s is None or not s._valid:
            raise RuntimeError("Linearization needs an accepted state")
        self._epoch = s._epoch
        self._engine = s._native
        self._order = s._order
        self._groups = s._groups
        self._wells = s._last[1]
        self._replay = None

    def close(self):
        self.solver = self._engine = self._replay = None

    def _check(self):
        if (
            self.solver is None
            or self._epoch != self.solver._epoch
            or not self.solver._valid
        ):
            raise RuntimeError("Stale linearization, refresh after an accepted solve")

    def checkpoint(self):
        self._check()
        return (
            self._engine.checkpoint(),
            self._order.copy(),
            self._groups.copy(),
            self._wells,
        )

    def restore(self, saved):
        self._check()
        if self._replay is None:
            self._replay = self.solver._native.workspace()
        snap, order, groups, wells = saved
        self._replay.restore(snap)
        self._engine = self._replay
        self._order, self._groups, self._wells = order, groups, wells

    def _shape(self, key, controls):
        if key in ("conductivity", "flux"):
            return (*self.solver.shape, 3)
        if key == "sfr":
            return (len(self._order), 7 if controls else 4)
        if key == "stress":
            n = self._groups["evt"].stop
            return (n, 4) if controls else (n,)
        if key == "hfb":
            return (len(self.solver._case.hfb_entries or ()),)
        return self.solver.shape

    def _result(self, data, reverse):
        self.diagnostics = {
            "iterations": data.pop("iterations"),
            "true_relative": data.pop("relative"),
        }
        for key in data:
            data[key] = data[key].reshape(self._shape(key, reverse))
            if key == "sfr":
                data[key] = data[key][np.argsort(self._order)]
        return data

    def _forcing_direction(self, seeds):
        data = dict(seeds)
        if "recharge" not in data and "wel" not in data:
            return data
        s = self.solver
        recharge = _array(data.pop("recharge", 0.0), s.shape[1:])
        source = _array(data.pop("source", 0.0), s.shape)
        entries = None
        if "wel" in data:
            wells = data.pop("wel")
            if self._wells is None or np.shape(wells) != (len(self._wells),):
                raise ValueError("Expected one signed rate per well")
            entries = _well_data(self._wells, wells)
        data["source"] = self._engine.forcing_direction(
            source.ravel(), recharge.ravel(), entries
        ).reshape(s.shape)
        return data

    def _controls(self, fields):
        extra = set(fields).intersection(("recharge", "wel"))
        if "wel" in extra and self._wells is None:
            raise ValueError("No accepted well entries")
        return list(dict.fromkeys("source" if k in extra else k for k in fields))

    def _pullback(self, result, fields):
        """Transpose of recharge depth times area and additive signed wells."""
        if "recharge" in fields or "wel" in fields:
            cells = _indices(self._wells.cells) if "wel" in fields else None
            r, q = self._engine.forcing_transpose(result["source"].ravel(), cells)
            if "recharge" in fields:
                result["recharge"] = r.reshape(self.solver.shape[1:])
            if "wel" in fields:
                result["wel"] = q
        if "source" not in fields:
            result.pop("source", None)
        return result

    def action(self, seeds, fields, *, reverse=False):
        self._check()
        fields = tuple(fields)
        if not reverse:
            seeds = self._forcing_direction(seeds)
        data = {}
        for key, x in seeds.items():
            a = np.asarray(x, dtype=float)
            if a.shape != self._shape(key, not reverse):
                raise ValueError(f"Invalid {key} seed shape")
            if key == "sfr":
                a = a[self._order]
            data[key] = a.ravel()
        keys = self._controls(fields) if reverse else list(fields)
        out = self._result(self._engine.action(data, keys, reverse), reverse)
        return self._pullback(out, fields) if reverse else out

    def jvp(self, direction, *, face_flows=False, boundary_flows=False):
        fields = ["head"]
        if face_flows:
            fields.append("flux")
        if boundary_flows:
            fields.extend(["ghb", "stress", "sfr"])
        data = self.action(direction, fields)
        result = [data["head"]]
        if face_flows:
            result.append(data["flux"])
        if boundary_flows:
            result.append(
                dict(
                    ghb=data["ghb"],
                    sfr=data["sfr"],
                    **{key: data["stress"][sl] for key, sl in self._groups.items()},
                )
            )
        return tuple(result) if len(result) > 1 else result[0]

    def vjp(
        self,
        head_weights,
        *,
        face_forcing=None,
        boundary_forcing=None,
        fields=("conductivity", "source"),
    ):
        seeds = {"head": head_weights}
        if face_forcing is not None:
            seeds["flux"] = face_forcing
        if boundary_forcing:
            seeds["stress"] = np.zeros(self._shape("stress", False))
            for key, v in boundary_forcing.items():
                if key in ("ghb", "sfr"):
                    seeds[key] = v
                else:
                    seeds["stress"][self._groups[key]] = v
        return self.action(seeds, fields, reverse=True)

    def objective_gradient(
        self, residual, weights, *, fields=("conductivity", "source")
    ):
        self._check()
        r, w = (_array(x, self.solver.shape).ravel() for x in (residual, weights))
        fields = tuple(fields)
        loss, result = self._engine.objective_gradient(r, w, self._controls(fields))
        return loss, self._pullback(self._result(result, True), fields)
