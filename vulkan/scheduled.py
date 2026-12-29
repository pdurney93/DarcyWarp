# SPDX-License-Identifier: AGPL-3.0-only
"""Export prepared NPF steps and check every saved native endpoint."""
import argparse
import json
from itertools import chain
from pathlib import Path
import struct

import numpy as np

from DARCY_WARP_PACKAGE.grid import cell_area
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662LayeredCase, NPF662Reference
from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import NPF662TransientReference
from fixture import export
from streams import stream_table

FIXTURES = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'prepared'


def inputs(setup, *, chd_suppressed=None):
    """Reuse DarcyWarp's checked forcing translation. Require one fixed mask."""
    model = setup.model
    if np.any(model.pass_through):
        raise ValueError('Pass-through cells require a different adjacency layout')
    fixed = None
    with setup.for_run(routing_backend='device') as prepared:
        for period, (transient, lengths) in enumerate(model.periods):
            for step, length in enumerate(lengths):
                f, excluded = prepared.read(kper=period, kstp=step)
                supported = {'bc_mask', 'bc_values', 'rhs', 'ghb_conductance', 'ghb_head',
                             'wel_entries', 'drn_entries', 'riv_entries', 'sfr_packages'}
                if excluded:
                    # MF6 gives a prescribed head precedence over DRN and
                    # GHB on that cell. The importer has already suppressed
                    # those entries. Never admit inactive exclusions here.
                    if chd_suppressed is None or any(
                            k not in ('DRN', 'GHB') or set(v) != {'chd'}
                            for k, v in excluded.items()):
                        raise ValueError('Unsupported excluded boundary entries')
                    chd_suppressed.update(excluded)
                if any(f[k] is not None and len(f[k]) for k in f.keys() - supported):
                    raise ValueError('Unsupported or excluded boundary entries')
                if fixed is not None and not np.array_equal(fixed, f['bc_mask']):
                    raise ValueError('Prescribed topology changed')
                fixed = np.array(f['bc_mask'], dtype=bool)
                q = np.zeros(model.shape) if f['rhs'] is None else np.array(f['rhs'], dtype=float)
                gross = np.abs(q)
                for cell, rate in f['wel_entries'] or ():
                    if fixed[cell] or not model.active[cell]:
                        raise ValueError('Well must be on a free row')
                    q[cell] += rate
                    gross[cell] += abs(rate)
                case = NPF662LayeredCase(kx=model.kx, ky=model.ky, kz=model.kz, active=model.active,
                    fixed=fixed, values=f['bc_values'], source=q, source_gross=np.maximum(gross, np.abs(q)),
                    initial=model.initial, cell_type=model.cell_type, dx=model.dx, dy=model.dy, z_interfaces=model.interfaces,
                    ghb_conductance=f['ghb_conductance'], ghb_head=f['ghb_head'],
                    drn_entries=f['drn_entries'], riv_entries=f['riv_entries'],
                    sfr_packages=f.get('sfr_packages') or ())
                case.validate()
                yield case, float(length) if transient else None, f


def write_schedule(setup, path, directed=False):
    """Write topology once. Each record stores the actual forcing, never results."""
    model = setup.model
    count = sum(len(lengths) for _, lengths in model.periods)
    suppressed = {} if directed else None
    records = inputs(setup, chd_suppressed=suppressed)
    initial = next(records)
    if model.ss is None and any(t for t, _ in model.periods):
        raise ValueError('A transient schedule requires defined specific storage')
    write_steps(initial[0], chain([initial], records), count, model.ss, model.sy, path, directed=directed)
    return initial[0], suppressed


def boundary_table(case, free):
    """Merge validated CSR columns, keeping drains first on tied cells."""
    drn, riv = case.drn_entries, case.riv_entries
    nd = len(drn) if drn is not None else 0
    nr = len(riv) if riv is not None else 0
    data = np.empty((nd+nr, 4), dtype='<f8')
    offsets = np.zeros(int(free.sum())+1, dtype='<f8')
    # validate() rebuilt each CSR in stable order. All records belong to
    # free cells, so selecting the inclusive ends skips only empty rows.
    for package in (drn, riv):
        if package is not None:
            offsets[1:] += package.offsets[1:][free.ravel()]
    if offsets[-1] != nd+nr:
        raise ValueError('Boundary entries outside the free rows')
    if nd:
        data[:nd, 0] = drn.conductance
        data[:nd, 1] = drn.first_level
        data[:nd, 2:] = 0.
    if nr:
        data[nd:, 0] = riv.conductance
        data[nd:, 1] = riv.second_level
        data[nd:, 2] = riv.third_level
        data[nd:, 3] = 1.
    if nd and nr:
        cells = np.concatenate((drn.flat_cells, riv.flat_cells))
        data = data[np.argsort(cells, kind='stable')]
    return offsets, data


def write_steps(first, records, count, ss, sy, path, *, directed=False, derivatives=None, shared_k=False):
    """Write a single checked DIS geometry and a sequence of boundary fields."""
    if shared_k and (derivatives is None or len(derivatives) != count):
        raise ValueError('Expected a single complete series for a shared log-K field')
    first.validate()
    export(first, path)
    shape = first.active.shape
    fixed = first.fixed != 0
    free = (first.active != 0) & ~fixed
    volume = cell_area(first.dx, first.dy, shape) * first.thicknesses
    capacity = volume * (0. if ss is None else ss)
    routed = bool(first.sfr_packages)
    if routed and directed:
        raise ValueError('Directed drain schedules cannot route streams')
    convertible = routed or np.any(first.cell_types)
    specific_yield = np.where(first.cell_types != 0, 0. if sy is None else sy, 0.)
    with path.open('r+b') as target:
        if directed and (count != 1 or shape[0] != 1 or not convertible):
            raise ValueError('Expected one convertible plane')
        version = b'DWVK0005' if convertible else b'DWVK0003'
        if routed:
            version = b'DWVK0007'
        if derivatives is not None:
            if directed or routed or not count or len(derivatives) % count:
                raise ValueError('Expected complete derivative sets without routing or continuation')
            if convertible:
                version = b'DWVK000B' if shared_k else b'DWVK000A'
            else:
                version = b'DWVK0009' if shared_k else b'DWVK0008'
        target.write(b'DWVK0006' if directed else version)
        target.seek(0, 2)
        if derivatives is not None:
            from sensitivity import payload
            payload(first, derivatives, target, shared_k=shared_k)
        target.write(struct.pack('<I', count))
        if routed:
            reaches = stream_table(first, free)[0].shape[0]
            target.write(struct.pack('<I', reaches))
        if convertible:
            height = np.where(first.cell_types != 0, first.thicknesses, -first.thicknesses)
            for field in (first.bottoms, height):
                for mask in (free, fixed):
                    np.asarray(field[mask], dtype='<f8').tofile(target)
        if directed:
            # These medians depend on static geometry and K only. A shift
            # never enters the physical residual or accepted endpoint.
            ratio = np.asarray(first.dy).reshape(-1, 1) / np.asarray(first.dx)
            scale = (.5*first.kx*ratio + .5*first.ky/ratio)*first.thicknesses
            diagonal = np.memmap(path, dtype='<f8', mode='r', shape=shape,
                                 offset=20+17*first.active.size)
            positive = diagonal[free & (diagonal > 0.)]
            typical = np.median(positive) if positive.size else 1.
            controls = (.08*np.median(scale[free]), typical, 5.*np.median(first.thicknesses[free]))
            np.asarray(controls, dtype='<f8').tofile(target)
        actual = 0
        for case, dt, _ in records:
            actual += 1
            if case is not first:
                case.validate()
            if any(getattr(case, key, None) is not None for key in (
                    'drn_conductance', 'riv_conductance', 'evt_entries', 'hfb_entries',
                    'reducing_wel_entries')) or bool(case.sfr_packages) != routed:
                raise ValueError('Unsupported scheduled boundary representation')
            for key in ('active', 'fixed', 'cell_types', 'bottoms', 'thicknesses', 'kx', 'ky', 'kz', 'dx', 'dy'):
                if not np.array_equal(getattr(first, key), getattr(case, key)):
                    raise ValueError(f'Changed static model field {key}')
            if dt is not None and (not np.isfinite(dt) or dt <= 0. or ss is None):
                raise ValueError('Invalid transient storage or time step')
            storage = capacity / dt if dt else np.zeros(shape)
            offsets, entries = boundary_table(case, free)
            target.write(struct.pack('<II', int(dt is not None), len(entries)))
            gross = np.abs(case.source) if case.source_gross is None else case.source_gross
            for field in (case.source, gross, storage, case.ghb_conductance, case.ghb_head):
                if field is None:
                    field = np.zeros(shape)
                np.asarray(field[free], dtype='<f8').tofile(target)
            offsets.tofile(target)
            entries.tofile(target)
            if convertible:
                release = volume * specific_yield / dt if dt else np.zeros(shape)
                np.asarray(release[free], dtype='<f8').tofile(target)
            np.asarray(case.values[fixed], dtype='<f8').tofile(target)
            if routed:
                streams, _ = stream_table(case, free)
                if len(streams) != reaches:
                    raise ValueError('Reach count changed')
                streams.tofile(target)
        if actual != count:
            raise ValueError('Inconsistent step count')


def verify_steps(setup, path, reference):
    import flopy
    model = setup.model
    previous = model.initial.copy()
    rows = []
    with flopy.utils.HeadFile(reference, precision='double') as mf6, path.open('rb') as src:
        keys = mf6.get_kstpkper()
        expected_keys = [(j, i) for i, (_, periods) in enumerate(model.periods) for j in range(len(periods))]
        if keys != expected_keys:
            raise ValueError('Mismatched MF6 period or time-step indices')
        for index, (case, dt, _) in enumerate(inputs(setup)):
            free = case.active & ~case.fixed
            head = np.where(case.fixed, case.values, previous)
            head[free] = np.fromfile(src, dtype='<f8', count=int(free.sum()))
            audit = NPF662Reference(case=case) if dt is None else NPF662TransientReference(
                case=case, previous=previous, dt=dt, ss=model.ss, sy=model.sy)
            checks, _ = audit.evaluate(head=head, physical_tolerance=1.e-12, relative_tolerance=1.e-11)
            expected = mf6.get_data(kstpkper=keys[index])
            difference = float(np.abs(head[case.active] - expected[case.active]).max())
            row = dict(step=index, dt=dt, max_mf6_difference_m=difference)
            for key in ('physical_rms', 'physical_max', 'signed_imbalance', 'relative_cell_imbalance',
                        'acceptance_head_residual_rms'):
                row[key] = float(checks[key])
            if not checks['independent_accepted'] or not checks['local_balance_valid'] or not difference < 1.e-7:
                raise RuntimeError(row)
            previous = head
            rows.append(row)
        if len(rows) != len(keys) or src.read(1):
            raise ValueError('Mismatched schedule lengths')
    print(json.dumps(rows, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['export', 'verify'])
    parser.add_argument('path', type=Path)
    parser.add_argument('--directed', action='store_true')
    parser.add_argument('--setup', type=Path, default=FIXTURES / 'confined-four-steps.dw')
    parser.add_argument('--mf6', type=Path, default=FIXTURES / 'confined-four-steps.mf6-heads')
    args = parser.parse_args()
    prepared = PreparedSetup(path=args.setup.resolve())
    if args.action == 'export':
        write_schedule(prepared, args.path, directed=args.directed)
    else:
        verify_steps(prepared, args.path, args.mf6)
