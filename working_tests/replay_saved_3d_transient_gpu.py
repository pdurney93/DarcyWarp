"""Replay an existing six-period MF6 Cartesian history without a native run."""
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import math
import json

import flopy
import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
if __package__:
    from .sanity_3d_controls import read_profiles
else:
    from sanity_3d_controls import read_profiles


def load_reference(*, reference_path):
    with np.load(file=reference_path, allow_pickle=False) as saved:
        data = {name: saved[name].copy() for name in saved.files}
    simulation = flopy.mf6.MFSimulation.load(sim_ws=str(reference_path.parent/'mf6_transient'), verbosity_level=0)
    native = simulation.get_model()
    shape = data['initial_head'].shape
    kx, kz = native.npf.k.array.copy(), native.npf.k33.array.copy()
    np.testing.assert_allclose(actual=kx, desired=np.broadcast_to(array=data['hk_2d'], shape=shape))
    np.testing.assert_allclose(actual=native.ic.strt.array, desired=data['initial_head'], atol=1e-7)
    np.testing.assert_array_equal(actual=native.dis.idomain.array, desired=data['active'])
    np.testing.assert_allclose(actual=native.sto.ss.array, desired=float(data['ss']))
    np.testing.assert_allclose(actual=simulation.tdis.perioddata.array['perlen'], desired=float(data['dt_days']))
    np.testing.assert_array_equal(actual=simulation.tdis.perioddata.array['nstp'], desired=1)
    if np.any(native.npf.icelltype.array):
        raise ValueError('This reference must be confined')
    return data, kx, kz


def replay(*, reference_path, output, device, implementations, repeats, options, tolerance):
    wp.init()
    data, kx, kz = load_reference(reference_path=reference_path)
    nz, ny, nx = kx.shape
    free = (data['active'] != 0)&(data['bc_mask'] == 0)
    result = dict(reference=str(reference_path), sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        metadata_verified=True, tolerance_m=tolerance, runs=[])
    for implementation in implementations:
        for repeat in range(repeats+1):
            previous = data['initial_head'].copy()
            rows, heads = [], []
            wp.synchronize_device(device=device)
            started = perf_counter()
            with WarpDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=float(data['dx']), dz=float(data['dz']),
                    device=device, implementation=implementation) as model:
                source = np.zeros_like(a=previous)
                model.build_from_K_fields(kx_field=kx, ky_field=kx, kz_field=kz, active=data['active'],
                    bc_mask=data['bc_mask'], bc_values=data['bc_values'], rhs=source, initial_head=previous)
                for period, rate in enumerate(data['recharge_rates']):
                    source[0] = rate*float(data['dx'])**2*data['active'][0]
                    model.update_rhs(rhs=source)
                    model.update_initial_head(initial_head=previous)
                    old = previous.copy()
                    head, info = model.solve(transient=True, storage_coeff=float(data['ss']),
                        dt=float(data['dt_days']), head_prev=previous, **options)
                    np.testing.assert_array_equal(actual=previous, desired=old)
                    difference = head[free]-data['heads_per_period'][period][free]
                    maximum = float(np.max(np.abs(difference)))
                    rows.append(dict(period=period, accepted=bool(info['converged'] and maximum <= tolerance),
                        head_rmse_m=float(np.sqrt(np.mean(difference**2))), head_max_m=maximum, info=info))
                    heads.append(head.copy())
                    previous = head.copy()
                wp.synchronize_device(device=device)
                elapsed = perf_counter()-started
            row = dict(implementation=implementation, repeat=repeat, warmup=repeat == 0,
                seconds=elapsed, accepted=all(item['accepted'] for item in rows), periods=rows)
            result['runs'].append(row)
            output.joinpath('cartesian_saved_transient.json').write_text(data=json.dumps(obj=result, indent=2, default=str))
            np.savez_compressed(file=output/f'cartesian_saved_{implementation}_{repeat}.npz', heads=np.stack(arrays=heads))
            print(f'Saved transient {implementation} repeat={repeat}: {elapsed:.4f}s accepted={row["accepted"]}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Saved .npz beside the mf6_transient directory")
    parser.add_argument("--output", type=Path, default=Path("outputs/saved-3d-transient"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--implementations", nargs="+", choices=("classic", "fast"),
                        default=("classic", "fast"))
    parser.add_argument("--repeats", type=int, default=3, help="Measured runs after one warm-up")
    parser.add_argument("--tolerance", type=float, default=1e-2, help="Maximum head error in metres")
    args = parser.parse_args(argv)
    if args.repeats < 1 or not math.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("repeats and tolerance must be positive and finite")
    if not args.reference.is_file() or not (args.reference.parent / "mf6_transient").is_dir():
        parser.error("supply the saved archive and its adjacent mf6_transient directory")
    root = Path(__file__).resolve().parents[1]
    options = read_profiles(root=root, transient_only=True)["transient"]
    args.output.mkdir(parents=True, exist_ok=True)
    replay(reference_path=args.reference, output=args.output, device=args.device,
           implementations=args.implementations, repeats=args.repeats, options=options,
           tolerance=args.tolerance)


if __name__ == "__main__":
    main()
