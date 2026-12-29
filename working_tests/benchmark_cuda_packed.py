# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare packed FP64 CUDA solves in separate processes against saved active heads."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

# An exported baseline may also contain an older working_tests package.
if __package__:
    from .cuda_receipt import receipt
else:
    from cuda_receipt import receipt


import numpy as np
import warp as wp

from working_tests.validate_npf662_confined import make_case, make_gpu_model


def select(record, fields):
    return {key: record[key] for key in fields.split()}


def benchmark(args):
    wp.config.enable_backward = False
    wp.init()
    from DARCY_WARP_PACKAGE.solvers import npf662_fgmres, npf662_kernels, npf662_packed
    from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

    device = wp.get_device('cuda:0')
    environment = receipt(wp, archive_revision=args.archive_revision)
    start = perf_counter()
    for module in (npf662_kernels, npf662_packed, npf662_fgmres):
        wp.load_module(module=module, device=device)
    projection = npf662_fgmres._project_tiles
    if projection.module.name != npf662_fgmres.__name__:
        wp.load_module(module=projection.module, device=device, block_dim=32)
    wp.synchronize_device(device)
    load = perf_counter() - start
    shape = (3, *args.grid)
    start = perf_counter()
    case = make_case(shape=shape, spacing=(2., 3., 1.), variant='masked', end_heads=(12., 9.),
                     contrast=(-args.contrast, args.contrast), source=-.2, seed=561, layer_kz=(.1, .2, 3.))
    active = case.active != 0
    initial = case.initial.copy()
    inputs = perf_counter() - start
    graph = not args.eager
    nonlinear = None
    if args.tiled or args.reuse_trial is not None:
        nonlinear = NPF662NewtonControls(tiled_reductions=args.tiled, reuse_trial_state=bool(args.reuse_trial))
    controls = NPF662KCycleControls(levels=9, use_cuda_graph=graph)
    result = dict(environment=environment, schema=2, seed=561, fp64=True,
                  free=int(np.count_nonzero(active & (case.fixed == 0))), levels=9,
                  final_relative_tolerance=1.e-11, device=device.name, warp=wp.__version__, shape=shape, active=int(active.sum()),
                  restart=args.restart, contrast=args.contrast, graph=graph, tiled=args.tiled, module_load_s=load, inputs_s=inputs, runs=[])
    reference = np.load(args.reference) if args.reference else None
    start = perf_counter()
    with make_gpu_model(case=case, device=str(device)) as model:
        wp.synchronize_device(device)
        result['build_s'] = perf_counter() - start
        result['model_bytes'] = wp.get_mempool_used_mem_current(device)
        for index in range(args.repeat + 1):
            restore = 0.
            if index:
                start = perf_counter()
                model.update_initial_head(initial.copy())
                wp.synchronize_device(device)
                restore = perf_counter() - start
            with patch.object(wp, 'ScopedCapture', wraps=wp.ScopedCapture) as capture, \
                 patch.object(wp, 'capture_launch', wraps=wp.capture_launch) as replay:
                start = perf_counter()
                heads, info = model.solve(acceptance_mode='independent', npf_preconditioner='kcycle',
                                          npf_final_relative_tolerance=1.e-11, npf_layout='packed',
                                          npf_krylov_method='fgmres', krylov_restart=args.restart,
                                          npf_newton_controls=nonlinear, npf_kcycle_controls=controls)
                wp.synchronize_device(device)
                wall = perf_counter() - start
            checks = info['independent_acceptance']
            history = info['linear_history']
            if not (info['converged'] and checks['independent_accepted'] and history
                    and all(row['true_residual'] <= row['target'] for row in history)
                    and info['fgmres_graph_solves'] == (len(history) if graph else 0)
                    and info['sparse_recovery_solves'] == 0
                    and info['npf_layout'] == 'packed' and info['krylov_method'] == 'FGMRES'):
                raise RuntimeError((info['stop_reason'], checks, history))
            start = perf_counter()
            values = heads[active]
            if reference is None:
                reference = values.copy()
                np.save(args.save, reference)
            np.testing.assert_allclose(values, reference, atol=1.e-8, rtol=0., equal_nan=False)
            comparison = perf_counter() - start
            row = select(info, 'seconds production_acceptance_seconds numerical_solution_seconds numerical_setup_seconds independent_acceptance_seconds '
                         'solution_retrieval_seconds outer_iterations krylov_iterations krylov_restarts '
                         'fallback_count sparse_recovery_solves nonlinear_backtracks fgmres_graph_solves krylov_scalar_readbacks '
                         'krylov_synchronization_seconds workspace_reused jacobian_vector_products')
            row.update(reuse_trial=info["controls"]["reuse_trial_state"],
                       physical_evaluations=info["nonlinear_residual_evaluations"],
                       wall_s=wall, restore_s=restore, comparison_s=comparison,
                       captures=capture.call_count, replays=replay.call_count,
                       peak_bytes=wp.get_mempool_used_mem_high(device),
                       live_bytes=wp.get_mempool_used_mem_current(device),
                       max_delta=float(np.max(np.abs(values-reference))),
                       checks=select(checks, 'physical_rms physical_max relative_cell_imbalance signed_imbalance '
                                     'head_residual_rms independent_accepted'),
                       mg=select(info['multigrid'], 'unknowns smoother cycle_kind precision allocated_device_bytes '
                                 'hierarchy_reused packed_jacobian applications cycles'),
                       linear=[select(item, 'iterations true_residual target') for item in history])
            result['runs'].append(row)
            print(index, row['numerical_solution_seconds'], row['krylov_iterations'], row['max_delta'],
                  row['peak_bytes'], flush=True)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--archive-revision', help='Full commit SHA for an exported solver')
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--save', type=Path)
    choice.add_argument('--reference', type=Path)
    parser.add_argument("--contrast", type=float, default=1., help="Log10 conductivity half range")
    parser.add_argument('--grid', type=int, nargs=2, default=(385, 513))
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--restart', type=int, default=24)
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--tiled', action='store_true', help='Use the existing tiled physical reduction')
    parser.add_argument('--reuse-trial', action=argparse.BooleanOptionalAction, default=None)
    benchmark(parser.parse_args())
