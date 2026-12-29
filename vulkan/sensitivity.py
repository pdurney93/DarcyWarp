# SPDX-License-Identifier: AGPL-3.0-only
"""Confined log-K/source derivatives, checked against independent perturbations and optional Warp."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import struct
import tempfile
from time import perf_counter

import numpy as np

from benchmark import digest, metadata, timed
from fixture import export, problem
from DARCY_WARP_PACKAGE.grid import cell_area
from working_tests.validate_npf662_confined import NPF662Reference, make_gpu_model


def directions(case, count):
    """One log multiplier per free cell scales all three principal conductivities."""
    rng = np.random.default_rng(732)
    free = (case.active != 0) & (case.fixed == 0)
    for _ in range(count):
        log_k = .2 * rng.normal(size=free.shape) * free
        source = .002 * rng.normal(size=free.shape) * free
        observed = case.values + rng.normal(size=free.shape) * .1
        weights = rng.uniform(.2, 2., size=free.shape) * free
        yield log_k, source, observed, weights


def payload(case, pairs, stream, *, shared_k=False):
    """Free-row series in DIS order, after the unmodified model arrays."""
    if not pairs or case.hfb_entries is not None or case.sfr_packages:
        raise ValueError('Expected harmonic faces and at least one derivative pair')
    free = (case.active != 0) & (case.fixed == 0)
    stream.write(struct.pack('<I', len(pairs)))
    dz = case.thicknesses
    volume = cell_area(case.dx, case.dy, free.shape) * dz
    widths = (case.dx, np.asarray(case.dy).reshape(-1, 1), dz)
    for width, k in zip(widths, (case.kx, case.ky, case.kz), strict=True):
        half = .5 * np.broadcast_to(width, free.shape)[free]**2
        np.asarray(half / (volume[free] * k[free]), dtype='<f8').tofile(stream)
    for slot, pair in enumerate(pairs):
        if len(pair) != 4 or any(field.shape != free.shape for field in pair):
            raise ValueError('Expected four full-grid fields per derivative pair')
        if shared_k and slot:
            if not np.array_equal(pair[0], pairs[0][0]):
                raise ValueError('Shared log-K direction changed')
            pair = pair[1:]
        for field in pair:
            np.asarray(field[free], dtype='<f8').tofile(stream)


def write(case, pairs, path):
    if np.any(case.cell_types):
        raise ValueError('Convertible derivatives require scheduled geometry')
    export(case, path)
    with path.open('r+b') as stream:
        stream.write(b'DWVK0004')
        stream.seek(0, 2)
        payload(case, pairs, stream)


def perturb(case, pair, step):
    log_k, source, _, _ = pair
    multiplier = np.exp(step * log_k)
    changed = replace(case, kx=case.kx*multiplier, ky=case.ky*multiplier, kz=case.kz*multiplier,
                      source=case.source+step*source)
    head, checks, _ = NPF662Reference(case=changed).solve()
    if not checks['independent_accepted']:
        raise ArithmeticError('independent perturbation failed')
    return head


def check(case, pairs, path, runs, finite_differences):
    free = (case.active != 0) & (case.fixed == 0)
    rows = np.fromfile(path, dtype='<f8').reshape(1+3*len(pairs), int(free.sum()))
    if not np.isfinite(rows).all():
        raise ArithmeticError('nonfinite derivative output')
    head = np.where(case.fixed, case.values, case.initial)
    head[free] = rows[0]
    checks, _ = NPF662Reference(case=case).evaluate(head=head, physical_tolerance=1.e-12,
                                                   relative_tolerance=1.e-11)
    if not checks['independent_accepted'] or not checks['local_balance_valid']:
        raise ArithmeticError('unaccepted forward solution')
    results = []
    for index, pair in enumerate(pairs):
        log_k, source, observed, weights = pair
        tangent, source_grad, k_grad = rows[1+3*index:4+3*index]
        loss = .5 * np.sum((weights*(head-observed))**2)
        lhs = np.sum((weights**2*(head-observed))[free] * tangent)
        rhs = np.sum(source[free]*source_grad + log_k[free]*k_grad)
        np.testing.assert_allclose(lhs, rhs, atol=2.e-9, rtol=5.e-9)
        record = dict(loss=float(loss), transpose_error=float(abs(lhs-rhs)), directional=float(rhs))
        for run in runs:
            if run.get('pair') == index and run['direction'] == 'vjp':
                np.testing.assert_allclose(run['loss'], loss, rtol=1.e-12, atol=1.e-12)
        if finite_differences:
            step = 1.e-4
            plus = perturb(case, pair, step)
            minus = perturb(case, pair, -step)
            fd = (plus[free]-minus[free])/(2*step)
            error = np.linalg.norm(fd-tangent)/np.linalg.norm(fd)
            objective = .5*np.sum(weights**2*(plus+minus-2*observed)*(plus-minus))/(2*step)
            if not error < 1.e-5:
                raise ArithmeticError(error)
            np.testing.assert_allclose(rhs, objective, atol=1.e-7, rtol=1.e-5)
            record.update(step=step, relative_fd_error=float(error), objective_fd_error=float(abs(rhs-objective)))
        results.append(record)
    return rows, results


def cuda_comparison(case, pairs, rows, repeat):
    import warp as wp
    from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

    free = (case.active != 0) & (case.fixed == 0)
    conductivity = np.stack((case.kx, case.ky, case.kz), axis=-1)
    samples = []

    def device(field):
        shape = (free.size,) + field.shape[3:]
        return wp.array(np.ascontiguousarray(field.reshape(shape)), device='cuda:0', dtype=wp.float64)

    with make_gpu_model(case=case, device='cuda:0') as model:
        h, info = model.solve(npf_layout='packed', npf_preconditioner='kcycle',
                              npf_kcycle_controls=NPF662KCycleControls(levels=9, use_cuda_graph=True),
                              npf_final_relative_tolerance=1.e-11, acceptance_mode='independent',
                              krylov_restart=24)
        if (not info['converged'] or not info['independent_acceptance']['independent_accepted']
                or info['sparse_recovery_solves'] or info['npf_layout'] != 'packed'):
            raise RuntimeError(info['stop_reason'])
        np.testing.assert_allclose(h[free], rows[0], rtol=0., atol=1.e-8)
        op = NPFLinearization(model, restart=24)
        try:
            for run in range(repeat+1):
                for index, (log_k, source, observed, weights) in enumerate(pairs):
                    direction = dict(source=device(source), conductivity=device(conductivity*log_k[..., None]))
                    residual = device(h-observed)
                    sigma_inverse = device(weights)
                    wp.synchronize_device('cuda:0')
                    start = perf_counter()
                    tangent = op.jvp(direction, device=True)
                    wp.synchronize_device('cuda:0')
                    mid = perf_counter()
                    forward = op.diagnostics
                    cost, grad = op.objective_gradient(residual, sigma_inverse, device=True,
                                                       fields=('source', 'conductivity'))
                    wp.synchronize_device('cuda:0')
                    end = perf_counter()
                    tangent = tangent.numpy().reshape(free.shape)
                    grad_log = np.sum(conductivity*grad['conductivity'].numpy().reshape(conductivity.shape), axis=-1)
                    actual = np.array([tangent[free], grad['source'].numpy().reshape(free.shape)[free], grad_log[free]])
                    expected = rows[1+3*index:4+3*index]
                    errors = np.linalg.norm(actual-expected, axis=1)/np.linalg.norm(expected, axis=1)
                    if not np.all(errors < 1.e-8):
                        raise ArithmeticError(errors)
                    samples.append(dict(run=run, pair=index, jvp=mid-start, vjp=end-mid,
                                        iterations=[forward['iterations'], op.diagnostics['iterations']],
                                        relative_errors=errors.tolist(), loss=float(cost)))
        finally:
            op.close()
    return dict(device=wp.get_device('cuda:0').name, warp=wp.__version__, samples=samples,
                pool_peak_bytes=wp.get_mempool_used_mem_high('cuda:0'))


def benchmark(args, folder):
    report = metadata(args.binary)
    case = problem(args.grid, 1)
    pairs = list(directions(case, args.pairs))
    data, heads, log = folder/'data', folder/'heads', folder/'native.log'
    write(case, pairs, data)
    trial = timed([args.binary, data, heads, '24', str(args.repeat)], log)
    settings, *runs = [json.loads(line) for line in log.read_text().splitlines()]
    if len(runs) != (args.repeat+1)*(1+2*args.pairs):
        raise RuntimeError('incomplete native runs')
    for run in runs:
        for row in run.get('linear', [run]):
            if row['residuals'][-1] > row['target']:
                raise ArithmeticError('true residual failed')
    rows, checks = check(case, pairs, heads, runs, args.fd)
    report.update(grid=args.grid, seed=732, derivative_rtol=1.e-11,
                  input_sha256=digest(data), output_sha256=digest(heads), checks=checks,
                  settings=settings, runs=runs, **trial)
    if args.cuda:
        report['cuda'] = cuda_comparison(case, pairs, rows, args.repeat)
    args.output.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print(checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--grid', nargs=2, type=int, default=(15, 23))
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--pairs', type=int, default=2)
    parser.add_argument('--fd', action='store_true', help='centred independent CPU solves on small grids')
    parser.add_argument('--cuda', action='store_true', help='cross-check each field against Warp CUDA')
    args = parser.parse_args()
    if args.pairs < 1 or args.repeat < 1:
        parser.error('use positive pair and repeat counts')
    args.binary = args.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as temp:
        benchmark(args, Path(temp))
