# SPDX-License-Identifier: AGPL-3.0-only
"""Optional Warp control for routed.py. Runs in a separate process."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import flopy
import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from working_tests.cuda_receipt import receipt


def run(model, setup, work, repeat):
    device = wp.get_device('cuda:0')
    info = receipt(wp)
    with flopy.utils.CellBudgetFile(model / 'freyberg6_freyberg.cbc') as bf:
        net = [float(q['q'].sum()) for q in bf.get_data(text='SFR')]
    samples = []
    for k in range(repeat+1):
        target = work / f'cuda-{k}'
        with patch('DARCY_WARP_PACKAGE.solvers.npf662_newton.assign_sparse_correction',
                   side_effect=AssertionError('Unexpected sparse correction')):
            report = run_mf6_model(setup, target, device='cuda:0', backend='warp',
                precision='float64', acceptance_mode='independent', verbose=False,
                solver_options=dict(npf_layout='packed', npf_final_relative_tolerance=1.e-11, krylov_restart=8),
                reference_head_file=model / 'freyberg6_freyberg.hds')
        steps = report['steps']
        comparisons = report['head_comparison']
        if (report['accepted_steps'] != 25 or len(steps) != 25 or len(comparisons) != 25
                or not all(row['max_abs'] < .001 for row in comparisons)):
            raise RuntimeError('Freyberg head comparison failed')
        if not all(s['independent_audit_performed'] and s['npf_layout'] == 'packed'
                   and s['krylov_method'] == 'FGMRES' and not s['sparse_recovery_solves']
                   and s['fgmres_graph_solves'] for s in steps):
            raise RuntimeError('Expected audited packed graph solves without sparse recovery')
        flux = [s['sfr']['net'] for s in steps]
        np.testing.assert_allclose(net, flux, rtol=.001, atol=.001)
        totals = {key: sum(s[key] for s in steps) for key in (
            'outer_iterations', 'krylov_iterations', 'fgmres_graph_solves', 'krylov_scalar_readbacks',
            'hierarchy_graph_replays', 'sparse_recovery_solves',
            'numerical_solution_seconds', 'solve_seconds', 'independent_acceptance_seconds')}
        samples.append(dict(run=k, run_s=report['run_seconds'], totals=totals, flux=flux,
                            pool_high_bytes=wp.get_mempool_used_mem_high(device), heads=comparisons,
                            physical=[{key: s['final_metrics'][key] for key in ('physical_rms',
                                       'relative_cell_imbalance', 'signed_imbalance')} for s in steps]))
        if k == 0:
            info['steady'] = steps[0]['effective_solver_settings']
            info['transient'] = steps[1]['effective_solver_settings']
    info['samples'] = samples
    (work/'cuda.json').write_text(json.dumps(info, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
