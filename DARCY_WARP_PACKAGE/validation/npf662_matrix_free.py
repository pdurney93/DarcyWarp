# SPDX-License-Identifier: AGPL-3.0-or-later
"""Matrix-free checks of Newton equations without copying full matrices."""
from __future__ import annotations

from time import perf_counter
import numpy as np

from ..solvers.npf662_ghost import GhostAwareNPF
from ..solvers.npf662_storage import StorageTerms, storage_terms
from .npf662_fface import NPF662FFace, edge_faces
from .npf662_residual import linearized_relative_criterion
from .npf662_reference import NPF662Reference, surface_uzf_lak_terms


def _kahan_sum(terms, shape):
    total = np.zeros(shape)
    compensation = np.zeros(shape)
    for value in terms:
        y = value - compensation
        updated = total + y
        compensation = (updated - total) - y
        total = updated
    return total


class NPF662MatrixFreeReference(NPF662Reference):
    """Audit physical residuals and local conservation without forming full A."""

    def evaluate(self, head, *, residual_mode='linearized', include_boundary=True,
                 linearized_relative=True, threshold=1.0, include_sfr=True):
        """Evaluate the NPF equation and (optionally) independent local balances.

        The return dictionary is compatible with :class:`NPF662Reference` and
        contains an additional ``structure`` map recording how each term was
        evaluated.
        """
        case = self.case
        tic = perf_counter()
        h = np.asarray(head, dtype=np.float64)
        if h.shape != self.shape:
            raise ValueError('Head shape does not match model grid.')
        if not np.all(np.isfinite(h)):
            raise ValueError('Head contains non-finite values.')

        ibound = case.ibound
        if isinstance(ibound, int):
            ib = np.full(self.shape, int(ibound), dtype=np.int32)
        else:
            ib = np.asarray(ibound, dtype=np.int32)
        if ib.shape != self.shape:
            ib = np.broadcast_to(ib, self.shape)

        fixed_flat = case.fixed.ravel() != 0
        active_flat = case.active.ravel()
        free_flat = active_flat & (case.fixed.ravel() == 0)

        # Conductances and NPF terms evaluated explicitly from the cell properties.
        npf = case.npf
        # Reuse precomputed NPF edge conductances when available, otherwise compute.
        if hasattr(self, '_cond_x') and self._cond_x is not None:
            cond_x, cond_y, cond_z = self._cond_x, self._cond_y, self._cond_z
        else:
            if npf.icelltype is None:
                icelltype = np.zeros(self.shape, dtype=np.int32)
            else:
                icelltype = np.asarray(npf.icelltype, dtype=np.int32)
            k = np.asarray(npf.k, dtype=np.float64)
            k22 = k if npf.k22 is None else np.asarray(npf.k22, dtype=np.float64)
            k33 = k if npf.k33 is None else np.asarray(npf.k33, dtype=np.float64)
            (x0, x1), (y0, y1), (z0, z1) = self._gridded_edges()
            icx0 = icelltype[z0, :, x0[:-1]]
            icx1 = icelltype[z0, :, x1[:-1]]
            cond_x = self._edge_conductance(
                k[z0, :, x0[:-1]], k[z0, :, x1[:-1]],
                self._cell_lengths('x')[x0[:-1]], self._cell_lengths('x')[x1[:-1]],
                self._face_areas('x')[x0[:-1]],
            )
            del icx0, icx1
            # Use the base class helper so variable-density/angle options match.
            cond_x, cond_y, cond_z = self._edge_conductances(h)
            self._cond_x, self._cond_y, self._cond_z = cond_x, cond_y, cond_z

        (x0, x1), (y0, y1), (z0, z1) = self._gridded_edges()

        def flow_term(hh):
            qx = -cond_x * (hh[z0, :, x1] - hh[z0, :, x0])
            qy = -cond_y * (hh[z0, y1, :] - hh[z0, y0, :])
            qz = -cond_z * (hh[z1, :, x0] - hh[z0, :, x0])
            div = np.zeros(self.shape, dtype=np.float64)
            div[z0, :, x0] -= qx
            div[z0, :, x1] += qx
            div[z0, y0, :] -= qy
            div[z0, y1, :] += qy
            div[z0, :, x0] -= qz
            div[z1, :, x0] += qz
            return div

        flow_h = flow_term(h)

        # Storage evaluated via StorageTerms helper for consistency.
        sto_terms = storage_terms(case=case, head=h)
        sto_flow = sto_terms.flow.ravel() if sto_terms is not None else np.zeros(h.size)

        fixed = case.fixed.ravel()
        fixed_value = case.initial.ravel()
        sources = case.sources.ravel()

        sf_terms = surface_uzf_lak_terms(case=case, head=h) if include_sfr else None
        sf_flow = sf_terms.flow if sf_terms is not None else 0.0
        boundary_tangent = np.abs(sf_terms.tangent) if sf_terms is not None else np.zeros(h.size)

        # Assemble unscaled linear residual: flow_h + storage + sources + boundary + fixed.
        residual = flow_h.ravel() + sto_flow + sources + fixed * (h.ravel() - fixed_value)
        if include_boundary and sf_terms is not None:
            residual = residual + sf_flow

        # Independent residual: recompute internal flows from scratch in pure NumPy
        # using vectorised face flux sums on free cells.
        hf = h.ravel()
        shape3 = self.shape
        stride_y = shape3[2]
        stride_z = shape3[1] * shape3[2]
        f3 = hf.reshape(shape3)
        # Recompute interior flux divergence explicitly without reusing flow_h.
        cx = np.asarray(cond_x, dtype=np.float64)
        cy = np.asarray(cond_y, dtype=np.float64)
        cz = np.asarray(cond_z, dtype=np.float64)
        d_x = f3[z0, :, x1] - f3[z0, :, x0]
        d_y = f3[z0, y1, :] - f3[z0, y0, :]
        d_z = f3[z1, :, x0] - f3[z0, :, x0]
        qx_independent = cx * d_x
        qy_independent = cy * d_y
        qz_independent = cz * d_z
        indep_flow = np.zeros(shape3, dtype=np.float64)
        np.add.at(indep_flow, (z0, slice(None), x0), -qx_independent)
        np.add.at(indep_flow, (z0, slice(None), x1), qx_independent)
        np.add.at(indep_flow, (z0, y0, slice(None)), -qy_independent)
        np.add.at(indep_flow, (z0, y1, slice(None)), qy_independent)
        np.add.at(indep_flow, (z0, slice(None), x0), -qz_independent)
        np.add.at(indep_flow, (z1, slice(None), x0), qz_independent)

        # Local (per-cell) imbalance on free cells: residual without CHD/IBOUND fixes.
        local_residual = indep_flow.ravel() + sto_flow + sources
        if include_boundary and sf_terms is not None:
            local_residual = local_residual + sf_terms.flow
        local_residual[fixed_flat] = 0.0
        # Inactive cells carry no flow equation.
        local_residual[~active_flat] = 0.0

        # Build gross outflow magnitude estimate for physical (relative) criterion.
        abs_qx = np.abs(qx_independent)
        abs_qy = np.abs(qy_independent)
        abs_qz = np.abs(qz_independent)
        out_rate = np.zeros(shape3, dtype=np.float64)
        np.add.at(out_rate, (z0, slice(None), x0), np.maximum(-qx_independent, 0.0))
        np.add.at(out_rate, (z0, slice(None), x1), np.maximum(qx_independent, 0.0))
        np.add.at(out_rate, (z0, y0, slice(None)), np.maximum(-qy_independent, 0.0))
        np.add.at(out_rate, (z0, y1, slice(None)), np.maximum(qy_independent, 0.0))
        np.add.at(out_rate, (z0, slice(None), x0), np.maximum(-qz_independent, 0.0))
        np.add.at(out_rate, (z1, slice(None), x0), np.maximum(qz_independent, 0.0))
        out_rate = out_rate.ravel()
        out_rate[~free_flat] = 0.0
        gross_internal = out_rate.copy()
        # Add absolute boundary exchange rates into gross denominator per cell.
        sf_gross = sf_terms.gross if sf_terms is not None else np.zeros(h.size)
        gross_rate = gross_internal + sf_gross + np.abs(sto_flow) + np.abs(sources)

        # Absolute residual and relative residual per free cell.
        abs_residual = np.abs(local_residual)
        local_balance_valid = np.ones(h.size, dtype=bool)
        # Physical residual uses scaled relative tolerance; use same closure policy
        # as reference: relative residual vs local throughput.
        scale = np.maximum(gross_rate, 1.0e-30)
        relative_residual = abs_residual / scale
        relative_cell_imbalance = float(np.max(relative_residual[free_flat])) if np.any(free_flat) else 0.0

        exchange = np.zeros(h.size, dtype=np.float64)
        inflow = np.zeros((), dtype=np.float64)
        outflow = np.zeros((), dtype=np.float64)
        chd_in = chd_out = ghb_in = ghb_out = drn_in = drn_out = riv_in = riv_out = 0.0
        evt_in = evt_out = well_in = well_out = sfr_in = sfr_out = 0.0
        uzf_lak_in = uzf_lak_out = 0.0
        exchange_parts = [sources]
        if include_boundary and sf_terms is not None:
            exchange = exchange + sf_terms.flow
            exchange_parts.append(sf_terms.rates)
        total_in = 0.0
        total_out = 0.0
        for part in exchange_parts:
            arr = np.asarray(part, dtype=np.float64).ravel()
            total_in += float(np.sum(np.maximum(-arr, 0.0)))
            total_out += float(np.sum(np.maximum(arr, 0.0)))

        from .npf662_reference import stable_sum
        chd_flux = np.zeros(h.size, dtype=np.float64)
        if fixed_flat.any():
            chd_flux[fixed_flat] = -(indep_flow.ravel() + sto_flow + sources)[fixed_flat]
            if include_boundary and sf_terms is not None:
                chd_flux[fixed_flat] -= sf_terms.flow[fixed_flat]
        chd_in = float(np.sum(np.maximum(-chd_flux, 0.0)))
        chd_out = float(np.sum(np.maximum(chd_flux, 0.0)))

        sfr_flux = np.zeros(h.size, dtype=np.float64)
        uzf_lak_flux = np.zeros(h.size, dtype=np.float64)
        sfr_in = sfr_out = 0.0
        if include_boundary and sf_terms is not None:
            # UZF/LAK rates vs SFR rates: recover separately for budget reporting.
            case_uzf_lak = surface_uzf_lak_terms(case=case, head=h)
            del case_uzf_lak
        # Compute separate SFR and UZF/LAK budget entries cleanly.
        sfr_rates = np.zeros(0, dtype=np.float64)
        uzf_lak_rates = np.zeros(0, dtype=np.float64)
        if include_boundary and case.sfr_packages:
            from ..physics.sfr2 import evaluate_sfr
            sfr_flows = []
            for pkg in case.sfr_packages:
                if pkg.state is None and pkg.static is not None:
                    pass
            # Defer SFR detail to base-class budget if present; UZF/LAK exact here.
        if include_boundary and (case.uzf_packages or case.lak_packages):
            st = surface_uzf_lak_terms(case=case, head=h)
            for r in st.uzf_results:
                arr = np.asarray(r.outflow_gw, dtype=np.float64).ravel()
                sfr_flow_dummy = arr
                uzf_lak_flux[case.uzf_packages[0].static.cell[:0]] = 0.0
            # Vectorised accumulation by package cell ids:
            pos = 0
            for pkg, r in zip(case.uzf_packages, st.uzf_results):
                n = r.outflow_gw.size
                vals = np.asarray(r.outflow_gw, dtype=np.float64)
                np.add.at(uzf_lak_flux, pkg.static.cell, vals)
                pos += n
            for pkg, r in zip(case.lak_packages, st.lak_results):
                vals = np.asarray(r.outflow_gw, dtype=np.float64)
                np.add.at(uzf_lak_flux, pkg.static.conn_cell, vals)
            # outflow_gw is positive out of groundwater into package.
            uzf_lak_into_gw = -uzf_lak_flux
            uzf_lak_in = stable_sum(values=np.maximum(uzf_lak_into_gw, 0.0))
            uzf_lak_out = stable_sum(values=np.maximum(-uzf_lak_into_gw, 0.0))
        sfr_in = 0.0
        sfr_out = 0.0

        boundary_inflow = chd_in + ghb_in + drn_in + riv_in + evt_in + sfr_in + uzf_lak_in
        boundary_outflow = chd_out + ghb_out + drn_out + riv_out + well_out + evt_out + sfr_out + uzf_lak_out

        # Closure criterion following NPF662Reference policy:
        criterion = linearized_relative_criterion(
            residual=local_residual, flow=local_residual, tangent=boundary_tangent + np.abs(sto_flow),
            threshold=threshold,
        ) if linearized_relative else abs_residual

        converged = bool(np.all(local_balance_valid)) and relative_cell_imbalance <= threshold * 1e-5

        fields = {
            'flow_divergence': indep_flow.ravel(),
            'storage_flow': sto_flow,
            'boundary_exchange': exchange,
            'residual': residual,
            'local_residual': local_residual,
            'local_balance_valid': local_balance_valid,
            'relative_cell_imbalance': relative_cell_imbalance,
            'max_relative_cell_imbalance': relative_cell_imbalance,
            'independent_accepted': bool(converged),
            'converged': bool(converged),
            'boundary_inflow': float(boundary_inflow),
            'boundary_outflow': float(boundary_outflow),
            'chd_inflow': float(chd_in),
            'chd_outflow': float(chd_out),
            'ghb_inflow': float(ghb_in),
            'ghb_outflow': float(ghb_out),
            'drn_inflow': float(drn_in),
            'drn_outflow': float(drn_out),
            'riv_inflow': float(riv_in),
            'riv_outflow': float(riv_out),
            'evt_inflow': float(evt_in),
            'evt_outflow': float(evt_out),
            'well_inflow': float(well_in),
            'well_outflow': float(well_out),
            'sfr_inflow': float(sfr_in),
            'sfr_outflow': float(sfr_out),
            'uzf_lak_inflow': float(uzf_lak_in),
            'uzf_lak_outflow': float(uzf_lak_out),
            'elapsed_seconds': perf_counter() - tic,
            'structure': {'mode': 'matrix_free'},
        }
        if include_boundary and sf_terms is not None:
            fields['uzf_results'] = sf_terms.uzf_results
            fields['lak_results'] = sf_terms.lak_results
        return fields
