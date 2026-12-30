"""Independent NumPy NPF/STO residuals for the MF6 6.6.2 default storage law."""
import numpy as np
from DARCY_WARP_PACKAGE.grid import cell_area
from scipy import sparse
from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference, quadratic_saturation_derivative
from DARCY_WARP_PACKAGE.validation.npf662_metrics import unbalanced_ungrounded_components
from DARCY_WARP_PACKAGE.validation.head_checks import invalid_head_values


def storage_previous_heads(*, case, previous, ss, sy):
    """Own the previous state and validate only cells used by STO."""
    head = np.array(previous, dtype=float, copy=True)
    if head.shape != case.active.shape:
        raise ValueError("Invalid previous transient head shape")
    free = (case.active != 0) & (case.fixed == 0)
    contributing = free & ((np.asarray(ss) > 0.0) | ((case.cell_types != 0) & (np.asarray(sy) > 0.0)))
    invalid = invalid_head_values(head=head)
    if np.any(contributing & invalid):
        raise ValueError("Invalid previous transient head on an active free storage cell")
    head[free & invalid] = case.initial[free & invalid]
    head[case.fixed != 0] = case.values[case.fixed != 0]
    head[case.active == 0] = 0.0
    return head


def _storage_tangent(ss, yield_coefficient, thickness, head, bottom, sat, derivative):
    tangent = ss*thickness*(sat+derivative*(head-bottom-thickness*sat))
    tangent += yield_coefficient*thickness*derivative
    return tangent


def storage_terms(state, *, head, with_tangent=True):
    """Evaluate native or reference storage without constructing a face operator."""
    c = state.case
    thickness = c.thicknesses
    sat, derivative = quadratic_saturation_derivative(head=head, bottom=c.bottoms,
        thickness=thickness, cell_type=c.cell_types)
    old, unused = quadratic_saturation_derivative(head=state.previous, bottom=c.bottoms,
        thickness=thickness, cell_type=c.cell_types)
    change = sat-old
    yield_coefficient = np.where(c.cell_types != 0, state.sy, 0.)
    # Difference of Ss*T*s*(h-bottom-T*s/2), factored to retain small changes.
    elastic = state.ss*thickness*(sat*(head-state.previous)
        +change*(state.previous-c.bottoms-.5*thickness*(sat+old)))
    gravity = yield_coefficient*thickness*change
    factor = cell_area(c.dx, c.dy, c.active.shape)/state.dt
    accumulation = np.where(state.free, (elastic+gravity)*factor, 0.)
    if not with_tangent:
        return accumulation, None
    tangent = _storage_tangent(state.ss, yield_coefficient, thickness, head, c.bottoms, sat, derivative)
    return accumulation, np.where(state.free, tangent*factor, 0.)


class NPF662TransientReference(NPF662Reference):
    def __init__(self, *, case, previous, dt, ss, sy, _face_arrays=None):
        super().__init__(case=case, _face_arrays=_face_arrays)
        self.refresh_storage(previous=previous, dt=dt, ss=ss, sy=sy)

    def refresh_storage(self, *, previous, dt, ss, sy):
        """Validate a new physical step on the same independently assembled grid."""
        case = self.case
        if np.ndim(dt) != 0 or not np.isfinite(dt) or dt <= 0.:
            raise ValueError('Positive finite transient dt required')
        self.dt = float(dt)
        self.ss = np.broadcast_to(np.asarray(ss, dtype=float), self.shape).copy()
        self.sy = np.broadcast_to(np.asarray(sy, dtype=float), self.shape).copy()
        if any(np.any(~np.isfinite(value)) or np.any(value < 0.) for value in (self.ss, self.sy)):
            raise ValueError('Finite nonnegative Ss and Sy required')
        if np.any(self.sy > 1.):
            raise ValueError('Specific yield must not exceed one')
        self.previous = storage_previous_heads(case=case, previous=previous, ss=self.ss, sy=self.sy)
        if np.any(case.cell_types != 0):
            # Only the previous tangent is required here. Evaluate the same
            # derivative on free rows without forming a second saturation,
            # the accumulation residual or an inactive grid of intermediates.
            rows = np.flatnonzero(self.free)
            h = self.previous.ravel()[rows]
            bottom = case.bottoms.ravel()[rows]
            thickness = case.thicknesses.ravel()[rows]
            types = case.cell_types.ravel()[rows]
            sat, derivative = quadratic_saturation_derivative(
                head=h, bottom=bottom, thickness=thickness, cell_type=types)
            yield_coefficient = np.where(types != 0, self.sy.ravel()[rows], 0.)
            tangent = _storage_tangent(self.ss.ravel()[rows], yield_coefficient, thickness,
                                       h, bottom, sat, derivative)
            factor = cell_area(case.dx, case.dy, self.shape)/self.dt
            if np.ndim(factor):
                factor = np.broadcast_to(factor, self.shape).ravel()[rows]
            self.preconditioner_storage = np.zeros(self.shape)
            self.preconditioner_storage.ravel()[rows] = tangent*factor
        else:
            # Confined saturation is one with zero derivative. No need to
            # form two saturation fields and an unused accumulation rate.
            tangent = (self.ss * case.thicknesses) * (cell_area(case.dx, case.dy, self.shape) / self.dt)
            self.preconditioner_storage = np.where(self.free, tangent, 0.)

    def storage(self, *, head):
        """Return accumulation rate and its tangent, positive into storage.

        :param head: Current total head in canonical cell order.
        """
        return storage_terms(self, head=head)

    def check_components(self):
        labels = self.potential_component_labels()
        drn_occupied, riv_occupied = self.boundary_occupancy()
        storage_potential=(self.case.thicknesses>0.)&(
            (self.ss>0.)|((self.sy>0.)&(self.case.cell_types!=0)))
        grounded=((self.case.fixed!=0)|(self.ghb_conductance>0.)|
                  (drn_occupied|riv_occupied).reshape(self.shape)|storage_potential)
        if self.case.sfr_packages:
            grounded |= self.sfr_boundary_potential().reshape(self.shape)
        unbalanced=unbalanced_ungrounded_components(labels=labels,active=self.case.active,
            grounded=grounded,source=self.case.source)
        if unbalanced:
            label,cells,net_source=unbalanced[0]
            raise ValueError(f'Ungrounded transient component {label} with {cells} cells has '
                             f'nonzero net source={net_source:.17g}')

    def jacobian(self, *, head, include_sfr=True):
        """Add the storage tangent to the steady Jacobian.

        :param head: Current groundwater heads.
        :param include_sfr: Include the standard local SFR approximation.
        :return: Backward-Euler Jacobian.
        """
        return super().jacobian(head=head, include_sfr=include_sfr)+sparse.diags(self.storage(head=head)[1].ravel())

    def _balance_storage(self, *, head):
        return self.storage(head=head)
