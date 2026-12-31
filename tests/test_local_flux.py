"""Remote anchors, local representability and the independent NPF gate."""
from types import SimpleNamespace
import numpy as np
import pytest
from DARCY_WARP_PACKAGE.validation.npf662_metrics import local_balance_valid


@pytest.mark.parametrize("remote", [1.e6, 1.e10])
def test_shared_restraint_does_not_supply_local_roundoff(remote):
    case = SimpleNamespace(fixed=np.zeros(2),source=np.zeros(2))
    head = np.full(2,340.)
    data = dict(case=case,free=np.ones(2,bool),left=np.array([0]),right=np.array([1]),
        head=head,flux=np.zeros(1),conductance=np.ones(1),ghb_conductance=np.array([remote,0.]),
        ghb_exchange=np.zeros(2),component_anchor=np.full(2,remote/2),
        thresholds=dict(physical_rms_m3_day=1.e-12,relative_cell_imbalance=2.e-6,head_equivalent_rms_m=1.e-6))
    half_step = 0.5*np.spacing(head[0])*remote
    assert local_balance_valid(residual=np.array([half_step,0.]),**data)
    assert not local_balance_valid(residual=np.array([0.,half_step]),**data)
    assert not local_balance_valid(residual=np.array([0.,-0.3]),**data)
